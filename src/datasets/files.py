"""Get dataset files: download them from Kaggle, accept uploads, and find or extract them.

Files live in ``data/raw/<dataset>/``, which Git ignores. Kaggle credentials are read from
the environment or the user's own .kaggle folder and are never stored or logged.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PureWindowsPath
from urllib.parse import urlparse

from config.settings import DATA_DIR
from config.sources import SOURCES, Source

RAW_DIR = DATA_DIR / "raw"
MAX_FILE = 1_000_000_000       # bytes; the largest real file is about 200 MB
TIMEOUT = 60


class DatasetError(ValueError):
    """Something is wrong with the dataset. The message is safe to show to the user."""


def folder(key: str) -> Path:
    if key not in SOURCES:
        raise DatasetError(f"Unknown dataset: {key}")
    return RAW_DIR / key


# ----------------------------------------------------------------- credentials
def _authorisation() -> str | None:
    """The HTTP Authorization header for Kaggle, or None without credentials."""
    home = Path(os.getenv("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle")
    token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if not token and (home / "access_token").is_file():
        token = (home / "access_token").read_text(encoding="utf-8").strip()
    if token:
        return f"Bearer {token}"
    user, secret = os.getenv("KAGGLE_USERNAME", ""), os.getenv("KAGGLE_KEY", "")
    if not (user and secret) and (home / "kaggle.json").is_file():
        try:
            saved = json.loads((home / "kaggle.json").read_text(encoding="utf-8"))
            user, secret = saved["username"], saved["key"]
        except (ValueError, KeyError) as exc:
            raise DatasetError("The kaggle.json file could not be read.") from exc
    if user and secret:
        return "Basic " + base64.b64encode(f"{user}:{secret}".encode()).decode()
    return None


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Kaggle redirects to a storage server, which must not receive the credentials."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlparse(newurl).hostname != urlparse(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


def _open(request: urllib.request.Request):
    return urllib.request.build_opener(_SafeRedirect).open(request, timeout=TIMEOUT)


def manual_steps(source: Source) -> str:
    steps = [f"Sign in at {source.url}"]
    if source.competition:
        steps.append("Open the Rules tab and accept the rules")
    steps += ["Download the data as a zip file",
              f"Put the zip (or the files inside it) in data/raw/{source.key}, or upload it here",
              "Import it"]
    return "\n".join(f"{i}. {s}." for i, s in enumerate(steps, 1))


def download(key: str, opener=_open) -> Path:
    """Download a dataset from Kaggle. On any failure the existing files are untouched."""
    source = SOURCES[key]
    if not source.kaggle:
        raise DatasetError("This dataset is not on Kaggle.")
    auth = _authorisation()
    if source.competition and auth is None:
        raise DatasetError("Kaggle needs an API token for this dataset, and none was found. "
                           "Use the manual steps instead.")
    kind = "competitions/data/download-all" if source.competition else "datasets/download"
    request = urllib.request.Request(
        f"https://www.kaggle.com/api/v1/{kind}/{source.kaggle}",
        headers={"User-Agent": "nexus-ai"} | ({"Authorization": auth} if auth else {}))
    target = folder(key)
    target.mkdir(parents=True, exist_ok=True)
    part, final = target / "download.part", target / "download.zip"
    try:
        with opener(request) as response, part.open("wb") as out:
            size = 0
            while block := response.read(1 << 20):
                size += len(block)
                if size > MAX_FILE:
                    raise DatasetError("The download is larger than expected, so it was stopped.")
                out.write(block)
        if not zipfile.is_zipfile(part):
            raise DatasetError("Kaggle did not send a zip file. Use the manual steps instead.")
        part.replace(final)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise DatasetError("Kaggle refused the download. Check your API token"
                               + (" and accept the competition rules" if source.competition else "")
                               + " on the Kaggle website.") from exc
        raise DatasetError(f"Kaggle answered with error {exc.code}. Try again later.") from exc
    except OSError as exc:
        raise DatasetError("The download failed. Check your internet connection.") from exc
    finally:
        part.unlink(missing_ok=True)
    for name in source.files:  # older extracted copies would hide the new download
        (target / name).unlink(missing_ok=True)
    return final


def save_upload(key: str, filename: str, data: bytes) -> Path:
    """Keep an uploaded zip, or one of the dataset's own CSV files."""
    # The browser may send a Windows or a POSIX path; keep only the file name, on any system.
    source, name = SOURCES[key], PureWindowsPath(filename).name
    known = {f.lower(): f for f in source.files}
    target = folder(key)
    if name.lower().endswith(".zip"):
        target.mkdir(parents=True, exist_ok=True)
        path = target / "download.zip"
        new = target / "upload.part"
        new.write_bytes(data)
        if not zipfile.is_zipfile(new):
            new.unlink()
            raise DatasetError("That is not a valid zip file.")
        new.replace(path)
        for f in source.files:
            (target / f).unlink(missing_ok=True)
        return path
    if name.lower() not in known:
        raise DatasetError(f"Expected a zip file or one of: {', '.join(source.files)}.")
    target.mkdir(parents=True, exist_ok=True)
    path = target / known[name.lower()]
    path.write_bytes(data)
    return path


# ------------------------------------------------------------ finding and extracting
def _extract(archive: Path, wanted: dict[str, str], target: Path) -> None:
    """Extract only the files we know by name. Paths inside the zip are ignored."""
    try:
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                name = wanted.get(Path(item.filename.replace("\\", "/")).name.lower())
                if name is None or item.is_dir() or (target / name).exists():
                    continue
                if item.file_size > MAX_FILE:
                    raise DatasetError(f"{name} is larger than expected.")
                part = target / f"{name}.part"
                with z.open(item) as src, part.open("wb") as out:
                    shutil.copyfileobj(src, out)
                part.replace(target / name)
    except (zipfile.BadZipFile, RuntimeError) as exc:
        raise DatasetError(f"{archive.name} is damaged. Download it again.") from exc


def locate(key: str) -> dict[str, Path]:
    """Paths of the dataset's files, extracting zips when needed. Raises if any is missing."""
    source, target = SOURCES[key], folder(key)
    wanted = {f.lower(): f for f in source.files}
    if target.is_dir() and any(not (target / f).exists() for f in source.files):
        for archive in sorted(target.glob("*.zip")):
            _extract(archive, wanted, target)
    missing = [f for f in source.files if not (target / f).is_file()]
    if missing:
        raise DatasetError(f"Missing from data/raw/{key}: {', '.join(missing)}.")
    return {f: target / f for f in source.files}


def available(key: str) -> bool:
    """True when every file is present, or a zip is waiting to be extracted."""
    target = folder(key)
    return target.is_dir() and (all((target / f).is_file() for f in SOURCES[key].files)
                                or any(target.glob("*.zip")))


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

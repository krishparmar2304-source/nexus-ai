"""Page 8: Data management."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import SAMPLE_DIR
from config.sources import active
from dashboard import common, datasets
from database import repository as repo
from database.init_db import initialise
from src.forecasting.models import prophet_available
from src.ingestion.loader import FileLoadError, read_file
from src.preprocessing.pipeline import LOAD_ORDER, ValidationError, clean_table, save_result
from src.preprocessing.validation import OPTIONAL, REQUIRED, validate


def render() -> None:
    st.title("Data management")
    if not active().synthetic:  # uploads and resets belong to the demo database only
        st.caption(f"{active().label} · {active().kind}")
        datasets.manage()
        return
    counts = repo.table_counts(common.engine())
    st.caption("Rows in the database")
    common.metric_row([(name.title(), f"{counts[name]:,}") for name in LOAD_ORDER])

    upload, train, quality, reset = st.tabs(
        ["Upload data", "Retrain models", "Data quality log", "Sample data"])
    with upload:
        _upload()
    with train:
        _train()
    with quality:
        log = repo.load_quality_log(common.engine())
        if log.empty:
            st.info("Nothing has been imported yet.")
        else:
            st.dataframe(log.drop(columns="id"), hide_index=True, width="stretch")
            common.download(log, "quality_log")
    with reset:
        _reset()


def _upload() -> None:
    flash = st.session_state.pop("upload_message", None)
    if flash:
        st.success(flash)

    table = st.selectbox("What are you uploading?", LOAD_ORDER, index=LOAD_ORDER.index("sales"),
                         format_func=str.title, key="upload_table")
    a, b = st.columns([3, 1], vertical_alignment="center")
    a.caption(f"**Required columns:** {', '.join(REQUIRED[table])}  \n"
              f"**Optional columns:** {', '.join(OPTIONAL[table])}")
    template = SAMPLE_DIR / "templates" / f"{table}_template.csv"
    if template.exists():
        b.download_button("Download template", template.read_bytes(), template.name, "text/csv",
                          icon=":material/download:", key="template")

    version = st.session_state.setdefault("uploader_version", 0)  # changing it empties the uploader
    file = st.file_uploader("CSV or Excel file", type=["csv", "xlsx"], key=f"file_{table}_{version}")
    if file is None:
        return

    engine = common.engine()
    try:
        raw = read_file(file.getvalue(), file.name)
        issues = validate(raw, table, repo.product_ids(engine))
        st.markdown(f"**Preview** ({len(raw):,} rows)")
        st.dataframe(raw.head(20), hide_index=True, width="stretch")

        st.markdown("**Validation**")
        if issues:
            st.dataframe(pd.DataFrame([vars(i) for i in issues]), hide_index=True, width="stretch")
        else:
            st.success("No problems found.")
        result = clean_table(raw, table, engine)
    except (FileLoadError, ValidationError) as exc:
        st.error(str(exc))
        return

    st.markdown("**Cleaning report**")
    common.metric_row([("Rows read", f"{result.rows_in:,}"), ("Clean rows", f"{len(result.clean):,}"),
                       ("Rejected rows", f"{len(result.rejected):,}")])
    if len(result.report):
        st.dataframe(result.report, hide_index=True, width="stretch")
    if len(result.rejected):
        with st.expander("Rejected rows"):
            st.dataframe(result.rejected.astype(str), hide_index=True, width="stretch")
            common.download(result.rejected, "rejected_rows")
    if result.clean.empty:
        st.error("No valid rows are left, so there is nothing to save.")
        return

    mode = st.radio("How should it be saved?", ["append", "replace"], key="upload_mode",
                    format_func={"append": "Add to the existing data",
                                 "replace": "Replace the existing data"}.get)
    confirmed = True
    if mode == "replace":
        extra = (" This also deletes all sales, stock, supplier and production records, and all "
                 "forecasts." if table == "products" else "")
        st.warning(f"All existing {table} rows will be deleted.{extra} This cannot be undone.")
        confirmed = st.checkbox("I understand", key="upload_confirm")
    if st.button("Save to database", type="primary", disabled=not confirmed, key="upload_save"):
        try:
            s = save_result(result, engine, mode, source=file.name)
        except Exception as exc:
            repo.log_event(engine, "ERROR", "upload", f"{type(exc).__name__}: {exc}")
            st.error(f"Nothing was saved. {type(exc).__name__}: {exc}")
            return
        common.refresh()
        st.session_state["uploader_version"] += 1
        st.session_state["upload_message"] = (
            f"Saved: {s['inserted']:,} added, {s['updated']:,} updated, {s['skipped']:,} already there. "
            "If this included sales or products, retrain the models next.")
        st.rerun()


def _train() -> None:
    st.write("Train all models on the latest data, pick the best one, and refresh every forecast.")
    prophet = False
    if prophet_available():
        prophet = st.checkbox("Include Prophet (about a minute longer)", key="train_prophet")
    else:
        st.caption("Prophet is not installed, so it is left out.")
    if st.button("Retrain models", type="primary", icon=":material/model_training:", key="train_button"):
        common.retrain(prophet)


def _reset() -> None:
    st.write("Delete everything and load the fictional sample company again. "
             "You will need to retrain the models afterwards.")
    st.warning("All data in the database will be deleted. This cannot be undone.")
    sure = st.checkbox("I understand", key="reset_confirm")
    if st.button("Reload sample data", disabled=not sure, key="reset_button"):
        with st.spinner("Loading sample data…"):
            initialise(common.engine(), reset=True)
        common.refresh()
        st.rerun()

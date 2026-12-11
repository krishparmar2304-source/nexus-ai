# Deployment

First publish the project to GitHub (see the README).

## Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub and choose **Create app**.
2. Select the repository, branch `main`, and main file `app.py`.
3. Under **Advanced settings**, choose Python 3.13 or the newest version offered.
4. Paste your settings under **Secrets** (below), then deploy.

Keep the app **private** in its sharing settings: NEXUS AI has no logins, and anyone who can open it can change or delete its data.

### Hosted database

Without a database, the app falls back to SQLite on the server, which is **erased whenever the app restarts**. That is fine for a demo with sample data. To keep data, create a free PostgreSQL database (for example at Neon or Supabase) and add this to Secrets:

```toml
DATABASE_URL = "postgresql://USER:PASSWORD@HOST/nexus?sslmode=require"
NEXUS_AUTO_SEED = "true"
```

| | Local | Hosted |
|---|---|---|
| Where the setting lives | `.env` | the app's Secrets page |
| Database | SQLite file | PostgreSQL |
| In GitHub? | never | never |

Set `NEXUS_AUTO_SEED` to `"false"` to start with an empty database instead of the sample company.

## Any other host

Install `requirements.txt`, set `DATABASE_URL`, and run:

```
python -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

Put it behind a login, because the app has none. Memory: allow at least 2 GB, since training is the heaviest step.

## Tests on GitHub

`.github/workflows/tests.yml` runs the tests on every push, on both SQLite and PostgreSQL.

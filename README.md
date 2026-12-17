# NEXUS AI

**AI-driven sales, inventory and production planning.** NEXUS AI cleans sales data, stores it in SQL, forecasts demand for the next 7, 30 and 90 days, and turns the forecasts into decisions: what to order, what to make, and what needs attention.

It runs on a simulated company, or on three public Kaggle datasets: see [Datasets](#datasets).

![Executive overview](docs/screenshots/overview.png)

## The problem

Companies that plan stock from averages run out in busy seasons and hold too much in quiet ones. NEXUS AI answers:

| Question | Page |
|---|---|
| How much will we sell in the next 7, 30 and 90 days? | AI sales forecasting |
| Which products will run out, and how much should we reorder? | Inventory intelligence |
| How much should we make, and is there enough capacity? | Production planning |
| Which products are underperforming? | Sales analytics |
| What should we do first? | AI recommendations |
| Can we trust the forecasts? | Model performance |

## Quick start (Windows)

You need [Python 3.11 or newer](https://www.python.org/downloads/) (tested on 3.14). Put the project in a **short path** such as `C:\projects\nexus-ai`.

**Easiest:** double-click `start.bat`. It installs everything and opens the dashboard.

**Or in the VS Code terminal:**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

The dashboard opens at http://localhost:8501. The first start loads a sample company and trains the models, which takes about a minute.

On macOS or Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

### Useful commands

Run these after activating the environment with `.\.venv\Scripts\Activate.ps1`.

| Command | What it does |
|---|---|
| `python -m scripts.train` | Train all models, Prophet included |
| `python -m scripts.train --no-prophet` | Train faster |
| `python -m database.init_db --reset` | **Delete all data** and reload the sample company |
| `python -m scripts.export_schema` | Regenerate `database/schema.sql` |
| `python -m pytest` | Run the tests (first: `pip install -r requirements-dev.txt`) |

## Architecture

```mermaid
flowchart LR
    A[CSV / Excel] --> B[Validate and clean]
    B --> C[(SQL database)]
    B -.-> Q[Quality report]
    C --> D[Features]
    D --> E[Train, test, choose a model]
    E --> F[Forecasts]
    F --> G[Inventory plan]
    F --> H[Production plan]
    G --> I[Recommendations]
    H --> I
    C --> J[Streamlit dashboard]
    F --> J
    I --> J
```

| Area | Technology |
|---|---|
| Language | Python, pandas, NumPy |
| Database | SQLAlchemy, with SQLite locally or PostgreSQL in production |
| Machine learning | scikit-learn, XGBoost, Prophet |
| Dashboard | Streamlit, Plotly |
| Analysis notebook | Jupyter, Matplotlib, seaborn |
| Tests | pytest |

There is no FastAPI layer: the dashboard calls the Python code directly, so an API would add work without adding anything.

```
nexus-ai/
├── app.py                  start here
├── start.bat               one-click setup and start on Windows
├── config/settings.py      every setting in one place
├── database/               tables, connection, queries, schema.sql
├── src/
│   ├── datasets/           download, clean and import the Kaggle datasets
│   ├── ingestion/          read files; generate the sample company
│   ├── preprocessing/      validate, clean, save
│   ├── features/           calendar and demand features
│   ├── eda/                analysis tables and charts
│   ├── forecasting/        models, training, intervals
│   ├── inventory/          reorder points and quantities
│   ├── production/         production plan
│   ├── recommendations/    business advice
│   └── evaluation/         error metrics and monitoring
├── dashboard/              one file per page
├── scripts/                training and schema export
├── notebooks/              exploratory analysis
├── data/sample/            sample CSVs and upload templates
├── tests/                  automated tests
└── docs/                   guides and screenshots
```

## Machine learning

Seven methods compete: moving average and seasonal naive (simple baselines), linear regression, random forest, gradient boosting, XGBoost and Prophet.

- **No peeking at the future.** A forecast made on a given day only uses data up to that day. A test checks this.
- **Testing in time order.** The last 90 days are the test period. The three 90-day periods before it are used for tuning and for choosing the model. The test period never influences the choice.
- **Ranges.** The 80% range comes from the model's own past errors.
- **New products.** With under 90 days of history a product gets a simple average and a visible warning; under 14 days it gets no forecast.

### Results on the sample data

Forecast error (WAPE: total error divided by total demand, lower is better) per product on the unseen test period:

| Model | Daily | 30-day totals | Daily, validation |
|---|---:|---:|---:|
| XGBoost | 35.1% | 15.2% | 31.1% |
| **Gradient Boosting (chosen)** | **35.3%** | **15.4%** | **30.9%** |
| Random Forest | 36.7% | 17.7% | 31.0% |
| Linear Regression | 36.8% | 16.7% | 34.4% |
| Prophet | 37.4% | 16.6% | 31.7% |
| Moving Average (baseline) | 44.3% | 31.1% | 38.9% |
| Seasonal Naive (baseline) | 47.7% | 20.3% | 35.1% |

- Gradient Boosting was chosen on validation. XGBoost did slightly better on the test period; switching after seeing that would be cheating.
- For the whole business, the daily error is 11.7% and the 30-day error is 4.3%.
- The 80% range contained 79.3% of the test days.

**The sample company is simulated.** These numbers show that the method works, not how accurate it will be on real data. Details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Datasets

Choose one under **Data source** in the sidebar. Each has its own database and models, so they never mix.

| Dataset | Real? | Sales | Stock | Production | Licence |
|---|---|---|---|---|---|
| Synthetic Demo Data (default) | No | Yes | Yes | Yes | Part of this project |
| M5 Walmart | Yes | Yes | No | No | Non-commercial; no redistribution |
| Retail Inventory | No, its author calls it synthetic | Yes | Yes | No | CC0 |
| DataCo Supply Chain | Not stated | Yes | No | No | CC0 / CC BY 4.0 |

Where a dataset has no production records, the Production page is a labelled simulation with adjustable assumptions.

To load one, use **Data management**, or:

```powershell
python -m scripts.datasets download retail
python -m scripts.datasets import retail
python -m scripts.datasets train retail
```

Use `retail`, `dataco` or `m5`. **M5 needs you to sign in to Kaggle and accept its rules first**; then put the zip, or `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv`, in `data/raw/m5`. Raw files and databases are ignored by Git.

### Results

Error (WAPE) per product on the last 90 days, which no model had seen:

| Dataset | Model chosen | Daily | 28-day totals | Repeat last week, daily | 28-day average, daily |
|---|---|---:|---:|---:|---:|
| Retail | Random Forest | 28.5% | 5.8% | 40.2% | 29.1% |
| DataCo | Moving Average | 21.7% | 6.0% | 32.5% | 21.7% |
| M5 (200 best sellers) | Random Forest | 27.7% | 17.4% | 32.3% | 31.7% |

Retail and DataCo have no pattern worth learning, so machine learning barely helps there. On M5, the only real data, it clearly wins day by day; over 28 days a moving average comes close. M5 models also use its events, SNAP days and Christmas closures, which mainly help the store, category and department forecasts. These are not Kaggle leaderboard scores. Details: [docs/DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md).

## Use your own data

This works with Synthetic Demo Data selected.

On **Data management**, upload CSV or Excel files in this order: products, suppliers, inventory, sales, production. Download a template for each on that page.

- Every fix and every rejected row is reported. Nothing is dropped silently.
- To remove the sample company, upload your products with **Replace the existing data**.
- Upload sales, then press **Retrain models**. Comparing models needs about 12 months of sales.

## PostgreSQL

SQLite needs no setup. To use PostgreSQL, create a database, copy `.env.example` to `.env`, and set:

```
DATABASE_URL=postgresql://USER:PASSWORD@HOST:5432/nexus
```

The tables are created on the next start. `.env` is never uploaded to GitHub. Hosting: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Screenshots

| | |
|---|---|
| ![Sales](docs/screenshots/sales.png) Sales analytics | ![Forecasting](docs/screenshots/forecasting.png) AI sales forecasting |
| ![Inventory](docs/screenshots/inventory.png) Inventory intelligence | ![Production](docs/screenshots/production.png) Production planning |
| ![Recommendations](docs/screenshots/recommendations.png) AI recommendations | ![Models](docs/screenshots/model-performance.png) Model performance |
| ![Data](docs/screenshots/data-management.png) Data management | ![Dark mode](docs/screenshots/dark/overview.png) Dark mode |

## Publish to GitHub

1. Install Git: `winget install Git.Git`, then reopen VS Code.
2. Create an **empty** repository named `nexus-ai` at https://github.com/new.
3. In the project folder, replacing `YOUR-NAME`:

```powershell
git init -b main
git add .
git status
git commit -m "NEXUS AI: sales, inventory and production planning"
git remote add origin https://github.com/YOUR-NAME/nexus-ai.git
git push -u origin main
```

Check the `git status` list before committing: `.env`, `.venv` and `data/nexus.db` must not be in it.

## Troubleshooting

| Problem | Fix |
|---|---|
| `DLL load failed ... filename or extension is too long` | Move the project to a short path such as `C:\projects\nexus-ai` and delete `.venv` |
| `Activate.ps1 cannot be loaded` | Skip activation and use `.\.venv\Scripts\python.exe` as in Quick start |
| Port 8501 is in use | Add `--server.port 8502` |
| A package will not install | Install the exact tested versions: `pip install -r requirements-lock.txt` |

## Limits and future improvements

- **Lost sales are invisible.** Recorded sales are treated as demand, so days without stock look like days without demand.
- **Incoming orders are not tracked.** Subtract them from reorder suggestions.
- **No logins.** Anyone who can open the app can change its data, so keep a hosted copy private.
- **The plan looks 90 days ahead.** Check overstock advice against the season that follows.
- Next: what-if prices and promotions, scheduled retraining, stock history, user accounts.

## License

None is included yet. The [MIT License](https://choosealicense.com/licenses/mit/) is recommended for a portfolio project; GitHub can add it when you create the repository or later.

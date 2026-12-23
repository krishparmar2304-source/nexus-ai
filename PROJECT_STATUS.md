# Project status

Last updated: 23 December 2026 (after v1.0.0)

## Completed milestones

### 1. Core application
- Streamlit dashboard with eight pages: Executive overview, Sales analytics, AI sales forecasting,
  Inventory intelligence, Production planning, AI recommendations, Model performance and Data management.
- SQL database through SQLAlchemy: SQLite locally, PostgreSQL supported through `DATABASE_URL`.
- Simulated sample company (products, suppliers, inventory, sales, production) loaded on first start.
- CSV and Excel upload with validation, cleaning and a data quality log.

### 2. Forecasting
- Models compared: Moving Average, Seasonal Naive, Linear Regression, Random Forest,
  Gradient Boosting, XGBoost and Prophet.
- Chronological backtest: three validation periods to choose the model, then an unseen 90-day test period.
- Forecasts for 7, 30 and 90 days with 80% ranges based on past errors.
- Monitoring of data drift and of past forecasts against actual sales.

### 3. Planning and recommendations
- Safety stock, reorder points and reorder quantities by service level.
- Production plan with capacity checks.
- Rule-based recommendations that cite the forecast or data behind them.

### 4. Real-world dataset integration
- Data-source selector: Synthetic Demo Data (default), M5 Walmart, Retail Inventory, DataCo Supply Chain.
- Separate database, models and scores for each dataset; the demo database is never changed.
- Kaggle download, manual upload, validation and import, with manual instructions when no
  credentials are available.
- Naive and weekly naive baselines; 7, 28 and 90-day evaluation.
- Labelled production simulation with adjustable assumptions where no production data exists.
- Dataset sources, licences, measured data quality and limitations documented in
  [docs/DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md).
- M5 validated, imported and trained; then improved with event, SNAP and Christmas-closure inputs,
  stockout-aware demand advice, and clearer growth and horizon labels.
- Every M5 page with product figures says how its products were chosen.

### 5. Quality
- 184 automated tests (pytest). Three train on the real Kaggle files and are skipped when those are
  missing; the M5 one takes several minutes and also needs `NEXUS_SLOW_TESTS=1`.
- One-click Windows start script (`start.bat`).
- GitHub Actions workflow for the tests.

## Current state of each dataset

| Dataset | Files | Imported | Models trained |
|---|---|---|---|
| Synthetic Demo Data | Included | Yes | Yes |
| Retail Inventory | Downloaded locally | Yes | Yes |
| DataCo Supply Chain | Downloaded locally | Yes | Yes |
| M5 Walmart | Downloaded locally | Yes | Yes |

Downloaded datasets, databases and trained models are kept out of version control and rebuilt locally.

## Known limitations
- M5 product pages cover 200 items, the best sellers of each department, summed over all stores
  (about 20% of revenue; the Overview says so). Long gaps in sales
  (probably stockouts) still count as zero demand in training; the advice flags recent dips instead.
- The Retail dataset is synthetic by its author's description, and DataCo's origin is not stated,
  so their results do not show real-world accuracy.
- PostgreSQL support for the per-dataset schemas has not been tested.
- There are no user accounts.

## Next steps
- What-if analysis for prices and promotions.
- Scheduled retraining.

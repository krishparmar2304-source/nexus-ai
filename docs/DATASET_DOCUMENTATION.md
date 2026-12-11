# Dataset documentation

Status on 11 December 2026: Retail and DataCo are downloaded, imported and trained. **M5 is built and
tested only on small made-up files**: its real files need a Kaggle account that has accepted the rules.

| Mark | Meaning |
|---|---|
| **Confirmed** | Read on the dataset's Kaggle page, its metadata or its rules |
| **Measured** | Checked in the downloaded file |
| **Reported** | From third-party documentation; not yet checked (M5 only) |

## 1. Summary

| | M5 Walmart | Retail Store Inventory | DataCo Supply Chain |
|---|---|---|---|
| Real data? | Yes, real Walmart unit sales | **No. Its author calls it synthetic** (confirmed) | Presented as a company's data; the source does not say whether it is real or simulated |
| Size | 450.47 MB, 5 files (confirmed) | 6.19 MB, 1 file (confirmed) | 95.91 MB main file (confirmed) |
| Records | 30,490 item-store series (reported) | 73,100 rows: 5 stores x 20 products x 731 days (measured) | 180,519 rows, 53 columns (measured) |
| Dates | 2011-01-29 to 2016-05-22 (reported) | 2022-01-01 to 2024-01-01 (confirmed) | 2015-01-01 to 2018-01-31 (measured) |
| Sales history | Yes | Yes, simulated | Yes, as orders |
| Stock levels | **No** | Yes, simulated | **No** |
| Production history | **No** | **No** | **No** (measured: no such field) |
| Unit cost | **No** | **No** | Profit per order only |
| Licence | Competition rules: **non-commercial, no redistribution** | CC0 public domain | CC0 on Kaggle, **CC BY 4.0** at the original source |
| Needs a Kaggle account | Yes, and you must accept the rules | No | No |

## 2. The existing application

### Pipeline

`loader.read_file` (all text) -> `validation.validate` -> `cleaning.clean_<table>` ->
`repository.save_table` -> `trainer.train_and_save` -> forecasts -> inventory plan ->
production plan -> recommendations -> dashboard.

### Database

One SQLite file, `data/nexus.db`. No table records which dataset a row came from.

| Table | Rows now | Limits that matter here |
|---|---:|---|
| products | 24 | `product_id` up to 20 characters; `unit_price` and `unit_cost` are required |
| sales | 53,436 (2023-12-01 to 2026-11-30) | quantity must be above 0; `transaction_id` must be unique |
| inventory | 48 | one row per product and warehouse: a snapshot, not a history |
| suppliers | 24 | |
| production | 2,669 | |
| model_runs, forecasts, model_metrics, backtest_predictions | | "latest run" is taken over the whole database |
| data_quality_log, system_events | | |

### What each page needs

| Page | Needs | Effect of a missing field |
|---|---|---|
| Executive overview | sales, cost, stock, forecasts | no cost: gross profit would be false; no stock: inventory value would show 0 |
| Sales analytics | sales, cost, region, channel | no cost: margin charts would be false |
| AI sales forecasting | sales, forecasts | works with sales alone |
| Inventory intelligence | stock, cost, suppliers, forecasts | no stock: every product shows "No stock record" |
| Production planning | stock, production, products marked `make` | no production history: capacity unknown |
| AI recommendations | everything above | would give advice based on missing data |
| Model performance | model runs, metrics, backtest | works |
| Data management | all tables | its reset and replace actions delete data |

### Conflicts found in the original code

These would have given wrong results with the new datasets. All are now handled.

| # | Where | Problem | Fix |
|---|---|---|---|
| 1 | `validation.to_date` | Reads ambiguous dates day first. DataCo is reported to be month first, so 2 January would silently become 1 February | Each dataset pipeline states its own date format |
| 2 | `validation.ALIASES` | Renames `order_id` to `transaction_id`, then rejects repeats. Every second and later item of a DataCo order would be lost | Use the order **item** ID as the key |
| 3 | `cleaning.clean_products` | Rejects products without a cost | Let cost be unknown and hide profit figures |
| 4 | `features/calendar.py` | Indian holidays and Diwali are built into the model | Choose the holiday calendar per dataset |
| 5 | `common.load` | One cache shared by all visitors, so one person's switch would change everybody's data | Cache separately per dataset; remember the choice per browser session |
| 6 | `init_db --reset`, "Reload sample data" | Deletes every table in the connected database | Allow only for the synthetic dataset |
| 7 | `models/champion.joblib`, `data/processed/` | Fixed names, so datasets would overwrite each other | One subfolder per dataset |
| 8 | `settings.horizons`, currency | 7/30/90 days and INR are global | Set per dataset |
| 9 | `SeasonalNaive` model | It is an adjusted version, not the textbook one | Add plain naive and seasonal naive (same weekday last week) baselines |
| 10 | `repository.load_sales`, trainer | Loads all sales into memory and loops over products; M5 has about 59 million daily values | Limit the M5 product scope (section 3) |

## 3. M5 Walmart

Source: <https://www.kaggle.com/competitions/m5-forecasting-accuracy> (University of Nicosia)

### Files (names confirmed)

| File | Contents | Use |
|---|---|---|
| `sales_train_evaluation.csv` | One row per item and store, one column per day, d_1 to d_1941 | Main file |
| `calendar.csv` | Dates, events, SNAP days; 14 columns (reported) | Dates and events |
| `sell_prices.csv` | Weekly price per store and item; 4 columns (reported) | Revenue |
| `sales_train_validation.csv` | Same as evaluation, but only to d_1913 | Not used: duplicate |
| `sample_submission.csv` | Competition form | Not used |

### Mapping

| Source field | NEXUS AI field | Note |
|---|---|---|
| `item_id` | `products.product_id` and `product_name` | Kept unchanged. Products are anonymous: there are no real names |
| `cat_id` | `products.category` | 3 categories |
| `dept_id`, `store_id`, `state_id` | new aggregate tables | Kept unchanged |
| `d_n` joined to `calendar.date` | `sales.date` | |
| daily units | `sales.quantity_sold` | Zero days are not stored; the model rebuilds them as zeros |
| `sell_price` | `sales.unit_price` | Revenue = units x price, so it is **derived** |
| events, SNAP | new calendar table | Features for training |
| *(none)* | cost, stock, suppliers, production | **Left empty, never invented** |

### Scope

- **Categories, departments and stores:** totals from all 30,490 series.
- **Products:** 200 items across all 10 stores combined, spread over the departments. They are chosen
  by sales *before* the test period, so the choice cannot leak the answer. The number is configurable.
  All 3,049 items would create several million backtest rows and need a different trainer.
- **Horizons:** 7 and 28 days. 90 days is shown only where it beats seasonal naive in the backtest.
  M5 is reported to list events for only 28 days past the last sale; later holidays would come from
  the `holidays` package.

### Checks planned before download

Row and column counts; missing prices (items not yet on sale must not count as zero demand); long
zero runs, which may be stockouts; Christmas closures; item IDs within 20 characters.

## 4. Retail Store Inventory

Source: <https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset>

**This dataset is synthetic.** Its subtitle is "A synthetic dataset for practicing inventory
management and demand forecasting." NEXUS AI must not present it as real-world data.

### Columns

15 columns (confirmed). Confirmed names: Date, Store ID, Product ID, Category, Region, Inventory Level,
Units Sold, Units Ordered, Demand Forecast, Price.
Reported names: Discount, Weather Condition, Holiday/Promotion, Competitor Pricing, Seasonality.

### Mapping

| Source field | NEXUS AI field | Type |
|---|---|---|
| Product ID, Store ID | `products.product_id`, `inventory.warehouse_location` | given, unchanged |
| Units Sold | `sales.quantity_sold` | given |
| Price, Discount | `sales.unit_price`, `sales.discount` | given; revenue is derived |
| Inventory Level on the last day | `inventory.current_stock` | given: the author says it is start-of-day stock, so closing stock = level - units sold is **derived** |
| Weather, Promotion, Seasonality, Competitor Pricing | new daily table | given; analysis only, because future values are unknown |
| Units Ordered | new daily table | shown only |
| Demand Forecast | **not used for training** | looks like units sold plus noise, so it would leak the answer |
| Safety stock, reorder point, reorder quantity, risk | calculated | **derived** |
| Lead time, minimum order, cost | user settings | **assumed** |

### Warning signs on the Kaggle page (confirmed)

- Inventory Level (50-500) and Price (10-100) are spread almost perfectly evenly, as random numbers would be.
- One store's rows on a single day list several different regions.
- Demand Forecast goes below zero (-9.99).

So real seasonality may be absent, and the models may not beat a simple average. If so, the dashboard
will say so.

### Checks planned before download

Whether stock follows from the day before; whether a product keeps one category; whether units sold
are capped by stock; how closely Demand Forecast tracks Units Sold; missing values and duplicates.

## 5. DataCo Supply Chain

Source: <https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis>;
original: <https://data.mendeley.com/datasets/8gx2fvg2k6/5>

### Files (confirmed)

| File | Use |
|---|---|
| `DataCoSupplyChainDataset.csv` | Main file |
| `DescriptionDataCoSupplyChain.csv` | Column descriptions |
| `tokenized_access_logs.csv` | **Not used**: website visits, reported to include IP addresses |

### Mapping

Confirmed names: Type, Days for shipping (real), Days for shipment (scheduled), Benefit per order,
Sales per customer, Delivery Status, Late_delivery_risk, Category Id, Category Name, Customer City.
The other names below are reported.

| Source field | NEXUS AI field | Note |
|---|---|---|
| Order Item Id | `sales.transaction_id` | Unique per row; Order Id kept separately |
| order date | `sales.date` | Month first; the time is dropped |
| Product Card Id, Product Name | `products.product_id`, `product_name` | unchanged |
| Category Name | `products.category` | |
| Order Item Quantity | `sales.quantity_sold` | |
| Order Item Product Price, Discount Rate | `sales.unit_price`, `sales.discount` | |
| Order Region | `sales.region` | |
| Type | *(not a sales channel)* | It is the payment method |
| Benefit per order | new shipments table | Given profit; checked before use |
| Shipping days, Delivery Status, Late_delivery_risk | new shipments table | Delivery performance |
| *(none)* | stock, production, suppliers | **Left empty, never invented** |

Two rules:

- **Shipping days are not supplier lead times.** They measure delivery to the customer, so they must
  not feed reorder points.
- **Cancelled and suspected-fraud orders** are counted and shown, but excluded from demand.

### Privacy

The file is reported to contain customer names, e-mails, passwords and street addresses. The importer
would read only an approved list of columns, so these never reach the database.

### Checks planned before download

Date format and range; text encoding; order statuses; product changes late in the series (one analyst
reports inconsistent 2018 records); whether profit and revenue columns agree; missing values.

## 6. Design

| Topic | How it works |
|---|---|
| Isolation | One database file per dataset: `data/nexus.db` (unchanged), `data/nexus_m5.db`, `data/nexus_retail.db`, `data/nexus_dataco.db`. PostgreSQL: one schema each (not tested) |
| Raw files | `data/raw/<dataset>/`, already ignored by Git |
| Download | Kaggle API; M5 also needs a token. Otherwise on-screen manual steps. A failure never stops the app |
| Switching | Selector in the sidebar, remembered per browser session; Synthetic Demo Data is the default |
| Writes | Upload, replace and reset act only on the active dataset; reset only on the synthetic one |
| Training | Separate runs, models and scores for each dataset |
| Evaluation | Chronological backtest; WAPE, MAE and RMSE, against naive and seasonal naive ("Weekly Naive") |
| Provenance | New `dataset_info` table: source, licence, rows, dates, import time, file checksum |
| Labels | Every figure is *given*, *derived*, *assumed* or *simulated* |

### What each page shows

| Page | Synthetic | M5 | Retail (synthetic) | DataCo |
|---|---|---|---|---|
| Overview | unchanged | no profit or stock | no profit | profit if it checks out; no stock |
| Sales analytics | unchanged | no margin or channel; adds events | no margin or channel; adds weather and promotions | no channel; adds delivery performance |
| Forecasting | unchanged | 7/28/90 days; product, store, category | 7/28/90 days | 7/28/90 days |
| Inventory | unchanged | "not in this dataset" | full, with labels | "not in this dataset" |
| Production | unchanged | simulation | simulation | simulation |
| Recommendations | unchanged | demand only | demand and stock | demand and delivery |
| Model performance | unchanged | own scores | own scores | own scores |
| Data management | unchanged | import status | import status | import status |

The production simulation is labelled as a simulation. Capacity, batch size, lead time and, where the
dataset has no stock, opening stock are visible inputs.

## 7. Licences

| Dataset | Terms | What that means here |
|---|---|---|
| M5 | "Competition Use, Academic, Non-Commercial Use"; no redistribution to anyone who has not accepted the rules | Keep it on your own computer. Do not commit it or host it publicly. Do not use it commercially |
| Retail | CC0 | No restriction |
| DataCo | CC0 on Kaggle, CC BY 4.0 at Mendeley | Follow the stricter one: credit Constante, Silva and Pereira, DOI 10.17632/8gx2fvg2k6.5 |

This is a reading of the published terms, not legal advice.

## 8. Other sources used

- M5 columns and dates: <https://search.r-project.org/CRAN/packages/m5/m5.pdf>
- DataCo dates: <https://freda-erinmwingbovo.github.io/projects/dataco/dataco_report.html>
- DataCo 2018 records: <https://awesome.ecosyste.ms/projects/github.com%2Fphanchenh%2Fdatacosupplychain_sqlproject>

## 9. What the files actually contain

### Retail (measured)

- 0 missing values, 0 duplicates, every store-product-day present.
- **The numbers behave like random numbers.** Sales on one day say nothing about the next day or the
  same day next week (correlation about 0), and neither does stock.
- Every product appears under all 5 categories and every store in 4 regions. Products are therefore
  not grouped by category, and stores are used instead of regions.
- Demand Forecast tracks Units Sold almost exactly (correlation 0.997), so it is never used.
- Sales never exceed stock, so recorded sales may understate demand.

### DataCo (measured)

- Encoding is Windows-1252, not UTF-8. Dates are month first; all could be read.
- 0 duplicate rows. Order Item Id is unique.
- 3,692 cancelled and 4,062 suspected-fraud lines are stored but excluded from demand: 172,765 remain.
- **The catalogue breaks in October 2017.** Every regular product stops selling by 2 October and is
  replaced by items sold for a few weeks. Pages and models stop at 30 September 2017.
- **Forecasts cover 9 products**, those still selling at that date. Choosing survivors makes the
  error look better than it would for a full catalogue.
- About 5,200 order lines every month and profit close to 12% of revenue: the data looks simulated,
  though its source does not say so.
- Customer names, e-mails, passwords and addresses are never read.

### Forecast accuracy

Error (WAPE) per product on the last 90 days, unseen. Models were chosen on earlier periods.

| Model | Retail, daily | DataCo, daily |
|---|---:|---:|
| Linear Regression | 28.3% | 21.3% |
| XGBoost | 28.5% | 21.3% |
| Random Forest | **28.5% (chosen)** | 21.5% |
| Gradient Boosting | 28.5% | 21.7% |
| Moving Average | 29.1% | **21.7% (chosen)** |
| Weekly Naive (repeat last week) | 40.2% | 32.5% |
| Naive (repeat yesterday) | 44.4% | 40.0% |

Beating the naive forecasts is easy here, because they copy random noise. The fair comparison is the
moving average: machine learning is level with it. These scores say nothing about M5 or the demo data.

# Dataset documentation

Status on 23 December 2026: all three datasets are imported and trained. For M5 (section 3),
Phases 1 and 2 are done; Phase 3 is a proposal.

| Mark | Meaning |
|---|---|
| **Confirmed** | Read on the dataset's Kaggle page, its metadata or its rules |
| **Measured** | Checked in the downloaded file |
| **Reported** | From third-party documentation; not checked in a file |

## 1. Summary

| | M5 Walmart | Retail Store Inventory | DataCo Supply Chain |
|---|---|---|---|
| Real data? | Yes, real Walmart unit sales | **No. Its author calls it synthetic** (confirmed) | Presented as a company's data; the source does not say whether it is real or simulated |
| Size | 450.47 MB, 5 files (measured) | 6.19 MB, 1 file (confirmed) | 95.91 MB main file (confirmed) |
| Records | 30,490 item-store series: 3,049 items x 10 stores (measured) | 73,100 rows: 5 stores x 20 products x 731 days (measured) | 180,519 rows, 53 columns (measured) |
| Dates | 2011-01-29 to 2016-05-22 (measured) | 2022-01-01 to 2024-01-01 (confirmed) | 2015-01-01 to 2018-01-31 (measured) |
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

### Files (measured)

| File | Size | Rows x columns | Contents | Use |
|---|---:|---|---|---|
| `sales_train_evaluation.csv` | 121.7 MB | 30,490 x 1,947 | 6 ID columns, then daily units d_1 to d_1941 | Main file |
| `calendar.csv` | 0.1 MB | 1,969 x 14 | Dates d_1 to d_1969, Walmart week, events, SNAP days per state | Dates and events |
| `sell_prices.csv` | 203.4 MB | 6,841,121 x 4 | `store_id`, `item_id`, `wm_yr_wk`, `sell_price` | Revenue |
| `sales_train_validation.csv` | 120.0 MB | 30,490 x 1,919 | Identical to the evaluation file, minus its last 28 days | Not used: duplicate |
| `sample_submission.csv` | 5.2 MB | 60,980 x 29 | Competition form, all zeros | Not used |

### Mapping

| Source field | NEXUS AI field | Note |
|---|---|---|
| `item_id` | `products.product_id` and `product_name` | Kept unchanged. Products are anonymous: there are no real names |
| `cat_id` | `products.category` | 3 categories |
| `dept_id`, `store_id`, `state_id` | new aggregate tables | Kept unchanged |
| `d_n` joined to `calendar.date` | `sales.date` | |
| daily units | `sales.quantity_sold` | Zero days are not stored; the model rebuilds them as zeros |
| `sell_price` | `sales.unit_price` | Revenue = units x price, so it is **derived** |
| events | `calendar_events` table | Used for event analysis and, since Phase 2, as a model input |
| `snap_CA`, `snap_TX`, `snap_WI` | *(not read)* | SNAP days follow fixed days of the month, so the model input is worked out from the date (Phase 2) |
| *(none)* | cost, stock, suppliers, production | **Left empty, never invented** |

### Scope

- **Categories, departments and stores:** totals from all 30,490 series.
- **Products:** 200 items across all 10 stores combined, spread over the departments. They are chosen
  by sales *before* the test period, so the choice cannot leak the answer. The number is configurable.
  All 3,049 items would create several million backtest rows and need a different trainer.
- **Horizons:** 7 and 28 days. 90 days is shown only where it beats seasonal naive in the backtest.
  The calendar lists events for 28 days past the last sale (measured); later holidays come from
  the `holidays` package.

### Validation results (measured 12 December 2026)

All five files were read in full. Nothing was imported.

**Structure and keys**

| Check | Result |
|---|---|
| Missing values | None in the sales, price and submission files. In the calendar only the event columns are empty, on days without an event |
| Duplicate rows | None in any file |
| Duplicate keys | None: `id`, item + store, and store + item + week are all unique |
| `id` | Always `<item_id>_<store_id>_evaluation` |
| Hierarchy | 3,049 items, 7 departments, 3 categories, 10 stores, 3 states. Each item has one department, each department one category, each store one state. Every store lists all 3,049 items |
| ID lengths | Item IDs up to 15 characters: within the database's 20 |
| Daily units | 0 to 763; no negatives; 66,927,173 units in all |

**Dates and calendar**

| Check | Result |
|---|---|
| Sales | 1,941 consecutive days, 2011-01-29 to 2016-05-22 |
| Calendar | 1,969 consecutive days to 2016-06-19, so it covers the 28 days after the last sale. `d_n` numbering and weekdays all agree with the dates |
| Walmart weeks | 282 weeks, each starting on a Saturday; the last has 2 days |
| Events | 162 days with an event, 5 of them with two; 30 event names (Religious 56, National 52, Cultural 41, Sporting 18) |
| SNAP | 650 days in each of California, Texas and Wisconsin |
| Christmas | **All stores closed**: chain-wide sales are 11 to 20 units on each 25 December, against about 34,500 on an average day |

**Prices**

| Check | Result |
|---|---|
| Coverage | Every item-store has prices, and every price matches an item-store in the sales file. All weeks are in the calendar |
| Values | $0.01 to $107.32 (median $3.47); none zero or negative. 8,247 item-stores never change price |
| Sales without a price | **None** |
| Days without a price | 20.8% of all days; all have zero sales. For 99.5% of item-stores the first price is in the week of the first sale, so these are days **before the item was on sale**, not days of zero demand |
| Future weeks | Every item-store has prices for the 28 days after the last sale |
| Revenue | $191.6 million in all (units x weekly price; **derived**) |

**Demand pattern**

| Check | Result |
|---|---|
| Zero days | 68% of item-store days; 60% after the first sale |
| Late starts | 77% of item-stores (23,511) first sell after day 1 |
| Long gaps | 12,447 item-stores (41%) have more than 100 days in a row without a sale after their first sale; 1,849 have more than a year. These are probably stockouts or delistings: the files cannot tell |
| Stores | CA_3 sells most (11.4 million units), CA_4 least (4.2 million) |
| Categories | FOODS 45.9 million units, HOUSEHOLD 14.8 million, HOBBIES 6.2 million |

**The two spare files**

- `sales_train_validation.csv` lists the same series in the same order, with identical values for
  every day it covers. It only lacks the last 28 days, so it adds nothing.
- `sample_submission.csv` is the competition's answer form: all zeros, with one validation and one
  evaluation row per series. Its evaluation IDs match the sales file exactly.

### Dry run of the existing pipeline

The current `src/datasets/m5.py` was run once on the real files, in memory only: nothing was saved,
copied or trained.

| Result | Value |
|---|---|
| Errors | None |
| Time | 10 to 12 seconds |
| Peak memory | 1.9 GB |
| Products kept | 200 of 3,049: FOODS 94, HOUSEHOLD 69, HOBBIES 37, spread over all 7 departments |
| Rows produced | 326,224 product-day sales, 38,820 store, category and department totals (20 series), 162 event rows |
| Totals check | Store totals add up to exactly the units and revenue measured above |
| Kept products' demand | Median 50 units a day across the 10 stores; 5% zero days. 74 started after February 2011. 49 have a gap of more than 28 days, the longest 386 days |

### Compatibility gaps

As found before Phase 1. Phase 2 closed gaps 3, 4, 8 and 9, and the pages now state gap 6.

| # | Gap | Effect | Severity |
|---|---|---|---|
| 1 | The files are in the Downloads folder; the app looks in `data/raw/m5` | Import cannot start | Blocking, but only a copy |
| 2 | Uploading through the dashboard: `sell_prices.csv` is 203 MB | Slow and fragile in a browser | Use the copy instead |
| 3 | M5 events and SNAP days are not model inputs; only US public holidays and the Christmas countdown are | Easter, Super Bowl, SNAP and other effects are learned only through weekday and season, if at all | Accuracy |
| 4 | Christmas closures are treated as real zero demand | The model may under-forecast around 25 December. The test period (23 February to 22 May 2016) does not include it, so the scores are unaffected | Low |
| 5 | Long zero gaps are treated as zero demand | Forecasts for items with stockouts may be too low | Medium for those 49 items |
| 6 | Product pages cover 200 best-selling items, not all 3,049, and items summed over all 10 stores, not per store | Product scores describe busy items only, which are easier to forecast. Store-level detail comes only from the store totals | Scope (documented) |
| 7 | The scores are WAPE over the last 90 days | **Not comparable to the Kaggle leaderboard**, which scored the last 28 days with WRMSSE at 12 levels | Interpretation |
| 8 | The calendar events are stored only up to the last sale | The 28 future days' events are dropped | Low, until events become inputs |
| 9 | The tests use small made-up M5 files only | The real-file training test covers Retail and DataCo, not M5 | Testing |
| 10 | Training size: 200 items x 1,941 days is about 5 times Retail | The trainer spaces its training dates 16 days apart instead of 5, and training will take minutes, not seconds | Time only |

### Integration plan

**Phase 1: import and evaluate with the existing pipeline.** No code change needed. **Done; results below.**

1. Copy the three files the pipeline uses (`sales_train_evaluation.csv`, `calendar.csv`,
   `sell_prices.csv`, about 325 MB) to `data/raw/m5`, which Git ignores.
2. Import into `data/nexus_m5.db`, which leaves the other databases untouched.
3. Train: product models and store, category and department models, with naive and weekly naive
   baselines, scored by date order over 7, 28 and 90 days. Prophet stays off.
4. Check the results: whether machine learning beats the baselines, and whether the 90-day forecast
   earns its place.
5. Check all eight pages in a browser.
6. Record the measured scores in this document and the README, without comparing them with Kaggle.

### Phase 1 results (12 December 2026)

| Step | Result |
|---|---|
| Copy | The 3 files, byte-for-byte identical to the download, in `data/raw/m5` (ignored by Git) |
| Import | 27 seconds. `data/nexus_m5.db`, 69 MB: 200 products, 326,224 sales rows, 38,820 total rows. Store totals match the file: 66,927,173 units, $191.6 million |
| Other datasets | Unchanged: the demo, Retail and DataCo databases have the same row counts as before |
| Training | 6 minutes 16 seconds, Prophet off. Test period 23 February to 22 May 2016; validation periods start 28 May, 26 August and 24 November 2015 |
| Forecasts | 200 products, 23 May to 20 August 2016 (90 days) |
| Pages | All eight open without errors with M5 selected, and with the demo data afterwards |

**Products** (200 best sellers, summed over the 10 stores). Error (WAPE, %) on the 90 unseen test days:

| Model | Daily | 7-day totals | 28-day totals | 90-day totals | Daily, validation |
|---|---:|---:|---:|---:|---:|
| **Random Forest (chosen)** | **27.8** | **20.6** | **17.4** | **15.1** | 30.4 |
| Gradient Boosting | 28.1 | 21.1 | 18.1 | 16.0 | 30.7 |
| XGBoost | 28.3 | 21.3 | 18.3 | 16.3 | 30.7 |
| Linear Regression | 29.6 | 22.5 | 20.0 | 17.8 | 33.4 |
| Moving Average | 31.7 | 20.6 | 17.7 | 16.0 | 36.0 |
| Weekly Naive (repeat last week) | 32.3 | 21.5 | 19.3 | 18.6 | 39.2 |
| Seasonal Naive (adjusted) | 36.2 | 29.4 | 24.5 | 21.3 | 37.8 |
| Naive (repeat yesterday) | 36.5 | 29.9 | 28.6 | 28.1 | 41.2 |

- Random Forest's average daily error is 0.86 times that of Weekly Naive.
- Daily, machine learning clearly beats the baselines. Over 7 and 28 days, a 28-day moving average
  is almost as good. At 90 days Random Forest beats Weekly Naive (15.1% against 18.6%), so the
  90-day forecast is shown.
- The 80% range contained 79.9% of the test days.

**Stores, categories and departments** (from all 3,049 items). Error (WAPE, %) of the model in use,
Random Forest, against the best simple method:

| Level | Daily | 28-day totals | 90-day totals | Best simple method at 28 / 90 days |
|---|---:|---:|---:|---|
| Store (10) | 7.7 | 3.5 | 3.1 | Moving Average 3.0 / 2.4 |
| Category (3) | 7.8 | 6.2 | 6.0 | Moving Average 2.4 / 2.1 |
| Department (7) | 7.7 | 4.9 | 4.6 | Moving Average 3.5 / 3.1 |

**For store, category and department totals over 4 weeks or more, a plain moving average beats the
chosen model.** Random Forest is chosen on daily error, where it is best or close to best.

**What the pages showed that needed attention** (found in the browser check; fixed in Phase 2):

- *Demand rising* advice can come from a stockout. FOODS_3_635 sold 40 units in the last 30 days
  against 2,382 a year earlier, and is flagged for a 742% rise (plan gap 5).
- *Business growth* shows +1,000% in early 2012, because many sampled products started selling during 2011.
- The overview's revenue trend starts and ends with part-months, without saying so.
- The overview says "next 30 days" while M5's main horizon is 28 days.

**These scores are not comparable to the Kaggle leaderboard** (gap 7), and they describe busy
products only (gap 6).

**Phase 2: small M5 improvements, kept only if the backtest improves.**

| Change | Outcome |
|---|---|
| Stockout-driven *Demand rising* advice | **Done** (below) |
| Choose the store, category and department model on 28-day error | **Rejected** by the validation results (below) |
| Event, SNAP and Christmas-closure inputs for M5; keep the 28 future days of events | **Done** (below) |
| Growth, part-month and horizon labels | **Done** (below) |
| M5 real-file training test; show the "200 best sellers" rule on the product pages | **Done** on 23 December (below) |

### Phase 2 results (12 December 2026)

Every model was scored on the same periods as in Phase 1. Decisions were made on the **validation**
periods; the test period only reports the result.

**1. Stockouts no longer read as rising demand.** *Demand rising* used to compare the forecast with the
last 30 days. After a dip, such as a likely stockout, a forecast that only returns to normal looked
like a big rise. Now, when the last 30 days are below 70% of the level of the 90 days before them,
the advice is **Sales dip: check whether the product was out of stock**, and a rise counts only
beyond the normal level.

| M5 product | Before | After |
|---|---|---|
| FOODS_3_635 (40 units against a normal 1,868; unsold on 67% of days, normally 23%) | Demand rising +742%, High | Sales dip, Medium |
| FOODS_1_161 (561 against a normal 1,739) | Demand rising +58%, High | Sales dip, Medium |
| HOUSEHOLD_2_336 (139 against a normal 219) | Demand rising +32% | Sales dip, Medium |

The demo data's advice is unchanged (the same 4 rising and 7 falling products). Retail and DataCo
had no demand advice before and have none now.

**2. Choosing the total-level models on 28-day error: rejected.** The moving average won the 28-day
*test* period in Phase 1, but on the earlier *validation* periods it was poor over 28 days (5.1% to
6.3%, against 3.3% to 3.8% for Random Forest). Choosing it because of the test result would be
choosing on the test. Choosing honestly on 28-day validation error would have changed only the
departments, to Gradient Boosting, whose 28-day test error is worse (5.9% against 4.9%). So the
daily choice stays.

**3. Calendar inputs: kept.** Added for M5 only, and only while it trains:

- one flag per event type on the target day (Cultural, National, Religious, Sporting);
- the share of the 10 stores on a SNAP day. SNAP follows fixed days of the month in each state,
  checked against all 1,969 calendar days, so it is known for any future date;
- a flag for 25 December, when every store is closed.

Events are known 28 days ahead; days 29 to 90 of a forecast count as having no event.

Each input was tested on its own on the store, category and department totals (daily validation
error of the model chosen, %):

| Inputs | Store | Category | Department |
|---|---:|---:|---:|
| None (Phase 1) | 8.62 | 6.62 | 7.12 |
| Events only | 8.53 | 6.54 | 7.11 |
| SNAP only | 8.55 | 6.11 | 6.94 |
| Christmas only | 8.74 | 6.50 | 7.07 |
| Events and SNAP | 8.48 | 6.17 | 6.89 |
| **All three (kept)** | **8.42** | **6.00** | **6.91** |

SNAP does most of the work. All three together have the lowest validation error for stores and
categories and are level for departments, so all three are kept. On the products all four
machine-learning models improved on validation too (Random Forest 30.4% to 30.1%).
SNAP share became the 7th most important input of the product model.

**Before and after** (test period, WAPE %, the model in use):

| Level | Model before / after | Daily | 7-day | 28-day | 90-day |
|---|---|---|---|---|---|
| Products (200) | Random Forest / Random Forest | 27.8 / **27.7** | 20.6 / **20.4** | 17.4 / 17.4 | 15.1 / 15.2 |
| Stores (10) | Random Forest / XGBoost | 7.7 / **7.2** | 4.8 / **4.3** | 3.5 / **2.8** | 3.1 / **2.4** |
| Categories (3) | Random Forest / Random Forest | 7.8 / **6.3** | 6.3 / **5.0** | 6.2 / **4.8** | 6.0 / **4.5** |
| Departments (7) | Random Forest / Random Forest | 7.7 / **6.9** | 5.9 / **5.3** | 4.9 / **4.5** | 4.6 / **4.1** |

- Products gain little; the totals gain clearly. The products' 90-day error is 0.1 point worse.
- The 80% range covered 79.7% of the product test days (79.9% before).
- A moving average is still better for category totals over 28 days (2.4%) on this test period,
  but not on the validation periods, so it is not chosen.

**4. Labels.**

- *Business growth* leaves out an incomplete first month and, for the Kaggle datasets, compares only
  products sold in both years. M5's largest value fell from +1,010% to +31%; DataCo's from +12.5% to
  +5.3%. The demo data's chart is unchanged, because its new products are real growth.
- The overview's revenue trend says that its first and last points may be part-periods.
- The overview's forecast card and chart use each dataset's main horizon: 28 days for M5, Retail
  and DataCo, still 30 for the demo data.

**Training history.** Importing a dataset again used to delete its earlier training runs, so the
Phase 1 run is no longer in the database; its scores are recorded only in this document. Since
the audit fixes, an import first copies every run and its scores into a `run_archive` table, and
the Model performance page lists them as earlier imports.

**5. Product selection rule and real-file test (23 December 2026).** The Overview, Sales analytics, AI
sales forecasting, Production planning, AI recommendations and Model performance pages now say how
the products were chosen: the best sellers of each department by units sold from 29 May 2014 to
28 May 2015, before the periods used to compare and test the models. Inventory shows no M5 products.

The real-file test imports the three M5 files, trains on about 20 products and all store, category and
department totals, and checks that the totals add up to 66,927,173 units and that the chosen models
beat Weekly Naive. It takes several minutes, so it runs only on request. In PowerShell:

```powershell
$env:NEXUS_SLOW_TESTS = "1"
python -m pytest -k "real_files and m5"
Remove-Item Env:NEXUS_SLOW_TESTS
```

So far it has passed only on made-up files of the same size, not yet on the real ones.

**Phase 3: optional, larger.** Treat long zero gaps as possible stockouts; offer an
item-per-store view; an M5-style 28-day hold-out report.

Each phase changes only the M5 path. The demo data, Retail and DataCo keep their behaviour, and the
existing tests must still pass.

**Licence.** The competition rules allow non-commercial use only and forbid redistribution. Raw files,
the M5 database and M5 models stay out of Git (already ignored). Published screenshots should show only
totals, not raw rows.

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

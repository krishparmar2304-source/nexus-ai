# Methodology

## Forecasting

### One model for all products

The machine-learning models learn from all products together. Products differ in size, so the model predicts a ratio: demand on the target day divided by the product's average over the last 56 days. A shared model has far more examples to learn from than 24 separate ones. Prophet is the exception: it is fitted per product.

Each training example has an **origin** (the last day that may be known) and a **horizon** (1 to 90 days ahead). Predicting each day directly avoids feeding predictions back in, which makes errors grow.

| Feature group | Examples |
|---|---|
| Recent demand | last 7 and 28 days, momentum, same-weekday average |
| Last year | the same period last year, year-over-year growth |
| Calendar | weekday, month, time of year, public holidays, days to Diwali |
| Price | recent price against the last 180 days, recent discounts |
| Product | category, and category x time of year |

Future discounts are unknown, so the model sees only past ones.

### Choosing a model

```
history ................| validation | validation | validation |  TEST   | forecast
                           90 days      90 days      90 days     90 days
```

1. Settings are tuned on the oldest validation period.
2. Every model is retrained and scored at each of the four cut-off dates.
3. The lowest average validation error wins.
4. The test period is used only to report accuracy.
5. The winner is retrained on everything and forecasts the next 90 days.

### Why WAPE

Many products sell few units a day, and MAPE divides by each day's sales, so it explodes near zero and is undefined at zero. WAPE (total error / total demand) does not. MAPE is shown only when at least 80% of the actual values are above zero.

### Ranges

Past errors are scaled by the size of the forecast; their 10th and 90th percentiles give the range. For period totals the range comes from past totals of the same length, and is hidden when fewer than 10 exist.

## Inventory

```
lead-time demand = sum of the daily forecast until new stock arrives
safety stock     = z x daily forecast error x sqrt(lead time)
reorder point    = lead-time demand + safety stock
reorder quantity = demand over (lead time + 30 days) + safety stock - available stock
```

`z` follows from the service level (95% gives 1.645). The square root assumes that one day's forecast error says nothing about the next day's. Real errors are partly related, so for long lead times choose a higher service level.

Each product is either **make** or **buy**, so a shortage produces a production run or a purchase order, never both. Bought products use the supplier's lead time and minimum order; made products use their own lead time and full batches.

## Production

```
required    = forecast demand + target ending stock - available stock
recommended = required, rounded up to full batches, never above capacity
```

The target ending stock is safety stock plus 14 days of the demand that follows. Capacity and the recent pace are averages over the last 8 weeks.

## Recommendations

| Source shown | Meaning |
|---|---|
| ML forecast | a model prediction, such as demand rising 50% |
| ML forecast + rule | a formula applied to a prediction, such as a stockout |
| Business rule | a rule on recorded data, such as a low margin |

"Declining sales" requires three falling months **and** sales below last year, so normal seasons do not trigger it.

## Data cleaning

| Problem | Decision |
|---|---|
| Missing or unknown product, unreadable or future date, zero or negative quantity | Rejected, with the reason |
| Duplicate rows or transaction IDs | The first is kept, the rest rejected |
| Missing quantity or price | Worked out from the revenue; a missing price otherwise uses the list price |
| Missing region, channel or discount | "Unknown", or 0 |
| Dates such as 31/01/2026 | Converted, reading the day first |
| Unusually large quantity | Kept and flagged; capped only for training |

Outliers are judged within one file, and only for products with at least 30 rows in it.

## Simplifications

- Gross profit uses today's unit cost for past sales.
- Inventory turnover uses today's stock, because past stock levels are not recorded.

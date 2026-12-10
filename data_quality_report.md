# Data Quality Report: Olist CX-to-Revenue Project

## 1. Raw tables

| Table | Rows | Columns | Missing cells |
|---|---|---|---|
| customers | 99,441 | 5 | 0 |
| geolocation | 1,000,163 | 5 | 0 |
| items | 112,650 | 7 | 0 |
| payments | 103,886 | 5 | 0 |
| reviews | 99,224 | 7 | 145,903 |
| orders | 99,441 | 8 | 4,908 |
| products | 32,951 | 9 | 2,448 |
| sellers | 3,095 | 4 | 0 |
| translation | 71 | 2 | 0 |

## 2. Cleaning steps

- Reviews: kept latest review per order (551 duplicates removed)
- Products: 610 products have no category -> 'Unknown'
- Geolocation: collapsed to 19,010 unique zip prefixes (outside-Brazil points dropped)

## 3. Key checks

- Orders: 99,441 | Customers (unique): 96,096
- Date range: 2016-09-04 to 2018-10-17
- Order status mix:
  - delivered: 96,478
  - shipped: 1,107
  - canceled: 625
  - unavailable: 609
  - invoiced: 314
  - processing: 301
  - created: 5
  - approved: 2
- Delivered orders missing delivery date: 8
- Orders without a review: 768
- Orders without coordinates: 279

## 4. First business signals (delivered orders)

- Late delivery rate: 8.1%
- Avg review score, on time: 4.29
- Avg review score, late:    2.57
- Repeat-customer rate: 3.0%
- Repurchase rate after on-time order: 3.31% | after late order: 2.72%

### Review score by delay bucket

| Delay bucket | Orders | Avg review | % negative (1-2 stars) |
|---|---|---|---|
| Early 7d+ | 71,303 | 4.32 | 9.0% |
| Early 0-7d | 17,341 | 4.20 | 10.2% |
| Late 1-3d | 2,662 | 3.77 | 19.1% |
| Late 4-7d | 1,819 | 2.32 | 61.3% |
| Late 8-14d | 1,790 | 1.74 | 78.1% |
| Late 15d+ | 1,555 | 1.71 | 78.8% |

## 5. Outputs

- fact_orders.csv: 99,441 rows x 49 cols
- fact_order_items.csv: 112,650 rows x 13 cols
- dim_customers.csv: 94,990 rows x 12 cols
- dim_sellers.csv: 3,095 rows x 11 cols
- reviews_text.csv: 40,748 rows x 13 cols
- olist.db: SQLite database with all tables above
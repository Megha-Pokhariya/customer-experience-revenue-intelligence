# Week 3 Model Report: Predicting Bad Reviews

## 1. Data

- Delivered orders with a review: 95,824
- Train (before 2018-04-01): 63,830 | Test (from 2018-04-01): 31,994
- Bad-review rate: train 14.0%, test 10.4%

## 2. Model performance (unseen, newer orders)

- Model: XGBoost (400 trees, depth 5)
- ROC-AUC: **0.699** (0.5 = random, 1.0 = perfect)
- PR-AUC: **0.340** (random = 0.104)
- Baseline rule 'order is late': precision 38.9%, catches 22.3% of bad reviews, flags 5.9% of orders

## 3. Who to contact first (test orders ranked by risk)

| Risk decile | Orders | Bad-review rate | Lift vs average | Cumulative bad reviews caught |
|---|---|---|---|---|
| 1 | 3,200 | 38.5% | 3.7x | 37.1% |
| 2 | 3,199 | 12.3% | 1.2x | 48.9% |
| 3 | 3,199 | 8.3% | 0.8x | 56.9% |
| 4 | 3,200 | 8.0% | 0.8x | 64.5% |
| 5 | 3,199 | 6.3% | 0.6x | 70.6% |
| 6 | 3,199 | 7.3% | 0.7x | 77.5% |
| 7 | 3,200 | 6.2% | 0.6x | 83.5% |
| 8 | 3,199 | 5.4% | 0.5x | 88.8% |
| 9 | 3,199 | 6.1% | 0.6x | 94.6% |
| 10 | 3,200 | 5.6% | 0.5x | 100.0% |

**Contacting the riskiest 10% of orders reaches 37% of all bad reviews (38% of those customers are unhappy, 3.7x the average).**
Top 20% reaches 49%.

## 4. What drives bad reviews (SHAP importance)

| Rank | Driver | Share of model impact |
|---|---|---|
| 1 | Days late vs promised date | 22.3% |
| 2 | Total delivery time (days) | 19.1% |
| 3 | Number of items | 15.4% |
| 4 | Days until handed to carrier | 5.7% |
| 5 | Freight cost | 5.1% |
| 6 | Product category | 4.5% |
| 7 | Promised delivery time (days) | 4.2% |
| 8 | Customer state | 3.4% |
| 9 | Seller state | 3.3% |
| 10 | Order value | 3.3% |

## 5. Effect of delay on risk (SHAP, log-odds)

- -10 days: -0.31
- -3 days: -0.20
- +0 days: -0.20
- +1 days: -0.16
- +2 days: +0.16
- +3 days: +0.84
- +4 days: +1.57
- +5 days: +1.73
- +7 days: +2.25
- +10 days: +2.40
- +15 days: +2.31

## 6. High-risk orders: most common reason

- Number of items: 54%
- Days late vs promised date: 34%
- Total delivery time (days): 6%
- Freight as % of order value: 2%
- Freight cost: 2%

# Customer Experience-to-Revenue Intelligence Platform

**Quantifying how delivery failures drive negative reviews, and predicting unhappy customers before they write a review.**

🔗 **[Live interactive Tableau dashboard](https://public.tableau.com/app/profile/megha.pokhariya/viz/CustomerExperience-to-RevenueIntelligenceOlistBrazil/ExecutiveOverview)**

`Python` · `SQL (SQLite)` · `NLP (TF-IDF + NMF)` · `XGBoost` · `SHAP` · `Tableau`

---

## Business problem

E-commerce companies track review scores, but rarely know *what is causing* bad reviews or *how to act before they happen*. Using about 96K delivered orders from Olist, a Brazilian marketplace, this project answers three questions:

1. **What drives negative reviews?** (descriptive analytics)
2. **What do unhappy customers actually complain about?** (NLP on review text)
3. **Can we predict which orders will get a bad review, and why?** (machine learning + explainable AI)

## Key findings

| # | Finding | Method |
|---|---|---|
| 1 | Negative reviews jump from **19% to 61%** once a delivery is **4+ days late**, a clear tipping point at about 3 days | Descriptive analysis |
| 2 | **71% of negative reviews are about fulfilment** (late, partial or missing orders), not product quality | NLP topic modelling |
| 3 | **803 customers** were shown "delivered" but say they never received the order | NLP topic modelling |
| 4 | The **riskiest 10% of orders hold 37% of all bad reviews** (3.7x lift), finding **66% more unhappy customers** than a simple "late order" rule at the same precision | XGBoost |
| 5 | The model **learned the 3-day tipping point by itself**: SHAP risk stays flat until +2 days, then rises sharply | SHAP |

Three independent methods point to the same conclusion: **keep delays under 3 days and fix multi-item fulfilment.**

## Recommendations

1. **3-day delay SLA** with proactive outreach (an apology or voucher) once an order is 3+ days late
2. **Proof of delivery** (OTP or photo) to stop "marked delivered, never received" cases
3. **Split-shipment alerts**: "only part of my order arrived" is the #1 complaint theme (3,464 reviews)
4. **Seller accuracy score**: wrong or missing items average 2.0 stars yet arrive on time, so the fix is seller checks, not logistics
5. **Score every order at delivery** and contact the top 10% risk segment first

---

## Approach

### 1. Data pipeline (`01_data_prep.py`)
- Joined **9 relational tables** (orders, customers, items, payments, reviews, products, sellers, geolocation, category translation)
- Fixed known data issues: duplicate reviews, `customer_id` vs `customer_unique_id`, and geolocation outliers outside Brazil
- Engineered features: delay vs promised date, delivery time, carrier hand-off time, repeat purchase and order sequence
- Output: analysis-ready CSVs plus a SQLite database and a data-quality report

### 2. Voice of Customer NLP (`02_nlp_reviews.py`)
- Analysed **40,748 Portuguese reviews** with written comments
- **Aspect tagging** (delivery, wrong/missing item, quality, refund, seller service, packaging, price)
- **Topic modelling** (TF-IDF + NMF) on negative reviews → 8 complaint themes
- **Model validation:** a multilingual transformer sentiment model agreed with star ratings only **74%** of the time, and a hand-checked sample showed low precision on "hidden dissatisfaction" flags. So **star ratings were used as ground truth**, and NLP was used for theme extraction, where it was reliable.

### 3. Predictive model (`03_predict_bad_reviews.py`)
- **Target:** 1–2 star review on a delivered order
- **Time-based split:** trained on 63,830 orders before Apr 2018 and tested on 31,994 newer orders (mimics real deployment)
- **Model:** XGBoost (400 trees, depth 5), compared against a rule-based baseline
- **Explainability:** SHAP values give global drivers, a delay-effect curve and the top reason for each order

| Metric (unseen test set) | Result |
|---|---|
| ROC-AUC | 0.70 |
| PR-AUC | 0.34 (random = 0.10) |
| Top-10% bad-review rate | 38.5% (3.7x average) |
| Bad reviews captured in top 10% | 37% (vs 22% for "flag late orders" rule) |

**Top SHAP drivers:** days late vs promised date (22%), total delivery time (19%), number of items (15%)

### 4. Tableau dashboard (3 pages)
- **Executive Overview:** KPI cards, late-delivery map by state, 3-day tipping-point chart (click a state to filter)
- **Voice of Customer:** complaint share, NLP complaint themes, recommendations
- **Predictive Risk:** lift by risk decile, SHAP drivers, delay-effect curve, model card

---

## How to run

```bash
pip install -r requirements.txt
```

1. Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle and place the 9 CSVs in `data/raw/`
2. `python 01_data_prep.py` → creates `data/processed/` (including `fact_orders.csv` and `reviews_text.csv`)
3. `python 02_nlp_reviews.py` → NLP outputs (a GPU is recommended for the transformer step, e.g. Google Colab T4)
4. `python 03_predict_bad_reviews.py` → risk scores, SHAP outputs and the lift table (copy `fact_orders.csv` next to the script)

## Project structure

```
├── 01_data_prep.py            # ETL, cleaning, feature engineering, data-quality report
├── 02_nlp_reviews.py          # Sentiment, aspect tagging, NMF topic modelling
├── 03_predict_bad_reviews.py  # XGBoost model, SHAP explanations, lift analysis
├── requirements.txt
└── README.md
```

Data files are not included. The dataset is public on Kaggle (CC BY-NC-SA 4.0).

## Limitations

- Only about 42% of reviews have written text, so NLP findings describe customers who chose to comment
- Product quality cannot be observed directly, which limits the model's ROC-AUC (0.70)
- The bad-review rate fell from 14% (train) to 10% (test) as delivery improved in 2018; the model still generalised to the newer period
- Findings are correlational; delay → rating is strongly consistent across methods but not a controlled experiment

---

**Author:** Megha Pokhariya · MBA, Artificial Intelligence & Data Science · [LinkedIn](https://linkedin.com/in/megha-pokhariya) · [GitHub](https://github.com/Megha-Pokhariya)

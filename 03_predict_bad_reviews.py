"""
CX-to-Revenue Intelligence Platform
Week 3: Predict which delivered orders will get a 1-2 star review

Business use: score every order at delivery time; contact the highest-risk
customers (apology / voucher) BEFORE they write a bad review.

Model     : XGBoost gradient boosting (baseline: "is the order late?" rule)
Explain   : SHAP values (XGBoost's built-in TreeSHAP, no extra library)
Validation: time-based split - train on older orders, test on the newest ones

Input : fact_orders.csv  (from Week 1)
Output: order_risk_scores.csv, shap_importance.csv, shap_delay_curve.csv,
        lift_table.csv, model_report.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(__file__).resolve().parent
INPUT = BASE / "fact_orders.csv"
if not INPUT.exists():
    INPUT = BASE / "data" / "processed" / "fact_orders.csv"
SPLIT_DATE = "2018-04-01"
report = ["# Week 3 Model Report: Predicting Bad Reviews\n"]


def log(line=""):
    print(line)
    report.append(line)


NUMERIC = {
    "delay_days": "Days late vs promised date",
    "delivery_days": "Total delivery time (days)",
    "estimated_days": "Promised delivery time (days)",
    "carrier_handoff_days": "Days until handed to carrier",
    "approval_hours": "Payment approval time (hours)",
    "freight_value": "Freight cost",
    "products_value": "Order value",
    "freight_ratio": "Freight as % of order value",
    "n_items": "Number of items",
    "n_sellers": "Number of sellers in order",
    "max_installments": "Payment installments",
    "purchase_hour": "Hour of purchase",
    "same_state_seller": "Seller in same state",
    "is_repeat": "Repeat customer",
}
CATEGORICAL = {
    "customer_state": ("Customer state", 15),
    "main_category": ("Product category", 15),
    "main_seller_state": ("Seller state", 8),
    "payment_type": ("Payment type", 5),
}


def load():
    df = pd.read_csv(INPUT, parse_dates=["order_purchase_timestamp"])
    df = df[(df["order_status"] == "delivered") & df["review_score"].notna()
            & df["delay_days"].notna()].copy()
    df["freight_ratio"] = df["freight_value"] / df["products_value"].replace(0, np.nan)
    df["is_repeat"] = (df["order_seq"].fillna(1) > 1).astype(int)
    df["target"] = (df["review_score"] <= 2).astype(int)
    return df


def make_features(df, top_levels=None):
    X = df[list(NUMERIC)].astype(float).copy()
    groups = {c: c for c in NUMERIC}
    top_levels = top_levels or {}
    for col, (_, k) in CATEGORICAL.items():
        if col not in top_levels:
            top_levels[col] = df[col].value_counts().head(k).index.tolist()
        vals = df[col].where(df[col].isin(top_levels[col]), "Other").fillna("Other")
        dummies = pd.get_dummies(vals, prefix=col, dtype=float)
        for d in dummies.columns:
            groups[d] = col
        X = pd.concat([X, dummies], axis=1)
    return X, groups, top_levels


def train_and_explain(X_tr, y_tr, X_te):
    try:
        import xgboost as xgb
        model = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8,
                                  eval_metric="aucpr", random_state=42, n_jobs=-1)
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        contribs = model.get_booster().predict(xgb.DMatrix(X_te), pred_contribs=True)[:, :-1]
        return p, contribs, "XGBoost (400 trees, depth 5)"
    except ImportError:  # local test fallback: linear model with exact linear SHAP
        from sklearn.linear_model import LogisticRegression
        mu, sd = X_tr.mean(), X_tr.std().replace(0, 1)
        Xs_tr, Xs_te = ((X_tr - mu) / sd).fillna(0), ((X_te - mu) / sd).fillna(0)
        m = LogisticRegression(max_iter=1000).fit(Xs_tr, y_tr)
        contribs = (Xs_te.values - Xs_tr.mean().values) * m.coef_[0]
        return m.predict_proba(Xs_te)[:, 1], contribs, "Logistic regression (TEST FALLBACK)"


def main():
    df = load()
    train = df[df["order_purchase_timestamp"] < SPLIT_DATE]
    test = df[df["order_purchase_timestamp"] >= SPLIT_DATE].copy()
    log("## 1. Data\n")
    log(f"- Delivered orders with a review: {len(df):,}")
    log(f"- Train (before {SPLIT_DATE}): {len(train):,} | Test (from {SPLIT_DATE}): {len(test):,}")
    log(f"- Bad-review rate: train {train['target'].mean():.1%}, test {test['target'].mean():.1%}\n")

    X_tr, groups, levels = make_features(train)
    X_te, _, _ = make_features(test, levels)
    X_te = X_te.reindex(columns=X_tr.columns, fill_value=0)
    y_tr, y_te = train["target"].values, test["target"].values

    p, contribs, model_name = train_and_explain(X_tr, y_tr, X_te)
    test["risk_score"] = p

    # ---------- Performance
    base = test["target"].mean()
    rule = test["is_late"].values
    log("## 2. Model performance (unseen, newer orders)\n")
    log(f"- Model: {model_name}")
    log(f"- ROC-AUC: **{roc_auc_score(y_te, p):.3f}** (0.5 = random, 1.0 = perfect)")
    log(f"- PR-AUC: **{average_precision_score(y_te, p):.3f}** (random = {base:.3f})")
    log(f"- Baseline rule 'order is late': precision {y_te[rule == 1].mean():.1%}, "
        f"catches {y_te[rule == 1].sum() / y_te.sum():.1%} of bad reviews, flags {rule.mean():.1%} of orders\n")

    # ---------- Lift table (deciles)
    test["decile"] = pd.qcut(test["risk_score"].rank(method="first", ascending=False),
                             10, labels=range(1, 11)).astype(int)
    lift = test.groupby("decile").agg(orders=("order_id", "count"),
                                      bad_reviews=("target", "sum"),
                                      revenue=("order_revenue", "sum")).reset_index()
    lift["bad_review_rate"] = lift["bad_reviews"] / lift["orders"]
    lift["cum_capture"] = lift["bad_reviews"].cumsum() / lift["bad_reviews"].sum()
    lift["lift"] = lift["bad_review_rate"] / base
    log("## 3. Who to contact first (test orders ranked by risk)\n")
    log("| Risk decile | Orders | Bad-review rate | Lift vs average | Cumulative bad reviews caught |")
    log("|---|---|---|---|---|")
    for _, r in lift.iterrows():
        log(f"| {int(r.decile)} | {int(r.orders):,} | {r.bad_review_rate:.1%} | {r.lift:.1f}x | {r.cum_capture:.1%} |")
    top = lift.iloc[0]
    top2 = lift.iloc[:2]
    log(f"\n**Contacting the riskiest 10% of orders reaches {top.cum_capture:.0%} of all bad reviews "
        f"({top.bad_review_rate:.0%} of those customers are unhappy, {top.lift:.1f}x the average).**")
    log(f"Top 20% reaches {top2['bad_reviews'].sum() / lift['bad_reviews'].sum():.0%}.\n")

    # ---------- SHAP: global importance (one-hot columns grouped back)
    C = pd.DataFrame(contribs, columns=X_te.columns, index=test.index)
    G = C.T.groupby(lambda c: groups[c]).sum().T
    names = {**NUMERIC, **{k: v[0] for k, v in CATEGORICAL.items()}}
    imp = G.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index()
    imp.columns = ["feature", "mean_abs_shap"]
    imp["driver"] = imp["feature"].map(names)
    imp["share_of_impact"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    log("## 4. What drives bad reviews (SHAP importance)\n")
    log("| Rank | Driver | Share of model impact |\n|---|---|---|")
    for i, r in imp.head(10).iterrows():
        log(f"| {i + 1} | {r.driver} | {r.share_of_impact:.1%} |")
    log()

    # ---------- SHAP: how delay changes risk (does the model learn the 3-day tipping point?)
    d = pd.DataFrame({"delay_days": test["delay_days"].round().clip(-30, 30),
                      "shap_delay": G["delay_days"]})
    curve = d.groupby("delay_days").agg(orders=("shap_delay", "size"),
                                        avg_shap=("shap_delay", "mean")).reset_index()
    curve = curve[curve["orders"] >= 20]
    log("## 5. Effect of delay on risk (SHAP, log-odds)\n")
    for dd in [-10, -3, 0, 1, 2, 3, 4, 5, 7, 10, 15]:
        row = curve[curve["delay_days"] == dd]
        if len(row):
            log(f"- {dd:+d} days: {row['avg_shap'].iloc[0]:+.2f}")
    log()

    # ---------- Per-order top reason + risk band
    pos = G.clip(lower=0)
    test["top_reason"] = np.where(pos.max(axis=1) > 0, pos.idxmax(axis=1).map(names), "No strong driver")
    test["risk_band"] = np.select([test["decile"] == 1, test["decile"] <= 3],
                                  ["High (top 10%)", "Medium (next 20%)"], "Low")
    log("## 6. High-risk orders: most common reason\n")
    hr = test[test["decile"] == 1]["top_reason"].value_counts(normalize=True).head(5)
    for k, v in hr.items():
        log(f"- {k}: {v:.0%}")
    log()

    # ---------- Save
    cols = ["order_id", "order_purchase_timestamp", "customer_state", "main_category",
            "main_seller_id", "delay_days", "is_late", "order_revenue", "review_score",
            "target", "risk_score", "decile", "risk_band", "top_reason"]
    test[cols].rename(columns={"target": "actual_bad_review"}).to_csv(BASE / "order_risk_scores.csv", index=False)
    imp.to_csv(BASE / "shap_importance.csv", index=False)
    curve.to_csv(BASE / "shap_delay_curve.csv", index=False)
    lift.to_csv(BASE / "lift_table.csv", index=False)
    (BASE / "model_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\nDone. Files: order_risk_scores.csv, shap_importance.csv, shap_delay_curve.csv, "
          "lift_table.csv, model_report.md")


if __name__ == "__main__":
    main()

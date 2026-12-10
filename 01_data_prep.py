"""
CX-to-Revenue Intelligence Platform
Step 1: Data preparation for the Olist Brazilian E-Commerce dataset

What this script does
---------------------
1. Loads the 9 Olist CSV files from ./data/raw/
2. Cleans and fixes known data issues (dates, duplicate reviews, geolocation duplicates)
3. Builds analysis-ready tables for Tableau and for the ML / NLP steps
4. Writes them to ./data/processed/ as CSV and to a SQLite database (olist.db)
5. Writes a data-quality report (data_quality_report.md)

How to run
----------
    pip install pandas numpy
    python 01_data_prep.py

Folder layout expected
----------------------
    olist_cx_project/
        01_data_prep.py
        data/raw/          <- put the 9 Kaggle CSV files here
        data/processed/    <- created automatically
"""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
OUT = BASE / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "translation": "product_category_name_translation.csv",
}

report = ["# Data Quality Report: Olist CX-to-Revenue Project\n"]


def log(line=""):
    print(line)
    report.append(line)


# ----------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------
def load_all():
    missing = [f for f in FILES.values() if not (RAW / f).exists()]
    if missing:
        raise FileNotFoundError(
            "These files are missing from data/raw/:\n  " + "\n  ".join(missing)
        )
    dfs = {k: pd.read_csv(RAW / f) for k, f in FILES.items()}
    log("## 1. Raw tables\n")
    log("| Table | Rows | Columns | Missing cells |")
    log("|---|---|---|---|")
    for k, df in dfs.items():
        log(f"| {k} | {len(df):,} | {df.shape[1]} | {int(df.isna().sum().sum()):,} |")
    log()
    return dfs


# ----------------------------------------------------------------------------
# 2. Clean
# ----------------------------------------------------------------------------
def clean(d):
    log("## 2. Cleaning steps\n")

    # Orders: parse dates
    date_cols = [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for c in date_cols:
        d["orders"][c] = pd.to_datetime(d["orders"][c], errors="coerce")

    # Reviews: some orders have more than one review -> keep the latest
    r = d["reviews"].copy()
    r["review_creation_date"] = pd.to_datetime(r["review_creation_date"], errors="coerce")
    r["review_answer_timestamp"] = pd.to_datetime(r["review_answer_timestamp"], errors="coerce")
    before = len(r)
    r = r.sort_values("review_answer_timestamp").drop_duplicates("order_id", keep="last")
    log(f"- Reviews: kept latest review per order ({before - len(r):,} duplicates removed)")
    d["reviews"] = r

    # Products: translate category names to English, fix misspelled columns
    p = d["products"].merge(d["translation"], on="product_category_name", how="left")
    p["category"] = (
        p["product_category_name_english"]
        .fillna(p["product_category_name"])
        .fillna("unknown")
        .astype(str)
        .str.replace("_", " ")
        .str.title()
    )
    p = p.rename(columns={
        "product_name_lenght": "product_name_length",
        "product_description_lenght": "product_description_length",
    })
    log(f"- Products: {int((p['category'] == 'Unknown').sum()):,} products have no category -> 'Unknown'")
    d["products"] = p

    # Geolocation: many rows per zip prefix -> average lat/lng per prefix
    g = d["geolocation"]
    # keep points inside Brazil's bounding box only
    g = g[g["geolocation_lat"].between(-34, 6) & g["geolocation_lng"].between(-74, -34)]
    g = (
        g.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(lat=("geolocation_lat", "mean"), lng=("geolocation_lng", "mean"))
    )
    log(f"- Geolocation: collapsed to {len(g):,} unique zip prefixes (outside-Brazil points dropped)")
    d["geo"] = g

    log()
    return d


# ----------------------------------------------------------------------------
# 3. Build analysis tables
# ----------------------------------------------------------------------------
def build_order_items(d):
    it = d["items"].merge(
        d["products"][["product_id", "category", "product_weight_g", "product_photos_qty"]],
        on="product_id", how="left",
    ).merge(
        d["sellers"][["seller_id", "seller_city", "seller_state"]],
        on="seller_id", how="left",
    )
    it["item_revenue"] = it["price"] + it["freight_value"]
    return it


def build_fact_orders(d, items):
    o = d["orders"].merge(
        d["customers"][["customer_id", "customer_unique_id", "customer_zip_code_prefix",
                        "customer_city", "customer_state"]],
        on="customer_id", how="left",
    )

    # --- Item-level aggregates per order
    agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        products_value=("price", "sum"),
        freight_value=("freight_value", "sum"),
    ).reset_index()

    # Main category / seller = the highest-priced item in the order
    main = (
        items.sort_values("price", ascending=False)
        .drop_duplicates("order_id")[["order_id", "category", "seller_id", "seller_state"]]
        .rename(columns={"category": "main_category", "seller_id": "main_seller_id",
                         "seller_state": "main_seller_state"})
    )

    # --- Payments
    pay = d["payments"]
    pay_agg = pay.groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
    ).reset_index()
    main_pay = (
        pay.sort_values("payment_value", ascending=False)
        .drop_duplicates("order_id")[["order_id", "payment_type"]]
    )

    # --- Reviews
    rv = d["reviews"][["order_id", "review_id", "review_score",
                       "review_comment_title", "review_comment_message",
                       "review_creation_date"]]

    o = (o.merge(agg, on="order_id", how="left")
          .merge(main, on="order_id", how="left")
          .merge(pay_agg, on="order_id", how="left")
          .merge(main_pay, on="order_id", how="left")
          .merge(rv, on="order_id", how="left"))

    # --- Delivery metrics (days)
    day = pd.Timedelta(days=1)
    o["delivery_days"] = (o["order_delivered_customer_date"] - o["order_purchase_timestamp"]) / day
    o["estimated_days"] = (o["order_estimated_delivery_date"] - o["order_purchase_timestamp"]) / day
    o["delay_days"] = (o["order_delivered_customer_date"] - o["order_estimated_delivery_date"]) / day
    o["is_late"] = np.where(o["delay_days"].isna(), np.nan, (o["delay_days"] > 0).astype(float))
    o["approval_hours"] = (o["order_approved_at"] - o["order_purchase_timestamp"]) / pd.Timedelta(hours=1)
    o["carrier_handoff_days"] = (o["order_delivered_carrier_date"] - o["order_approved_at"]) / day
    o["same_state_seller"] = (o["customer_state"] == o["main_seller_state"]).astype(int)

    o["delay_bucket"] = pd.cut(
        o["delay_days"],
        bins=[-np.inf, -7, 0, 3, 7, 14, np.inf],
        labels=["Early 7d+", "Early 0-7d", "Late 1-3d", "Late 4-7d", "Late 8-14d", "Late 15d+"],
    ).astype(object)

    # --- Review flags
    o["has_review"] = o["review_score"].notna().astype(int)
    o["is_negative_review"] = np.where(o["review_score"].isna(), np.nan,
                                       (o["review_score"] <= 2).astype(float))
    o["has_comment"] = o["review_comment_message"].fillna("").str.strip().ne("").astype(int)

    # --- Customer journey: order sequence and repeat purchase
    # NOTE: customer_id is per ORDER in Olist; customer_unique_id is the real person.
    o = o.sort_values(["customer_unique_id", "order_purchase_timestamp"])
    valid = o["order_status"].ne("canceled") & o["order_status"].ne("unavailable")
    o["order_seq"] = np.nan
    o.loc[valid, "order_seq"] = (
        o[valid].groupby("customer_unique_id").cumcount() + 1
    )
    next_purchase = o[valid].groupby("customer_unique_id")["order_purchase_timestamp"].shift(-1)
    o["next_order_date"] = pd.NaT
    o.loc[valid, "next_order_date"] = next_purchase
    o["days_to_next_order"] = (o["next_order_date"] - o["order_purchase_timestamp"]) / day
    o["repurchased"] = o["next_order_date"].notna().astype(int)

    # --- Time fields for Tableau
    o["purchase_date"] = o["order_purchase_timestamp"].dt.date
    o["purchase_month"] = o["order_purchase_timestamp"].dt.to_period("M").astype(str)
    o["purchase_weekday"] = o["order_purchase_timestamp"].dt.day_name()
    o["purchase_hour"] = o["order_purchase_timestamp"].dt.hour

    # --- Customer coordinates
    o = o.merge(d["geo"], left_on="customer_zip_code_prefix",
                right_on="geolocation_zip_code_prefix", how="left") \
         .drop(columns=["geolocation_zip_code_prefix"]) \
         .rename(columns={"lat": "customer_lat", "lng": "customer_lng"})

    o["order_revenue"] = o["payment_value"].fillna(o["products_value"].fillna(0) + o["freight_value"].fillna(0))
    return o.reset_index(drop=True)


def build_dim_customers(fo):
    v = fo[fo["order_seq"].notna()]
    c = v.groupby("customer_unique_id").agg(
        customer_state=("customer_state", "first"),
        customer_city=("customer_city", "first"),
        first_order=("order_purchase_timestamp", "min"),
        last_order=("order_purchase_timestamp", "max"),
        n_orders=("order_id", "nunique"),
        total_spend=("order_revenue", "sum"),
        avg_review=("review_score", "mean"),
        late_orders=("is_late", "sum"),
    ).reset_index()
    c["cohort_month"] = c["first_order"].dt.to_period("M").astype(str)
    c["is_repeat_customer"] = (c["n_orders"] > 1).astype(int)

    # RFM (recency measured from the last date in the dataset)
    ref = v["order_purchase_timestamp"].max() + pd.Timedelta(days=1)
    c["recency_days"] = (ref - c["last_order"]).dt.days
    return c


def build_dim_sellers(fo, items, sellers):
    delivered = fo[fo["order_status"] == "delivered"][["order_id", "is_late", "delay_days",
                                                       "review_score", "is_negative_review"]]
    s = items.merge(delivered, on="order_id", how="inner").groupby("seller_id").agg(
        orders=("order_id", "nunique"),
        revenue=("item_revenue", "sum"),
        late_rate=("is_late", "mean"),
        avg_delay_days=("delay_days", "mean"),
        avg_review=("review_score", "mean"),
        negative_review_rate=("is_negative_review", "mean"),
        n_categories=("category", "nunique"),
    ).reset_index()
    return sellers.merge(s, on="seller_id", how="left")


def build_reviews_text(fo):
    # Input for Week 2 (NLP). Only reviews with written comments.
    cols = ["review_id", "order_id", "customer_unique_id", "review_score",
            "review_comment_title", "review_comment_message", "review_creation_date",
            "main_category", "main_seller_id", "customer_state", "is_late", "delay_days",
            "order_revenue"]
    t = fo.loc[fo["has_comment"] == 1, cols].copy()
    t["review_comment_message"] = (t["review_comment_message"].astype(str)
                                   .str.replace(r"\s+", " ", regex=True).str.strip())
    return t


# ----------------------------------------------------------------------------
# 4. Quality checks and first insights
# ----------------------------------------------------------------------------
def summarize(fo, cust):
    log("## 3. Key checks\n")
    log(f"- Orders: {fo['order_id'].nunique():,} | Customers (unique): {fo['customer_unique_id'].nunique():,}")
    log(f"- Date range: {fo['order_purchase_timestamp'].min():%Y-%m-%d} to {fo['order_purchase_timestamp'].max():%Y-%m-%d}")
    log("- Order status mix:")
    for s, n in fo["order_status"].value_counts().items():
        log(f"  - {s}: {n:,}")
    dlv = fo[fo["order_status"] == "delivered"]
    log(f"- Delivered orders missing delivery date: {int(dlv['order_delivered_customer_date'].isna().sum()):,}")
    log(f"- Orders without a review: {int((fo['has_review'] == 0).sum()):,}")
    log(f"- Orders without coordinates: {int(fo['customer_lat'].isna().sum()):,}")
    log()

    log("## 4. First business signals (delivered orders)\n")
    late_rate = dlv["is_late"].mean()
    log(f"- Late delivery rate: {late_rate:.1%}")
    log(f"- Avg review score, on time: {dlv.loc[dlv['is_late'] == 0, 'review_score'].mean():.2f}")
    log(f"- Avg review score, late:    {dlv.loc[dlv['is_late'] == 1, 'review_score'].mean():.2f}")
    log(f"- Repeat-customer rate: {cust['is_repeat_customer'].mean():.1%}  "
        "(expect this to be low; it shapes the modelling choice in Week 3)")
    rr = dlv.groupby("is_late")["repurchased"].mean()
    if {0.0, 1.0}.issubset(rr.index):
        log(f"- Repurchase rate after on-time order: {rr[0.0]:.2%} | after late order: {rr[1.0]:.2%}")
    log()
    log("### Review score by delay bucket\n")
    log("| Delay bucket | Orders | Avg review | % negative (1-2 stars) |")
    log("|---|---|---|---|")
    order = ["Early 7d+", "Early 0-7d", "Late 1-3d", "Late 4-7d", "Late 8-14d", "Late 15d+"]
    t = dlv.groupby("delay_bucket").agg(n=("order_id", "count"),
                                        avg=("review_score", "mean"),
                                        neg=("is_negative_review", "mean"))
    for b in order:
        if b in t.index:
            r = t.loc[b]
            log(f"| {b} | {int(r['n']):,} | {r['avg']:.2f} | {r['neg']:.1%} |")
    log()


# ----------------------------------------------------------------------------
# 5. Save
# ----------------------------------------------------------------------------
def save(tables):
    log("## 5. Outputs\n")
    con = sqlite3.connect(OUT / "olist.db")
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        df.to_sql(name, con, if_exists="replace", index=False)
        log(f"- {name}.csv: {len(df):,} rows x {df.shape[1]} cols")
    con.close()
    log("- olist.db: SQLite database with all tables above (for SQL practice)")
    (OUT / "data_quality_report.md").write_text("\n".join(report), encoding="utf-8")


def main():
    d = clean(load_all())
    items = build_order_items(d)
    fo = build_fact_orders(d, items)
    cust = build_dim_customers(fo)
    sellers = build_dim_sellers(fo, items, d["sellers"])
    reviews = build_reviews_text(fo)
    summarize(fo, cust)
    save({
        "fact_orders": fo,
        "fact_order_items": items,
        "dim_customers": cust,
        "dim_sellers": sellers,
        "reviews_text": reviews,
    })
    print(f"\nDone. Files are in {OUT}")


if __name__ == "__main__":
    main()

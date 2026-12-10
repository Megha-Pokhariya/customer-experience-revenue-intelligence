"""
CX-to-Revenue Intelligence Platform
Week 2: Voice of Customer - NLP on Olist review text

What it does
1. Transformer sentiment on every written review (multilingual XLM-RoBERTa)
2. Aspect tagging: what each review talks about (delivery, quality, wrong item...)
3. Topic discovery on negative reviews (TF-IDF + NMF)
4. Business summaries for Tableau

Input : data/processed/reviews_text.csv   (from Week 1)
Output: data/processed/reviews_nlp.csv, aspect_long.csv, aspect_summary.csv,
        nmf_topics.csv, nlp_report.md

In Colab: Runtime -> Change runtime type -> T4 GPU (much faster)
"""
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "processed"
INPUT = DATA / "reviews_text.csv"
if not INPUT.exists():
    INPUT = BASE / "reviews_text.csv"

TEST_MODE = os.environ.get("NLP_TEST") == "1"
report = ["# Week 2 NLP Report: Voice of Customer\n"]


def log(line=""):
    print(line)
    report.append(line)


def normalize(text):
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " " + re.sub(r"[^a-z0-9 ]+", " ", text) + " "


# ---------------------------------------------------------------- aspects
# Portuguese keyword stems (accents removed). A review can mention several.
ASPECTS = {
    "Delivery": ["entreg", "cheg", "prazo", "atras", "demor", "correio",
                 "transportador", "receb", " envio", "enviad", "rastrei"],
    "Wrong / missing item": ["errad", "diferente", " falt", "incomplet",
                             "outro produto", "so veio", "veio so", "apenas um",
                             "apenas 1", "somente um", "nao veio", "trocad"],
    "Product quality": ["qualidade", "defeit", "quebr", "danific", "estrag",
                        "nao funciona", "parou de funcionar", "material",
                        "fragil", "falsific", "original"],
    "Refund / cancellation": ["devol", "reembols", "estorn", "cancel",
                              "dinheiro de volta"],
    "Seller service": ["atendimento", "vendedor", " loja", "contato",
                       "resposta", "respond", " sac ", "suporte"],
    "Packaging": ["embalag", " caixa", "embrulh", "lacrad", "violad"],
    "Price / value": ["preco", "custo beneficio", "barat", " caro", " valor"],
}
# Used to pick ONE main complaint per review (most specific first)
PRIORITY = ["Wrong / missing item", "Product quality", "Refund / cancellation",
            "Delivery", "Seller service", "Packaging", "Price / value"]


def tag_aspects(norm_text):
    return {a: int(any(k in norm_text for k in kws)) for a, kws in ASPECTS.items()}


# ---------------------------------------------------------------- sentiment
def run_sentiment(texts):
    if TEST_MODE:  # offline test: crude keyword stand-in
        neg = ("nao", "ruim", "pessim", "atras", "errad", "defeit")
        labels = ["negative" if any(w in normalize(t) for w in neg) else "positive"
                  for t in texts]
        return labels, [0.9] * len(texts), "TEST-STUB"

    import torch
    from transformers import AutoTokenizer, pipeline
    device = 0 if torch.cuda.is_available() else -1
    log(f"- Device: {'GPU' if device == 0 else 'CPU (slow - switch Colab to T4 GPU)'}")
    model_name = None
    for name in ["cardiffnlp/twitter-xlm-roberta-base-sentiment",
                 "lxyuan/distilbert-base-multilingual-cased-sentiments-student"]:
        try:
            # use_fast=False avoids the protobuf/sentencepiece conversion error
            tok = AutoTokenizer.from_pretrained(name, use_fast=False)
            clf = pipeline("sentiment-analysis", model=name, tokenizer=tok,
                           device=device, truncation=True, max_length=128)
            model_name = name
            break
        except Exception as e:  # fall back to the second model
            print(f"Could not load {name}: {e}")
    if model_name is None:
        raise RuntimeError("No sentiment model could be loaded.")

    out = clf(list(texts), batch_size=64)
    labels = [o["label"].lower() for o in out]
    labels = [{"label_0": "negative", "label_1": "neutral",
               "label_2": "positive"}.get(l, l) for l in labels]
    return labels, [round(o["score"], 4) for o in out], model_name


# ---------------------------------------------------------------- topics
PT_STOP = set("""a o e é de do da dos das em no na nos nas um uma uns umas para por
com sem que se não nao mas mais muito muita pois foi ser ter tem tinha já ja ainda
até ate eu me meu minha meus minhas ele ela eles elas isso esse essa este esta
aqui ali lá la como quando onde porque porém porem também tambem só so ao aos
às as os pelo pela pelos pelas sobre entre depois antes até então entao bem
está esta estava estão estao era são sao vai vou fiz fez feito
produto produtos compra comprei pedido loja lojas""".split())


def topics_on_negatives(df, n_topics=8):
    neg = df[df["review_score"] <= 2]
    if len(neg) < 50:
        return pd.DataFrame(), pd.Series(dtype=float)
    try:
        import nltk
        nltk.download("stopwords", quiet=True)
        stop = set(nltk.corpus.stopwords.words("portuguese")) | PT_STOP
    except Exception:
        stop = PT_STOP
    stop = {normalize(w).strip() for w in stop}
    texts = neg["review_comment_message"].map(lambda t: normalize(t).strip())
    vec = TfidfVectorizer(stop_words=list(stop), min_df=5, max_df=0.5,
                          ngram_range=(1, 2), max_features=5000)
    X = vec.fit_transform(texts)
    k = min(n_topics, X.shape[1] - 1)
    nmf = NMF(n_components=k, random_state=42, init="nndsvd", max_iter=400)
    W = nmf.fit_transform(X)
    words = np.array(vec.get_feature_names_out())
    rows = []
    for i, comp in enumerate(nmf.components_):
        top = words[comp.argsort()[::-1][:10]]
        rows.append({"topic": i + 1, "n_reviews": int((W.argmax(1) == i).sum()),
                     "top_words": ", ".join(top)})
    topic = pd.Series(W.argmax(1) + 1, index=neg.index)
    return pd.DataFrame(rows).sort_values("n_reviews", ascending=False), topic


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(INPUT)
    df["review_comment_message"] = df["review_comment_message"].fillna("").astype(str)
    df = df[df["review_comment_message"].str.strip().ne("")].copy()
    log(f"## 1. Input\n\n- Reviews with written text: {len(df):,}\n")

    # Aspects
    norm = df["review_comment_message"].map(normalize)
    flags = pd.DataFrame(list(norm.map(tag_aspects)), index=df.index)
    flags.columns = ["aspect_" + re.sub(r"[^a-z]+", "_", c.lower()).strip("_")
                     for c in ASPECTS]
    df = pd.concat([df, flags], axis=1)
    name_of = dict(zip(flags.columns, ASPECTS.keys()))
    df["n_aspects"] = flags.sum(axis=1)

    # Sentiment
    log("## 2. Sentiment model\n")
    labels, scores, model = run_sentiment(df["review_comment_message"].tolist())
    df["sentiment"] = labels
    df["sentiment_confidence"] = scores
    log(f"- Model: `{model}`")
    log("- Sentiment mix: " + ", ".join(
        f"{k} {v:.1%}" for k, v in df["sentiment"].value_counts(normalize=True).items()))
    # Stars decide; the model only breaks ties on neutral 3-star reviews
    df["is_complaint"] = ((df["review_score"] <= 2) |
                          ((df["review_score"] == 3) & (df["sentiment"] == "negative"))).astype(int)
    df["mismatch_happy_stars_negative_text"] = (
        (df["review_score"] >= 4) & (df["sentiment"] == "negative")
        & (df["sentiment_confidence"] >= 0.8)).astype(int)
    df["mismatch_low_stars_positive_text"] = (
        (df["review_score"] <= 2) & (df["sentiment"] == "positive")).astype(int)
    log(f"- 4-5 star reviews whose text is negative: "
        f"{df['mismatch_happy_stars_negative_text'].sum():,} (hidden dissatisfaction)")
    log(f"- 1-2 star reviews whose text is positive: "
        f"{df['mismatch_low_stars_positive_text'].sum():,}")
    # Agreement check: how often does the model agree with the stars?
    clear = df[df["review_score"].isin([1, 5])]
    agree = ((clear["review_score"] == 5) & (clear["sentiment"] == "positive")) | \
            ((clear["review_score"] == 1) & (clear["sentiment"] == "negative"))
    log(f"- Model agrees with stars on clear cases (1 vs 5 stars): {agree.mean():.1%}\n")
    log("### Validation sample: 4-5 star reviews flagged negative\n")
    sample = df[df["mismatch_happy_stars_negative_text"] == 1]
    for _, r in sample.sample(min(15, len(sample)), random_state=1).iterrows():
        log(f"- {int(r.review_score)} stars | {r.review_comment_message[:150]}")
    log()

    # Primary complaint
    def primary(row):
        if not row["is_complaint"]:
            return "Not a complaint"
        for a in PRIORITY:
            col = [c for c, n in name_of.items() if n == a][0]
            if row[col]:
                return a
        return "Other / general"
    df["primary_complaint"] = df.apply(primary, axis=1)

    # Topics
    log("## 3. Topics found in negative reviews (TF-IDF + NMF)\n")
    topics, topic_id = topics_on_negatives(df)
    df["neg_topic"] = topic_id.reindex(df.index)
    if len(topics):
        log("| Topic | Reviews | Top words |\n|---|---|---|")
        for _, r in topics.iterrows():
            log(f"| {r.topic} | {r.n_reviews:,} | {r.top_words} |")
    log()

    # Long format: one row per review x aspect mentioned
    keep = ["review_id", "order_id", "review_score", "sentiment", "is_complaint",
            "main_category", "customer_state", "is_late", "delay_days", "order_revenue"]
    long = df[keep + list(flags.columns)].melt(id_vars=keep, var_name="aspect_col",
                                                 value_name="mentioned")
    long = long[long["mentioned"] == 1].drop(columns="mentioned")
    long["aspect"] = long["aspect_col"].map(name_of)
    long = long.drop(columns="aspect_col")

    # Summary
    summ = long.groupby("aspect").agg(
        mentions=("review_id", "nunique"),
        complaints=("is_complaint", "sum"),
        avg_review=("review_score", "mean"),
        late_rate=("is_late", "mean"),
        revenue_in_complaints=("order_revenue",
                               lambda s: s[long.loc[s.index, "is_complaint"] == 1].sum()),
    ).reset_index()
    summ["complaint_rate"] = summ["complaints"] / summ["mentions"]
    summ["share_of_all_complaints"] = summ["complaints"] / df["is_complaint"].sum()
    summ = summ.sort_values("complaints", ascending=False)

    log("## 4. What customers complain about\n")
    log("| Aspect | Mentions | Complaints | Complaint rate | Avg stars | Late rate | Revenue in complaints |")
    log("|---|---|---|---|---|---|---|")
    for _, r in summ.iterrows():
        log(f"| {r.aspect} | {r.mentions:,} | {int(r.complaints):,} | {r.complaint_rate:.1%} | "
            f"{r.avg_review:.2f} | {r.late_rate:.1%} | R$ {r.revenue_in_complaints:,.0f} |")
    log()
    log("### Main complaint per negative review (one label each)\n")
    pc = df.loc[df["is_complaint"] == 1, "primary_complaint"].value_counts(normalize=True)
    for k, v in pc.items():
        log(f"- {k}: {v:.1%}")
    log()

    # Save
    df["review_comment_message"] = df["review_comment_message"].str.slice(0, 300)
    df.to_csv(DATA / "reviews_nlp.csv", index=False) if DATA.exists() else df.to_csv("reviews_nlp.csv", index=False)
    out = DATA if DATA.exists() else BASE
    long.to_csv(out / "aspect_long.csv", index=False)
    summ.to_csv(out / "aspect_summary.csv", index=False)
    topics.to_csv(out / "nmf_topics.csv", index=False)
    log("## 5. Outputs\n")
    for f in ["reviews_nlp.csv", "aspect_long.csv", "aspect_summary.csv", "nmf_topics.csv"]:
        log(f"- {f}")
    (out / "nlp_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\nDone. Files are in {out}")


if __name__ == "__main__":
    main()

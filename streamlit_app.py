"""
Restaurant Review Reviewers (RRR) - Streamlit website.

Local:   streamlit run streamlit_app.py
Cloud:   deploy this repo on Streamlit Community Cloud, main file = streamlit_app.py.
         No API keys or secrets are needed.

Privacy: reviews a visitor pastes in only live in their session while they use the page.
Nothing is written to disk or a database; downloads go straight to the visitor.
"""

import io
import os
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
os.chdir(BASE)  # predict.py loads "models/yelp_sentiment.joblib" relative to the working dir
ASSETS = BASE / "assets"
SAMPLES_CSV = BASE / "data" / "sample_reviews.csv"
WORDCLOUD_DIR = BASE / "wordclouds"
ACCENT = "#c2410c"
MAX_PASTED = 200  # reviews analyzed per paste

st.set_page_config(page_title="RRR · Restaurant Review Reviewers", page_icon="🍽️", layout="wide")


# ================================================================ loading ====
@st.cache_resource(show_spinner="Loading the sentiment model…")
def load_analysis():
    import analysis  # imports your predict.py, which loads models/yelp_sentiment.joblib
    return analysis


@st.cache_data
def load_samples():
    if not SAMPLES_CSV.exists():
        return None
    return pd.read_csv(SAMPLES_CSV)


A = load_analysis()


# ======================================================== pasted reviews ====
# Optional star rating at the start of a review: "4 | text", "4: text", "4 stars - text", "4★ text"
STAR_PREFIX = re.compile(r"^\s*([1-5])(?:\.0)?\s*(?:stars?|★)?\s*(?:[|:\-–]|(?<=★))\s*(.+)$",
                         re.IGNORECASE | re.DOTALL)


def parse_pasted(text):
    """Split pasted text into reviews (blank line between reviews) and read optional star ratings."""
    chunks = [c.strip() for c in re.split(r"\n\s*\n", text.strip()) if c.strip()]
    reviews = []
    for i, chunk in enumerate(chunks[:MAX_PASTED], start=1):
        m = STAR_PREFIX.match(chunk)
        rating = float(m.group(1)) if m else None
        body = " ".join((m.group(2) if m else chunk).split())
        reviews.append({"review_id": str(i), "rating": rating, "date": "", "user": "",
                        "text": body, "url": ""})
    return reviews, len(chunks)


# =============================================================== helpers ====
MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|$~])")


def md_escape(text):
    """Review text can contain $, *, _ ... which Streamlit would render as math/markdown."""
    return MD_SPECIAL.sub(r"\\\1", str(text or ""))


def badge(label, score):
    color = {"Suspicious": "red", "Check": "orange"}.get(label, "green")
    return f":{color}-badge[{label} · {score}/100]"


def bar_chart(df, x, y, height=220):
    """Simple bar chart with upright category labels."""
    chart = alt.Chart(df).mark_bar(color=ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X(f"{x}:N", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
        y=alt.Y(f"{y}:Q", title=y), tooltip=[x, y])
    st.altair_chart(chart.properties(height=height), width="stretch")


def run_analysis(business, reviews, source):
    st.session_state.result = {"business": business, "reviews": reviews, "source": source,
                               "analysis": A.analyze_reviews(reviews)}


def results_csv(res):
    by_id = {s["review_id"]: s for s in res["analysis"]["scores"]}
    rows = []
    for r in res["reviews"]:
        s = by_id.get(r["review_id"], {})
        rows.append({"restaurant": res["business"].get("name"), "review_id": r["review_id"],
                     "rating": r.get("rating"), "date": r.get("date"), "text": r.get("text"),
                     "sentiment": s.get("sentiment"), "confidence": s.get("confidence"),
                     "suspicion": s.get("suspicion"), "label": s.get("label"),
                     "reasons": "; ".join(s.get("reasons", [])), "url": r.get("url", "")})
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


# =========================================================== results view ====
def show_results(res):
    b, a, reviews = res["business"], res["analysis"], res["reviews"]
    source = {"pasted": "Pasted reviews", "sample": "Yelp Open Dataset sample"}[res["source"]]

    top_l, top_r = st.columns([3, 1], vertical_alignment="bottom")
    with top_l:
        st.subheader(b.get("name") or "Results")
        meta = [b.get("location"), b.get("rating") and f"★ {b['rating']} overall",
                b.get("review_count") and f"{b['review_count']:,} reviews", f"Source: {source}"]
        st.caption(" · ".join(str(m) for m in meta if m) +
                   (f" · [View on Yelp]({b['url']})" if b.get("url") else ""))
    with top_r:
        st.download_button("⬇ Download results (CSV)", results_csv(res), on_click="ignore",
                           file_name=f"{re.sub(r'[^A-Za-z0-9]+', '_', b.get('name') or 'reviews')}_analysis.csv",
                           mime="text/csv", width="stretch")

    if res["source"] == "pasted" and a["avg_rating"] is None:
        st.info("No star ratings were included, so the stars-vs-text check and the star charts are skipped. "
                "Start a review with its rating, like `4 | Great tacos…`, to include them.", icon="ℹ️")

    m = st.columns(5)
    m[0].metric("Reviews analyzed", a["count"])
    m[1].metric("Average stars", a["avg_rating"] if a["avg_rating"] is not None else "–")
    m[2].metric("Text reads positive", f"{a['positive_share']:.0%}" if a["positive_share"] is not None else "n/a")
    m[3].metric("Stars ≠ text", a["mismatches"] if a["model_loaded"] else "n/a",
                help="Reviews whose star rating contradicts the sentiment our model reads in the text")
    m[4].metric("Flagged suspicious", a["flagged"], help="Suspicion score of 50 or more")

    # ---- charts (only when there is enough to chart) ----
    if a["count"] >= 5 and a["avg_rating"] is not None:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Star distribution**")
            df = pd.DataFrame({"Stars": [f"{k}★" for k in a["rating_distribution"]],
                               "Reviews": list(a["rating_distribution"].values())})
            bar_chart(df, "Stars", "Reviews")
        with c2:
            st.markdown("**Average words by stars**")
            df = pd.DataFrame({"Stars": [f"{k}★" for k in a["avg_words_by_rating"]],
                               "Words": list(a["avg_words_by_rating"].values())})
            bar_chart(df, "Stars", "Words")
        with c3:
            st.markdown("**Most common words**")
            st.markdown(" ".join(f":orange-badge[{md_escape(w)} {c}]" for w, c in a["top_words"]) or "–")
    elif a["count"] >= 5:
        st.markdown("**Most common words**")
        st.markdown(" ".join(f":orange-badge[{md_escape(w)} {c}]" for w, c in a["top_words"]) or "–")

    if a["count"] >= 5:
        months = a["reviews_per_month"]
        if len(months) >= 4:
            spikes = {s["month"] for s in a["spikes"]}
            df = pd.DataFrame({"Month": list(months), "Reviews": list(months.values())})
            df["Spike"] = df["Month"].isin(spikes)
            st.markdown("**Reviews per month**" + (f" · unusual spike in {', '.join(sorted(spikes))}" if spikes else ""))
            chart = alt.Chart(df).mark_bar().encode(
                x=alt.X("Month:N", sort=None, axis=alt.Axis(labelAngle=-45)),
                y="Reviews:Q",
                color=alt.condition("datum.Spike", alt.value("#b91c1c"), alt.value("#e9a67f")),
                tooltip=["Month", "Reviews"])
            st.altair_chart(chart.properties(height=200), width="stretch")

    # ---- review list ----
    st.markdown("#### Reviews")
    choice = st.segmented_control("Show", ["All", "Suspicious", "Check", "Stars ≠ text"],
                                  default="All", key="review_filter", label_visibility="collapsed")
    scores = {s["review_id"]: s for s in a["scores"]}
    ordered = sorted(reviews, key=lambda r: -scores[r["review_id"]]["suspicion"])
    shown = 0
    for r in ordered:
        s = scores[r["review_id"]]
        mismatch = any("but the text reads" in x for x in s["reasons"])
        if (choice == "Suspicious" and s["label"] != "Suspicious") or \
           (choice == "Check" and s["label"] != "Check") or \
           (choice == "Stars ≠ text" and not mismatch):
            continue
        shown += 1
        with st.container(border=True):
            stars = "★" * round(r["rating"] or 0) + "☆" * (5 - round(r["rating"] or 0)) if r.get("rating") else ""
            sent = ""
            if s["sentiment"]:
                sent = f":{'green' if s['sentiment'] == 'positive' else 'red'}[**{s['sentiment']}** {s['confidence']:.0%}]"
            head = " · ".join(x for x in [f":orange[{stars}]" if stars else "", sent,
                                          md_escape(r.get("user")), md_escape(r.get("date"))] if x)
            st.markdown(f"{head}  \n{badge(s['label'], s['suspicion'])}")
            st.markdown(md_escape(r["text"]))
            if s["reasons"]:
                st.caption("Signals: " + " · ".join(s["reasons"]))
            if r.get("url"):
                st.caption(f"[Read the full review]({r['url']})")
    if not shown:
        st.caption("No reviews in this group.")


# =================================================================== page ====
st.markdown(f"""<div style="display:flex;align-items:center;gap:.6rem;margin-bottom:.25rem">
  <span style="background:{ACCENT};color:#fff;font-family:serif;font-weight:800;padding:.15rem .5rem;
  border-radius:8px">RRR</span><span style="font-weight:600">Restaurant Review Reviewers</span></div>""",
            unsafe_allow_html=True)

home, models, data, paper, about = st.tabs(["Home", "Try Our Models", "Data", "Paper", "About Us"])

# ------------------------------------------------------------------- HOME ----
with home:
    st.caption("CAPSTONE PROJECT · BIG DATA & MACHINE LEARNING")
    st.title("Can you trust that five-star review?")
    st.markdown("Online reviews make or break restaurants. We analyzed hundreds of thousands of Yelp reviews to "
                "find patterns in how people write about food, trained a model that reads the sentiment of a "
                "review, and use it to flag reviews whose words don't match their stars.")
    st.markdown("👉 Open the **Try Our Models** tab to analyze a restaurant.")

    k = st.columns(4)
    k[0].metric("Yelp reviews used to train", "400K")
    k[1].metric("Sentiment model accuracy", "96.3%")
    k[2].metric("Macro F1 score", "0.95")
    k[3].metric("Fake-review signals", "7")

    c = st.columns(3)
    for col, (title, body) in zip(c, [
        ("01 · Find patterns", "How ratings relate to review length, word choice and timing, from word clouds for every star level."),
        ("02 · Read the sentiment", "A TF-IDF + logistic regression model predicts whether a review's text is positive or negative."),
        ("03 · Flag the suspicious", "Stars that contradict the text, duplicate text, review spikes and hype-heavy writing get flagged."),
    ]):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)

    st.subheader("Project video")
    st.video("https://youtu.be/6dcLtDoQv4Q")

# --------------------------------------------------------- TRY OUR MODELS ----
with models:
    st.header("Try our models")
    st.write("Analyze a restaurant's reviews with our sentiment model and fake-review checks. "
             "Nothing you look up is stored; results stay in your browser session.")

    if A.MODEL_ERROR:
        st.warning(f"The sentiment model couldn't be loaded, so only the text checks will run. ({A.MODEL_ERROR})")

    mode = st.radio("How do you want to start?",
                    ["Paste reviews", "Sample restaurants", "Single review"],
                    horizontal=True, key="mode")

    if mode == "Paste reviews":
        with st.form("paste_form"):
            name = st.text_input("Restaurant name (optional)", placeholder="e.g. Tartine Bakery")
            text = st.text_area(
                "Paste reviews, with an empty line between each one", height=260,
                placeholder="5 | The morning bun was flaky and the line moved fast, about 15 minutes.\n\n"
                            "1 | Rude staff, cold food, waited an hour. Never again!!!\n\n"
                            "Copy reviews from Yelp, Google or anywhere else. The star rating at the start "
                            "is optional.")
            go = st.form_submit_button("Analyze reviews", type="primary")
        st.caption("Tip: start a review with its star rating, like `4 | …`, to turn on the stars-vs-text check. "
                   f"Up to {MAX_PASTED} reviews at a time.")
        if go:
            reviews, total = parse_pasted(text)
            if not reviews:
                st.session_state.pop("result", None)
                st.error("Paste at least one review first.")
            else:
                if total > MAX_PASTED:
                    st.warning(f"Only the first {MAX_PASTED} of {total} reviews were analyzed.")
                run_analysis({"name": name.strip() or "Your pasted reviews"}, reviews, "pasted")

    elif mode == "Sample restaurants":
        samples = load_samples()
        if samples is None:
            st.info("No samples yet. Run `python make_samples.py` and commit `data/sample_reviews.csv`.")
        else:
            st.caption("A few restaurants sampled from the Yelp Open Dataset (Kaggle), with enough reviews to "
                       "show patterns over time.")
            groups = samples.groupby(["business_name", "city", "state"], sort=True)
            keys = list(groups.groups)
            pick = st.selectbox("Sample restaurant", range(len(keys)),
                                format_func=lambda i: f"{keys[i][0]} — {keys[i][1]}, {keys[i][2]} "
                                                      f"({len(groups.get_group(keys[i]))} reviews)")
            if st.button("Analyze sample", type="primary"):
                g = groups.get_group(keys[pick])
                business = {"name": keys[pick][0], "location": f"{keys[pick][1]}, {keys[pick][2]}",
                            "rating": float(g["business_stars"].iloc[0])}
                reviews = [{"review_id": str(r.review_id), "rating": float(r.stars), "date": str(r.date),
                            "user": "", "text": str(r.text), "url": ""} for r in g.itertuples()]
                run_analysis(business, reviews, "sample")

    else:  # single review
        with st.form("single_form"):
            text = st.text_area("Paste or write a review", height=120,
                                placeholder="Waited 45 minutes for cold food. Never coming back.")
            stars = st.select_slider("Stars it was given (optional)", options=["–", 1, 2, 3, 4, 5], value="–")
            go = st.form_submit_button("Analyze review", type="primary")
        if go and text.strip():
            rating = None if stars == "–" else stars
            (label, conf), = A.predict_batch([text])
            score, reasons = A.score_review({"text": text, "rating": rating}, label, conf)
            c1, c2 = st.columns([1, 2])
            with c1.container(border=True):
                if label:
                    st.metric("Sentiment", label.capitalize(), f"{conf:.0%} confident",
                              delta_color="normal" if label == "positive" else "inverse",
                              delta_arrow="off")
                else:
                    st.write("Model not loaded.")
            with c2.container(border=True):
                st.markdown(badge(A.label_for(score), score))
                st.caption("Signals: " + " · ".join(reasons) if reasons else "No fake-review signals found.")

    # results for paste / sample modes
    if mode != "Single review" and "result" in st.session_state:
        st.divider()
        show_results(st.session_state.result)

# ------------------------------------------------------------------- DATA ----
with data:
    st.header("Data")
    st.write("Our analysis uses the **Yelp Open Dataset**, downloaded from Kaggle "
             "(`yelp-dataset/yelp-dataset`, version 4). The full dataset isn't hosted on this site; "
             "only a few sample restaurants are included for the demo.")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Yelp Open Dataset**")
        st.write("Real Yelp businesses and reviews released by Yelp for research. The review file is about 7 GB "
                 "of JSON lines, so we stream it and work with samples: 200K reviews for exploration and 400K "
                 "for the model.")
    with c2.container(border=True):
        st.markdown("**Live data**")
        st.write("The Try Our Models tab analyzes reviews that visitors paste in from any site, plus a few "
                 "sample restaurants from the dataset. Nothing is stored; visitors can download their own results.")

    st.subheader("Star ratings are skewed positive")
    stars_df = pd.DataFrame({"Stars": ["1★", "2★", "3★", "4★", "5★"],
                             "Reviews": [47928, 31674, 43854, 96120, 180424]})
    st.bar_chart(stars_df, x="Stars", y="Reviews", color=ACCENT, horizontal=True, height=260)
    st.write("Star distribution in our 400,000-review training sample. Almost two thirds of reviews are 4 or 5 "
             "stars. After removing neutral 3-star reviews, **77.6%** are positive, so the model uses balanced "
             "class weights to avoid simply guessing \"positive\".")

    st.subheader("What people talk about at each star level")
    st.caption('Word clouds from 200,000 reviews, with common words like "food", "place" and "service" removed.')
    files = [WORDCLOUD_DIR / f"wordcloud_{n}_star.png" for n in range(1, 6)]
    if all(f.exists() for f in files):
        st.image(str(files[0]), caption="1★ reviews")
        for row in (files[1:3], files[3:5]):
            cols = st.columns(2)
            for col, f in zip(cols, row):
                col.image(str(f), caption=f"{f.stem.split('_')[1]}★ reviews")
    else:
        st.image(str(ASSETS / "wordclouds_by_star.png"))
    st.write("1-star reviews center on waiting, ordering and being told things; 5-star reviews on staff, "
             "friendliness and recommending the place.")

    st.subheader("Cleaning steps")
    st.markdown("""
1. Stream the review JSON and keep the first *N* records (stars + text)
2. Convert stars to integers; drop 3-star reviews for the sentiment model
3. Label 4–5★ as positive (1) and 1–2★ as negative (0)
4. Lowercase, replace punctuation with spaces, collapse whitespace
5. Remove NLTK English stop words plus domain words for the word clouds
""")

# ------------------------------------------------------------------ PAPER ----
with paper:
    st.header("Paper")
    st.caption("Restaurant Review Reviewers (RRR) · Michael La Vance & Isaac Hou")
    st.subheader("Abstract")
    st.write("This capstone project uses big data analytics and machine learning to analyze restaurant reviews, "
             "identify patterns, and detect potentially fraudulent reviews. Using the Yelp Open Dataset, we explore "
             "relationships between ratings, review length, word patterns and review timing. We train a sentiment "
             "classifier (TF-IDF with logistic regression) on 400,000 reviews that reaches 96.3% accuracy, and use "
             "it, together with text and timing signals, to flag reviews whose content contradicts their rating. "
             "An interactive website lets anyone run the analysis on a restaurant of their choice.")
    st.subheader("1. Introduction")
    st.markdown("*[Why online reviews matter, the problem of fake reviews, and our research questions: Do higher "
                "ratings go into more detail? Can review spikes reveal promotions? Can we tell genuine reviews "
                "from suspicious ones?]*")
    st.subheader("2. Data")
    st.write("We used the Yelp Open Dataset from Kaggle. For exploration we sampled 200,000 reviews; for modeling, "
             "400,000. Reviews were lowercased, punctuation removed and whitespace normalized. For the sentiment "
             "model we dropped 3-star reviews (43,854) and labeled 4–5★ as positive and 1–2★ as negative, leaving "
             "356,146 reviews (77.6% positive).")
    st.subheader("3. Methods")
    st.markdown("The model is a scikit-learn pipeline: a TF-IDF vectorizer over unigrams and bigrams "
                "(`min_df=3`, `max_df=0.9`, sublinear TF) feeding a logistic regression with balanced class "
                "weights, trained on a stratified 80/20 split (`random_state=42`).")
    st.write("To flag possibly fake reviews we combine the model with explainable signals: a rating that "
             "contradicts the predicted sentiment, duplicated text, very short reviews, extreme ratings with little "
             "explanation, heavy use of hype words, excessive exclamation marks or capitals, and months with "
             "unusually many reviews (more than two standard deviations above the mean).")
    st.subheader("4. Results")
    st.write("On 71,230 held-out reviews the model reached **96.34% accuracy**.")
    c1, c2 = st.columns([3, 2])
    c1.dataframe(pd.DataFrame({
        "Class": ["Negative", "Positive", "Macro avg"],
        "Precision": [0.89, 0.99, 0.94], "Recall": [0.96, 0.96, 0.96],
        "F1": [0.92, 0.98, 0.95], "Support": ["15,921", "55,309", "71,230"],
    }), hide_index=True, width="stretch")
    c2.image(str(ASSETS / "confusion_matrix.png"), caption="Confusion matrix on the test set")
    st.markdown("*[Add your interpretation and findings from the word clouds, review lengths and spikes.]*")
    st.subheader("5. Limitations & future work")
    st.write("The Yelp Open Dataset does not label fake reviews, so the suspicion score is a set of heuristics "
             "built on the sentiment model rather than a trained fake-review classifier. A labeled dataset would "
             "let us train and measure one directly. Yelp ended free access to its API in 2024, so the live tool "
             "analyzes reviews that visitors paste in rather than fetching them automatically.")
    pdf = ASSETS / "paper.pdf"
    if pdf.exists():
        st.download_button("⬇ Download full paper (PDF)", pdf.read_bytes(), file_name="RRR_paper.pdf",
                           mime="application/pdf", on_click="ignore")

# ------------------------------------------------------------------ ABOUT ----
with about:
    st.header("About us")
    st.write("We're a capstone team interested in how data can make online reviews more transparent for diners "
             "and fairer for businesses.")
    c1, c2 = st.columns(2)
    for col, (name, initials) in zip((c1, c2), [("Michael La Vance", "ML"), ("Isaac Hou", "IH")]):
        with col.container(border=True):
            st.markdown(f"### {name}")
            st.caption("[Role]")
            st.markdown("*[Short bio]*")

st.divider()
st.caption("© 2026 Restaurant Review Reviewers · Capstone Project · Data: Yelp Open Dataset")

"""
Review analysis used by the website.

* Sentiment comes from YOUR trained model (models/yelp_sentiment.joblib),
  loaded through predict.py, so the site and the notebook use the same
  cleaning + model.
* "Suspicion" is a set of explainable signals for possibly fake reviews.
  The strongest one uses the model: a review whose stars disagree with
  the sentiment of its text (e.g. 5 stars, clearly negative words).

When the group trains a real fake-review classifier, add it in
`score_review()` and keep the same return format.
"""

import re
import statistics
from collections import Counter

# ----------------------------------------------------------- the model ----
try:
    import predict  # your file: loads models/yelp_sentiment.joblib on import
    MODEL = predict.model
    clean_text = predict.clean_text
    MODEL_ERROR = None
except Exception as e:  # model missing -> site still runs, without sentiment
    MODEL = None
    MODEL_ERROR = f"{type(e).__name__}: {e}"

    def clean_text(text):
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text).lower())).strip()

# ----------------------------------------------------------- word lists ----
try:
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    STOPWORDS = set("""a an the and or but if of to in on at for with is was were are be been it its
    this that these those i we you they he she my our your their me us them so very just really too as
    from by not no had have has do did there here what which who would could will can get got one also
    """.split())
# same extra stop words as main.ipynb so the themes match the word clouds
STOPWORDS |= {"food", "place", "great", "good", "bad", "service", "time", "restaurant", "just", "really"}

HYPE_WORDS = {"best", "amazing", "awesome", "perfect", "incredible", "fantastic", "must",
              "ever", "worst", "terrible", "horrible", "love", "loved", "delicious"}
DETAIL_WORDS = {"ordered", "server", "waiter", "waitress", "wait", "minutes", "table", "menu",
                "price", "portion", "seated", "reservation", "parking", "check", "appetizer",
                "dessert", "drink", "drinks", "dish", "staff", "bill", "tip", "hour", "sauce"}


def tokenize(text):
    return re.findall(r"[a-zA-Z']+", (text or "").lower())


def predict_batch(texts):
    """[(label, confidence)] for a list of texts, using your model."""
    if MODEL is None or not texts:
        return [(None, None)] * len(texts)
    probs = MODEL.predict_proba([clean_text(t) for t in texts])
    out = []
    for p in probs:
        idx = int(p.argmax())
        out.append(("positive" if idx == 1 else "negative", float(p[idx])))
    return out


def score_review(review, sentiment, confidence):
    """Return (suspicion 0-100, reasons[])."""
    text = review.get("text") or ""
    words = tokenize(text)
    n = len(words)
    rating = review.get("rating")
    score, reasons = 0, []

    # 1) model-based: stars disagree with what the text says
    if sentiment and confidence and isinstance(rating, (int, float)):
        if rating >= 4 and sentiment == "negative" and confidence >= 0.75:
            score += 35
            reasons.append(f"{rating:g}★ but the text reads negative ({confidence:.0%})")
        elif rating <= 2 and sentiment == "positive" and confidence >= 0.75:
            score += 35
            reasons.append(f"{rating:g}★ but the text reads positive ({confidence:.0%})")

    # 2) text-style signals
    if n < 12:
        score += 20
        reasons.append("Very short review")
    exclam = text.count("!")
    if exclam >= 3:
        score += 15
        reasons.append(f"{exclam} exclamation marks")
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 10 and sum(c.isupper() for c in letters) / len(letters) > 0.3:
        score += 10
        reasons.append("Lots of ALL CAPS")
    if n and sum(w in HYPE_WORDS for w in words) / n > 0.15:
        score += 15
        reasons.append("Heavy use of hype words")
    if n and not any(w in DETAIL_WORDS for w in words):
        score += 10
        reasons.append("No concrete details")
    if rating in (1, 5) and n < 20:
        score += 10
        reasons.append("Extreme rating with little explanation")

    return min(score, 100), reasons


def label_for(score):
    return "Suspicious" if score >= 50 else ("Check" if score >= 30 else "Looks genuine")


def analyze_reviews(reviews, duplicate_check=True):
    texts = [r.get("text") or "" for r in reviews]
    preds = predict_batch(texts)

    # identical text posted more than once is a classic fake-review signal
    dup_counts = Counter(clean_text(t) for t in texts if len(t) > 20) if duplicate_check else Counter()

    scored = []
    for r, (lab, conf) in zip(reviews, preds):
        s, why = score_review(r, lab, conf)
        if duplicate_check and len(r.get("text") or "") > 20 and dup_counts[clean_text(r["text"])] > 1:
            s = min(100, s + 30)
            why.append("Same text appears in another review")
        scored.append({
            "review_id": r.get("review_id"),
            "sentiment": lab,
            "confidence": round(conf, 3) if conf is not None else None,
            "suspicion": s,
            "label": label_for(s),
            "reasons": why,
            "word_count": len(tokenize(r.get("text"))),
        })

    ratings = [r.get("rating") for r in reviews if isinstance(r.get("rating"), (int, float))]
    rating_dist = {str(i): 0 for i in range(1, 6)}
    for x in ratings:
        rating_dist[str(min(5, max(1, int(round(x)))))] += 1

    by_rating = {}
    for r, s in zip(reviews, scored):
        if isinstance(r.get("rating"), (int, float)):
            by_rating.setdefault(str(int(round(r["rating"]))), []).append(s["word_count"])
    avg_words_by_rating = {k: round(sum(v) / len(v), 1) for k, v in sorted(by_rating.items())}

    # reviews per month + spike detection (mean + 2 std, at least 5 reviews)
    per_month = Counter((r.get("date") or "")[:7] for r in reviews if r.get("date"))
    per_month = dict(sorted(per_month.items()))
    spikes = []
    if len(per_month) >= 4:
        vals = list(per_month.values())
        mu, sd = statistics.mean(vals), statistics.pstdev(vals)
        spikes = [{"month": m, "count": c} for m, c in per_month.items()
                  if c >= 5 and c > mu + 2 * sd]

    sentiments = [s["sentiment"] for s in scored if s["sentiment"]]
    pos_share = round(sentiments.count("positive") / len(sentiments), 3) if sentiments else None

    words = Counter(w for t in texts for w in tokenize(t)
                    if w not in STOPWORDS and len(w) > 2)

    return {
        "model_loaded": MODEL is not None,
        "model_error": MODEL_ERROR,
        "count": len(reviews),
        "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
        "rating_distribution": rating_dist,
        "avg_words": round(sum(s["word_count"] for s in scored) / len(scored), 1) if scored else 0,
        "avg_words_by_rating": avg_words_by_rating,
        "positive_share": pos_share,
        "mismatches": sum(any("but the text reads" in x for x in s["reasons"]) for s in scored),
        "reviews_per_month": per_month,
        "spikes": spikes,
        "top_words": words.most_common(15),
        "flagged": sum(s["suspicion"] >= 50 for s in scored),
        "scores": scored,
    }

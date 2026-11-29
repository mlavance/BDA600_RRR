import re
import string
from pathlib import Path

import joblib

MODEL_PATH = Path("models") / "yelp_sentiment.joblib"
model = joblib.load(MODEL_PATH)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_sentiment(text):
    """Return (label, confidence). label is 'positive' or 'negative'."""
    proba = model.predict_proba([clean_text(text)])[0]
    idx = proba.argmax()
    label = 'positive' if idx == 1 else 'negative'
    return label, float(proba[idx])

if __name__ == "__main__":
    samples = [
        "Absolutely loved the food and the staff was amazing!",
        "Waited 45 minutes for cold food. Never coming back.",
        "It was okay, nothing special.",
    ]
    for s in samples:
        label, conf = predict_sentiment(s)
        print(f"{label:8s} ({conf:.2%})  |  {s}")
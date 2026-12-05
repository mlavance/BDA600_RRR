"""
Load the YelpChi fake-review dataset (Mukherjee et al., 2013).

Yelp reviews of Chicago restaurants and hotels, labeled by Yelp's review filter:
Y = filtered (fake), N = recommended (genuine).

Expected layout:
    data/Yelp Datasets/YelpChi/
        output_meta_yelpResData_NRYRcleaned.txt      restaurant metadata
        output_review_yelpResData_NRYRcleaned.txt    restaurant review text
        output_meta_yelpHotelData_NRYRcleaned.txt    hotel metadata
        output_review_yelpHotelData_NRYRcleaned.txt  hotel review text

Line N of a review file is the text for line N of the matching metadata file.
Metadata columns (space-separated): date, review ID, reviewer ID, product ID,
label (Y/N), three count columns, star rating.

Usage:
    from yelpchi_data import load_yelpchi
    df = load_yelpchi()                      # restaurants
    df = load_yelpchi(domain="both")         # restaurants + hotels
"""

import re
import string
from pathlib import Path

import pandas as pd

YELPCHI_DIR = Path("data") / "Yelp Datasets" / "YelpChi"

FILES = {
    "restaurants": ("output_meta_yelpResData_NRYRcleaned.txt", "output_review_yelpResData_NRYRcleaned.txt"),
    "hotels": ("output_meta_yelpHotelData_NRYRcleaned.txt", "output_review_yelpHotelData_NRYRcleaned.txt"),
}


def clean_text(text):
    """Same cleaning as predict.py and the notebooks."""
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _read_lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def load_yelpchi(folder=YELPCHI_DIR, domain="restaurants"):
    """Return a DataFrame with columns:
    date, review_id, reviewer_id, product_id, label (1 = fake), stars, domain, text, clean_text
    """
    folder = Path(folder)
    domains = ["restaurants", "hotels"] if domain == "both" else [domain]
    frames = []
    for d in domains:
        meta_file, text_file = (folder / f for f in FILES[d])
        for f in (meta_file, text_file):
            if not f.exists():
                raise FileNotFoundError(f"Can't find {f}")

        meta = [line.split() for line in _read_lines(meta_file)]
        texts = _read_lines(text_file)
        if len(meta) != len(texts):
            raise ValueError(f"{meta_file.name} has {len(meta):,} lines but "
                             f"{text_file.name} has {len(texts):,}; they must line up one-to-one.")

        frames.append(pd.DataFrame({
            "date": [m[0] for m in meta],
            "review_id": [m[1] for m in meta],
            "reviewer_id": [m[2] for m in meta],
            # read the rest from the right-hand end, in case an ID ever contains a space
            "product_id": [m[-6] for m in meta],
            "label": [int(m[-5] == "Y") for m in meta],   # 1 = fake (filtered), 0 = genuine
            "stars": [int(float(m[-1])) for m in meta],
            "domain": d,
            "text": texts,
        }))

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = load_yelpchi(domain="both")
    print(df.groupby("domain")["label"].agg(reviews="size", fake_share="mean"))
    print(df.head())

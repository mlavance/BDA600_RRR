"""
Make data/sample_reviews.csv: a FEW restaurants from the Kaggle Yelp dataset,
so the website can show examples without hosting the full 7 GB dataset.

Run once from the repo root, then commit data/sample_reviews.csv:
    python make_samples.py                       # 5 restaurants x 40 reviews
    python make_samples.py --restaurants 8 --reviews 30
    python make_samples.py --data-dir path/to/yelp-dataset

Restaurants are picked at random (fixed seed) from those with at least
--min-reviews reviews, so each sample has enough reviews to show patterns.
"""

import argparse
import csv
import json
import random
from pathlib import Path


def default_data_dir():
    try:
        from locations import path
        return Path(path).parent
    except Exception:
        return Path("data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=default_data_dir())
    ap.add_argument("--restaurants", type=int, default=5)
    ap.add_argument("--reviews", type=int, default=40, help="reviews kept per restaurant")
    ap.add_argument("--min-reviews", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data") / "sample_reviews.csv")
    args = ap.parse_args()

    biz_file = args.data_dir / "yelp_academic_dataset_business.json"
    rev_file = args.data_dir / "yelp_academic_dataset_review.json"
    for f in (biz_file, rev_file):
        if not f.exists():
            raise SystemExit(f"Can't find {f}. Use --data-dir to point at your Kaggle download folder.")

    # 1. choose a few restaurants
    candidates = []
    with open(biz_file, encoding="utf-8") as f:
        for line in f:
            b = json.loads(line)
            if "Restaurants" in (b.get("categories") or "") and (b.get("review_count") or 0) >= args.min_reviews:
                candidates.append(b)
    random.Random(args.seed).shuffle(candidates)
    chosen = {b["business_id"]: b for b in candidates[: args.restaurants]}
    print("chosen:", ", ".join(f"{b['name']} ({b['city']})" for b in chosen.values()))

    # 2. stream the review file once, reservoir-sample reviews for each restaurant
    rng = random.Random(args.seed)
    seen = {bid: 0 for bid in chosen}
    picked = {bid: [] for bid in chosen}
    with open(rev_file, encoding="utf-8") as f:
        for line in f:
            if '"business_id"' not in line:
                continue
            r = json.loads(line)
            bid = r["business_id"]
            if bid not in chosen:
                continue
            seen[bid] += 1
            if len(picked[bid]) < args.reviews:
                picked[bid].append(r)
            else:
                j = rng.randrange(seen[bid])
                if j < args.reviews:
                    picked[bid][j] = r

    # 3. write a small CSV (no user ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["business_name", "city", "state", "business_stars", "review_id", "stars", "date", "text"]
    n = 0
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for bid, reviews in picked.items():
            b = chosen[bid]
            for r in sorted(reviews, key=lambda x: x.get("date", "")):
                w.writerow({"business_name": b["name"], "city": b.get("city"), "state": b.get("state"),
                            "business_stars": b.get("stars"), "review_id": r["review_id"],
                            "stars": r.get("stars"), "date": (r.get("date") or "")[:10], "text": r.get("text")})
                n += 1
    print(f"wrote {n} reviews -> {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

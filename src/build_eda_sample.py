"""Build data/eda_sample.parquet without Spark or Java.

Streams the compressed raw file once, applies the preprocessing cleaning rules
(notebooks/01_preprocessing.ipynb) and keeps a ~150k-row random sample with the
same 19 columns. Needs about 2 GB of disk and little memory.

Rows are chosen by hashing (user_id, asin, timestamp), so the sample is the same
on every machine and all copies of a duplicated review land in it together, which
makes de-duplicating the sample equivalent to de-duplicating the full data first.
The rows differ from the sample drawn with Spark's sampleBy; both are
~0.93% random samples of the same cleaned population.

Usage (from the repo root):  python src/build_eda_sample.py [--force]
"""
import gzip
import json
import re
import sys
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from orjson import loads
except ImportError:
    from json import loads

ROOT = Path(__file__).resolve().parents[1]
GZ = ROOT / "data" / "Toys_and_Games.jsonl.gz"
OUT = ROOT / "data" / "eda_sample.parquet"
SUMMARY = json.loads((ROOT / "results" / "data_summary.json").read_text(encoding="utf-8"))
SEED = 42
HASH_SPACE = 2**32
TARGET_ROWS = 150_000
CUTOFF = int(HASH_SPACE * TARGET_ROWS / SUMMARY["cleaned_rows"])

ENTITIES = [("&nbsp;", " "), ("&amp;", "&"), ("&quot;", '"'), ("&#34;", '"'),
            ("&#39;", "'"), ("&apos;", "'"), ("&lt;", "<"), ("&gt;", ">")]
# re.ASCII matches Java's default \s and \S, which Spark uses.
STAR_TITLE = re.compile(r"^\s*(?:one|two|three|four|five|[1-5])\s*stars?[.!\s]*$", re.I | re.ASCII)
TAG = re.compile(r"<[^>]+>")
URL = re.compile(r"https?://\S+|www\.\S+", re.ASCII)
SPACE = re.compile(r"\s+", re.ASCII)
NON_ALNUM = re.compile(r"[^a-z0-9\s]", re.ASCII)


def clean_text(title, text):
    """Return (raw_text, review_text), mirroring build_text_columns in 01_preprocessing.ipynb."""
    t_str = (title or "").strip(" ")
    if STAR_TITLE.match(t_str):
        t_str = ""
    raw = f"{t_str} {(text or '').strip(' ')}"
    raw = URL.sub(" ", TAG.sub(" ", raw))
    for entity, repl in ENTITIES:
        raw = raw.replace(entity, repl)
    raw = re.sub("[\u2018\u2019\u02bc]", "'", raw)
    raw = re.sub("[\u201c\u201d]", '"', raw)
    raw = SPACE.sub(" ", raw).strip(" ")
    norm = NON_ALNUM.sub(" ", raw.lower().replace("'", ""))
    return raw, SPACE.sub(" ", norm).strip(" ")


def download():
    expected = int(urllib.request.urlopen(
        urllib.request.Request(SUMMARY["primary_url"], method="HEAD")).headers["Content-Length"])
    if GZ.exists() and GZ.stat().st_size == expected:
        return
    GZ.parent.mkdir(exist_ok=True)
    print(f"Downloading {expected / 2**30:.2f} GiB to {GZ} ...")
    urllib.request.urlretrieve(SUMMARY["primary_url"], GZ)


def main():
    if OUT.exists() and "--force" not in sys.argv:
        print(f"{OUT} already exists; use --force to rebuild it.")
        return
    download()
    start, rows, raw_rows = time.time(), {}, 0
    ratings = dict.fromkeys((1.0, 2.0, 3.0, 4.0, 5.0), 0)
    with gzip.open(GZ, "rb") as fh:
        for line in fh:
            r = loads(line)
            raw_rows += 1
            ratings[r["rating"]] += 1
            key = (r["user_id"], r["asin"], r["timestamp"])
            if zlib.crc32(f"{SEED}|{key[0]}|{key[1]}|{key[2]}".encode()) >= CUTOFF or key in rows:
                continue
            raw, norm = clean_text(r["title"], r["text"])
            if norm:
                rows[key] = (*key, r["parent_asin"], r["rating"], raw, norm, r["helpful_vote"],
                             r["verified_purchase"], len(r["images"] or []))

    # The whole raw file was read, so its counts must equal the ones recorded in data_summary.json.
    quality = SUMMARY["raw_quality"]
    assert raw_rows == quality["raw_rows"], (raw_rows, quality["raw_rows"])
    for star, n in ratings.items():
        assert n == quality[f"raw_rating_{int(star)}"], (star, n)

    df = pd.DataFrame(rows.values(), columns=[
        "user_id", "asin", "timestamp", "parent_asin", "rating", "raw_text", "review_text",
        "helpful_vote", "verified_purchase", "num_images"])
    df["helpful_vote"] = df["helpful_vote"].clip(lower=0)
    df["sentiment_label"] = np.select([df["rating"] <= 2, df["rating"] == 3], [0, 1], 2)
    df["review_timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["review_year"] = df["review_timestamp"].dt.year
    df["review_month"] = df["review_timestamp"].dt.month
    df["char_len"] = df["review_text"].str.len()
    df["word_count"] = df["review_text"].str.count(" ") + 1
    df["word_count_log"] = np.log1p(df["word_count"])
    df["helpful_vote_log"] = np.log1p(df["helpful_vote"])
    df["has_images"] = df["num_images"] > 0
    df[[c["name"] for c in SUMMARY["final_schema"]]].to_parquet(OUT, index=False)
    print(f"Read {raw_rows:,} raw rows (counts match data_summary.json); "
          f"wrote {len(df):,} rows to {OUT} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()

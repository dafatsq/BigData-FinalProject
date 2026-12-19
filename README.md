# Big Data & AI — Final Project (*Tugas Besar*)

**Customer Sentiment Analysis on Amazon Reviews 2023 (`Toys_and_Games`) using Apache Spark (PySpark)**

- **Course:** Artificial Intelligence dan Big Data
- **Topic:** Penerapan AI untuk Big Data (Case Study #1 — *Analisis Sentimen Pelanggan*)

### Team Members
| Name | NIM |
| :--- | :--- |
| **Maliki Kadafa Tsaqif** | `103012340185` |
| **Muhammad Zayyad Azizan** | `103012340211` |
| **Farrel Immanuel Pasaribu** | `103012340215` |

---

## Dataset & Problem Setup

- **Source:** [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (McAuley Lab, UCSD) — category `Toys_and_Games` (no API key or login required).
  - Compressed `.jsonl.gz` (primary, decompressed with `gunzip` before Spark): **1.82 GiB (1.95 GB)** — https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Toys_and_Games.jsonl.gz
  - Uncompressed JSONL (fallback, directly splittable in Spark): **6.81 GiB (7.32 GB)** — https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Toys_and_Games.jsonl
- **Target (`sentiment_label`, derived from `rating`):**
  - `1.0–2.0` → `0` (Negative)
  - `3.0` → `1` (Neutral)
  - `4.0–5.0` → `2` (Positive)
  - **Leakage controls:** `rating` is retained in exported Parquet files for exploratory analysis only and **excluded** from all model features during training and evaluation. Auto-default rating-only titles (`"Five Stars"`, `"One Star"`, etc., present in `11.7%` of raw reviews) are stripped before combining `title` and `text`.
- **Evaluation Metrics:** **Macro F1-Score** (primary), Weighted F1-Score, Accuracy, Per-class Precision / Recall / F1, and 3×3 Confusion Matrix.

### Verified Dataset Summary (`PySpark 4.3.0`, see `results/data_summary.json`)
- **Raw JSONL (`Toys_and_Games.jsonl`):** `6.81 GiB` (`7,316,094,780 bytes`) · **16,260,406** rows · **10** columns
- **Star-title leakage removal:** **1,896,699** (`11.66%`) rating-only titles blanked before joining `title` and `text` (peaking at `39.33%` in 2015; genuine review-body mentions preserved)
- **Removed:** **16,709** empty/punctuation-only reviews (`1,616` empty raw text including `1,613` empty-body star-title reviews + `15,093` empty after normalization) + **173,899** exact `(user_id, asin, timestamp)` duplicates (**190,608** total removed; `3` negative `helpful_vote` values clamped to `0`)
- **Cleaned total:** **16,069,798** rows (**98.83%** retained) · **19** columns · UTC date range `1998-10-18` to `2023-09-13`
- **Verified disjoint splits (`xxhash64`, `seed=42`, zero key overlap):**
  - `data/train.parquet`: **11,248,351** rows (`70.00%`, `3.14 GiB` / `3,215.7 MiB`) — Neg `14.74%` / Neu `6.79%` / Pos `78.47%`
  - `data/val.parquet`: **2,408,765** rows (`14.99%`, `689.2 MiB`) — Neg `14.75%` / Neu `6.79%` / Pos `78.46%`
  - `data/test.parquet`: **2,412,682** rows (`15.01%`, `690.6 MiB`) — Neg `14.73%` / Neu `6.80%` / Pos `78.47%`
  - `data/eda_sample.parquet` *(EDA only)*: **150,192** rows (`43.2 MiB`, proportional stratified sample)

---

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── Final Project.pdf
├── notebooks/
│   ├── 01_preprocessing.ipynb        # Data ingestion, cleaning, leakage removal, and splitting
│   ├── 02_modeling.ipynb             # Modeling, hyperparameter tuning, and evaluation
│   └── 03_eda_visualization.ipynb    # EDA, charts, and interpretation
├── src/                              # Spark helpers (Windows support) and standalone EDA sample builder
├── results/                          # Tracked small summary JSON/CSV/MD outputs
├── figures/                          # Tracked visualization outputs (14 PNG charts)
└── data/                             # Gitignored local raw JSONL, Parquet splits, and checkpoints
```

---

## How to Run

### Prerequisites
- **Local (recommended if ≥16 GB RAM & ≥15 GB free disk):** Python `3.11–3.14`, Java 17+, `curl`, and `gunzip`. Create a virtual environment in the repo root:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install pyspark ipykernel nbclient nbformat
  ```
- **Google Colab alternative (preprocessing):** Upload or open `notebooks/01_preprocessing.ipynb` with **Runtime → Change runtime type → Python 3, Hardware accelerator: `CPU`**.

### Data Ingestion & Preprocessing (`notebooks/01_preprocessing.ipynb`)
1. **Local:** Run via VS Code / JupyterLab using the `.venv` kernel, or from the repo root:
   ```bash
   .venv/bin/jupyter execute --inplace --timeout=-1 notebooks/01_preprocessing.ipynb
   ```
   *(Or on Colab: upload `notebooks/01_preprocessing.ipynb` and click **Runtime → Run all**; set `COPY_TO_DRIVE = True` in Section 0 to copy only the compact Parquet splits and `results/` to Google Drive.)*
2. The notebook automatically:
   - Installs `pyspark` if not already present and configures `SparkSession` (`local[*]`, `12g` driver RAM on ≥20 GB machines / `8g` otherwise, `UTC` timezone).
   - Downloads `Toys_and_Games.jsonl.gz` (1.82 GiB) from UCSD with resumable HTTP/1.1 retries and `gzip -t` verification, then decompresses it into `data/Toys_and_Games.jsonl` (6.81 GiB), falling back to Hugging Face's uncompressed JSONL if needed (skips download if already present).
   - Loads with an explicit `StructType` and runs a single-pass data-quality check.
   - Strips rating-only auto-default star-count titles (`"Five Stars"`, `"One Star"`, etc.) before concatenating `title` and `text`, drops empty/punctuation-only rows, builds `raw_text` (cased, HTML-stripped, for Transformer/DL models) and `review_text` (lowercased, normalized, for TF-IDF/MLlib), deduplicates on `(user_id, asin, timestamp)`, engineers temporal/behavior features (`review_year`, `review_month`, `char_len`, `word_count`, `word_count_log`, `helpful_vote_log`, `num_images`, `has_images`), and creates `sentiment_label`.
   - Writes disjoint, deterministic `70% / 15% / 15%` splits (`xxhash64`, `seed=42`) to `data/train.parquet`, `data/val.parquet`, and `data/test.parquet`, plus a proportional ~150k-row `data/eda_sample.parquet` (EDA only).
   - Exports small tracked summaries to `results/`:
     - `results/data_summary.json`
     - `results/eda_rating_sentiment_counts.csv`
     - `results/eda_monthly_sentiment.csv`
     - `results/eda_behavior_summary.csv`
     - `results/eda_star_title_by_year.csv`
3. **Reusing the Parquet splits:** Downstream modeling and visualization notebooks read directly from `data/*.parquet` (`~4.54 GiB` total). Re-running `notebooks/01_preprocessing.ipynb` reproduces the exact same splits (`seed=42`; ~6 min on an Apple M4 10-core / 24 GB machine once the file is downloaded). *(Set `DELETE_RAW_AFTER_EXPORT = True` in Section 0 if you want to remove the 6.81 GiB raw JSONL after Parquet export.)*

### AI Modeling & Evaluation (`notebooks/02_modeling.ipynb`)

**Best model: DistilBERT**, leak-free Macro F1 **`0.756`** (Weighted F1 `0.913`, Accuracy `0.908`) on the fixed 50,000-review test subset — ahead of Tuned Logistic Regression (`0.722`), Baseline Logistic Regression (`0.697`), Multinomial Naive Bayes (`0.690`), and Complement Naive Bayes (`0.689`). Full comparison, tuning grid, algorithm rationale, and limitations: [`results/model_notes.md`](results/model_notes.md).

**Requirements:** the preprocessed splits in `data/`, ~24 GB RAM (the Spark driver uses up to 11 GB), ~30 GB free disk, and an **NVIDIA CUDA GPU** or **Apple Silicon GPU (MPS)** for DistilBERT (`bfloat16` mixed precision on MPS; `float16` on CUDA). A full end-to-end run takes ~4–5 hours (verified in 4h 44m on Apple M4 / 24 GB unified memory and ~4h on an RTX 2050 laptop).

```bash
pip install pyspark pandas pyarrow numpy scikit-learn ipykernel nbclient nbformat transformers==5.27.1 accelerate
# Apple Silicon (macOS MPS) or CPU:
pip install torch
# Or NVIDIA CUDA (Windows/Linux):
# pip install torch --index-url https://download.pytorch.org/whl/cu126
jupyter execute --inplace --timeout=-1 notebooks/02_modeling.ipynb
```

Google Colab has not been tested for modeling, as a free runtime has less RAM than the notebook's Spark settings assume.

- After an interrupted run, set `REUSE=1` to reuse finished grid points and saved MLlib models.
- `SMOKE=1` runs everything on a tiny fraction for debugging; its outputs go to `data/`, not `results/`.

**Outputs in `results/`:** `metrics_summary.csv`, `pre_fix_metrics_summary.csv`, `per_class_metrics.csv`, `confusion_matrix.csv`, `tuning_results.csv`, `predictions_sample.csv`, `model_notes.md`.

**Windows note:** `notebooks/01_preprocessing.ipynb`'s Spark Parquet writes require Hadoop native binaries on Windows. To rebuild the splits without them, place `Toys_and_Games.jsonl` in `data/` and run `python src/regenerate_splits.py` — it applies the exact cleaning logic from `notebooks/01_preprocessing.ipynb` and checks split counts against `results/data_summary.json`.

### EDA, Visualizations & Interpretation (`notebooks/03_eda_visualization.ipynb`)

Creates the 14 charts in `figures/`. The written conclusions and recommendations are in [`results/insights.md`](results/insights.md).

**Requirements:** Python 3.11+ and the tracked files in `results/`. Spark, Java, and a GPU are not needed.

```bash
pip install pandas pyarrow numpy matplotlib scikit-learn orjson ipykernel nbclient nbformat
jupyter execute --inplace --timeout=-1 notebooks/03_eda_visualization.ipynb
```

- The notebook reads `data/eda_sample.parquet` (`150,192` rows, generated by `notebooks/01_preprocessing.ipynb`). The committed charts were generated directly from that sample.
- If `data/eda_sample.parquet` is absent, the notebook automatically runs `src/build_eda_sample.py`, which downloads the 1.82 GiB compressed dataset (needs ~2 GB free disk) and builds a ~150k cleaned sample with the same star-title stripping rules in a few minutes without Spark.

**Outputs:** `figures/*.png` (14 charts), plus `eda_top_terms.csv`, `error_examples.csv`, and `star_title_check.csv` in `results/`.

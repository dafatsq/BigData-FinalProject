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
  - **Leakage rule:** `rating` is retained in exported Parquet files for exploratory analysis only and **must be excluded** from all model features during training and evaluation.
- **Evaluation Metrics:** **Macro F1-Score** (primary), Weighted F1-Score, Accuracy, Per-class Precision / Recall / F1, and 3×3 Confusion Matrix.

### Verified Dataset Summary (`PySpark 4.3.0`, see `results/data_summary.json`)
- **Raw JSONL (`Toys_and_Games.jsonl`):** `6.81 GiB` (`7,316,094,780 bytes`) · **16,260,406** rows · **10** columns
- **Removed:** **10,215** empty/punctuation-only reviews (`3` empty raw text + `10,212` empty after normalization) + **173,981** exact `(user_id, asin, timestamp)` duplicates (**184,196** total removed; `3` negative `helpful_vote` values clamped to `0`)
- **Cleaned total:** **16,076,210** rows (**98.87%** retained) · **19** columns · UTC date range `1998-10-18` to `2023-09-13`
- **Verified disjoint splits (`xxhash64`, `seed=42`, zero key overlap):**
  - `data/train.parquet`: **11,252,826** rows (`70.00%`, `3.15 GiB` / `3,226.3 MiB`) — Neg `14.73%` / Neu `6.79%` / Pos `78.48%`
  - `data/val.parquet`: **2,409,744** rows (`14.99%`, `691.5 MiB`) — Neg `14.74%` / Neu `6.79%` / Pos `78.47%`
  - `data/test.parquet`: **2,413,640** rows (`15.01%`, `692.9 MiB`) — Neg `14.72%` / Neu `6.80%` / Pos `78.47%`
  - `data/eda_sample.parquet` *(EDA only)*: **150,227** rows (`43.4 MiB`, proportional stratified sample)

---

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── Final Project.pdf
├── notebooks/
│   ├── 01_preprocessing.ipynb        # Data ingestion, cleaning, and splitting
│   ├── 02_modeling.ipynb             # Modeling, tuning, and evaluation
│   └── 03_eda_visualization.ipynb    # EDA, charts, and interpretation
├── src/                              # Spark helpers (Windows support) and EDA sample builder
├── results/                          # Tracked small summary JSON/CSV outputs
├── figures/                          # Tracked visualization outputs
└── data/                             # Gitignored local raw JSONL & Parquet splits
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
- **Google Colab alternative:** Upload or open the notebook with **Runtime → Change runtime type → Python 3, Hardware accelerator: `CPU`** (no GPU needed for preprocessing).

### Data Ingestion & Preprocessing (`notebooks/01_preprocessing.ipynb`)
1. **Local:** Run via VS Code / JupyterLab using the `.venv` kernel, or from the repo root:
   ```bash
   .venv/bin/jupyter execute --inplace --timeout=-1 notebooks/01_preprocessing.ipynb
   ```
   *(Or on Colab: upload `notebooks/01_preprocessing.ipynb` and click **Runtime → Run all**; set `COPY_TO_DRIVE = True` in Section 0 to copy only the compact Parquet splits and `results/` to Google Drive.)*
2. The notebook automatically:
   - Installs `pyspark` if not already present and configures `SparkSession` (`local[*]`, `12g` driver RAM on ≥20 GB machines / `8g` otherwise, `UTC` timezone).
   - Downloads `Toys_and_Games.jsonl.gz` (1.82 GiB) from UCSD and decompresses it with `gunzip` into `data/Toys_and_Games.jsonl` (6.81 GiB), falling back to Hugging Face's uncompressed JSONL if needed (skips download if already present).
   - Loads with an explicit `StructType` and runs a single-pass data-quality check.
   - Cleans invalid/empty rows, builds `raw_text` (cased, HTML-stripped, for Transformer/DL models) and `review_text` (lowercased, normalized, for TF-IDF/MLlib), deduplicates on `(user_id, asin, timestamp)`, engineers temporal/behavior features (`review_year`, `review_month`, `char_len`, `word_count`, `word_count_log`, `helpful_vote_log`, `num_images`, `has_images`), and creates `sentiment_label`.
   - Writes disjoint, deterministic `70% / 15% / 15%` splits (`xxhash64`, `seed=42`) to `data/train.parquet`, `data/val.parquet`, and `data/test.parquet`, plus a proportional ~150k-row `data/eda_sample.parquet` (EDA only).
   - Exports small tracked summaries to `results/`:
     - `results/data_summary.json`
     - `results/eda_rating_sentiment_counts.csv`
     - `results/eda_monthly_sentiment.csv`
     - `results/eda_behavior_summary.csv`
3. Commit and push the executed notebook and `results/` files (`.venv/` and `data/` are gitignored). *(Set `DELETE_RAW_AFTER_EXPORT = True` in Section 0 if you want to delete the 6.81 GiB raw JSONL after Parquet export.)*
4. **Reusing the Parquet splits:** Downstream modeling and visualization notebooks read directly from `data/*.parquet` (`~4.54 GiB` total). Re-running `notebooks/01_preprocessing.ipynb` reproduces the exact same splits (`seed=42`; ~9 min on a 10-core/24 GB machine once the file is downloaded).

### AI Modeling & Evaluation (`notebooks/02_modeling.ipynb`)

**Best model: DistilBERT**, Macro F1 `0.781` on a fixed 50,000-review test subset (tuned Logistic Regression
`0.756`, baseline `0.735`). Full comparison, algorithm rationale and limitations: [`results/model_notes.md`](results/model_notes.md).

**Requirements:** the Step 1 splits in `data/`, about 24 GB RAM (the Spark driver takes 11 GB), about 30 GB free
disk, and an NVIDIA GPU for DistilBERT (tested on an RTX 2050, 4 GB; without a GPU that part is impractically slow).
A full run takes roughly 4 hours on a 12-thread laptop.

```bash
pip install pyspark==4.1.1 pandas pyarrow numpy scikit-learn ipykernel nbclient nbformat transformers==5.27.1 accelerate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA build; check torch.cuda.is_available()
jupyter execute --inplace --timeout=-1 notebooks/02_modeling.ipynb
```

If `torch.cuda.is_available()` is `False`, add `--force-reinstall --no-deps` to the second command.
Google Colab has not been tested. A free runtime has less RAM than the notebook's Spark settings assume.

- After an interrupted run, set the environment variable `REUSE=1` to reuse finished grid points and final MLlib models.
- `SMOKE=1` runs everything on a tiny fraction for debugging; its outputs go to `data/`, not `results/`.

**Outputs in `results/`:** `metrics_summary.csv`, `per_class_metrics.csv`, `confusion_matrix.csv`,
`tuning_results.csv`, `predictions_sample.csv`, `model_notes.md`.

**Windows note:** the Step 1 notebook's Spark writes need Hadoop native binaries on Windows. To rebuild the
splits without them, put `Toys_and_Games.jsonl` in `data/` and run `python src/regenerate_splits.py`. It runs
Step 1's own cleaning code and checks the class counts against `results/data_summary.json`.

### EDA, Visualizations & Interpretation (`notebooks/03_eda_visualization.ipynb`)

Creates the 14 charts in `figures/`. The written conclusions are in [`results/insights.md`](results/insights.md).

**Requirements:** Python 3.11+ and the tracked files in `results/`. Spark, Java and a GPU are not needed.

```bash
pip install pandas pyarrow numpy matplotlib scikit-learn orjson ipykernel nbclient nbformat
jupyter execute --inplace --timeout=-1 notebooks/03_eda_visualization.ipynb
```

- The notebook reads `data/eda_sample.parquet`. If it is missing, the notebook runs `src/build_eda_sample.py`, which
  downloads the 1.82 GiB compressed dataset (needs about 2 GB of free disk) and builds the sample in a few minutes
  after the download.
- That script draws a different random ~150k reviews than Step 1 does, from the same cleaned population. With
  Step 1's own sample, charts 6, 7, 8, 9 and 14 will show slightly different numbers. The committed charts use the script's
  sample.

**Outputs:** `figures/*.png`, plus `eda_top_terms.csv`, `error_examples.csv` and `star_title_check.csv` in `results/`.

# Big Data & AI — Final Project (*Tugas Besar*)

**Customer Sentiment Analysis on Amazon Reviews 2023 (`Toys_and_Games`) using Apache Spark (PySpark)**

- **Course:** Artificial Intelligence dan Big Data
- **Topic:** Penerapan AI untuk Big Data (Case Study #1 — *Analisis Sentimen Pelanggan*)

### Team Members
| Name | NIM | Sequential Step |
| :--- | :--- | :--- |
| **Maliki Kadafa Tsaqif** | `103012340185` | Step 1 — Data Ingestion, Big Data Setup & Preprocessing |
| **Muhammad Zayyad Azizan** | `103012340211` | Step 2 — AI Modeling, Hyperparameter Tuning & Evaluation |
| **Farrel Immanuel Pasaribu** | `103012340215` | Step 3 — Full EDA, Visualizations & Interpretation |

---

## Dataset & Problem Setup

- **Source:** [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (McAuley Lab, UCSD) — category `Toys_and_Games` (no API key or login required).
  - Compressed `.jsonl.gz` (primary, decompressed with `gunzip` before Spark): **1.82 GiB (1.95 GB)** — https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Toys_and_Games.jsonl.gz
  - Uncompressed JSONL (fallback, directly splittable in Spark): **6.81 GiB (7.32 GB)** — https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Toys_and_Games.jsonl
- **Target (`sentiment_label`, derived from `rating`):**
  - `1.0–2.0` → `0` (Negative)
  - `3.0` → `1` (Neutral)
  - `4.0–5.0` → `2` (Positive)
  - **Leakage rule:** `rating` is retained in exported Parquet files for Step 3 EDA only and **must be excluded** from all model features in Step 2.
- **Evaluation Metrics:** **Macro F1-Score** (primary), Weighted F1-Score, Accuracy, Per-class Precision / Recall / F1, and 3×3 Confusion Matrix.

### Verified Step 1 Dataset Summary (`PySpark 4.3.0`, see `results/data_summary.json`)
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
│   └── 01_preprocessing.ipynb        # Step 1 (Maliki) — ingestion, cleaning, splitting
├── results/                          # Tracked small summary JSON/CSV outputs
├── figures/                          # Tracked visualization outputs (Step 3)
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
- **Google Colab alternative:** Upload or open the notebook with **Runtime → Change runtime type → Python 3, Hardware accelerator: `CPU`** (no GPU needed for Step 1).

### Step 1 — Data Ingestion & Preprocessing (`notebooks/01_preprocessing.ipynb`)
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
4. **For Step 2 (Azizan):** Either re-run `notebooks/01_preprocessing.ipynb` (fully deterministic with `seed=42`; ~9 min on a 10-core/24 GB machine once the file is downloaded) or download the shared `data/*.parquet` folder (`~4.54 GiB` total) from Google Drive if provided by Maliki.

### Step 2 — AI Modeling & Evaluation
*(To be documented by Azizan upon completing `notebooks/02_modeling.ipynb`.)*

### Step 3 — EDA, Visualizations & Interpretation
*(To be documented by Farrel upon completing `notebooks/03_eda_visualization.ipynb`.)*

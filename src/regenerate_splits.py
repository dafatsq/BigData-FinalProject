"""Regenerate data/*.parquet on Windows by running notebooks/01_preprocessing.ipynb.

Only Spark's Parquet writes and directory reads are swapped for `spark_env` helpers; cleaning and
splitting logic are untouched. Tracked files in results/ are not overwritten.
Run from the repo root:  python src/regenerate_splits.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spark_env  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PATCHES = {
    'df_clean.coalesce(16).write.mode("overwrite").partitionBy("split").parquet(str(SPLITS_TMP))':
        'shutil.rmtree(SPLITS_TMP, ignore_errors=True); spark_env.write_parquet(df_clean.coalesce(16), SPLITS_TMP, "split")',
    'df_eda_sample.coalesce(2).write.mode("overwrite").parquet(str(EDA_SAMPLE_PATH))':
        'shutil.rmtree(EDA_SAMPLE_PATH, ignore_errors=True); spark_env.write_parquet(df_eda_sample.coalesce(2), EDA_SAMPLE_PATH)',
    'spark.read.parquet(str(TRAIN_PATH))': 'spark_env.read_parquet(spark, TRAIN_PATH)',
    'spark.read.parquet(str(VAL_PATH))': 'spark_env.read_parquet(spark, VAL_PATH)',
    'spark.read.parquet(str(TEST_PATH))': 'spark_env.read_parquet(spark, TEST_PATH)',
    'spark.read.parquet(str(EDA_SAMPLE_PATH))': 'spark_env.read_parquet(spark, EDA_SAMPLE_PATH)',
    # Fewer parallel tasks, and retry a task whose Python worker drops (seen on Windows).
    '.master("local[*]")': '.master("local[6,4]")',
    'RESULTS_DIR = PROJECT_ROOT / "results"':
        'RESULTS_DIR = PROJECT_ROOT / "data" / "preprocessing_results"',
}

spark_env.configure()
cells = json.loads((ROOT / "notebooks" / "01_preprocessing.ipynb").read_text(encoding="utf-8"))["cells"]
namespace = {"__name__": "__main__", "spark_env": spark_env, "shutil": shutil,
             "display": print}
applied = set()
for index, cell in enumerate(cells):
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    for old, new in PATCHES.items():
        if old in source:
            source = source.replace(old, new)
            applied.add(old)
    print(f"--- cell {index}", flush=True)
    exec(compile(source, f"preprocessing_cell_{index}", "exec"), namespace)
    sys.stdout.flush()
assert len(applied) == len(PATCHES), "01_preprocessing.ipynb changed; update PATCHES."

tracked = json.loads((ROOT / "results" / "data_summary.json").read_text(encoding="utf-8"))
fresh = json.loads((ROOT / "data" / "preprocessing_results" / "data_summary.json").read_text(encoding="utf-8"))
for split in ("train", "val", "test"):
    expected, got = tracked["splits"][split], fresh["splits"][split]
    assert expected["class_counts"] == got["class_counts"], (split, expected, got)
    print(f"{split}: {got['rows']:,} rows, class counts match results/data_summary.json")

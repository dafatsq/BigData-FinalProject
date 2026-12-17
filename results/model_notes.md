# Step 2 — Model notes

Code and outputs: [`notebooks/02_modeling.ipynb`](../notebooks/02_modeling.ipynb).

## Results

Macro F1 is the primary metric. The **50k subset** is the same fixed set of test reviews for every model, so
it is the fair comparison with DistilBERT. **Full test** is all 2,413,640 test reviews.

| Model | Training rows | Macro F1 (50k subset) | Weighted F1 | Accuracy | Macro F1 (full test) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **DistilBERT** | 200,000 | **0.781** | 0.923 | 0.920 | not run |
| Tuned Logistic Regression | 11,252,826 | 0.756 | 0.911 | 0.911 | 0.751 |
| Baseline Logistic Regression | 11,252,826 | 0.735 | 0.906 | 0.914 | 0.732 |
| Complement Naive Bayes | 11,252,826 | 0.716 | 0.889 | 0.888 | 0.711 |
| Multinomial Naive Bayes | 11,252,826 | 0.708 | 0.873 | 0.851 | 0.706 |
| Always predict "Positive" | — | 0.293 | 0.690 | 0.785 | 0.293 |

Per-class F1 on the 50k subset:

| Model | Negative | Neutral | Positive |
| :--- | ---: | ---: | ---: |
| DistilBERT | 0.854 | 0.518 | 0.971 |
| Tuned LR | 0.830 | 0.476 | 0.963 |
| Baseline LR | 0.830 | 0.411 | 0.964 |

- **Winner: DistilBERT**, although it saw under 2% of the training rows. Its gain over Tuned LR is mostly on
  Neutral reviews.
- **Neutral is the hard class** for every model. DistilBERT recognises 56% of true 3-star reviews.
- **Accuracy misleads here.** Always answering "Positive" already scores 0.785. The baseline LR has slightly
  *higher* accuracy than the tuned LR but clearly lower Neutral F1.

## Features (MLlib models)

`review_text` → whitespace tokens → stop-word removal → unigrams + bigrams → `HashingTF` (2^18 buckets) →
`IDF`. Negation words (*not*, *no*, *never*, contractions ending in *n't*) are kept, because Spark's default
list would remove them and flip the meaning of phrases such as "not good". The tuned LR and Naive Bayes
models also get `word_count_log`, `helpful_vote_log`, `num_images`, `has_images` and `verified_purchase`.

## Why these algorithms

| Algorithm | Why | Trade-off |
| :--- | :--- | :--- |
| Baseline: multinomial Logistic Regression | Standard, strong linear model for sparse text; a reference with no imbalance handling | Favours the majority class; weak on Neutral |
| Tuned Logistic Regression | Class weights counter the 15 / 7 / 78 imbalance; L2 regularisation controls a 262k-feature model | Slow: each full fit takes many passes over 11M rows; word order beyond bigrams is lost |
| Multinomial / Complement Naive Bayes | Single-pass training, seconds per setting; Complement NB is designed for imbalanced text | Assumes features are independent; lower scores here |
| DistilBERT (transfer learning) | Reads words in context, so it handles negation and mixed opinions better; pretrained, so 200k rows suffice | Needs a GPU; reads at most 128 tokens; does not scale to all 11M rows on this hardware |

## Tuning (selected by validation Macro F1)

MLlib grids were fitted on about 10% of `train` (~1.13M rows) and scored on 20% of `val` (~483k rows). The
selected settings were then refitted on all of `train`. All scores are in `tuning_results.csv`.

| Model | Searched | Selected |
| :--- | :--- | :--- |
| Logistic Regression | `regParam` 0.001, 0.01, 0.1 × class-weight power 0, 0.5, 1 | 0.1, 0.5 |
| Multinomial NB | smoothing 0.1, 1, 5 × weight power 0, 0.5 | 5, 0 |
| Complement NB | smoothing 0.1, 1, 5 × weight power 0, 0.5 | 5, 0.5 |
| DistilBERT | 4 combinations of learning rate and weight power on 30k rows, 1 epoch | lr 5e-5, power 0.5, 2 epochs on 200k |

Class-weight power 0 means unweighted, 1 means fully inverse-frequency, 0.5 is the square root.

## Leakage controls

- `rating` is never loaded into the modeling notebook.
- The text pipeline and IDF are fitted on training rows only.
- Settings were chosen on `val`; `test` was used only for the final scores.

## Limitations

- **The label is a proxy.** Stars do not always match the text. Among confidently wrong predictions there are
  sarcastic reviews, and reviews whose wording is clearly positive despite a low or middle rating.
- **Several best values sit at the edge of their grid** (`regParam` 0.1, smoothing 5, learning rate 5e-5), so
  a wider search might improve them.
- **Grids used a 10% sample.** The best `regParam` on the full data may differ.
- **The tuned LR changes three things at once** versus the baseline (class weights, regularisation, metadata),
  so the gain cannot be attributed to any one of them. The baseline's `regParam` was fixed at 0.01, not tuned.
- **`helpful_vote` accumulates after a review is posted**, so it would not be available when scoring a
  brand-new review.
- **The saved tuning scores came from a slightly different 10% sample** than a fresh run would draw: the run
  was resumed after an out-of-memory fix that changed Spark's partitioning.

## For Step 3 (plotting)

- `metrics_summary.csv`, `per_class_metrics.csv`: filter on `split == "test_subset"` to compare all models.
- `confusion_matrix.csv`: long format, one row per model, split, true label and predicted label.
- `predictions_sample.csv`: 3,000 random test reviews (`sample_type == "random"`) plus 450 confident
  DistilBERT errors (`"confident_error"`). **Use only the random rows for rates or proportions.**
- Ideas: Neutral confused with both neighbours; confident errors caused by sarcasm or rating/text mismatch.

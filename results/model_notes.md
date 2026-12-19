# Model Notes

Code and outputs: [`notebooks/02_modeling.ipynb`](../notebooks/02_modeling.ipynb).

## Results

Macro F1 is the primary metric. All scores below are from the leak-free pipeline (after stripping `1,896,699`
auto-default star-count titles in preprocessing and retraining every model from scratch). The **50k subset** is
the same fixed set of test reviews for every model, so it is the fair comparison with DistilBERT. **Full test**
is all 2,412,682 test reviews.

| Model | Training rows | Macro F1 (50k subset) | Weighted F1 | Accuracy | Macro F1 (full test) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **DistilBERT** | 200,000 | **0.756** | **0.913** | **0.908** | not run |
| Tuned Logistic Regression | 11,248,351 | 0.722 | 0.887 | 0.871 | 0.719 |
| Baseline Logistic Regression | 11,248,351 | 0.697 | 0.893 | 0.904 | 0.695 |
| Multinomial Naive Bayes | 11,248,351 | 0.690 | 0.864 | 0.841 | 0.689 |
| Complement Naive Bayes | 11,248,351 | 0.689 | 0.879 | 0.877 | 0.684 |
| Always predict "Positive" | — | 0.293 | 0.690 | 0.785 | 0.293 |

Per-class F1 on the 50k subset:

| Model | Negative | Neutral | Positive |
| :--- | ---: | ---: | ---: |
| DistilBERT | **0.837** | **0.466** | **0.966** |
| Tuned LR | 0.794 | 0.429 | 0.944 |
| Baseline LR | 0.812 | 0.322 | 0.958 |
| Multinomial NB | 0.762 | 0.384 | 0.925 |
| Complement NB | 0.769 | 0.352 | 0.945 |

- **Winner: DistilBERT**, although it saw under 2% of the training rows (`200k` vs. `11.25M`). Removing the
  star-title shortcut widened its Macro F1 lead over Tuned LR from `+0.024` to **`+0.034`**, with gains across
  every class (Negative `+0.043`, Neutral `+0.037`, Positive `+0.022`).
- **Neutral is the hard class** for every model. DistilBERT recognises `52%` of true 3-star reviews (`0.419`
  precision, `0.466` F1). Tuned LR reaches `63%` Neutral recall via full inverse-frequency weighting, at the
  cost of lower Neutral precision (`0.325`) and overall accuracy (`0.871`).
- **Accuracy misleads here.** Always answering "Positive" already scores `0.785`. Baseline LR has clearly
  *higher* accuracy (`0.904`) than Tuned LR (`0.871`) while missing three quarters of Neutral reviews (Neutral
  recall `24.4%`, F1 `0.322`).
- **Naive Bayes ranking:** Multinomial NB (`0.690` subset / `0.689` full) edges out Complement NB (`0.689`
  subset / `0.684` full) on Macro F1, though Complement NB achieves higher accuracy (`0.877` vs. `0.841`).

## Features (MLlib models)

`review_text` → whitespace tokens → stop-word removal → unigrams + bigrams → `HashingTF` (2^18 buckets) →
`IDF`. Negation words (*not*, *no*, *never*, and apostrophe-stripped negative contractions such as *dont*,
*cant*, *didnt*, *wont*) are kept, because Spark's default stop-word list would remove negation cues and flip
the meaning of phrases such as `"not good"`. The tuned LR and Naive Bayes models also include `word_count_log`,
`helpful_vote_log`, `num_images`, `has_images`, and `verified_purchase`.

## Why these algorithms

| Algorithm | Why | Trade-off |
| :--- | :--- | :--- |
| Baseline: multinomial Logistic Regression | Standard, strong linear model for sparse text; clean reference with no imbalance handling | Favours the majority class; weak on Neutral (`0.322` F1) |
| Tuned Logistic Regression | Class weights counter the 15 / 7 / 78 imbalance; L2 regularisation controls a 262k-feature model | Slow: each full fit takes many passes over 11M rows; word order beyond bigrams is lost |
| Multinomial / Complement Naive Bayes | Single-pass training, seconds per setting; Complement NB is designed for imbalanced text | Assumes feature independence; lower Macro F1 than Logistic Regression and DistilBERT |
| DistilBERT (transfer learning) | Reads words in context, handling negation and mixed opinions better; pretrained, so 200k rows suffice | Needs a CUDA GPU or Apple Silicon MPS; reads at most 128 tokens; does not scale to all 11M rows on consumer hardware |

## Tuning (selected by validation Macro F1)

MLlib grids were fitted on about 10% of `train` (`~1.12M` rows) and scored on 20% of `val` (`~482k` rows) in
a single clean run on the leak-free splits. The selected settings were then refitted on all `11,248,351`
training rows. All validation scores are recorded in `tuning_results.csv`.

| Model | Searched | Selected | Val Macro F1 |
| :--- | :--- | :--- | ---: |
| Logistic Regression | `regParam` 0.001, 0.01, 0.1 × class-weight power 0, 0.5, 1 | `regParam=0.1`, `weight_power=1.0` | 0.690 |
| Multinomial NB | smoothing 0.1, 1, 5 × weight power 0, 0.5 | `smoothing=5.0`, `weight_power=0.0` | 0.681 |
| Complement NB | smoothing 0.1, 1, 5 × weight power 0, 0.5 | `smoothing=5.0`, `weight_power=0.5` | 0.675 |
| DistilBERT | 4 combinations of learning rate and weight power on 30k rows, 1 epoch | `lr=5e-5`, `weight_power=0.5`, 2 epochs on 200k | 0.759 |

Class-weight power `0` means unweighted, `1` means full inverse-frequency weighting, and `0.5` is the square
root. After stripping auto-default star titles, validation tuning shifted Tuned LR from `weight_power=0.5` to
`weight_power=1.0` because without the literal `"Three Stars"` cue, stronger minority-class weighting was
needed to maximise Macro F1.

## Leakage controls

- `rating` is never loaded into the modeling notebook.
- Auto-default star-count titles (`"Five Stars"`, `"One Star"`, etc., present in `1,896,699` / `11.7%` of raw
  reviews, peaking at `39.3%` in 2015) were stripped in preprocessing before joining `title` and `text`, while
  preserving genuine review-body mentions. Before-vs.-after retrained metrics are saved in
  `pre_fix_metrics_summary.csv` and `star_title_check.csv`.
- The text pipeline and IDF are fitted on training rows only.
- Hyperparameters were selected on `val`; `test` was used only for final evaluation.

## Limitations

- **The label is a proxy.** Star ratings do not always match review text. Among DistilBERT's most confident
  errors are pure praise paired with 1–2 stars, harsh complaints paired with 3–5 stars, domain-specific
  ambiguity (e.g., `"Giant!"` meaning oversized for a child), and sarcasm.
- **Several best values sit at the edge of their grid** (`regParam=0.1`, `weight_power=1.0` for LR,
  `smoothing=5.0`, `lr=5e-5`), so a wider search could improve them further.
- **MLlib grids used a 10% sample.** The optimal `regParam` on all 11.25M rows may differ slightly.
- **Tuned LR changes three things at once** versus the baseline (class weights, regularisation, and metadata),
  so the Macro F1 gain cannot be attributed to a single factor. The baseline's `regParam` was fixed at `0.01`.
- **`helpful_vote` accumulates after a review is posted**, so it is unavailable when scoring a brand-new review
  at submission time.

## Downstream Artifacts (for Visualization & Analysis)

- `metrics_summary.csv`, `per_class_metrics.csv`: filter on `split == "test_subset"` to compare all models on
  the exact same 50,000 held-out reviews.
- `pre_fix_metrics_summary.csv`, `star_title_check.csv`: pre-fix vs. leak-free retrained comparison on the
  50,000-review test subset.
- `confusion_matrix.csv`: long format, one row per model, split, true label, and predicted label.
- `predictions_sample.csv`: 3,000 random test reviews (`sample_type == "random"`) plus 450 confident
  DistilBERT errors (`"confident_error"`). **Use only the random rows for rates or proportions.**

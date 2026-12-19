# Insights and Conclusions

Amazon Reviews 2023, `Toys_and_Games`: 16,069,798 cleaned reviews, 1998 to September 2023.
Charts and code: [`notebooks/03_eda_visualization.ipynb`](../notebooks/03_eda_visualization.ipynb).
Negative = 1–2 stars, Neutral = 3 stars, Positive = 4–5 stars.

## Main conclusions

1. **Customers are mostly satisfied, but less than before.** 78.5% of reviews are Positive. The Negative share
   nearly doubled, from 10.3% in 2015 to 19.9% in 2022.
2. **Negative reviews are the most informative.** They are longer (median 30 words vs. 20 for Positive),
   receive more helpful votes (32.2% vs. 19.3%), attach photos more often, and name concrete product failures.
3. **DistilBERT is the best model** (leak-free Macro F1 **0.756**, Weighted F1 **0.913**, Accuracy **0.908**).
   It separates Positive from Negative reliably (only 2.2% of Negative reviews are called Positive), while
   Neutral remains the hardest class (52% recall, 0.47 F1).
4. **Upstream text leakage was detected and resolved.** Stripping 1,896,699 auto-default star-count titles
   (11.7% of raw reviews, peaking at 39.3% in 2015) and retraining all models from scratch lowered inflated
   Macro F1 scores by 0.018–0.037 while widening DistilBERT's lead over Tuned Logistic Regression from
   +0.024 to +0.034.

## Customer behavior

| Finding | Evidence | Chart |
| :--- | :--- | :--- |
| The data was mostly clean after leakage removal | 1.2% of rows removed (173,899 duplicates + 16,709 empty/non-alphanumeric after stripping 1,896,699 rating-only star titles) | [01](../figures/01_data_cleaning.png) |
| Classes are very uneven | 78.5% Positive, 14.7% Negative, 6.8% Neutral | [02](../figures/02_rating_sentiment_distribution.png) |
| Volume peaked in 2020 while dissatisfaction grew | 2.37M reviews in 2020; Negative share 12.1% in 2019, 19.0% in 2021, 19.9% in 2022 | [03](../figures/03_yearly_volume_sentiment.png) |
| Reviews peak in December and January | About 1.6 times an average month; Negative share is highest in December (16.9%) and lowest in January (12.1%) | [04](../figures/04_monthly_seasonality.png) |
| Photo reviews are more often complaints | 21.6% Negative with a photo, 14.2% without | [05](../figures/05_verified_photo_sentiment.png) |
| Verified purchases are slightly more positive | 78.7% Positive, against 75.9% for unverified | [05](../figures/05_verified_photo_sentiment.png) |
| Unhappy customers write more | Median 30 words (Negative) and 33 (Neutral), against 20 (Positive) | [06](../figures/06_review_length_sentiment.png) |
| Shoppers find criticism useful | 32.2% of Negative reviews have a helpful vote (mean 1.28), against 19.3% of Positive (mean 0.73) | [07](../figures/07_helpful_votes_sentiment.png) |
| Complaints are about value and durability | "waste (of) money" (105× lift), "poor quality", "stopped working", "fell apart" | [08](../figures/08_top_words.png), [09](../figures/09_distinctive_phrases.png) |

These are associations. The data does not establish causal mechanisms.

## Model results

All models were trained on the leak-free splits and compared on the same fixed 50,000-review test subset.

- **Ranking by Macro F1:** DistilBERT **0.756**, Tuned Logistic Regression **0.722**, Baseline Logistic
  Regression **0.697**, Multinomial Naive Bayes **0.690**, Complement Naive Bayes **0.689**
  ([chart 10](../figures/10_model_comparison.png)).
- **By class (DistilBERT):** F1 is **0.97** for Positive (precision 0.98, recall 0.95), **0.84** for Negative
  (precision 0.83, recall 0.85), and **0.47** for Neutral (precision 0.42, recall 0.52)
  ([chart 11](../figures/11_per_class_metrics.png)).
- **Errors:** **89%** (4,096 of 4,581) involve the Neutral class. Only **2.2%** of Negative reviews are called
  Positive and **0.8%** of Positive reviews are called Negative
  ([charts 12](../figures/12_confusion_matrix.png) and [13](../figures/13_error_types.png)).
- **Typical mistakes:** ratings that contradict the review text (praise with 1–2 stars or defect reports with
  4–5 stars), domain ambiguity (e.g., `"Giant!"` describing an oversized watch), mixed/lukewarm opinions, and
  mildly worded complaints ([examples](error_examples.csv)).
- **Leakage audit impact:** Before stripping auto-default star titles, every model's Macro F1 was inflated by
  0.018–0.037 (DistilBERT 0.781 → 0.756; Tuned LR 0.756 → 0.722; Baseline LR 0.735 → 0.697; Multinomial NB
  0.708 → 0.690; Complement NB 0.716 → 0.689). Removing the shortcut left only 2 of 3,000 random test reviews
  (0.07%) starting with a genuine body mention of stars and widened DistilBERT's lead over Tuned LR from
  +0.024 to +0.034 ([chart 14](../figures/14_star_title_leakage.png), [numbers](star_title_check.csv)).

### Why Macro F1 and not accuracy

Always answering "Positive" gives 78.5% accuracy without reading a single review, but a Macro F1 of only 0.293.
Likewise, Baseline Logistic Regression beats Tuned Logistic Regression on accuracy (90.4% vs. 87.1%) even
though it misses three quarters of Neutral reviews (Neutral recall 24.4%). Macro F1 weights all three classes
equally, so a model cannot score well by ignoring Negative and Neutral reviews, which are the ones a business
most needs to catch.

## Limitations

- **Stars are only a proxy for sentiment.** Some customers praise a product and give 1 star, or report a defect
  and still give 4–5 stars.
- **Neutral is inherently ambiguous.** A 3-star review can read like a mild complaint or lukewarm praise, so
  some boundary errors are unavoidable under star-derived labels.
- **Sarcasm and domain phrasing** remain difficult even for contextual Transformers.
- **Reviewers are not all customers.** Buyers with strong positive or negative experiences are more likely to
  leave a review.
- **Sampled vs. full-dataset charts.** Charts 6, 7 (helpful-vote share), 8, and 9 use the proportional
  stratified sample of 150,192 cleaned reviews (`data/eda_sample.parquet`); charts 1–5, 7 (mean helpful votes),
  and 14 (left) use the full dataset; charts 10–13 and 14 (right) use the fixed 50,000-review test subset.
- **Single product category.** Findings from `Toys_and_Games` may not transfer identically to other categories.

## Recommendations for e-commerce teams

1. **Route predicted Negative reviews to customer service first.** DistilBERT catches 85% of true Negative
   reviews, and 83% of its Negative predictions are genuinely Negative.
2. **Keep a human in the loop for Neutral predictions.** Only 42% of Neutral predictions are true 3-star
   reviews, so they should feed into review queues rather than automated actions.
3. **Prepare for December.** Review volume (1.65× average) and the Negative share (16.9%) both peak in
   December, so scale support and fulfilment quality checks ahead of the holiday rush.
4. **Prioritise Negative reviews with photos.** Photo reviews are 1.5× more likely to be Negative (21.6% vs.
   14.2%) and often provide visual proof of defects or shipping damage.
5. **State product dimensions clearly.** `"smaller expected"` and `"smaller thought"` are signature Neutral
   phrases; clearer size charts and scale photos can prevent avoidable 3-star disappointments.
6. **Track the Negative share, not just the average rating.** The Negative share nearly doubled between 2015
   (10.3%) and 2022 (19.9%) even though the majority of reviews remained Positive.

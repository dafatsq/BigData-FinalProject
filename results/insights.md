# Step 3: Insights and Conclusions

Amazon Reviews 2023, `Toys_and_Games`: 16,076,210 cleaned reviews, 1998 to September 2023.
Charts and code: [`notebooks/03_eda_visualization.ipynb`](../notebooks/03_eda_visualization.ipynb).
Negative = 1–2 stars, Neutral = 3 stars, Positive = 4–5 stars.

## Main conclusions

1. **Customers are mostly satisfied, but less than before.** 78.5% of reviews are Positive. The Negative share
   nearly doubled, from 10.3% in 2015 to 19.9% in 2022.
2. **Negative reviews are the most informative.** They are longer, receive more helpful votes and name concrete
   problems.
3. **DistilBERT is the best model** (Macro F1 0.781). It separates Positive from Negative reliably but
   recognises only 56% of Neutral reviews.
4. **The model scores are slightly optimistic**, because 11.7% of reviews have a title that states the star rating.

## Customer behavior

| Finding | Evidence | Chart |
| :--- | :--- | :--- |
| The data was already clean | 1.1% of rows removed, almost all duplicates | [01](../figures/01_data_cleaning.png) |
| Classes are very uneven | 78.5% Positive, 14.7% Negative, 6.8% Neutral | [02](../figures/02_rating_sentiment_distribution.png) |
| Volume peaked in 2020 while dissatisfaction grew | 2.37M reviews in 2020; Negative share 12.1% in 2019, 19.0% in 2021 | [03](../figures/03_yearly_volume_sentiment.png) |
| Reviews peak in December and January | About 1.6 times an average month; Negative share is highest in December (16.9%) and lowest in January (12.1%) | [04](../figures/04_monthly_seasonality.png) |
| Photo reviews are more often complaints | 21.6% Negative with a photo, 14.2% without | [05](../figures/05_verified_photo_sentiment.png) |
| Verified purchases are slightly more positive | 78.7% Positive, against 75.9% for unverified | [05](../figures/05_verified_photo_sentiment.png) |
| Unhappy customers write more | Median 30 words (Negative) and 34 (Neutral), against 20 (Positive) | [06](../figures/06_review_length_sentiment.png) |
| Shoppers find criticism useful | 32.6% of Negative reviews have a helpful vote, against 19.4% of Positive | [07](../figures/07_helpful_votes_sentiment.png) |
| Complaints are about value and durability | "waste (of) money", "poor quality", "stopped working", "fell apart" | [08](../figures/08_top_words.png), [09](../figures/09_distinctive_phrases.png) |

These are associations. The data does not show what caused them.

## Model results

All models were compared on the same 50,000 test reviews.

- **Ranking by Macro F1:** DistilBERT 0.781, tuned Logistic Regression 0.756, baseline Logistic Regression 0.735,
  Complement Naive Bayes 0.716, Multinomial Naive Bayes 0.708 ([chart 10](../figures/10_model_comparison.png)).
- **By class, DistilBERT:** F1 is 0.97 for Positive, 0.85 for Negative and 0.52 for Neutral
  ([chart 11](../figures/11_per_class_metrics.png)).
- **Errors:** 89% involve the Neutral class. Only 2.1% of Negative reviews are called Positive
  ([charts 12](../figures/12_confusion_matrix.png) and [13](../figures/13_error_types.png)).
- **Typical mistakes:** sarcasm, polite complaints, and ratings that do not match the text
  ([examples](error_examples.csv)).

### Why Macro F1 and not accuracy

Always answering "Positive" gives 78.5% accuracy without reading a single review, but a Macro F1 of only 0.293.
Macro F1 gives each class the same weight, so a model cannot score well by ignoring Negative and Neutral reviews,
which are the ones a business most needs to find.

## Limitations

- **Some titles reveal the rating.** Titles such as "Five Stars" (common from 2014 to 2018) were part of the
  text the models read. Without those reviews, DistilBERT's Macro F1 falls from 0.789 to 0.770 on 3,000 random
  test predictions. The model ranking does not change ([chart 14](../figures/14_star_title_leakage.png),
  [numbers](star_title_check.csv)). Removing these titles in Step 1 and retraining would fix it.
- **Stars are only a proxy for sentiment.** Some customers praise a product and give 1 star, or the reverse.
- **Neutral is ambiguous.** A 3-star review can be a mild complaint or mild praise, so some errors are
  unavoidable with this label.
- **Sarcasm** is still misread, as the examples show.
- **Reviewers are not all customers.** People with strong opinions may be more likely to write a review.
- **Charts 6, 7, 8, 9 and 14 use samples** of about 150,000 reviews (the average votes in chart 7 use all the data), and
  the right side of chart 14 uses 3,000 predictions.
- **One product category.** The results may not carry over to other categories.

## Recommendations for e-commerce teams

1. **Send predicted Negative reviews to customer service first.** The model finds 86% of them, and 85% of its
   Negative predictions are correct.
2. **Have people check Neutral predictions.** Only 48% are correct, so they should not trigger automatic actions.
3. **Prepare for December.** Review volume and the Negative share are both high, so plan extra support and quality
   checks before the holidays.
4. **Look at Negative reviews with photos.** They may show defects directly.
5. **State product size clearly.** "Smaller than expected" is a typical phrase in 3-star reviews.
6. **Watch the Negative share, not just the average rating.** It nearly doubled in seven years while most reviews stayed
   Positive.

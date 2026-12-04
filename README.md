# Hotel Search Ranking Engine: Ranking for Revenue, Not Just Clicks

An expected-revenue scoring engine that re-ranks hotels on an online travel search page, built on Expedia search-impression data.

$$\text{Score}_{ij} = P(\text{click}_{ij}) \times P(\text{book}_{ij} \mid \text{click}_{ij}) \times \text{Revenue}_{ij}^{\,\alpha}$$

![Engine vs. current ranking](figures/ranking_results.png)

## Headline result

On six held-out weeks (1,623 searches, 1,121 bookings), evaluated with inverse-propensity weighting:

| Ranking | Bookings captured in top 5 | Booked revenue captured in top 5 |
|---|---|---|
| Current displayed order | 35.3% | 36.8% |
| **This engine** | **43.0% (+22%)** | **42.5% (+15%)** |

## The story in five steps

1. **Position drives clicks.** In randomly ordered result pages, slot 1 still gets 7× the click-through rate of slot 25+. A model trained naively on logged data just learns to copy today's ranking.

   ![Position bias](figures/position_bias.png)

2. **Two-stage model.** A gradient-boosted click model (test AUC 0.73) and a booking-given-click model (test AUC 0.90). The strongest features are *relative to the rest of the page* (price rank, location-score rank), plus an engineered **position-debiased popularity** feature: how many more clicks a hotel historically earned than its slot would predict.

3. **What customers pay for (MNL).** A conditional logit on 4,000+ within-search booking choices gives implied willingness to pay: **+1 star ≈ +48%**, **+1 review point ≈ +22%**, **promotion flag ≈ +37%**, chain brand only ≈ +5%. Leisure travelers are the most price-sensitive; families the least.

   ![WTP and price sensitivity by segment](figures/wtp_segments.png)

4. **Revenue weight α by segment.** α trades booking volume against booking value. It is tuned on a separate validation month with a guardrail (bookings may not fall more than 2 points vs. α = 0): **α = 0.5** for family and solo-weekday (business-like) searches, **α = 0** for other leisure searches.

   ![Alpha trade-off](figures/alpha_tradeoff.png)

5. **Recommendation:** pilot the engine in an online A/B test against the current ranking, including a higher-α arm — logged data cannot reveal whether customers would *trade up* to pricier hotels if they were shown higher.

## Key design decisions

| Decision | Why |
|---|---|
| Position excluded from the click model | Position is unknown at serving time. Training with it and scoring at "slot 1" did worse on validation (AUC 0.712 vs 0.728) — the current order carries real quality signal. |
| Inverse-propensity-weighted evaluation | A naive comparison flatters the incumbent ranking, because customers click what is on top. Each booking is weighted by the inverse of its slot's attention. |
| Platt calibration before multiplying | The product of the two probabilities overstated booking rates by ~30%, more for expensive hotels. Calibration is monotone, so α = 0 rankings are unchanged. |
| No class re-weighting / SMOTE | Probabilities are multiplied by dollars, so they must stay calibrated. |
| `HistGradientBoostingClassifier` over LightGBM / LambdaRank | Same histogram-boosting family with no native dependencies; LambdaRank outputs scores, not probabilities, which breaks the expected-revenue formula. |
| No rows dropped | Removing a hotel would change the result list the customer actually saw. Missing values are imputed with missing-indicator flags. |
| Time-based split | Train → validation month (all tuning) → final 6-week test (reporting only). |

## Limitations

- Most of the booking model's AUC comes from the random-vs-ranked flag; within normally ranked searches it is 0.62–0.65 — conversion depends more on *who* is searching than on *which* hotel.
- The gain from segment-specific α is small on validation (40.0% → 40.4%) and larger on test (40.9% → 42.5%); treat it as a sensible default to be sized by an A/B test.
- The random-order test subset has only 66 bookings, so results there are directional.
- Competitor price fields are mostly missing and are summarized as counts only.

## Repository structure

```
├── hotel_ranking.ipynb    # full pipeline: cleaning → click model → booking model + MNL → scoring & evaluation
├── slides.pptx            # 9-slide executive presentation
├── data/
│   └── DATA_DICTIONARY.md
├── figures/               # charts used in the notebook and slides
├── outputs/               # ranker comparisons, α sweeps, MNL WTP estimates
└── requirements.txt
```

## Data

The notebook uses a ~200k-row sample (8,069 searches, Nov 2012 – Jun 2013) of the public **Expedia "Personalize Expedia Hotel Searches" (ICDM 2013)** dataset from Kaggle. The data file is not redistributed here. Download it from Kaggle and save the sample as `data/expedia_hotel_searches.csv`; field definitions are in `data/DATA_DICTIONARY.md`.

## Reproduce

```bash
pip install -r requirements.txt
jupyter notebook hotel_ranking.ipynb
```

Runs end-to-end in about 3 minutes.

**Tools:** Python · pandas · scikit-learn · statsmodels (ConditionalLogit) · Matplotlib

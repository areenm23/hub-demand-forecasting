# Hub Demand Forecasting

This project forecasts 42 days of daily order volume for 1,115 quick-commerce fulfilment hubs, which is 46,830 predictions. It uses classical ML only: a blend of six gradient-boosted models plus a correction for days likely to have zero orders.

Built for the **CH-27 hackathon (Celebal Technologies × IIT Kanpur)**: **10th in the final ranking**, private RMSLE **0.06780** (public 0.06587, 14th).

Full write-up with theory, evidence and what failed: [`docs/technical_report.pdf`](docs/technical_report.pdf).

## The problem

- Predict `OrderVolume` per hub and day for 2015-06-20 to 2015-07-31.
- Training history: 900 days (2013-01-01 to 2015-06-19) with open, promo, holiday and school flags, plus hub metadata.
- **Metric: RMSLE**, i.e. relative error.
- **Rules:** no external data, classical ML only.

The competition data is a renamed version of the public Rossmann store-sales dataset. **It is not included here.** To run the code, place the hackathon's `orders_train.csv`, `orders_test.csv` and `hub_metadata.csv` in `data/`.

## Approach

**Three views of the data × two GBMs (LightGBM, XGBoost) = six models, then a blend, then a zero hedge.**

| View | Idea |
| --- | --- |
| **A**: hub statistics | Calendar, event-distance, refurbishment and region features, plus each hub's history (means, promo lift, weekday profile) |
| **B**: forecast origins | Examples built every 14 days that see only data before their origin; the target is relative to the hub's 91-day level |
| **C**: trend-adjusted | The target is relative to the hub's trailing-year level as known 1–42 days earlier, plus region and network momentum features |

What made the difference:

- **Log target with squared loss.** RMSLE is RMSE on `log1p`, so this optimises the metric directly.
- **Leakage-safe validation.** Four rolling-origin 42-day folds, one of them the same season a year earlier. Every target-derived feature is recomputed per fold from pre-cut data only.
- **Detrending (view C).** Trees cannot extrapolate growth, so plain models under-predicted by about 3%. Predicting the deviation from a moving level fixed most of it.
- **RMSLE-optimal zero hedge.** On the first open day after a long closure, 46% of hubs record zero orders. The optimal log forecast is `(1 − P(zero)) · μ`, applied to those rows.
- **Honest blending.** Non-negative weights plus one scale. Every candidate model also faced a leave-one-fold-out test; that test rejected ExtraTrees, RandomForest and a per-hub ridge.

## Results (backtest RMSLE, all rows)

| Fold | Window | Blend + zero hedge |
| --- | --- | --- |
| 0 | 2015-05-09 to 06-19 | 0.0881 |
| 1 | 2015-03-28 to 05-08 | 0.0822 |
| 2 | 2015-02-14 to 03-27 | 0.0981 |
| 3 | 2014-06-21 to 08-01 | 0.1338 |

The leaderboard (0.066–0.068) came in below the backtest. Our folds contain holiday weeks, and the test window has none. The rank rose from 14th (public) to 10th (private) because models were chosen on the backtest, not tuned against the public board.

## Repository

| Path | What |
| --- | --- |
| `src/pipeline.py` | Full pipeline: features, views A/B/C, learners, backtest, final refit, blend, zero hedge |
| `src/solution.py` | Shared feature helpers, metrics and the first baseline model |
| `src/eda.py` | Exploratory data summary |
| `scripts/lofo.py` | Leave-one-fold-out comparison of blends |
| `results/` | Final blend weights, chosen boosting rounds, backtest log |
| `docs/technical_report.pdf` | Technical report |

## Run

```bash
pip install -r requirements.txt
python -P src/pipeline.py data
```

- The full run (4-fold backtest, refit, blend) takes about 2.5 h on a 16-thread CPU and writes `submission.csv`.
- Stages can run separately with `--stage backtest|final|blend`.
- `--quick` runs a smoke test.
- Use `python -P` (not `-I`), so user-installed packages stay importable.

Tested with Python 3.13, numpy 2.2.4, pandas 2.3.3, scikit-learn 1.7.2, scipy 1.15.2, LightGBM 4.7.0, XGBoost 3.4.1.

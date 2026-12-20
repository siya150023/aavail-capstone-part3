# Final report – AAVAIL 30-day revenue forecasting service

## 1. What was built
A Flask API (`/train`, `/predict`, `/ingest`, `/logs`, `/drift`) serving one model per series (total revenue + top-10 countries),
packaged in Docker together with the unit tests (60 tests, executed during the image build). The model re-trains on whatever
files are in a data directory, which makes scheduled re-training a one-line cron job; this was demonstrated in the simulation
(weekly re-training, 14 re-trainings of ~8–10 s each). The production months (Aug 1 – Dec 6 2019) were replayed day by day
against the API: every day the previous day's invoices were ingested, and 11 forecasts were requested (1,089 logged forecasts,
1 Aug – 7 Nov 2019 – the last day whose 30-day outcome is fully known). Forecasts were then compared with the realised revenue
(gold standard).

**Business metric (assumption).** The case study does not give a numeric target. I assumed a forecast is *useful for planning* when
it is within **±20 %** of the revenue actually booked in the following 30 days (`--tolerance` in `analysis.py` changes this).
A naive baseline ("next 30 days = last 28 days, scaled") is reported next to every result.

## 2. Model selection (training data to 31 Jul 2019, chronological 80/20 hold-out)
Random forest vs. gradient boosting (grid search with `TimeSeriesSplit`), features: revenue of the previous 7/14/28/70 days,
revenue of the same 30 days a year earlier, recent invoices and views.

| series | chosen | hold-out MAPE | naive MAPE |
|---|---|---|---|
| all | GBM | 17.9 % | 14.3 % |
| united_kingdom | GBM | 14.7 % | 13.4 % |
| germany | RF | 26.1 % | 27.6 % |
| france | RF | 33.4 % | 67.8 % |
| eire | GBM | 60.1 % | 178.7 % |

On the two big series the model did **not** beat the naive baseline in the offline hold-out; I tried ratio targets and a ridge
model as alternatives but no approach won consistently (differences were within the noise of ~100 hold-out days), so the
tree-based models were kept. Small countries (Hong Kong, Singapore, Portugal…) have sparse, spiky revenue and unusable MAPEs.

## 3. Production simulation results (gold standard comparison)
`all` series, 99 daily forecasts (Aug 1 – Nov 7):

| | model | naive |
|---|---|---|
| MAPE | **15.8 %** | 25.1 % |
| forecasts within ±20 % | **65.7 %** | 27.3 % |
| RMSE | 52.8 k | – |
| bias (forecast − actual) | **−13.0 %** | – |

| month | MAPE | within ±20 % | bias |
|---|---|---|---|
| Aug | 13.9 % | 77 % | +3.7 % |
| Sep | 12.3 % | 77 % | −11.6 % |
| Oct | 16.7 % | 58 % | −17.4 % |
| Nov (7 days only) | 34.7 % | 0 % | −34.9 % |

The United Kingdom (90 % of revenue) behaves the same way (MAPE 16.1 %, 66.7 % within tolerance). All other countries are far
outside the tolerance (median error 43 %–62 %, Hong Kong/Portugal/Singapore worse); for Germany the naive baseline was better
(25 % vs 45 %). Details: `reports/country_metrics.csv`, figures in `reports/figures/`.

## 4. Model performance vs. the business metric
* **Only the large streams are usable.** The total (`all`) and the United Kingdom (90 % of revenue) meet the business target about two thirds of
  the time; every small country meets it in less than 30 % of days. Across countries, higher revenue goes with lower error
  (Spearman ρ = −0.30, but n = 11 and p = 0.38, so this is suggestive, not significant).
* **The error is a systematic under-forecast during the seasonal ramp-up**, not random noise (figure 1). Revenue grew from ~140 k to
  ~370 k per 30 days between August and November; the forecast stayed at ~170–250 k. Tree models cannot extrapolate beyond the
  range seen in training and the training history has only one previous year, so the model has no knowledge of the Q4 peak.
  The business impact is concrete: a planner relying on the forecast in October would have under-estimated bookings by ~17 %.
* **Inputs flagged as outliers are less accurate** (median error 67 % vs 47 % across series), so the `outlier` flag in the log is a
  useful "do not trust" signal.
* The relationship between recent volatility and error was weak and counter-intuitive (ρ = −0.23 on `all`); I would not act on it.
* Weekly re-training kept the model current (it follows the level of the business with a lag) but cannot fix the structural bias.

## 5. Monitoring, drift and load
* `/drift` flagged 8 of 11 series. For `all`, the mean normalised feature distance is 0.60 and the prediction distance 0.52
  (threshold 0.5), dominated by `previous_year` (1.6) and `recent_views` (0.8). Part of this is real (the business grew by ~2x)
  and part is an artefact (`previous_year` is zero for half of the training rows because the history is < 2 years), so the
  threshold needs recalibration once more history exists. The outlier rate was 0 % for `all` and ≤ 3 % elsewhere.
* Load test (local, 2 gunicorn workers): 600 requests / 20 clients → 110 req/s, p50 171 ms, p95 232 ms, 0 errors;
  300 requests / 5 clients → p50 41 ms, p95 50 ms.
* Bugs found while iterating test-first and during the simulation: country series ending a day early when a country had no sales
  that day (broke next-day prediction after ingestion) and `NaN` in JSON responses. Each now has a regression test. The `/logs/<file>`
  endpoint is whitelist-based and covered by path-traversal tests.

## 6. Recommendations
1. Add calendar features (month / week of year) and a trend-capable model (linear / ratio target) or a seasonal model once ≥ 2–3 years
   of data exist; re-evaluate against the naive baseline with the same ±20 % metric.
2. Serve `all` and `united_kingdom` as "supported"; return a low-confidence warning (or a share-of-total fallback) for the small countries.
3. Alert on **bias** (rolling mean of forecast − actual) in addition to the drift distances; it moved from +4 % to −17 % in two months.
4. Re-train weekly (already automated by `scripts/retrain.sh`) and run `analysis.py` monthly as the performance review.
5. Recalibrate the drift thresholds on a longer history and log the training-data window in every prediction.

## 7. Limitations
The ±20 % tolerance is my assumption; the November result rests on 7 forecasts; the Docker image was written but could not be built
in my sandbox (no Docker daemon) – the unit tests and the gunicorn service were run directly with Python 3.12.

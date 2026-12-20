# AI Workflow Capstone – Part 3: Model deployment & monitoring

Revenue forecasting API for AAVAIL: *"given a country (or `all`) and a date, predict the revenue of the next 30 days."*
The case study brief is in the [course repo](https://github.com/aavail/ai-workflow-capstone); this repository holds the
Part 3 deliverables (API, Docker image, unit tests, simulation, post-production analysis and final report).

| Task | Where |
|---|---|
| 1. API with train / predict / logfile endpoints | `app.py`, `model.py`, `logger.py` |
| 2. Docker bundle (API + model code + unit tests) | `Dockerfile`, `docker-compose.yml`, `run-tests.py` |
| 3. TDD for scale, load and drift | `unittests/` (60 tests), `load_test.py`, `monitoring.py` |
| 4. Post-production analysis script | `simulate.py` → `analysis.py` |
| 5. Final report | [`reports/final_report.md`](reports/final_report.md) |

## Layout
```
app.py            Flask API                      cslib.py       ingestion + feature engineering
model.py          train / ingest / predict       logger.py      train & predict logs (csv)
monitoring.py     drift report                   simulate.py    replays the production months day by day
analysis.py       performance vs. business metric load_test.py  concurrent /predict load test
unittests/        pytest suite                   scripts/       get_data.sh, retrain.sh (cron)
reports/          final report, figures, results.json, sample logs
```

## Quick start
```bash
pip install -r requirements.txt
./scripts/get_data.sh                      # downloads cs-train + cs-production into ./data
python run-tests.py                        # 60 unit tests (use synthetic data, no download needed)
gunicorn -b 0.0.0.0:8080 -w 2 --timeout 900 app:app
curl -X POST localhost:8080/train -H 'Content-Type: application/json' -d '{"data_dir":"data/cs-train"}'
curl -X POST localhost:8080/predict -H 'Content-Type: application/json' -d '{"country":"all","date":"2019-08-15"}'
```

### Docker
```bash
docker build -t aavail-api .               # unit tests run during the build; a failing test => no image
docker run -p 8080:8080 -v $PWD/data:/app/data -v $PWD/models:/app/models -v $PWD/logs:/app/logs aavail-api
docker run --rm aavail-api python run-tests.py   # run the bundled tests on demand
```

## API
| Endpoint | Description |
|---|---|
| `GET /` | health, model version, training time, last day of data, available series |
| `POST /train` `{"data_dir": "data/cs-train", "tune": true, "mode": "prod\|test"}` | trains on **every** `*.json` in the directory (so re-training = drop new files + call this). `409` if a job is already running. |
| `POST /predict` `{"country": "all", "date": "2019-09-15"}` (or `year`/`month`/`day`) | 30-day revenue forecast from that day. Batch: `{"queries": [{...}, {...}]}` |
| `POST /ingest` `{"records": [...], "through_date": "2019-09-14"}` | append *complete* new days without re-fitting, so tomorrow's forecast can be asked (idempotent) |
| `GET /logs`, `GET /logs/<file>` | list / download train & predict logs |
| `GET /drift` | input / prediction drift vs. the training distribution, built from the predict log |

Series available: `all` + the 10 countries with the highest revenue. Bad input gives a JSON `{"error": ...}` with 400 (404 if no model yet).

## Design notes (scale, load, drift)
* **Scale** – one model per series; features are vectorised (cumulative sums), predictions are cached per model file;
  the model file is replaced atomically and every gunicorn worker reloads it when its mtime changes (no restart).
  Training uses a file lock => only one job at a time across workers.
* **Load** – `/predict` takes ~40 ms (p50, 5 clients) – 170 ms (p50, 20 clients), ~110 req/s on 2 workers with 0 errors (`load_test.py`).
  Batch predictions are supported to reduce round trips.
* **Drift** – at train time the feature/target distribution is stored. Each prediction logs its input features and an
  `outlier` flag (|z| > 5). `GET /drift` and `analysis.py` compute normalised Wasserstein distances and outlier rates;
  performance drift is tracked in `analysis.py` by comparing forecasts with the realised revenue.
* **Re-training** – `scripts/retrain.sh` (cron) or `simulate.py --retrain-every 7` (weekly re-training demonstrated in the simulation).
  Previous models are archived in `models/archive/` (last 10 kept).

## Reproduce the production simulation and analysis
```bash
python simulate.py --base-url http://localhost:8080 --retrain-every 7   # ~3 min
python analysis.py --tolerance 0.20                                     # writes reports/
python load_test.py --requests 600 --workers 20                         # NB: these requests are logged too
```
The numbers, figures and interpretation are in [`reports/final_report.md`](reports/final_report.md).

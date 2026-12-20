"""
Model code: train / ingest / predict.

* One model per series ('all' plus the top-10 revenue countries).
* Training reads *every* json file in a data directory, so scheduled re-training
  (cron, Airflow, `scripts/retrain.sh`) only needs to drop new files there.
* New daily data can be appended without re-fitting through `model_ingest`.
"""
import json
import os
import shutil
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import cslib
from logger import update_predict_log, update_train_log

MODEL_VERSION = "0.2"
MODEL_VERSION_NOTE = "per-country RF/GBM on lagged revenue features, 30 day horizon"
OUTLIER_Z = 5.0     # |z| of an input feature above this flags the query as an outlier
MIN_ROWS = 40       # minimum number of training rows for a series
KEEP_ARCHIVE = 10


class ModelNotTrained(Exception):
    pass


# --------------------------------------------------------------------- paths
def model_dir():
    path = os.environ.get('MODEL_DIR', 'models')
    os.makedirs(path, exist_ok=True)
    return path


def _paths(test):
    prefix = 'test' if test else 'prod'
    return (os.path.join(model_dir(), "model-{}.joblib".format(prefix)),
            os.path.join(model_dir(), "ts-{}.joblib".format(prefix)))


def _atomic_dump(obj, path):
    tmp = "{}.{}.tmp".format(path, os.getpid())
    joblib.dump(obj, tmp)
    os.replace(tmp, path)  # readers never see a half written file


_CACHE = {}


def _cached_load(path):
    if not os.path.exists(path):
        raise ModelNotTrained("no trained model found, call /train first")
    mtime = os.path.getmtime(path)
    hit = _CACHE.get(path)
    if hit is None or hit[0] != mtime:
        _CACHE[path] = (mtime, joblib.load(path))
        for key in [k for k in _FEATURE_CACHE if k[0] == path]:
            _FEATURE_CACHE.pop(key)
    return _CACHE[path][1]


def model_load(test=False):
    """Returns (bundle, ts_store); reloaded automatically when files change."""
    bundle_path, ts_path = _paths(test)
    return _cached_load(bundle_path), _cached_load(ts_path)


# ------------------------------------------------------------------ training
def _metrics(y_true, y_pred):
    nz = y_true > 0
    return {'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'mape': float(np.mean(np.abs(y_true[nz] - y_pred[nz]) / y_true[nz])) if nz.any() else float('nan'),
            'r2': float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float('nan')}


def _candidates():
    scaler = lambda: ('scaler', StandardScaler())
    return {
        'rf': (Pipeline([scaler(), ('est', RandomForestRegressor(random_state=42, n_jobs=1))]),
               {'est__n_estimators': [50, 150], 'est__max_depth': [None, 8]}),
        'gbm': (Pipeline([scaler(), ('est', GradientBoostingRegressor(random_state=42))]),
                {'est__n_estimators': [100, 200], 'est__learning_rate': [0.05, 0.1],
                 'est__max_depth': [2, 3]}),
    }


def _fit_series(ts, tune=True, test=False):
    """Select, evaluate (chronological hold-out) and refit a model for one series."""
    X, y, _ = cslib.engineer_features(ts, training=True)
    n = len(y)
    if n < MIN_ROWS:
        raise ValueError("only {} usable rows, need {}".format(n, MIN_ROWS))
    split = int(n * 0.8)
    X_tr, X_te, y_tr, y_te = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]

    cands = _candidates()
    if test:
        cands = {'rf': (Pipeline([('scaler', StandardScaler()),
                                  ('est', RandomForestRegressor(n_estimators=10, random_state=42))]), {})}
    chosen, params, cv_rmse = 'rf', {}, None
    if tune and not test and split >= 60:
        best = None
        for name, (pipe, grid) in cands.items():
            gs = GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=3),
                              scoring='neg_root_mean_squared_error', n_jobs=1)
            gs.fit(X_tr, y_tr)
            if best is None or gs.best_score_ > best[1].best_score_:
                best = (name, gs)
        chosen, gs = best
        pipe, params, cv_rmse = gs.best_estimator_, gs.best_params_, -float(gs.best_score_)
    else:
        pipe = cands['rf'][0] if test else clone(cands['rf'][0]).set_params(est__n_estimators=100)

    holdout_pipe = clone(pipe).fit(X_tr, y_tr)
    pred = holdout_pipe.predict(X_te)
    baseline = X_te['previous_28'].to_numpy() * cslib.HORIZON / 28.0   # naive "same as last 28 days"
    metrics = {'holdout': _metrics(y_te.to_numpy(), pred),
               'baseline_naive': _metrics(y_te.to_numpy(), baseline),
               'cv_rmse': cv_rmse, 'n_train': int(split), 'n_holdout': int(n - split)}

    final = clone(pipe).fit(X, y)          # final model uses all available rows
    return {'model': final, 'model_name': chosen, 'params': {k: v for k, v in params.items()},
            'metrics': metrics, 'n_rows': int(n),
            'baseline': {'X_mean': X.mean().tolist(), 'X_std': X.std().replace(0, 1).fillna(1).tolist(),
                         'X_ref': X, 'y_ref': y.to_numpy()}}


def model_train(data_dir, test=False, tune=True, countries=None):
    """
    Train on every json file in `data_dir`. test=True is a fast sandbox run
    (2 series, tiny model, separate model/log files) used by the unit tests.
    """
    start = time.time()
    df = cslib.fetch_data(data_dir)
    ts_store = cslib.build_ts(df, n_countries=10)
    del df
    keys = list(ts_store)
    if test:
        keys = keys[:2]
    if countries:
        keys = [k for k in keys if k in countries]
        if not keys:
            raise ValueError("none of the requested countries is available")

    entries, skipped = {}, {}
    for key in keys:
        try:
            entries[key] = _fit_series(ts_store[key], tune=tune, test=test)
        except ValueError as err:
            skipped[key] = str(err)
    if not entries:
        raise ValueError("no model could be trained: {}".format(skipped))

    last = max(ts['date'].max() for ts in ts_store.values())
    bundle = {'version': MODEL_VERSION, 'note': MODEL_VERSION_NOTE,
              'trained_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S'),
              'data_dir': data_dir, 'data_end': str(last.date()), 'tuned': bool(tune and not test),
              'models': entries, 'skipped': skipped}

    bundle_path, ts_path = _paths(test)
    if os.path.exists(bundle_path):                      # keep history of models
        arch = os.path.join(model_dir(), 'archive')
        os.makedirs(arch, exist_ok=True)
        shutil.copy(bundle_path, os.path.join(arch, "model-{}-{}.joblib".format(
            'test' if test else 'prod', datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))))
        for old in sorted(os.listdir(arch))[:-KEEP_ARCHIVE]:
            os.remove(os.path.join(arch, old))
    _atomic_dump({k: ts_store[k] for k in keys if k in entries}, ts_path)
    _atomic_dump(bundle, bundle_path)

    runtime = time.time() - start
    def _r(v, nd):   # NaN is not valid json => None
        return None if v is None or v != v else round(v, nd)
    summary = {k: {'model': e['model_name'], 'rows': e['n_rows'],
                   'holdout_rmse': _r(e['metrics']['holdout']['rmse'], 2),
                   'holdout_mape': _r(e['metrics']['holdout']['mape'], 4),
                   'naive_mape': _r(e['metrics']['baseline_naive']['mape'], 4)}
               for k, e in entries.items()}
    update_train_log('all-series', json.dumps(summary), runtime, MODEL_VERSION,
                     MODEL_VERSION_NOTE, test=test)
    return {'model_version': MODEL_VERSION, 'data_end': bundle['data_end'],
            'runtime_seconds': round(runtime, 2), 'series': summary, 'skipped': skipped}


# ----------------------------------------------------------------- ingestion
def model_ingest(records, through_date=None, test=False):
    """
    Append *complete days* of new invoices to the stored history so predictions
    can be made for the next day without re-training. Days that are already
    stored are skipped (idempotent).
    """
    bundle, ts_store = model_load(test)
    df = cslib.clean_records(pd.DataFrame(records)) if records else None
    updated, skipped_days = {}, 0
    end = pd.Timestamp(through_date) if through_date else None
    if df is not None and (end is None or df['invoice_date'].max() > end):
        end = df['invoice_date'].max()
    if end is None:
        raise ValueError("provide records and/or through_date")

    new_store = {}
    for key, ts in ts_store.items():
        last = ts['date'].max()
        if end <= last:
            new_store[key] = ts
            continue
        days = pd.date_range(last + pd.Timedelta(days=1), end, freq='D')
        if df is not None:
            sub = df if key == 'all' else df[df['country'].map(cslib.country_id) == key]
            sub = sub[sub['invoice_date'] > last]
        else:
            sub = None
        if sub is not None and not sub.empty:
            add = cslib.aggregate_daily(sub, start=days[0], end=end)
        else:
            add = pd.DataFrame({'date': days})
            for col in ['purchases', 'unique_invoices', 'unique_streams', 'total_views', 'revenue']:
                add[col] = 0
        new_store[key] = pd.concat([ts, add[ts.columns]], ignore_index=True)
        updated[key] = len(days)
    if df is not None:
        skipped_days = int(df[df['invoice_date'] <= ts_store['all']['date'].max()]['invoice_date'].nunique())
    if updated:
        _atomic_dump(new_store, _paths(test)[1])
    return {'updated_series': len(updated), 'days_added': max(updated.values()) if updated else 0,
            'data_end': str(max(t['date'].max() for t in new_store.values()).date()),
            'days_skipped_already_present': skipped_days}


# ---------------------------------------------------------------- prediction
_FEATURE_CACHE = {}


def _features(ts_path, ts_store, key):
    mtime = os.path.getmtime(ts_path)
    ck = (ts_path, key, mtime)
    if ck not in _FEATURE_CACHE:
        ts = ts_store[key]
        ext = pd.concat([ts, pd.DataFrame({'date': [ts['date'].max() + pd.Timedelta(days=1)],
                                           **{c: [0] for c in ts.columns if c != 'date'}})],
                        ignore_index=True)           # one extra row => can predict "tomorrow"
        _FEATURE_CACHE[ck] = cslib.compute_features(ext)[0]
    return _FEATURE_CACHE[ck]


def parse_query_date(query):
    if 'date' in query:
        return pd.Timestamp(query['date'])
    return pd.Timestamp(year=int(query['year']), month=int(query['month']), day=int(query['day']))


def model_predict(country, target_date, test=False, log=True):
    """Predict the revenue of the 30 days starting on `target_date`."""
    start = time.time()
    bundle, ts_store = model_load(test)
    key = cslib.country_id(country)
    if key not in bundle['models']:
        raise ValueError("country '{}' not available, choose from {}".format(
            country, sorted(bundle['models'])))
    d = pd.Timestamp(target_date).normalize()
    ts = ts_store[key]
    first, last = ts['date'].min(), ts['date'].max()
    if d < first or d > last + pd.Timedelta(days=1):
        raise ValueError("date {} outside of the available data range {} .. {} (+1 day); "
                         "ingest newer data first".format(d.date(), first.date(), last.date()))

    X = _features(_paths(test)[1], ts_store, key)
    row = X.loc[[d]]
    entry = bundle['models'][key]
    y_pred = float(max(entry['model'].predict(row)[0], 0.0))
    base = entry['baseline']
    z = np.abs((row.to_numpy()[0] - np.array(base['X_mean'])) / np.array(base['X_std']))
    outlier = bool((z > OUTLIER_Z).any())
    runtime = time.time() - start
    result = {'country': key, 'date': str(d.date()), 'y_pred': round(y_pred, 2),
              'outlier': outlier, 'model_version': bundle['version'],
              'model_trained_at': bundle['trained_at'], 'runtime': round(runtime, 5)}
    if log:
        update_predict_log(key, str(d.date()), y_pred,
                           json.dumps({k: round(float(v), 4) for k, v in row.iloc[0].items()}),
                           outlier, runtime, bundle['version'], test=test)
    return result

"""
Data ingestion and feature engineering helpers.

Everything here is deterministic and vectorised so it stays fast when the
amount of data grows (the API recomputes features at predict time).
"""
import os
import re

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ['country', 'invoice', 'price', 'stream_id',
                    'times_viewed', 'year', 'month', 'day']
OPTIONAL_COLUMNS = ['customer_id']
# the raw files do not use uniform column names
RENAMES = {'StreamID': 'stream_id', 'TimesViewed': 'times_viewed',
           'total_price': 'price'}
FEATURE_NAMES = ['previous_7', 'previous_14', 'previous_28', 'previous_70',
                 'previous_year', 'recent_invoices', 'recent_views']
PREVIOUS_WINDOWS = [7, 14, 28, 70]
HORIZON = 30  # we forecast the revenue of the next 30 days


def country_id(name):
    """'United Kingdom' -> 'united_kingdom'"""
    return re.sub(r"\s+", "_", str(name).strip().lower())


def clean_records(df):
    """Harmonise column names / types of a raw invoice DataFrame."""
    df = df.copy()
    for old, new in RENAMES.items():
        if old in df.columns:
            if new in df.columns:
                df[new] = df[new].fillna(df[old])
                df = df.drop(columns=[old])
            else:
                df = df.rename(columns={old: new})

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("columns could not be matched, missing: {}".format(missing))
    if 'customer_id' not in df.columns:
        df['customer_id'] = np.nan
    df = df[REQUIRED_COLUMNS + OPTIONAL_COLUMNS].copy()

    for col in ['year', 'month', 'day', 'price', 'times_viewed']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['year', 'month', 'day', 'price'])
    df['times_viewed'] = df['times_viewed'].fillna(0)
    df['invoice'] = df['invoice'].astype(str).str.replace(r"\D+", "", regex=True)
    df['stream_id'] = df['stream_id'].astype(str)
    df['invoice_date'] = pd.to_datetime(
        {'year': df['year'].astype(int), 'month': df['month'].astype(int),
         'day': df['day'].astype(int)}, errors='coerce')
    df = df.dropna(subset=['invoice_date'])
    return df.sort_values('invoice_date').reset_index(drop=True)


def fetch_data(data_dir):
    """Load every *.json file of a directory into one clean DataFrame."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError("specified data dir does not exist: {}".format(data_dir))
    files = sorted(os.path.join(data_dir, f) for f in os.listdir(data_dir)
                   if f.endswith(".json"))
    if not files:
        raise FileNotFoundError("specified data dir does not contain any json files")

    frames = []
    for path in files:
        try:
            raw = pd.read_json(path, dtype=False)
        except ValueError as err:
            raise ValueError("could not parse {}: {}".format(path, err))
        if raw.empty:
            continue
        frames.append(clean_records(raw))
    if not frames:
        raise ValueError("no records found in {}".format(data_dir))
    return pd.concat(frames, ignore_index=True).sort_values('invoice_date').reset_index(drop=True)


def aggregate_daily(df, country=None, start=None, end=None):
    """Aggregate invoices to one row per day (gaps are filled with zeros)."""
    if country is not None:
        df = df[df['country'] == country]
    if df.empty:
        raise ValueError("no data for country {}".format(country))
    grp = df.groupby('invoice_date')
    daily = pd.DataFrame({
        'purchases': grp.size(),
        'unique_invoices': grp['invoice'].nunique(),
        'unique_streams': grp['stream_id'].nunique(),
        'total_views': grp['times_viewed'].sum(),
        'revenue': grp['price'].sum()})
    index = pd.date_range(start or daily.index.min(), end or daily.index.max(), freq='D')
    daily = daily.reindex(index, fill_value=0)
    daily.index.name = 'date'
    return daily.reset_index()


def top_countries(df, n=10):
    return list(df.groupby('country')['price'].sum().sort_values(ascending=False).index[:n])


def build_ts(df, n_countries=10):
    """{'all': ts, 'united_kingdom': ts, ...} for the total and the top-n countries."""
    end = df['invoice_date'].max()   # every series must end on the same day (quiet days = zeros)
    out = {'all': aggregate_daily(df, end=end)}
    for country in top_countries(df, n_countries):
        out[country_id(country)] = aggregate_daily(df, country=country, end=end)
    return out


def _window_sum(cumsum, lo, hi):
    n = cumsum.size - 1
    lo, hi = np.clip(lo, 0, n), np.clip(hi, 0, n)
    return cumsum[hi] - cumsum[lo]


def compute_features(ts):
    """
    Features for *every* day of a contiguous daily ts. A row only uses data
    strictly before that day, so it is safe to use at prediction time.
    Returns (X, y) indexed by date; y is the revenue of the 30 days starting
    on that day (only complete for days that are >= 30 days before the end).
    """
    ts = ts.sort_values('date').reset_index(drop=True)
    n = len(ts)
    idx = np.arange(n)
    csum = lambda col: np.concatenate([[0.0], np.cumsum(ts[col].to_numpy(dtype=float))])
    rev, inv, views = csum('revenue'), csum('unique_invoices'), csum('total_views')

    feats = {}
    for w in PREVIOUS_WINDOWS:
        feats['previous_{}'.format(w)] = _window_sum(rev, idx - w, idx)
    feats['previous_year'] = _window_sum(rev, idx - 365, idx - 365 + HORIZON)
    cnt = np.clip(idx, 0, 30).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        feats['recent_invoices'] = np.where(cnt > 0, _window_sum(inv, idx - 30, idx) / cnt, 0.0)
        feats['recent_views'] = np.where(cnt > 0, _window_sum(views, idx - 30, idx) / cnt, 0.0)
    X = pd.DataFrame(feats, index=pd.DatetimeIndex(ts['date'], name='date'))[FEATURE_NAMES]
    y = pd.Series(_window_sum(rev, idx, idx + HORIZON), index=X.index, name='y')
    return X, y


def engineer_features(ts, training=True, min_history=70):
    """
    Returns X, y, dates. With training=True the last 30 days (incomplete
    target) and the first `min_history` days (incomplete windows) are removed.
    """
    X, y = compute_features(ts)
    keep = np.ones(len(X), dtype=bool)
    if training:
        keep[len(X) - HORIZON:] = False
        if keep.sum() - min_history >= 100:
            keep[:min_history] = False
    keep &= (X.sum(axis=1) > 0).to_numpy()
    return X[keep], y[keep], X.index[keep]


def actual_30_day_revenue(ts):
    """Gold standard: the realised revenue for the 30 days starting on each day."""
    _, y = compute_features(ts)
    complete = np.arange(len(y)) <= len(y) - HORIZON
    return y[complete]

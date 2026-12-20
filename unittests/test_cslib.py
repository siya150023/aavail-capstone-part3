import os

import numpy as np
import pandas as pd
import pytest

import cslib


def test_fetch_data_unifies_column_names(data_dir):
    df = cslib.fetch_data(data_dir)
    assert {'price', 'stream_id', 'times_viewed', 'invoice_date'} <= set(df.columns)
    assert 'total_price' not in df.columns and 'StreamID' not in df.columns
    assert df['price'].notna().all()


def test_fetch_data_cleans_invoice_ids(data_dir):
    df = cslib.fetch_data(data_dir)
    assert df['invoice'].str.fullmatch(r"\d+").all()


def test_fetch_data_sorted_by_date(data_dir):
    df = cslib.fetch_data(data_dir)
    assert df['invoice_date'].is_monotonic_increasing


def test_fetch_data_missing_dir():
    with pytest.raises(FileNotFoundError):
        cslib.fetch_data("/does/not/exist")


def test_fetch_data_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        cslib.fetch_data(str(tmp_path))


def test_clean_records_rejects_unknown_columns():
    with pytest.raises(ValueError):
        cslib.clean_records(pd.DataFrame({'foo': [1]}))


def test_aggregate_daily_has_no_gaps(data_dir):
    df = cslib.fetch_data(data_dir)
    ts = cslib.aggregate_daily(df)
    assert (ts['date'].diff().dropna() == pd.Timedelta(days=1)).all()
    assert ts['revenue'].sum() == pytest.approx(df['price'].sum())


def test_aggregate_daily_unknown_country(data_dir):
    with pytest.raises(ValueError):
        cslib.aggregate_daily(cslib.fetch_data(data_dir), country="Atlantis")


def _toy_ts(n=120):
    return pd.DataFrame({'date': pd.date_range("2019-01-01", periods=n), 'purchases': 1,
                         'unique_invoices': 2, 'unique_streams': 1, 'total_views': 3,
                         'revenue': np.arange(n, dtype=float)})


def test_features_only_use_the_past():
    ts = _toy_ts()
    X, y = cslib.compute_features(ts)
    day = 100
    assert X['previous_7'].iloc[day] == ts['revenue'].iloc[day - 7:day].sum()
    assert X['previous_28'].iloc[day] == ts['revenue'].iloc[day - 28:day].sum()
    assert y.iloc[day] == ts['revenue'].iloc[day:day + 30].sum()
    assert X['recent_invoices'].iloc[day] == 2


def test_features_unchanged_by_future_data():
    ts = _toy_ts()
    X_full, _ = cslib.compute_features(ts)
    X_cut, _ = cslib.compute_features(ts.iloc[:90])
    pd.testing.assert_frame_equal(X_full.iloc[:90], X_cut)


def test_training_trims_incomplete_target_window():
    X, y, dates = cslib.engineer_features(_toy_ts(200), training=True)
    assert dates.max() == pd.Timestamp("2019-01-01") + pd.Timedelta(days=200 - 31)
    Xp, _, dp = cslib.engineer_features(_toy_ts(200), training=False)
    assert len(dp) > len(dates)


def test_actual_30_day_revenue_only_complete_windows():
    y = cslib.actual_30_day_revenue(_toy_ts(100))
    assert len(y) == 71


def test_all_series_end_on_the_same_day():
    rows = [{'country': 'A', 'invoice': '1', 'price': 1.0, 'stream_id': 's', 'times_viewed': 1,
             'year': 2019, 'month': 1, 'day': 1},
            {'country': 'A', 'invoice': '2', 'price': 1.0, 'stream_id': 's', 'times_viewed': 1,
             'year': 2019, 'month': 1, 'day': 5},
            {'country': 'B', 'invoice': '3', 'price': 1.0, 'stream_id': 's', 'times_viewed': 1,
             'year': 2019, 'month': 1, 'day': 2}]
    ts = cslib.build_ts(cslib.clean_records(pd.DataFrame(rows)))
    assert {t['date'].max() for t in ts.values()} == {pd.Timestamp("2019-01-05")}

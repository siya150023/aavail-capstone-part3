import os

import pandas as pd
import pytest

import model
from conftest import make_invoices


def test_predict_before_training_raises(sandbox):
    with pytest.raises(model.ModelNotTrained):
        model.model_predict("all", "2019-01-01", test=True)


def test_train_creates_model_files_and_log(sandbox, data_dir):
    out = model.model_train(data_dir, test=True)
    assert out['series'] and out['model_version'] == model.MODEL_VERSION
    assert os.path.exists(sandbox / 'models' / 'model-test.joblib')
    assert os.path.exists(sandbox / 'logs' / 'train-test.log')


def test_train_reports_baseline_comparison(trained):
    bundle, _ = model.model_load(test=True)
    m = next(iter(bundle['models'].values()))['metrics']
    assert {'holdout', 'baseline_naive'} <= set(m)


def test_predict_returns_non_negative_float(trained):
    res = model.model_predict("all", "2019-03-01", test=True)
    assert isinstance(res['y_pred'], float) and res['y_pred'] >= 0
    assert res['model_version'] == model.MODEL_VERSION


def test_predict_is_deterministic(trained):
    a = model.model_predict("all", "2019-03-01", test=True, log=False)['y_pred']
    b = model.model_predict("all", "2019-03-01", test=True, log=False)['y_pred']
    assert a == b


def test_predict_accepts_country_name_variants(trained):
    bundle, _ = model.model_load(test=True)
    key = [k for k in bundle['models'] if k != 'all'][0]
    assert model.model_predict(key.replace("_", " ").upper(), "2019-03-01", test=True)['country'] == key


def test_predict_unknown_country(trained):
    with pytest.raises(ValueError):
        model.model_predict("atlantis", "2019-03-01", test=True)


def test_predict_date_outside_range(trained):
    with pytest.raises(ValueError):
        model.model_predict("all", "2030-01-01", test=True)
    with pytest.raises(ValueError):
        model.model_predict("all", "2010-01-01", test=True)


def test_predict_is_logged(trained):
    from logger import read_logs
    model.model_predict("all", "2019-03-01", test=True)
    log = read_logs('predict', test=True)
    assert len(log) == 1 and log.loc[0, 'country'] == 'all'


def test_extreme_input_flags_outlier(trained):
    _, ts = model.model_load(test=True)
    day = ts['all']['date'].max()
    ok = model.model_predict("all", str((day - pd.Timedelta(days=100)).date()), test=True, log=False)
    assert ok['outlier'] is False
    big = make_invoices(start=str((day + pd.Timedelta(days=1)).date()), days=15, seed=3, shift=1000.0)
    model.model_ingest(big, test=True)
    res = model.model_predict("all", str((day + pd.Timedelta(days=16)).date()), test=True, log=False)
    assert res['outlier'] is True


def test_ingest_extends_prediction_range(trained):
    _, ts = model.model_load(test=True)
    last = ts['all']['date'].max()
    nxt = str((last + pd.Timedelta(days=3)).date())
    with pytest.raises(ValueError):
        model.model_predict("all", nxt, test=True)
    new = make_invoices(start=str((last + pd.Timedelta(days=1)).date()), days=3, seed=5)
    out = model.model_ingest(new, test=True)
    assert out['days_added'] == 3
    assert model.model_predict("all", nxt, test=True)['date'] == nxt


def test_ingest_is_idempotent(trained):
    _, ts = model.model_load(test=True)
    last = ts['all']['date'].max()
    new = make_invoices(start=str((last + pd.Timedelta(days=1)).date()), days=2, seed=5)
    model.model_ingest(new, test=True)
    again = model.model_ingest(new, test=True)
    assert again['days_added'] == 0 and again['days_skipped_already_present'] == 2


def test_ingest_through_date_fills_empty_days(trained):
    _, ts = model.model_load(test=True)
    last = ts['all']['date'].max()
    out = model.model_ingest([], through_date=str((last + pd.Timedelta(days=2)).date()), test=True)
    assert out['days_added'] == 2


def test_retraining_archives_previous_model(sandbox, data_dir):
    model.model_train(data_dir, test=True)
    model.model_train(data_dir, test=True)
    assert len(os.listdir(sandbox / 'models' / 'archive')) == 1


def test_new_model_is_picked_up_without_restart(sandbox, data_dir):
    model.model_train(data_dir, test=True)
    model.model_predict("all", "2019-03-01", test=True, log=False)
    model.model_train(data_dir, test=True)    # overwrites file => mtime changes
    assert model.model_predict("all", "2019-03-01", test=True, log=False)['y_pred'] >= 0


def test_model_beats_nothing_sanity(sandbox, data_dir):
    """tuned model should be in a sane range on easy synthetic data"""
    out = model.model_train(data_dir, test=False, tune=False, countries=['all'])
    assert out['series']['all']['holdout_mape'] < 0.5


def test_train_summary_is_valid_json(sandbox, data_dir):
    import json
    out = model.model_train(data_dir, test=True)
    json.loads(json.dumps(out, allow_nan=False))   # no NaN allowed in api responses

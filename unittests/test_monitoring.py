import json

import numpy as np
import pandas as pd

import model
import monitoring


def _log(entries):
    if not entries:
        return pd.DataFrame(columns=['country', 'y_pred', 'features', 'outlier'])
    rows = [{'country': 'all', 'y_pred': y, 'features': json.dumps(f), 'outlier': 0} for y, f in entries]
    return pd.DataFrame(rows)


def test_not_enough_queries(trained):
    bundle, _ = model.model_load(test=True)
    rep = monitoring.drift_report(bundle, log=_log([]), min_queries=10)
    assert rep['all']['status'] == 'not enough queries'


def test_no_drift_when_inputs_come_from_training_distribution(trained):
    bundle, _ = model.model_load(test=True)
    ref = bundle['models']['all']['baseline']['X_ref']
    pos = np.random.RandomState(0).choice(len(ref), 60, replace=False)
    y = bundle['models']['all']['baseline']['y_ref'][pos]
    log = _log([(yy, ref.iloc[p].to_dict()) for yy, p in zip(y, pos)])
    rep = monitoring.drift_report(bundle, log=log)
    assert rep['all']['drift_detected'] is False


def test_drift_detected_when_inputs_shift(trained):
    bundle, _ = model.model_load(test=True)
    ref = bundle['models']['all']['baseline']['X_ref']
    sample = ref.sample(40, random_state=0) * 5
    y = bundle['models']['all']['baseline']['y_ref'][:40] * 5
    log = _log([(yy, r.to_dict()) for yy, (_, r) in zip(y, sample.iterrows())])
    rep = monitoring.drift_report(bundle, log=log)
    assert rep['all']['drift_detected'] is True
    assert rep['all']['mean_feature_distance'] > monitoring.DRIFT_THRESHOLD

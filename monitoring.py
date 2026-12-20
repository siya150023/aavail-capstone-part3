"""Performance and drift monitoring based on the prediction logs."""
import json

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import cslib
from logger import read_logs

DRIFT_THRESHOLD = 0.5     # normalised Wasserstein distance above which we flag drift
OUTLIER_RATE_THRESHOLD = 0.05


def _features_frame(log):
    feats = pd.DataFrame([json.loads(f) for f in log['features']], index=log.index)
    return feats


def drift_report(bundle, log=None, test=False, min_queries=10):
    """
    Compare what the API *saw* (logged input features and predictions) with the
    training distribution, per country. Distances are normalised by the
    training standard deviation so they are comparable between features.
    """
    log = read_logs('predict', test) if log is None else log
    report = {}
    for key, entry in bundle['models'].items():
        sub = log[log['country'] == key]
        if len(sub) < min_queries:
            report[key] = {'n_queries': int(len(sub)), 'status': 'not enough queries'}
            continue
        feats = _features_frame(sub)
        ref = entry['baseline']['X_ref']
        dist = {c: float(wasserstein_distance(ref[c], feats[c]) / (ref[c].std() or 1.0))
                for c in cslib.FEATURE_NAMES}
        y_ref = entry['baseline']['y_ref']
        pred_dist = float(wasserstein_distance(y_ref, sub['y_pred']) / (y_ref.std() or 1.0))
        outlier_rate = float(sub['outlier'].mean())
        drift = np.mean(list(dist.values())) > DRIFT_THRESHOLD or pred_dist > DRIFT_THRESHOLD
        report[key] = {'n_queries': int(len(sub)),
                       'mean_feature_distance': round(float(np.mean(list(dist.values()))), 3),
                       'feature_distance': {k: round(v, 3) for k, v in dist.items()},
                       'prediction_distance': round(pred_dist, 3),
                       'outlier_rate': round(outlier_rate, 4),
                       'drift_detected': bool(drift),
                       'outlier_alert': bool(outlier_rate > OUTLIER_RATE_THRESHOLD)}
    return report

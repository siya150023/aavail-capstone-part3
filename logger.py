"""Thread/process-friendly CSV logging for training and prediction."""
import csv
import glob
import os
import threading
import time
import uuid
from datetime import date

import pandas as pd

_LOCK = threading.Lock()
TRAIN_COLUMNS = ['unique_id', 'timestamp', 'tag', 'metrics', 'runtime',
                 'model_version', 'model_version_note']
PREDICT_COLUMNS = ['unique_id', 'timestamp', 'country', 'target_date', 'y_pred',
                   'features', 'outlier', 'runtime', 'model_version']


def log_dir():
    path = os.environ.get('LOG_DIR', 'logs')
    os.makedirs(path, exist_ok=True)
    return path


def _log_path(kind, test):
    if test:
        name = "{}-test.log".format(kind)
    else:
        today = date.today()
        name = "{}-{}-{}.log".format(kind, today.year, today.month)
    return os.path.join(log_dir(), name)


def _append(kind, columns, row, test):
    path = _log_path(kind, test)
    with _LOCK:
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as fh:
            writer = csv.writer(fh, delimiter=',')
            if new:
                writer.writerow(columns)
            writer.writerow(row)


def update_train_log(tag, metrics, runtime, model_version, model_version_note, test=False):
    m, s = divmod(runtime, 60)
    h, m = divmod(m, 60)
    _append('train', TRAIN_COLUMNS,
            [uuid.uuid4(), time.time(), tag, metrics, "%d:%02d:%02d" % (h, m, s),
             model_version, model_version_note], test)


def update_predict_log(country, target_date, y_pred, features, outlier, runtime,
                       model_version, test=False):
    _append('predict', PREDICT_COLUMNS,
            [uuid.uuid4(), time.time(), country, target_date, y_pred, features,
             int(bool(outlier)), round(runtime, 5), model_version], test)


def list_logs():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(log_dir(), "*.log")))


def read_logs(kind, test=False):
    """All logs of one kind as a DataFrame (empty if nothing was logged yet)."""
    pattern = "{}-test.log".format(kind) if test else "{}-[0-9]*.log".format(kind)
    files = sorted(glob.glob(os.path.join(log_dir(), pattern)))
    if not files:
        return pd.DataFrame(columns=TRAIN_COLUMNS if kind == 'train' else PREDICT_COLUMNS)
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

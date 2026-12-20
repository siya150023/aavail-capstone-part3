"""
Flask API
  GET  /                health + model info
  POST /train           {"data_dir": "...", "mode": "prod|test", "tune": true}
  POST /predict         {"country": "all", "date": "2019-09-15"}  or year/month/day
                        or {"queries": [ {...}, {...} ]} for a batch
  POST /ingest          {"records": [...], "through_date": "2019-09-14"}
  GET  /logs            list the log files
  GET  /logs/<name>     download one log file
  GET  /drift           drift report built from the prediction logs
"""
import os
import time

from flask import Flask, jsonify, request, send_from_directory

import model
from logger import list_logs, log_dir
from monitoring import drift_report

app = Flask(__name__)
DEFAULT_DATA_DIR = os.environ.get('DATA_DIR', os.path.join('data', 'cs-train'))
LOCK_STALE_SECONDS = 3600


def _error(message, code=400):
    return jsonify({'error': message}), code


def _is_test(payload):
    return str(payload.get('mode', 'prod')).lower() == 'test'


class _TrainLock:
    """File based lock => only one training job at a time, even across gunicorn workers."""

    def __init__(self):
        self.path = os.path.join(model.model_dir(), 'train.lock')

    def __enter__(self):
        if os.path.exists(self.path) and time.time() - os.path.getmtime(self.path) > LOCK_STALE_SECONDS:
            os.remove(self.path)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError("a training job is already running")
        return self

    def __exit__(self, *exc):
        os.close(self.fd)
        os.remove(self.path)


@app.route('/', methods=['GET'])
def health():
    info = {'status': 'ok'}
    try:
        bundle, ts = model.model_load(test=request.args.get('mode') == 'test')
        info.update({'model_version': bundle['version'], 'trained_at': bundle['trained_at'],
                     'data_end': str(ts['all']['date'].max().date()) if 'all' in ts else None,
                     'series': sorted(bundle['models'])})
    except model.ModelNotTrained:
        info['model_version'] = None
    return jsonify(info)


@app.route('/train', methods=['POST'])
def train():
    payload = request.get_json(silent=True) or {}
    data_dir = payload.get('data_dir', DEFAULT_DATA_DIR)
    if not isinstance(data_dir, str):
        return _error("'data_dir' must be a string")
    try:
        with _TrainLock():
            result = model.model_train(data_dir, test=_is_test(payload),
                                       tune=bool(payload.get('tune', True)),
                                       countries=payload.get('countries'))
    except RuntimeError as err:
        return _error(str(err), 409)
    except (FileNotFoundError, ValueError) as err:
        return _error(str(err))
    return jsonify(result)


def _run_query(query, test):
    if not isinstance(query, dict) or 'country' not in query:
        raise ValueError("each query needs a 'country'")
    try:
        date = model.parse_query_date(query)
    except (KeyError, ValueError, TypeError):
        raise ValueError("provide 'date' (YYYY-MM-DD) or 'year', 'month' and 'day'")
    if date != date:  # NaT
        raise ValueError("invalid date")
    return model.model_predict(query['country'], date, test=test)


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("request body must be a json object")
    test = _is_test(payload)
    try:
        if 'queries' in payload:
            queries = payload['queries']
            if not isinstance(queries, list) or not queries:
                return _error("'queries' must be a non-empty list")
            return jsonify({'predictions': [_run_query(q, test) for q in queries]})
        return jsonify(_run_query(payload, test))
    except model.ModelNotTrained as err:
        return _error(str(err), 404)
    except ValueError as err:
        return _error(str(err))


@app.route('/ingest', methods=['POST'])
def ingest():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("request body must be a json object")
    try:
        return jsonify(model.model_ingest(payload.get('records'), payload.get('through_date'),
                                          test=_is_test(payload)))
    except model.ModelNotTrained as err:
        return _error(str(err), 404)
    except (ValueError, KeyError) as err:
        return _error(str(err))


@app.route('/logs', methods=['GET'])
def logs():
    return jsonify({'logs': list_logs()})


@app.route('/logs/<path:filename>', methods=['GET'])
def get_log(filename):
    if filename not in list_logs():        # whitelist => no path traversal
        return _error("file '{}' does not exist".format(filename), 404)
    return send_from_directory(os.path.abspath(log_dir()), filename, mimetype='text/plain')


@app.route('/drift', methods=['GET'])
def drift():
    test = request.args.get('mode') == 'test'
    try:
        bundle, _ = model.model_load(test)
    except model.ModelNotTrained as err:
        return _error(str(err), 404)
    return jsonify(drift_report(bundle, test=test))


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8080)), debug=False)

import json

import pytest

import app as api


@pytest.fixture()
def client(sandbox):
    api.app.config['TESTING'] = True
    return api.app.test_client()


@pytest.fixture()
def tclient(client, data_dir):
    r = client.post('/train', json={'data_dir': data_dir, 'mode': 'test'})
    assert r.status_code == 200
    return client


def test_health_without_model(client):
    r = client.get('/')
    assert r.status_code == 200 and r.get_json()['model_version'] is None


def test_train_bad_dir(client):
    r = client.post('/train', json={'data_dir': '/nope', 'mode': 'test'})
    assert r.status_code == 400 and 'error' in r.get_json()


def test_train_rejects_non_string_dir(client):
    assert client.post('/train', json={'data_dir': 5}).status_code == 400


def test_train_ok(tclient):
    assert tclient.get('/?mode=test').get_json()['model_version']


def test_train_lock_returns_409(client, data_dir, sandbox):
    import os
    os.makedirs(sandbox / 'models', exist_ok=True)
    (sandbox / 'models' / 'train.lock').write_text('x')
    r = client.post('/train', json={'data_dir': data_dir, 'mode': 'test'})
    assert r.status_code == 409


def test_predict_before_training_404(client):
    r = client.post('/predict', json={'country': 'all', 'date': '2019-01-01', 'mode': 'test'})
    assert r.status_code == 404


@pytest.mark.parametrize("payload", [
    {}, {'country': 'all'}, {'country': 'all', 'date': 'not-a-date'},
    {'country': 'all', 'year': '2019', 'month': '13', 'day': '40'},
    {'country': 'atlantis', 'date': '2019-03-01'}, {'queries': []}, {'queries': ['x']}])
def test_predict_bad_input_400(tclient, payload):
    payload = dict(payload, mode='test')
    assert tclient.post('/predict', json=payload).status_code == 400


def test_predict_not_json(tclient):
    assert tclient.post('/predict', data='hello').status_code == 400


def test_predict_ok_date_and_ymd(tclient):
    a = tclient.post('/predict', json={'country': 'all', 'date': '2019-03-01', 'mode': 'test'})
    b = tclient.post('/predict', json={'country': 'all', 'year': '2019', 'month': '03', 'day': '01', 'mode': 'test'})
    assert a.status_code == b.status_code == 200
    assert a.get_json()['y_pred'] == b.get_json()['y_pred']


def test_predict_batch(tclient):
    qs = [{'country': 'all', 'date': '2019-03-0{}'.format(i)} for i in range(1, 5)]
    r = tclient.post('/predict', json={'queries': qs, 'mode': 'test'})
    assert r.status_code == 200 and len(r.get_json()['predictions']) == 4


def test_ingest_endpoint(tclient):
    health = tclient.get('/?mode=test').get_json()
    r = tclient.post('/ingest', json={'records': [], 'through_date': '2030-01-01', 'mode': 'test'})
    assert r.status_code == 200 and r.get_json()['days_added'] > 0
    assert tclient.post('/ingest', json={'mode': 'test'}).status_code == 400


def test_logs_list_and_download(tclient):
    tclient.post('/predict', json={'country': 'all', 'date': '2019-03-01', 'mode': 'test'})
    names = tclient.get('/logs').get_json()['logs']
    assert 'predict-test.log' in names and 'train-test.log' in names
    r = tclient.get('/logs/predict-test.log')
    assert r.status_code == 200 and b'y_pred' in r.data


@pytest.mark.parametrize("name", ["../app.py", "..%2Fapp.py", "nope.log", "%2Fetc%2Fpasswd"])
def test_logs_no_path_traversal(tclient, name):
    assert tclient.get('/logs/' + name, follow_redirects=True).status_code == 404


def test_drift_endpoint(tclient):
    for i in range(1, 13):
        tclient.post('/predict', json={'country': 'all', 'date': '2019-03-{:02d}'.format(i), 'mode': 'test'})
    rep = tclient.get('/drift?mode=test').get_json()
    assert rep['all']['n_queries'] == 12 and 'drift_detected' in rep['all']

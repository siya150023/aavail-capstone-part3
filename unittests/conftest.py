import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def make_invoices(start="2018-01-01", days=500, seed=0, countries=("United Kingdom", "France", "Germany"),
                  legacy_names=True, shift=1.0):
    """Synthetic invoices with trend + weekly seasonality + noise."""
    import pandas as pd
    rng = np.random.RandomState(seed)
    rows, invoice = [], 100000
    for i, day in enumerate(pd.date_range(start, periods=days, freq='D')):
        for c, weight in zip(countries, (5, 2, 1)):
            n = max(int(rng.poisson(weight * (1 + 0.002 * i) * (0.5 if day.dayofweek >= 5 else 1.0))), 0)
            for _ in range(n):
                invoice += 1
                for s in range(rng.randint(1, 4)):
                    price = round(float(rng.gamma(2.0, 3.0)) * shift, 2)
                    rec = {"country": c, "customer_id": float(rng.randint(10000, 10100)),
                           "invoice": "{}{}".format(rng.choice(["", "C", "A"]), invoice),
                           "year": str(day.year), "month": str(day.month).zfill(2),
                           "day": str(day.day).zfill(2)}
                    if legacy_names and i % 2:
                        rec.update({"total_price": price, "StreamID": str(rng.randint(100, 120)),
                                    "TimesViewed": int(rng.randint(1, 5))})
                    else:
                        rec.update({"price": price, "stream_id": str(rng.randint(100, 120)),
                                    "times_viewed": int(rng.randint(1, 5))})
                    rows.append(rec)
    return rows


def write_monthly(rows, directory):
    os.makedirs(directory, exist_ok=True)
    by_month = {}
    for r in rows:
        by_month.setdefault((r['year'], r['month']), []).append(r)
    for (y, m), recs in by_month.items():
        with open(os.path.join(directory, "invoices-{}-{}.json".format(y, m)), 'w') as fh:
            json.dump(recs, fh)


@pytest.fixture(scope="session")
def invoice_rows():
    return make_invoices()


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory, invoice_rows):
    d = str(tmp_path_factory.mktemp("data"))
    write_monthly(invoice_rows, d)
    return d


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Isolated model + log directories for every test."""
    monkeypatch.setenv('MODEL_DIR', str(tmp_path / 'models'))
    monkeypatch.setenv('LOG_DIR', str(tmp_path / 'logs'))
    return tmp_path


@pytest.fixture()
def trained(sandbox, data_dir):
    import model
    model.model_train(data_dir, test=True)
    return sandbox

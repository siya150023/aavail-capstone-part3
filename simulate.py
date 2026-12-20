"""
Simulate production: replay the 'cs-production' months day by day against the API.

for every simulated day d:
    1. ingest the invoices of day d-1 (the newest data we would really have)
    2. (every --retrain-every days) re-train on everything seen so far
    3. ask the API for the 30-day revenue forecast starting on d, for each series
Predictions are logged by the API itself (logs/predict-*.log); analysis.py
compares them to the realised revenue afterwards.

usage:  python simulate.py --base-url http://localhost:8080
"""
import argparse
import json
import os
import shutil
import time

import pandas as pd
import requests

import cslib


def post(url, payload, timeout=1800):
    r = requests.post(url, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError("{} -> {} {}".format(url, r.status_code, r.text[:300]))
    return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='http://localhost:8080')
    ap.add_argument('--train-dir', default=os.path.join('data', 'cs-train'))
    ap.add_argument('--prod-dir', default=os.path.join('data', 'cs-production'))
    ap.add_argument('--live-dir', default=os.path.join('data', 'live'))
    ap.add_argument('--retrain-every', type=int, default=7, help='days between re-trainings (0 = never)')
    ap.add_argument('--countries', nargs='*', default=None, help='default: every series of the model')
    ap.add_argument('--skip-initial-train', action='store_true')
    args = ap.parse_args()

    prod = cslib.fetch_data(args.prod_dir)
    first, last = prod['invoice_date'].min(), prod['invoice_date'].max()
    stop = last - pd.Timedelta(days=cslib.HORIZON - 1)   # last day whose 30 day outcome is fully known
    payload_cols = [c for c in prod.columns if c != 'invoice_date']
    records_by_day = {d: g[payload_cols].astype(object).where(g[payload_cols].notna(), None).to_dict('records')
                      for d, g in prod.groupby('invoice_date')}

    # the "live" directory = training files + the production rows seen so far
    if os.path.isdir(args.live_dir):
        shutil.rmtree(args.live_dir)
    os.makedirs(args.live_dir)
    for f in os.listdir(args.train_dir):
        if f.endswith('.json'):
            os.symlink(os.path.abspath(os.path.join(args.train_dir, f)), os.path.join(args.live_dir, f))
    live_file = os.path.join(args.live_dir, 'invoices-production-so-far.json')

    if not args.skip_initial_train:
        t = time.time()
        res = post(args.base_url + '/train', {'data_dir': args.train_dir, 'tune': True})
        print("initial training done in {:.0f}s (data until {})".format(time.time() - t, res['data_end']))

    series = args.countries or list(requests.get(args.base_url + '/').json()['series'])
    print("simulating {} -> {} for {} series".format(first.date(), stop.date(), len(series)))
    day, n_days, since_retrain = first, 0, 0
    while day <= stop:
        yesterday = day - pd.Timedelta(days=1)
        recs = records_by_day.get(yesterday, [])
        post(args.base_url + '/ingest', {'records': recs,
                                         'through_date': str(yesterday.date())})
        if args.retrain_every and since_retrain >= args.retrain_every:
            seen = prod[prod['invoice_date'] < day]
            seen.drop(columns=['invoice_date']).to_json(live_file, orient='records')
            res = post(args.base_url + '/train', {'data_dir': args.live_dir, 'tune': False})
            print("  {}: re-trained in {:.0f}s on data until {}".format(day.date(), res['runtime_seconds'], res['data_end']))
            since_retrain = 0
        post(args.base_url + '/predict', {'queries': [{'country': c, 'date': str(day.date())} for c in series]})
        day += pd.Timedelta(days=1)
        n_days += 1
        since_retrain += 1
    print("done: {} days x {} series".format(n_days, len(series)))


if __name__ == '__main__':
    main()

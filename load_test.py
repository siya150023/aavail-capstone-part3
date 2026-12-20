"""
Tiny load test for /predict:  python load_test.py --url http://localhost:8080 --requests 600 --workers 20
Reports throughput, latency percentiles and error rate (exit code 1 if errors / slow p95).
"""
import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def one(args):
    url, i, series = args
    payload = {'country': series[i % len(series)], 'date': '2019-09-{:02d}'.format(i % 28 + 1)}
    t = time.time()
    try:
        ok = requests.post(url + '/predict', json=payload, timeout=60).status_code == 200
    except requests.RequestException:
        ok = False
    return ok, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://localhost:8080')
    ap.add_argument('--requests', type=int, default=600)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--max-p95', type=float, default=1.0, help='seconds')
    a = ap.parse_args()
    series = requests.get(a.url + '/').json()['series']
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, [(a.url, i, series) for i in range(a.requests)]))
    wall = time.time() - t0
    lat = sorted(l for _, l in res)
    errors = sum(1 for ok, _ in res if not ok)
    out = {'requests': a.requests, 'workers': a.workers, 'throughput_rps': round(a.requests / wall, 1),
           'p50_ms': round(1000 * statistics.median(lat), 1), 'p95_ms': round(1000 * lat[int(.95 * len(lat)) - 1], 1),
           'max_ms': round(1000 * lat[-1], 1), 'errors': errors}
    print(out)
    sys.exit(1 if errors or out['p95_ms'] > 1000 * a.max_p95 else 0)


if __name__ == '__main__':
    main()

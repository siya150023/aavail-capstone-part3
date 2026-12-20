"""
Post-production analysis: relate model performance to the business metric.

Business question: "can leadership trust the 30-day revenue forecast?"
Business metric (assumption, adjustable with --tolerance): a forecast is *useful* when it is
within +-TOLERANCE of the revenue that was really booked in the following 30 days.

Inputs : prediction logs written by the API (logs/predict-*.log) + the raw invoices (gold standard)
Outputs: reports/results.json, reports/country_metrics.csv, reports/figures/*.png

usage:  python analysis.py [--tolerance 0.2] [--out reports]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import cslib
import model
from logger import read_logs
from monitoring import drift_report


def build_results(log, truth_ts, tolerance):
    """Join logged predictions to the realised 30 day revenue and the naive baseline."""
    log = log.drop_duplicates(['country', 'target_date'], keep='last').copy()
    log['date'] = pd.to_datetime(log['target_date'])
    parts = []
    for key, ts in truth_ts.items():
        X, y = cslib.compute_features(ts)
        complete = np.arange(len(y)) <= len(y) - cslib.HORIZON
        frame = pd.DataFrame({'y_true': y[complete], 'y_naive': (X['previous_28'] * cslib.HORIZON / 28.0)[complete]})
        frame['country'] = key
        parts.append(frame.reset_index())
    truth = pd.concat(parts)
    df = log.merge(truth, on=['country', 'date'], how='inner')
    df['error'] = df['y_pred'] - df['y_true']
    df['ape'] = np.where(df['y_true'] > 0, df['error'].abs() / df['y_true'].where(df['y_true'] > 0), np.nan)
    df['ape_naive'] = np.where(df['y_true'] > 0, (df['y_naive'] - df['y_true']).abs() / df['y_true'].where(df['y_true'] > 0), np.nan)
    df['within'] = df['ape'] <= tolerance
    df['within_naive'] = df['ape_naive'] <= tolerance
    feats = pd.DataFrame([json.loads(f) for f in df['features']], index=df.index)
    df['volatility'] = (feats['previous_7'] * 4 / feats['previous_28'].replace(0, np.nan) - 1).abs()
    return df


def per_country(df, truth_ts):
    rows = []
    for key, g in df.groupby('country'):
        nz = g[g['y_true'] > 0]
        rows.append({'series': key, 'n_forecasts': len(g),
                     'mean_30d_revenue': g['y_true'].mean(),
                     'share_of_total_revenue': truth_ts[key]['revenue'].sum() / truth_ts['all']['revenue'].sum(),
                     'mape': nz['ape'].mean(), 'median_ape': nz['ape'].median(),
                     'mape_naive': nz['ape_naive'].mean(),
                     'rmse': float(np.sqrt((g['error'] ** 2).mean())),
                     'bias_pct': g['error'].sum() / g['y_true'].sum(),
                     'pct_within_tolerance': g['within'].mean(),
                     'pct_within_tolerance_naive': g['within_naive'].mean()})
    return pd.DataFrame(rows).sort_values('mean_30d_revenue', ascending=False).reset_index(drop=True)


def make_figures(df, table, out, tolerance):
    os.makedirs(out, exist_ok=True)
    # 1. projected vs known 30 day revenue
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, key in zip(axes, ['all', 'united_kingdom']):
        g = df[df['country'] == key].sort_values('date')
        ax.plot(g['date'], g['y_true'], label='actual (gold standard)', color='black')
        ax.plot(g['date'], g['y_pred'], label='model forecast', color='royalblue')
        ax.plot(g['date'], g['y_naive'], label='naive baseline', color='slategrey', ls=':')
        ax.fill_between(g['date'], g['y_true'] * (1 - tolerance), g['y_true'] * (1 + tolerance),
                        color='darkorange', alpha=.15, label='+-{:.0%} tolerance'.format(tolerance))
        ax.set_title(key); ax.set_ylabel('30 day revenue')
    axes[0].legend(loc='best', fontsize=8)
    fig.suptitle('Projected vs. known 30-day revenue (daily forecasts, Aug-Nov 2019)')
    fig.tight_layout(); fig.savefig(os.path.join(out, '1_forecast_vs_actual.png'), dpi=130); plt.close(fig)

    # 2. performance per country vs naive
    fig, ax = plt.subplots(figsize=(10, 4.5))
    t = table[table['series'] != 'all']
    x = np.arange(len(t))
    ax.bar(x - .2, t['median_ape'], .4, label='model (median APE)', color='royalblue')
    ax.bar(x + .2, t['mape_naive'].clip(upper=3), .4, label='naive (MAPE, capped at 3)', color='slategrey')
    ax.axhline(tolerance, color='darkorange', ls='--', label='business tolerance')
    ax.set_xticks(x); ax.set_xticklabels(t['series'], rotation=35, ha='right'); ax.set_ylabel('relative error')
    ax.set_yscale('log'); ax.legend(); ax.set_title('Forecast error per country')
    fig.tight_layout(); fig.savefig(os.path.join(out, '2_error_per_country.png'), dpi=130); plt.close(fig)

    # 3. revenue size vs error  (the core model-performance <-> business relationship)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(table['mean_30d_revenue'], table['median_ape'], s=60, color='royalblue')
    for _, r in table.iterrows():
        ax.annotate(r['series'], (r['mean_30d_revenue'], r['median_ape']), fontsize=8, xytext=(4, 4), textcoords='offset points')
    ax.axhline(tolerance, color='darkorange', ls='--'); ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('mean 30-day revenue of the series'); ax.set_ylabel('median absolute % error')
    ax.set_title('Bigger revenue streams are easier to forecast')
    fig.tight_layout(); fig.savefig(os.path.join(out, '3_revenue_vs_error.png'), dpi=130); plt.close(fig)

    # 4. business metric through time
    g = df[df['country'] == 'all'].sort_values('date').set_index('date')
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(g['within'].astype(float).rolling(14).mean(), label='model', color='royalblue')
    ax.plot(g['within_naive'].astype(float).rolling(14).mean(), label='naive', color='slategrey', ls=':')
    ax.set_ylim(-.02, 1.02); ax.set_ylabel('share within tolerance (14d rolling)')
    ax.set_title("Business metric over time ('all' series)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, '4_business_metric_over_time.png'), dpi=130); plt.close(fig)

    # 5. predicted vs actual scatter, all series (log-log)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    d = df[(df['y_true'] > 0) & (df['y_pred'] > 0)]
    ax.scatter(d['y_true'], d['y_pred'], s=6, alpha=.4)
    lim = [d[['y_true', 'y_pred']].min().min(), d[['y_true', 'y_pred']].max().max()]
    ax.plot(lim, lim, color='black', lw=1); ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('actual'); ax.set_ylabel('predicted'); ax.set_title('Predicted vs actual (all series)')
    fig.tight_layout(); fig.savefig(os.path.join(out, '5_pred_vs_actual.png'), dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tolerance', type=float, default=0.20)
    ap.add_argument('--out', default='reports')
    ap.add_argument('--data-dirs', nargs='*', default=[os.path.join('data', 'cs-train'), os.path.join('data', 'cs-production')])
    args = ap.parse_args()

    log = read_logs('predict')
    if log.empty:
        raise SystemExit("no prediction logs found - run simulate.py first")
    frames = [cslib.fetch_data(d) for d in args.data_dirs]
    full = pd.concat(frames, ignore_index=True)
    truth_ts = cslib.build_ts(full)
    df = build_results(log, truth_ts, args.tolerance)
    table = per_country(df, truth_ts)
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(os.path.join(args.out, 'country_metrics.csv'), index=False)
    make_figures(df, table, os.path.join(args.out, 'figures'), args.tolerance)

    allg = df[df['country'] == 'all']
    rho, p = spearmanr(table['mean_30d_revenue'], table['median_ape'])
    df['month'] = df['date'].dt.to_period('M').astype(str)
    monthly = df[df['country'] == 'all'].groupby('month').agg(mape=('ape', 'mean'), within=('within', 'mean'),
                                                              bias=('error', 'sum'), actual=('y_true', 'sum'))
    monthly['bias_pct'] = monthly['bias'] / monthly['actual']
    vol = df[df['country'] == 'all']
    vol_rho = spearmanr(vol['volatility'].fillna(0), vol['ape'].fillna(0))
    outliers = df.groupby('outlier')['ape'].median().to_dict()
    bundle, _ = model.model_load()
    drift = drift_report(bundle, log=log)
    results = {
        'tolerance': args.tolerance, 'n_forecasts': int(len(df)),
        'period': [str(df['date'].min().date()), str(df['date'].max().date())],
        'all_series': {'mape': float(allg['ape'].mean()), 'median_ape': float(allg['ape'].median()),
                       'rmse': float(np.sqrt((allg['error'] ** 2).mean())),
                       'bias_pct': float(allg['error'].sum() / allg['y_true'].sum()),
                       'pct_within_tolerance': float(allg['within'].mean()),
                       'naive_mape': float(allg['ape_naive'].mean()),
                       'naive_pct_within_tolerance': float(allg['within_naive'].mean())},
        'revenue_size_vs_error_spearman': {'rho': float(rho), 'p': float(p)},
        'volatility_vs_error_spearman_all': {'rho': float(vol_rho[0]), 'p': float(vol_rho[1])},
        'median_ape_by_outlier_flag': {str(k): float(v) for k, v in outliers.items()},
        'monthly_all': monthly.round(4).reset_index().to_dict('records'),
        'drift_flagged_series': [k for k, v in drift.items() if v.get('drift_detected')],
        'drift_summary': {k: {kk: vv for kk, vv in v.items() if kk != 'feature_distance'} for k, v in drift.items()},
    }
    with open(os.path.join(args.out, 'results.json'), 'w') as fh:
        json.dump(results, fh, indent=2, default=float)
    pd.set_option('display.width', 200)
    print(table.round(3).to_string())
    print(json.dumps({k: v for k, v in results.items() if k != 'drift_summary'}, indent=2, default=float))


if __name__ == '__main__':
    main()

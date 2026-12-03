"""Paired Validation test: Item-CF vs CF + CBF 0.3, using Experiment 8 results.

Run in repository root (PowerShell):
  & $PY scripts/experiment_30k_cf_cbf_significance.py `
      --results-dir results_candidates_light_30k `
      --out-dir results_cf_cbf_significance_30k --bootstrap 3000

No retraining. Does not read/evaluate Test targets.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

BASE = 'cf_only'
NEW = 'light_cf_cb_0.3'
METRICS = ('recall@5', 'recall@10', 'ndcg@10')


def paired_ci(diff: np.ndarray, rng: np.random.Generator, nboot: int, chunk_size: int = 60):
    n = diff.size
    values = np.empty(nboot, dtype=float)
    for start in range(0, nboot, chunk_size):
        count = min(chunk_size, nboot - start)
        ids = rng.integers(0, n, size=(count, n))
        values[start:start+count] = diff[ids].mean(axis=1)
    return np.quantile(values, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', default='results_candidates_light_30k')
    parser.add_argument('--out-dir', default='results_cf_cbf_significance_30k')
    parser.add_argument('--bootstrap', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error('--bootstrap must be at least 100')
    path = Path(args.results_dir) / 'user_level_validation.csv'
    if not path.is_file():
        parser.error(f'File not found: {path}. Run experiment_30k_candidates_light.py first.')
    df = pd.read_csv(path, encoding='utf-8-sig')
    required = {'user_id','train_pos','validation_positive'} | {f'{name}__{metric}' for name in (BASE, NEW) for metric in METRICS}
    missing = required - set(df.columns)
    if missing:
        parser.error(f'Required columns missing: {sorted(missing)}; found: {list(df.columns)[:15]}')
    if df.user_id.duplicated().any():
        parser.error('Duplicate user_id; expected one paired row per Validation user')
    if df.empty or (df.validation_positive <= 0).any():
        parser.error('No users or users with zero validation positives')
    for metric in METRICS:
        for variant in (BASE,NEW):
            col = f'{variant}__{metric}'
            df[col] = pd.to_numeric(df[col], errors='raise')
            if not np.isfinite(df[col]).all():
                parser.error(f'Nonfinite values: {col}')
            if ((df[col] < -1e-10) | (df[col] > 1+1e-10)).any():
                parser.error(f'Values outside [0,1]: {col}')

    rng = np.random.default_rng(args.seed)
    rows = []
    deltas = df[['user_id','train_pos','validation_positive']].copy()
    for metric in METRICS:
        a = df[f'{BASE}__{metric}'].to_numpy(dtype=float)
        b = df[f'{NEW}__{metric}'].to_numpy(dtype=float)
        delta = b-a
        deltas[f'{metric}_cf_only'] = a
        deltas[f'{metric}_cf_plus_cbf'] = b
        deltas[f'{metric}_difference'] = delta
        positive = int((delta > 1e-12).sum())
        negative = int((delta < -1e-12).sum())
        unchanged = len(delta)-positive-negative
        nonzero = delta[np.abs(delta)>1e-12]
        p_w = float(wilcoxon(nonzero, alternative='two-sided', method='auto').pvalue) if len(nonzero) else 1.0
        p_sign = float(binomtest(positive,positive+negative,0.5).pvalue) if positive+negative else 1.0
        low,high = paired_ci(delta,rng,args.bootstrap)
        rows.append(dict(metric=metric, users=len(delta), mean_cf=float(a.mean()),
                         mean_cf_plus_cbf=float(b.mean()), mean_difference=float(delta.mean()),
                         relative_improvement_pct=(float(100*delta.mean()/a.mean()) if a.mean() else None),
                         ci95_low=float(low),ci95_high=float(high),
                         users_better=positive,users_worse=negative,users_unchanged=unchanged,
                         wilcoxon_p=p_w,sign_test_p=p_sign))
    out=Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'paired_comparison.csv',index=False,encoding='utf-8-sig')
    deltas.to_csv(out/'user_differences.csv',index=False,encoding='utf-8-sig')
    metadata = dict(analysis='Validation paired comparison, same users',baseline=BASE,alternative=NEW,
                    bootstrap_iterations=args.bootstrap,random_seed=args.seed,users=len(df),
                    primary_metric='recall@10', secondary_metrics=['ndcg@10','recall@5'],
                    warnings=['CF+CBF 0.3 was selected after inspecting the same Validation; reported confidence intervals and p-values are descriptive, not independent confirmation.',
                              'Compare practical size of improvement, not only p-values.',
                              'No Test labels read or evaluated.',
                              'Observed positive reviews are incomplete relevance labels.'])
    (out/'experiment_info.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n=== PAIRED VALIDATION: CF-only vs CF+CBF 0.3 ===')
    print(pd.DataFrame(rows).round(6).to_string(index=False))
    print('\nSaved:',out.resolve())

if __name__=='__main__':
    main()

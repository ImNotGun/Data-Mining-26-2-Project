"""Validation-only controlled experiment: number of CF candidates in Hybrid.

Run from project root:
    python scripts/experiment_candidate_sizes.py --results-dir results_smoke \
        --out-dir results_candidate_experiment

Keeps fitted model, users, train split, weights, and final K fixed. Only N changes.
Never reads test targets or modifies the original experiment outputs.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import Config
from src import data as D, preprocess as P
from src.models import RerankHybrid
from run_pipeline import fit_all


def one_user_metrics(top: np.ndarray, truth: np.ndarray, k: int) -> tuple[float, float, int]:
    recommended = top[:k]
    rel = np.isin(recommended, truth)
    hits = int(rel.sum())
    recall = hits / len(truth)
    discounts = 1 / np.log2(np.arange(2, len(recommended) + 2))
    ideal_discounts = 1 / np.log2(np.arange(2, min(k, len(truth)) + 2))
    ndcg = float(np.dot(rel, discounts) / ideal_discounts.sum()) if len(ideal_discounts) else 0.0
    return recall, ndcg, hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-dir', default='results_smoke')
    ap.add_argument('--out-dir', default='results_candidate_experiment')
    ap.add_argument('--candidate-sizes', type=int, nargs='+', default=[50, 100, 200, 300])
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--weights', choices=['accuracy', 'tail_aware'], default='accuracy')
    args = ap.parse_args()
    if args.batch_size < 1 or any(x < 20 for x in args.candidate_sizes):
        ap.error('batch-size must be >= 1, candidate-sizes must be >= 20')

    orig = Path(args.results_dir)
    config_file, chosen_file = orig / 'config.json', orig / 'chosen_params.json'
    if not config_file.exists() or not chosen_file.exists():
        ap.error(f'Missing {config_file} or {chosen_file}; run run_pipeline.py first')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(**json.loads(config_file.read_text(encoding='utf-8')))
    chosen = json.loads(chosen_file.read_text(encoding='utf-8'))
    weights = {str(k): float(v) for k, v in chosen[f'weights_{args.weights}'].items()}
    baseline_n = int(chosen['n_candidates'])
    ns = sorted(set(args.candidate_sizes) | {baseline_n})

    print('1/3 Reconstructing original Train/Validation split...', flush=True)
    # Preprocessor writes only to our NEW output dir, preserving original experiment.
    reviews, titles, meta, _ = P.run(cfg, str(out))
    ds = D.build_dataset_from_reviews(reviews, titles, meta)
    del reviews
    ns = [n for n in ns if n <= ds.n_items]
    if baseline_n not in ns:
        ap.error(f'Original N={baseline_n} exceeds catalog size={ds.n_items}')

    X = ds.confidence(['train'])
    seen = ds.seen(['train'])
    truth = ds.targets('val')
    users = np.flatnonzero(np.diff(truth.indptr) > 0)
    print(f'  users={len(users)} games={ds.n_items} N={ns} weights={weights}', flush=True)
    print('2/3 Fitting the ORIGINAL selected models on Train only...', flush=True)
    comps = fit_all(cfg, ds, X, int(chosen['k']), float(chosen['min_support']), int(chosen['cf_neighbors']))
    cnt = np.asarray((X > 0).sum(axis=0)).ravel()
    cold = cnt < np.quantile(cnt, cfg.cold_quantile)
    hybrids = {
        n: RerankHybrid(comps['cf'], comps, seen, n, cold, cfg.cold_boost, weights)
        for n in ns
    }
    # Calculate scores for each candidate size on precisely the same users.
    print('3/3 Comparing Top-10/20 ranking on Validation...', flush=True)
    rows = []
    for start in range(0, len(users), args.batch_size):
        batch = users[start:start + args.batch_size]
        # Batch computation explicitly independent of validation target information.
        # Each N uses same CF/CBF/Apriori/Kmeans model, weights, normalization method.
        predictions = {}
        candidates = {}
        for n, hyb in hybrids.items():
            prep = hyb.prepare(batch)
            predictions[n] = RerankHybrid.ranked_items(prep, weights, 20)
            candidates[n] = (prep['cand'], prep['valid'])
        for j, user_idx in enumerate(batch):
            target = truth.indices[truth.indptr[user_idx]:truth.indptr[user_idx + 1]]
            row = {'user_id': int(ds.user_ids[user_idx]), 'val_positive': len(target),
                   'train_positive': int(X.indptr[user_idx + 1] - X.indptr[user_idx])}
            for n in ns:
                valid_cand = candidates[n][0][j][candidates[n][1][j]]
                row[f'candidate_hits_{n}'] = int(np.isin(target, valid_cand).sum())
                row[f'candidate_count_{n}'] = int(len(valid_cand))
                for k in (10, 20):
                    recall, ndcg, hit = one_user_metrics(predictions[n][j], target, k)
                    row[f'recall@{k}_{n}'] = recall
                    row[f'ndcg@{k}_{n}'] = ndcg
                    row[f'hits@{k}_{n}'] = hit
            rows.append(row)
        if start == 0 or (start // args.batch_size) % 5 == 0:
            print(f'  evaluated {min(start + len(batch), len(users))}/{len(users)}', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / 'candidate_experiment_user_level.csv', index=False, encoding='utf-8-sig')
    summary = []
    for n in ns:
        d = {'candidate_size': n, 'users': len(df),
             'avg_actual_candidates': float(df[f'candidate_count_{n}'].mean()),
             'candidate_recall_micro': float(df[f'candidate_hits_{n}'].sum() / df.val_positive.sum()),
             'candidate_recall_macro': float((df[f'candidate_hits_{n}'] / df.val_positive).mean())}
        for k in (10, 20):
            d[f'recall@{k}'] = float(df[f'recall@{k}_{n}'].mean())
            d[f'ndcg@{k}'] = float(df[f'ndcg@{k}_{n}'].mean())
            d[f'delta_recall@{k}_vs_{baseline_n}'] = float((df[f'recall@{k}_{n}'] - df[f'recall@{k}_{baseline_n}']).mean())
            d[f'delta_ndcg@{k}_vs_{baseline_n}'] = float((df[f'ndcg@{k}_{n}'] - df[f'ndcg@{k}_{baseline_n}']).mean())
            d[f'users_better_recall@{k}_vs_{baseline_n}'] = int((df[f'recall@{k}_{n}'] > df[f'recall@{k}_{baseline_n}']).sum())
            d[f'users_worse_recall@{k}_vs_{baseline_n}'] = int((df[f'recall@{k}_{n}'] < df[f'recall@{k}_{baseline_n}']).sum())
        summary.append(d)
    report = pd.DataFrame(summary)
    report.to_csv(out / 'candidate_experiment_summary.csv', index=False, encoding='utf-8-sig')
    info = {'based_on': str(orig), 'split': 'validation', 'n_users': int(len(users)),
            'game_count': int(ds.n_items), 'candidate_sizes': ns, 'reference_candidate_size': baseline_n,
            'weights': weights, 'cf_neighbors': int(chosen['cf_neighbors']),
            'metrics': 'macro-average over users with positive validation targets',
            'note': 'CF model and all learned components are fixed; candidate N changes only. No test evaluation.'}
    (out / 'experiment_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    cols = ['candidate_size', 'candidate_recall_micro', 'recall@10', 'ndcg@10', 'recall@20', 'ndcg@20',
            f'delta_recall@10_vs_{baseline_n}', f'delta_ndcg@10_vs_{baseline_n}']
    print('\n=== FINAL VALIDATION COMPARISON (all metrics as fractions) ===')
    print(report[cols].round(5).to_string(index=False))
    print(f'\nSaved files to {out.resolve()}')


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    main()

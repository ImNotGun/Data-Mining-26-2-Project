"""Validation-only diagnosis of user history and ItemCF candidate bottlenecks.

Run from repository root after the same run_pipeline.py quick experiment.
Does not modify models, tune parameters, inspect Test targets, or change existing results.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

# Allow `python scripts/diagnose_cf_bottleneck.py` from repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import Config
from src import data as D, preprocess as P
from src.models import RerankHybrid
from run_pipeline import fit_all


def metrics(top, target, k):
    rel = np.isin(top[:k], target)
    hits = int(rel.sum())
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    idcg = discount[:min(len(target), k)].sum()
    return hits / len(target), float((discount * rel).sum() / idcg), hits


def group_name(n):
    if n <= 3:
        return '01-03'
    if n <= 5:
        return '04-05'
    if n <= 10:
        return '06-10'
    return '11+'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', default='results_smoke', help='Existing run_pipeline.py output, with config.json and chosen_params.json')
    p.add_argument('--out-dir', default='results_diagnosis')
    p.add_argument('--candidate-sizes', type=int, nargs='+', default=[20, 50, 100, 200, 300])
    p.add_argument('--batch-size', type=int, default=128)
    args = p.parse_args()
    result = Path(args.results_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path, chosen_path = result / 'config.json', result / 'chosen_params.json'
    if not cfg_path.exists() or not chosen_path.exists():
        raise SystemExit(f'Cannot find {cfg_path} and {chosen_path}. First run the original pipeline.')
    cfg = Config(**json.loads(cfg_path.read_text(encoding='utf-8')))
    chosen = json.loads(chosen_path.read_text(encoding='utf-8'))
    candidates = sorted(set(x for x in args.candidate_sizes if x >= 20))
    if not candidates:
        raise SystemExit('Need at least one candidate size >= 20')

    print('Reconstructing EXACT split from original experiment config (seed, filters, limits)...', flush=True)
    reviews, titles, meta, _ = P.run(cfg, str(out))
    ds = D.build_dataset_from_reviews(reviews, titles, meta)
    del reviews
    X = ds.confidence(['train'])
    seen = ds.seen(['train'])
    T = ds.targets('val')
    train_n = np.diff(X.indptr)
    val_n = np.diff(T.indptr)
    users = np.flatnonzero(val_n > 0)
    print(f'Validation users with positive target: {len(users)}; fitting selected components...', flush=True)
    comps = fit_all(cfg, ds, X, int(chosen['k']), float(chosen['min_support']), int(chosen['cf_neighbors']))
    counts = np.asarray((X > 0).sum(axis=0)).ravel()
    cold = counts < np.quantile(counts, cfg.cold_quantile)
    hyb = RerankHybrid(comps['cf'], comps, seen, int(chosen['n_candidates']), cold,
                       cfg.cold_boost, chosen['weights_accuracy'])
    max_cand = min(max(candidates + [int(chosen['n_candidates'])]), ds.n_items)
    rows = []
    for b0 in range(0, len(users), args.batch_size):
        ub = users[b0:b0 + args.batch_size]
        scores = comps['cf'].score(ub).astype(np.float32)
        rr, cc = seen[ub].nonzero()
        scores[rr, cc] = -np.inf
        # argsort gives deterministic ordering across equal/zero-score candidates
        cf_order = np.argsort(-scores, axis=1, kind='stable')
        prep = hyb.prepare(ub)
        hyb_top = RerankHybrid.ranked_items(prep, chosen['weights_accuracy'], 20)
        for j, u in enumerate(ub):
            target = T.indices[T.indptr[u]:T.indptr[u + 1]]
            possible = np.isfinite(scores[j])
            sorted_cf = cf_order[j][possible[cf_order[j]]]
            cf_top = sorted_cf[:20]
            ht = hyb_top[j]
            row = {'user_id': int(ds.user_ids[u]), 'train_positive': int(train_n[u]),
                   'val_positive': int(len(target)), 'group': group_name(int(train_n[u])),
                   'cf_positive_score_candidates': int(np.sum(scores[j] > 0)),
                   'cf_target_positive_score_hits': int(np.sum(scores[j, target] > 0))}
            for k in (10, 20):
                for key, top in (('cf', cf_top), ('hybrid', ht)):
                    recall, ndcg, hit = metrics(top, target, k)
                    row[f'{key}_recall@{k}'] = recall
                    row[f'{key}_ndcg@{k}'] = ndcg
                    row[f'{key}_hits@{k}'] = hit
            for n in candidates:
                # Effective number may be less than requested if seen items were masked
                top = sorted_cf[:n]
                h = int(np.isin(target, top).sum())
                row[f'candidate_hits@{n}'] = h
                row[f'candidate_recall@{n}'] = h / len(target)
                row[f'candidate_n@{n}'] = len(top)
            # compare against EXACT original hybrid candidate set (argpartition tie semantics)
            h_cand = prep['cand'][j][prep['valid'][j]]
            row['hybrid_candidate_hits'] = int(np.isin(target, h_cand).sum())
            row['hybrid_candidate_recall'] = row['hybrid_candidate_hits'] / len(target)
            rows.append(row)
        if (b0 // args.batch_size) % 5 == 0:
            print(f'  analyzed {min(b0 + args.batch_size, len(users))}/{len(users)} users', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / 'user_level_validation.csv', index=False, encoding='utf-8-sig')
    metrics_cols = [f'{m}_{metric}@{k}' for m in ('cf', 'hybrid') for metric in ('recall', 'ndcg') for k in (10, 20)]
    cand_cols = [f'candidate_recall@{n}' for n in candidates]
    summary = (df.groupby('group', sort=True).agg(
        users=('user_id', 'size'), mean_train_pos=('train_positive', 'mean'),
        mean_val_targets=('val_positive', 'mean'),
        **{c:(c, 'mean') for c in (metrics_cols + cand_cols + ['hybrid_candidate_recall'])},
        positive_score_candidates=('cf_positive_score_candidates', 'mean')
    ).reset_index())
    summary.to_csv(out / 'by_history_group.csv', index=False, encoding='utf-8-sig')
    extra = []
    for n in candidates:
        extra.append({'candidate_size': n,
                      'micro_recall': df[f'candidate_hits@{n}'].sum() / df.val_positive.sum(),
                      'macro_recall': df[f'candidate_recall@{n}'].mean(),
                      'avg_actual_candidates': df[f'candidate_n@{n}'].mean()})
    extra.append({'candidate_size': f'original_hybrid_{chosen["n_candidates"]}',
                  'micro_recall': df.hybrid_candidate_hits.sum() / df.val_positive.sum(),
                  'macro_recall': df.hybrid_candidate_recall.mean(),
                  'avg_actual_candidates': np.nan})
    pd.DataFrame(extra).to_csv(out / 'candidate_size_comparison.csv', index=False, encoding='utf-8-sig')
    overall = {'n_users': int(len(df)), 'train_positive_median': float(df.train_positive.median()),
               'validation_positive_total': int(df.val_positive.sum()),
               'cf_recall@10': float(df['cf_recall@10'].mean()),
               'hybrid_recall@10': float(df['hybrid_recall@10'].mean()),
               'cf_ndcg@10': float(df['cf_ndcg@10'].mean()),
               'hybrid_ndcg@10': float(df['hybrid_ndcg@10'].mean()),
               'original_hybrid_candidate_micro_recall': float(df.hybrid_candidate_hits.sum() / df.val_positive.sum()),
               'original_hybrid_candidate_macro_recall': float(df.hybrid_candidate_recall.mean()),
               'target_positive_cf_score_fraction': float(df.cf_target_positive_score_hits.sum() / df.val_positive.sum())}
    (out / 'diagnosis_summary.json').write_text(json.dumps(overall, indent=2), encoding='utf-8')
    print('\n=== USER HISTORY vs METRICS (VALIDATION only) ===')
    show = ['group','users','mean_train_pos','mean_val_targets','cf_recall@10','hybrid_recall@10','cf_ndcg@10','hybrid_ndcg@10','hybrid_candidate_recall']
    print(summary[show].round(4).to_string(index=False))
    print('\n=== CANDIDATE RECALL BY N (VALIDATION only) ===')
    print(pd.DataFrame(extra).round(4).to_string(index=False))
    print('\n=== DIAGNOSIS SUMMARY ===')
    print(json.dumps(overall, indent=2))
    print(f'\nSaved to {out.resolve()}')


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(message)s')
    main()

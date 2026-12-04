"""Repository experiment: train-only hyperparameter grid, Validation user holdout.

Run from repository root:
  py -3.12 scripts/experiment_30k_full_grid.py --data-dir data/raw \
    --out-dir results/validation_full_grid --max-users 30000

This is an exploratory validation holdout, NOT a previously untouched final Test.
"""
from __future__ import annotations
import argparse
import itertools
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config import Config
from src import data as D, preprocess as P
from src.metrics import topk_from_scores
from src.models import ContentBased, ItemCF, RerankHybrid
from run_pipeline import make_kmeans, make_rules


def metrics_for_rank(rank, targets, k=10):
    """Macro recall/NDCG per user, using the original project's binary metrics."""
    disc = 1 / np.log2(np.arange(2, k + 2))
    rr, nn = np.zeros(len(rank)), np.zeros(len(rank))
    for j, recommended in enumerate(rank):
        truth = targets.indices[targets.indptr[j]:targets.indptr[j + 1]]
        if not len(truth):
            continue
        relevant = np.isin(recommended[:k], truth)
        rr[j] = relevant.sum() / len(truth)
        idcg = disc[:min(k, len(truth))].sum()
        nn[j] = np.dot(relevant, disc[:len(relevant)]) / idcg
    return rr, nn


def evaluate_setting(ds, comps, seen, X, users, weights, candidate_size, batch_size, k=10, keep_users=False):
    counts = np.asarray((X > 0).sum(axis=0)).ravel()
    cold = counts < np.quantile(counts, .5)
    hyb = RerankHybrid(comps['cf'], comps, seen, candidate_size, cold, 1.0)
    truths = ds.targets('val')
    model_names = list(weights)
    results = {name: {'recall': [], 'ndcg': []} for name in model_names}
    for start in range(0, len(users), batch_size):
        ub = users[start:start + batch_size]
        target_batch = truths[ub]
        cf = comps['cf'].score(ub)
        cf_rank = topk_from_scores(cf, seen[ub], k)
        cf_r, cf_n = metrics_for_rank(cf_rank, target_batch, k)
        if 'cf_only' in results:
            results['cf_only']['recall'].extend(cf_r)
            results['cf_only']['ndcg'].extend(cf_n)
        hybrid_keys = [name for name in model_names if name != 'cf_only']
        if hybrid_keys:
            prep = hyb.prepare(ub)
            for name in hybrid_keys:
                rank = RerankHybrid.ranked_items(prep, weights[name], k)
                r, n = metrics_for_rank(rank, target_batch, k)
                results[name]['recall'].extend(r)
                results[name]['ndcg'].extend(n)
    output = {}
    for name, vals in results.items():
        r = np.asarray(vals['recall'], dtype=float)
        n = np.asarray(vals['ndcg'], dtype=float)
        output[name] = {'recall@10': float(r.mean()), 'ndcg@10': float(n.mean())}
        if keep_users:
            output[name]['per_user_recall'] = r
            output[name]['per_user_ndcg'] = n
    return output


def paired_test(diff, rng, bootstrap=3000):
    diff = np.asarray(diff, dtype=np.float64)
    nonzero = np.count_nonzero(diff)
    if nonzero:
        p = float(wilcoxon(diff, zero_method='wilcox', alternative='two-sided').pvalue)
    else:
        p = 1.0
    # A loop prevents the huge (bootstrap x users) memory allocation.
    means = np.empty(bootstrap, dtype=float)
    for t in range(bootstrap):
        means[t] = diff[rng.integers(0, len(diff), size=len(diff))].mean()
    lo, hi = np.quantile(means, [.025, .975])
    return {'delta_mean': float(diff.mean()), 'bootstrap_ci_low': float(lo),
            'bootstrap_ci_high': float(hi), 'wilcoxon_p': p,
            'improved_users': int((diff > 1e-12).sum()),
            'worsened_users': int((diff < -1e-12).sum()),
            'unchanged_users': int((np.abs(diff) <= 1e-12).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', default='data/raw')
    ap.add_argument('--supplement', default='data/supplement/supplement_metadata.jsonl')
    ap.add_argument('--out-dir', default='results/validation_full_grid')
    ap.add_argument('--max-users', type=int, default=30000)
    ap.add_argument('--max-rows', type=int, default=None, help='Only for small synthetic smoke tests')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--k-grid', nargs='+', type=int, default=[2, 4])
    ap.add_argument('--support-grid', nargs='+', type=float, default=[.003, .005])
    ap.add_argument('--neighbors-grid', nargs='+', type=int, default=[100, 200])
    ap.add_argument('--candidates-grid', nargs='+', type=int, default=[100, 200])
    ap.add_argument('--cb-grid', nargs='+', type=float, default=[.0, .1, .3, .5])
    ap.add_argument('--tune-users', type=int, default=6000)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--bootstrap', type=int, default=3000)
    args = ap.parse_args()
    if min(args.k_grid) < 1 or min(args.support_grid) <= 0 or min(args.neighbors_grid) < 1 or min(args.candidates_grid) < 10:
        ap.error('Invalid grid values')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(data_dir=args.data_dir, out_dir=str(out), seed=args.seed,
                 max_rows=args.max_rows, max_users=args.max_users, supplement_path=args.supplement,
                 split='temporal')
    (out / 'experiment_config.json').write_text(json.dumps({'config': asdict(cfg), 'args': vars(args)},
                                            indent=2, ensure_ascii=False), encoding='utf-8')
    print('Step 1: preprocessing...', flush=True)
    reviews, titles, meta, _ = P.run(cfg, str(out))
    ds = D.build_dataset_from_reviews(reviews, titles, meta)
    del reviews
    X = ds.confidence(['train'])
    seen = ds.seen(['train'])
    targets = ds.targets('val')
    users = np.flatnonzero(np.diff(targets.indptr) > 0)
    if not len(users):
        raise ValueError('No Validation users')
    if max(args.candidates_grid) >= ds.n_items:
        raise ValueError(f'Candidate size must be less than number of games {ds.n_items}; use --candidates-grid 20 40 for smoke tests')
    rng = np.random.default_rng(args.seed + 717)
    users = rng.permutation(users)
    tune_n = min(args.tune_users, max(1, len(users) // 2))
    tuning_users, holdout_users = users[:tune_n], users[tune_n:]
    if len(holdout_users) < 1:
        raise ValueError('Need at least two Validation users')
    print(f'Users tuning={len(tuning_users)}, holdout={len(holdout_users)}, items={ds.n_items}', flush=True)
    print('Step 2: fitting unique models on TRAIN only...', flush=True)
    cbs = ContentBased(cfg.use_description, cfg.desc_weight, cfg.max_desc_features).fit(X, ds.item_tags, ds.item_desc)
    kms = {}
    for k in sorted(set(args.k_grid)):
        print('  K-means', k, flush=True)
        kms[k] = make_kmeans(cfg, k).fit(X, ds.item_tags)
    ars = {}
    for sup in sorted(set(args.support_grid)):
        print('  Apriori', sup, flush=True)
        ars[sup] = make_rules(cfg, sup).fit(X)
    cfs = {}
    for n in sorted(set(args.neighbors_grid)):
        print('  Item-CF neighbors', n, flush=True)
        cfs[n] = ItemCF(n).fit(X)
    print('Step 3: grid search on tuning users (not Test)...', flush=True)
    rows = []
    combos = list(itertools.product(args.k_grid, args.support_grid, args.neighbors_grid, args.candidates_grid))
    for j, (k, sup, n, candidates) in enumerate(combos, 1):
        comps = {'km': kms[k], 'ar': ars[sup], 'cf': cfs[n], 'cb': cbs}
        weights = {'cf_only': {'km': 0., 'ar': 0., 'cb': 0.}}
        weights.update({f'cf_cb_{w:g}': {'km': 0., 'ar': 0., 'cb': float(w)} for w in args.cb_grid if w > 0})
        weights['all_0.3'] = {'km': .3, 'ar': .3, 'cb': .3}
        result = evaluate_setting(ds, comps, seen, X, tuning_users, weights, candidates, args.batch_size)
        for name, metrics in result.items():
            rows.append({'k': k, 'min_support': sup, 'neighbors': n, 'candidates': candidates,
                         'variant': name, **metrics})
        print(f'  [{j}/{len(combos)}] k={k}, support={sup:g}, neighbors={n}, candidates={candidates}', flush=True)
        pd.DataFrame(rows).to_csv(out / 'grid_tuning.csv', index=False, encoding='utf-8-sig')
    grid = pd.DataFrame(rows)
    # Predeclare a single model-selection metric, avoiding a choice based on Test.
    winner = grid.sort_values(['ndcg@10', 'recall@10'], ascending=False, kind='stable').iloc[0]
    k, sup, n, candidates = int(winner['k']), float(winner['min_support']), int(winner['neighbors']), int(winner['candidates'])
    variant = str(winner['variant'])
    if variant == 'cf_only':
        selection_weights = {'km': 0., 'ar': 0., 'cb': 0.}
    elif variant == 'all_0.3':
        selection_weights = {'km': .3, 'ar': .3, 'cb': .3}
    else:
        selection_weights = {'km': 0., 'ar': 0., 'cb': float(variant.split('_')[-1])}
    print('Winner (tuning NDCG@10):', winner.to_dict(), flush=True)
    print('Step 4: assess locked winner on held-out VALIDATION USERS...', flush=True)
    comps = {'km': kms[k], 'ar': ars[sup], 'cf': cfs[n], 'cb': cbs}
    # Also report a fixed reference CF100; this and the same-neighbors CF are not tuned.
    held = evaluate_setting(ds, comps, seen, X, holdout_users,
                            {'cf_only': {'km': 0., 'ar': 0., 'cb': 0.},
                             'winner': selection_weights}, candidates, args.batch_size, keep_users=True)
    if variant == 'cf_only':
        # Do not compare CF against its candidate-wise normalized reranking surrogate.
        held['winner'] = dict(held['cf_only'])
    ref = evaluate_setting(ds, {'km': kms[k], 'ar': ars[sup], 'cf': cfs[min(args.neighbors_grid)], 'cb': cbs},
                           seen, X, holdout_users, {'cf_only': {'km': 0., 'ar': 0., 'cb': 0.}},
                           candidates, args.batch_size, keep_users=True)['cf_only']
    user_ids = ds.user_ids[holdout_users]
    per_user = pd.DataFrame({'user_id': user_ids,
                             'cf_same_recall@10': held['cf_only']['per_user_recall'],
                             'cf_same_ndcg@10': held['cf_only']['per_user_ndcg'],
                             'winner_recall@10': held['winner']['per_user_recall'],
                             'winner_ndcg@10': held['winner']['per_user_ndcg'],
                             'cf_reference_recall@10': ref['per_user_recall'],
                             'cf_reference_ndcg@10': ref['per_user_ndcg']})
    per_user.to_csv(out / 'holdout_user_level.csv', index=False, encoding='utf-8-sig')
    significance = {}
    for metric in ['recall', 'ndcg']:
        significance[metric] = paired_test(held['winner'][f'per_user_{metric}'] -
                                          held['cf_only'][f'per_user_{metric}'], rng, args.bootstrap)
    def means(d):
        return {metric: d[metric] for metric in ['recall@10', 'ndcg@10']}
    summary = {'selection_metric': 'tuning-validation-user mean NDCG@10',
               'winner': {'k': k, 'support': sup, 'neighbors': n, 'candidates': candidates,
                          'variant': variant, 'weights': selection_weights},
               'users': {'tuning': int(len(tuning_users)), 'holdout': int(len(holdout_users))},
               'holdout': {'winner': means(held['winner']), 'cf_same_neighbors': means(held['cf_only']),
                           'cf_reference_lowest_neighbors': means(ref)},
               'paired_vs_cf_same_neighbors': significance,
               'important_limitation': 'This holdout consists of Validation users, some of whose results may already have been viewed during previous development. NOT a newly independent Test set.'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    # Chart for the report, from the tuning grid; do not use it as holdout results.
    best = grid.sort_values('ndcg@10', ascending=False).head(18).iloc[::-1]
    labels = [f"k={int(x.k)},s={x.min_support:g},n={int(x.neighbors)},c={int(x.candidates)},{x.variant}"
              for x in best.itertuples()]
    plt.figure(figsize=(11, max(5, len(best) * .32)))
    plt.barh(np.arange(len(best)), best['ndcg@10'].to_numpy())
    plt.yticks(np.arange(len(best)), labels, fontsize=8)
    plt.xlabel('Tuning users: NDCG@10')
    plt.title('30K hyperparameter grid — top 18 (exploratory Validation only)')
    plt.tight_layout()
    plt.savefig(out / 'grid_top18_ndcg.png', dpi=170)
    plt.close()
    print('\nFINAL SUMMARY:', json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('Saved to', out.resolve(), flush=True)


if __name__ == '__main__':
    main()

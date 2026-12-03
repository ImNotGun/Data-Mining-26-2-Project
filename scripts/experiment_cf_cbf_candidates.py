"""Validation-only experiment: CF-only candidates vs fixed-budget CF+CBF candidates.

Run from the repository root:
  python scripts/experiment_cf_cbf_candidates.py --results-dir results_smoke \
      --out-dir results_cf_cbf_candidates

Uses the original preprocessing split, training-only models, and weights.
Total candidate budget is fixed at the selected N (usually 100). CBF candidates
are the top CBF-scored unseen games NOT already selected by CF; this prevents
candidate overlap from reducing the budget. This is a replacement experiment:
CF=70, CBF=30 means 70 CF ranked candidates + 30 distinct CBF ranked candidates.
Only Validation positives are used as evaluation labels. No Test evaluation.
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
from src.models import RerankHybrid, minmax_rows, ClusterPop, RuleRec
from run_pipeline import fit_all


def metrics(recommended, truth, k):
    rec = recommended[:k]
    relevant = np.isin(rec, truth)
    hits = int(relevant.sum())
    discounts = 1 / np.log2(np.arange(2, len(rec) + 2))
    ideal = 1 / np.log2(np.arange(2, min(k, len(truth)) + 2))
    ndcg = float((relevant * discounts).sum() / ideal.sum()) if ideal.size else 0.0
    return hits / len(truth), ndcg, hits


def prepare_mixed(users, cf_count, cb_count, cf, cb, comps, seen, cold, cold_boost):
    """Generate a fixed number of distinct unseen candidates and score as original Hybrid."""
    cf_s = cf.score(users).astype(np.float32)
    cb_s = cb.score(users).astype(np.float32)
    rows, cols = seen[users].nonzero()
    cf_s[rows, cols] = -np.inf
    cb_s[rows, cols] = -np.inf

    cf_order = np.argsort(-cf_s, axis=1, kind='stable')
    cb_order = np.argsort(-cb_s, axis=1, kind='stable')
    batch, n_items = cf_s.shape
    budget = cf_count + cb_count
    candidates = np.empty((batch, budget), dtype=np.int32)
    valid = np.zeros((batch, budget), dtype=bool)
    source = np.zeros((batch, budget), dtype=np.int8)  # 1=CF, 2=CBF, 0=invalid
    for r in range(batch):
        selected = set()
        at = 0
        for item in cf_order[r]:
            if at == cf_count:
                break
            if not np.isfinite(cf_s[r, item]):
                break
            item = int(item)
            candidates[r, at] = item
            valid[r, at] = True
            source[r, at] = 1
            selected.add(item)
            at += 1
        cb_at = 0
        for item in cb_order[r]:
            if cb_at == cb_count:
                break
            if not np.isfinite(cb_s[r, item]):
                break
            item = int(item)
            if item in selected:
                continue
            pos = at + cb_at
            candidates[r, pos] = item
            valid[r, pos] = True
            source[r, pos] = 2
            selected.add(item)
            cb_at += 1
        # Rare cold users may have <budget unseen games. Mark remaining invalid.
        if at + cb_at < budget:
            candidates[r, at + cb_at:] = 0
    out = {"cand": candidates, "valid": valid, "source": source}
    gathered_cf = np.take_along_axis(np.nan_to_num(cf_s, neginf=0.0), candidates, axis=1)
    out['cf'] = minmax_rows(np.where(valid, gathered_cf, 0.0))
    for key in RerankHybrid.keys:
        model = comps[key]
        s = model.score(users, tie_break=False) if isinstance(model, (ClusterPop, RuleRec)) else model.score(users)
        s = np.take_along_axis(s.astype(np.float32), candidates, axis=1)
        if key == 'cb':
            s *= 1.0 + cold_boost * cold[candidates]
        out[key] = minmax_rows(np.where(valid, s, 0.0))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', default='results_smoke')
    parser.add_argument('--out-dir', default='results_cf_cbf_candidates')
    parser.add_argument('--cf-counts', type=int, nargs='+', default=[100, 90, 70, 50, 30])
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--weights', choices=['accuracy', 'tail_aware'], default='accuracy')
    args = parser.parse_args()
    src = Path(args.results_dir)
    if not (src / 'config.json').exists() or not (src / 'chosen_params.json').exists():
        parser.error('results-dir must contain config.json and chosen_params.json')
    cfg = Config(**json.loads((src / 'config.json').read_text(encoding='utf-8')))
    chosen = json.loads((src / 'chosen_params.json').read_text(encoding='utf-8'))
    n = int(chosen['n_candidates'])
    counts = sorted(set(args.cf_counts) | {n}, reverse=True)
    if args.batch_size < 1 or any(c < 0 or c > n for c in counts):
        parser.error(f'CF counts must be between 0 and {n}; batch-size >= 1')
    weights = {key: float(value) for key, value in chosen[f'weights_{args.weights}'].items()}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print('1/3 Reconstructing the exact original Train / Validation dataset...', flush=True)
    reviews, titles, meta, _ = P.run(cfg, str(out))
    ds = D.build_dataset_from_reviews(reviews, titles, meta)
    del reviews
    X = ds.confidence(['train'])
    seen = ds.seen(['train'])
    val = ds.targets('val')
    users = np.flatnonzero(np.diff(val.indptr) > 0)
    cnt = np.asarray((X > 0).sum(axis=0)).ravel()
    cold = (cnt < np.quantile(cnt, cfg.cold_quantile)).astype(np.float32)

    print(f'2/3 Fitting Train-only selected models: users={len(users)}, games={ds.n_items}, N={n}...', flush=True)
    comps = fit_all(cfg, ds, X, int(chosen['k']), float(chosen['min_support']), int(chosen['cf_neighbors']))
    baseline = RerankHybrid(comps['cf'], comps, seen, n, cold, cfg.cold_boost, weights)
    cases = [(c, n-c) for c in counts]
    print(f'3/3 Comparing {cases} with fixed Hybrid weights={weights}...', flush=True)
    records = []
    for start in range(0, len(users), args.batch_size):
        batch = users[start:start + args.batch_size]
        prep_dict = {}
        recs = {}
        for cf_n, cb_n in cases:
            if cb_n == 0:
                p = baseline.prepare(batch)   # EXACT original implementation
                p['source'] = np.where(p['valid'], 1, 0).astype(np.int8)
            else:
                p = prepare_mixed(batch, cf_n, cb_n, comps['cf'], comps['cb'], comps, seen, cold, cfg.cold_boost)
            prep_dict[(cf_n, cb_n)] = p
            recs[(cf_n, cb_n)] = RerankHybrid.ranked_items(p, weights, 20)

        for j, u in enumerate(batch):
            target = val.indices[val.indptr[u]:val.indptr[u+1]]
            row = {'user_id': int(ds.user_ids[u]), 'val_positive': int(len(target)),
                   'train_positive': int(X.indptr[u+1]-X.indptr[u])}
            for cf_n, cb_n in cases:
                key = f'cf{cf_n}_cb{cb_n}'
                p = prep_dict[(cf_n, cb_n)]
                cand = p['cand'][j][p['valid'][j]]
                src_mask = p['source'][j][p['valid'][j]]
                row[f'candidate_count_{key}'] = len(cand)
                row[f'candidate_hits_{key}'] = int(np.isin(target, cand).sum())
                row[f'cbf_only_hits_{key}'] = int(np.isin(target, cand[src_mask == 2]).sum())
                for k in (10, 20):
                    r, d, hits = metrics(recs[(cf_n, cb_n)][j], target, k)
                    row[f'recall@{k}_{key}'] = r
                    row[f'ndcg@{k}_{key}'] = d
                    row[f'hits@{k}_{key}'] = hits
            records.append(row)
        if start == 0 or start // args.batch_size % 5 == 0:
            print(f'  {min(start+len(batch), len(users))}/{len(users)} users', flush=True)

    df = pd.DataFrame(records)
    df.to_csv(out / 'user_level_validation.csv', index=False, encoding='utf-8-sig')
    base = f'cf{n}_cb0'
    summary = []
    for cf_n, cb_n in cases:
        key = f'cf{cf_n}_cb{cb_n}'
        result = {'cf_count': cf_n, 'cbf_count': cb_n, 'total_candidate_budget': n,
                  'users': len(df), 'avg_actual_candidates': float(df[f'candidate_count_{key}'].mean()),
                  'candidate_recall_micro': float(df[f'candidate_hits_{key}'].sum() / df['val_positive'].sum()),
                  'candidate_recall_macro': float((df[f'candidate_hits_{key}'] / df['val_positive']).mean()),
                  'cbf_only_target_hits': int(df[f'cbf_only_hits_{key}'].sum()),
                  'candidate_hits_total': int(df[f'candidate_hits_{key}'].sum())}
        for k in (10, 20):
            a, b = df[f'recall@{k}_{key}'], df[f'recall@{k}_{base}']
            an, bn = df[f'ndcg@{k}_{key}'], df[f'ndcg@{k}_{base}']
            result[f'recall@{k}'] = float(a.mean())
            result[f'ndcg@{k}'] = float(an.mean())
            result[f'delta_recall@{k}_vs_cfonly'] = float((a-b).mean())
            result[f'delta_ndcg@{k}_vs_cfonly'] = float((an-bn).mean())
            result[f'users_better_recall@{k}'] = int((a>b).sum())
            result[f'users_worse_recall@{k}'] = int((a<b).sum())
        summary.append(result)
    table = pd.DataFrame(summary)
    table.to_csv(out / 'candidate_mix_summary.csv', index=False, encoding='utf-8-sig')
    info = {'reference': str(src), 'split': 'validation_only', 'train': 'train_only',
            'users': len(users), 'n_items': ds.n_items, 'budget': n,
            'cf_counts': counts, 'weights': weights,
            'cf_neighbors': int(chosen['cf_neighbors']),
            'candidate_definition': 'CF top c unseen + CBF top (N-c) distinct unseen not already chosen by CF',
            'ranking': 'original Hybrid components and per-candidate min-max normalization; weights fixed',
            'tie_breaks': 'CF-only matches original prepare; mixed candidates sorted by descending score with stable item order',
            'metrics': 'macro averaged over users with >=1 positive Validation target; micro candidate recall over positive targets',
            'note': 'Diagnostic experiment only. No Test evaluation. Selection of best mix on this Validation reuses tuning data.'}
    (out / 'experiment_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n=== CF + CBF MIX (VALIDATION) ===')
    display = ['cf_count', 'cbf_count', 'candidate_recall_micro', 'recall@10', 'ndcg@10', 'recall@20', 'ndcg@20', 'cbf_only_target_hits', 'users_better_recall@10', 'users_worse_recall@10']
    print(table[display].round(5).to_string(index=False))
    print(f'\nSaved to {out.resolve()}', flush=True)

if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    main()

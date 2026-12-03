"""FINAL HELD-OUT TEST (one-shot): frozen 30K Steam setup from Validation.

Run from repository root:
  python scripts/experiment_final_test_30k.py --data-dir data/raw \
    --max-users 30000 --out-dir results_final_test_30k

No parameter tuning, model selection, or data-dependent branching on Test results.
The PRIMARY model was selected before this evaluation: Item-CF (100 neighbors).
Other component baselines plus two previously-defined Hybrid variants are reported
for comparison, not to retroactively reselect the primary model.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.config import Config
from src import preprocess as P, data as D
from src.metrics import RankAccumulator, topk_from_scores
from src.models import RerankHybrid
from run_pipeline import fit_all

KS = (3, 5, 10, 20)
FROZEN = {
    'k': 4,
    'min_support': 0.005,
    'cf_neighbors': 100,
    'candidate_count': 100,
    'weights_hybrid_baseline': {'km': 0.3, 'ar': 0.3, 'cb': 0.3},
    'weights_cf_cbf_0.3': {'km': 0.0, 'ar': 0.0, 'cb': 0.3},
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data/raw')
    p.add_argument('--supplement', default='data/supplement/supplement_metadata.jsonl')
    p.add_argument('--out-dir', default='results_final_test_30k')
    p.add_argument('--max-users', type=int, default=30000)
    p.add_argument('--max-rows', type=int, default=None, help='Synthetic smoke-test only: read first N rows')
    p.add_argument('--min-user-pos', type=int, default=10)
    p.add_argument('--min-item-pos', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=64)
    a = p.parse_args()
    if a.max_users < 1 or a.batch_size < 1 or a.min_user_pos < 1 or a.min_item_pos < 1:
        p.error('max-users/batch-size/min-user-pos/min-item-pos must be positive')
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(data_dir=a.data_dir, out_dir=str(out), max_users=a.max_users,
                 max_rows=a.max_rows, min_user_pos=a.min_user_pos,
                 min_item_pos=a.min_item_pos, supplement_path=a.supplement,
                 seed=a.seed, split='temporal')
    (out/'config.json').write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding='utf-8')
    (out/'experiment_info.json').write_text(json.dumps({
        'role': 'One-time held-out Test evaluation; selected model is Item-CF',
        'evaluation_plan_frozen_before_test': True,
        'training_parts': ['train', 'val'],
        'ranking_mask_parts': ['train', 'val'],
        'target_part': 'test',
        'primary_model': 'Item-CF',
        'secondary_models_for_reporting_only': [
            'Popularity', 'K-means', 'Apriori', 'CBF', 'Hybrid original', 'CF+CBF 0.3'],
        'frozen_hyperparameters': FROZEN,
        'evaluation_k': KS,
        'note': 'No tuning after inspecting Test. Preprocessing uses all reviews to select cohort / k-core before split, a known sample selection limitation.'
    }, indent=2, ensure_ascii=False), encoding='utf-8')

    print('1/3 Reconstructing frozen Steam 30K temporal splits...', flush=True)
    reviews, titles, meta, _ = P.run(cfg, str(out))
    ds = D.build_dataset_from_reviews(reviews, titles, meta)
    del reviews
    X_fit = ds.confidence(['train', 'val'])
    seen_fit = ds.seen(['train', 'val'])
    targets = ds.targets('test')
    users = np.flatnonzero(np.diff(targets.indptr) > 0)
    if not len(users):
        raise ValueError('Test has no users with positive targets')
    if ds.n_items <= max(KS) or ds.n_items <= FROZEN['candidate_count']:
        raise ValueError('Not enough games for this experiment: {}'.format(ds.n_items))
    counts = np.asarray((X_fit > 0).sum(axis=0)).ravel()
    cold = counts < np.quantile(counts, cfg.cold_quantile)
    print(f'  Users={ds.n_users:,}, Games={ds.n_items:,}, Test users={len(users):,}; positive targets={targets.nnz:,}', flush=True)

    print('2/3 Refitting locked models on Train+Validation only...', flush=True)
    comps = fit_all(cfg, ds, X_fit, FROZEN['k'], FROZEN['min_support'], FROZEN['cf_neighbors'])
    hybrid = RerankHybrid(comps['cf'], comps, seen_fit, FROZEN['candidate_count'], cold,
                          cfg.cold_boost, FROZEN['weights_hybrid_baseline'])
    model_keys = [('Popularity','pop'), ('K-means','km'), ('Apriori','ar'),
                  ('Item-CF','cf'), ('CBF','cb')]
    names = [name for name, _ in model_keys] + ['Hybrid original', 'CF+CBF 0.3']
    acc = {name: RankAccumulator(KS, ds.n_items) for name in names}
    user_rows = []
    disc = 1.0 / np.log2(np.arange(2, max(KS) + 2))

    print('3/3 One-shot evaluation on untouched Test targets...', flush=True)
    for start in range(0, len(users), a.batch_size):
        ub = users[start:start+a.batch_size]
        tb = targets[ub]
        sb = seen_fit[ub]
        ranks = {}
        for name, key in model_keys:
            scores = comps[key].score(ub)
            ranks[name] = topk_from_scores(scores, sb, max(KS))
            acc[name].add(ranks[name], tb)
        prep = hybrid.prepare(ub)
        ranks['Hybrid original'] = RerankHybrid.ranked_items(prep, FROZEN['weights_hybrid_baseline'], max(KS))
        ranks['CF+CBF 0.3'] = RerankHybrid.ranked_items(prep, FROZEN['weights_cf_cbf_0.3'], max(KS))
        acc['Hybrid original'].add(ranks['Hybrid original'], tb)
        acc['CF+CBF 0.3'].add(ranks['CF+CBF 0.3'], tb)

        for j, u in enumerate(ub):
            t = tb.indices[tb.indptr[j]:tb.indptr[j+1]]
            row = {'user_id': int(ds.user_ids[u]),
                   'train_val_positive': int(X_fit.indptr[u+1]-X_fit.indptr[u]),
                   'test_positive': len(t)}
            for name in names:
                rel = np.isin(ranks[name][j], t)
                for k in KS:
                    hits = int(rel[:k].sum())
                    idcg = float(disc[:min(k, len(t))].sum())
                    row[f'{name}__recall@{k}'] = hits / len(t)
                    row[f'{name}__ndcg@{k}'] = float(np.dot(disc[:k], rel[:k]) / idcg)
            user_rows.append(row)
        if start == 0 or (start // a.batch_size) % 40 == 0:
            print(f'  {min(start + len(ub), len(users)):,}/{len(users):,}', flush=True)

    order = ['model', 'n_users'] + [f'{metric}@{k}' for k in KS for metric in ('precision','recall','ndcg','hit')] + [f'coverage@{k}' for k in KS]
    table = []
    for name in names:
        data = acc[name].result()[0]
        row = {'model': name, **{key: int(data[key]) if key=='n_users' else float(data[key]) for key in order[1:]}}
        table.append(row)
    pd.DataFrame(table)[order].to_csv(out/'final_test_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(user_rows).to_csv(out/'user_level_test.csv', index=False, encoding='utf-8-sig')
    stats = D.describe(ds)
    stats['n_test_users_with_positive_targets'] = int(len(users))
    stats['n_test_positive_targets'] = int(targets.nnz)
    stats['frozen_params'] = FROZEN
    (out/'final_test_info.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== FINAL HELD-OUT TEST (DO NOT TUNE AGAINST THESE RESULTS) ===')
    print(pd.DataFrame(table)[['model','recall@5','recall@10','ndcg@10','recall@20','ndcg@20','coverage@10']].round(5).to_string(index=False))
    print('Saved:', out.resolve(), flush=True)

if __name__ == '__main__':
    main()

"""Validation-only 30K experiment: candidate count, lightweight Hybrid weights, and Top-K.

Two controlled comparisons using the original project models:
 A) candidate count 100/200/300/500 with baseline hybrid weights fixed at .3/.3/.3
 B) candidate count 100 fixed, from CF-only to light CF+KM/AR/CBF configurations.

Evaluate final Top-K = 3,5,10,20, with identical Train/Val users, no Test label use.
Run from the repository root:
  python scripts/experiment_30k_candidates_light.py --data-dir data/raw \
      --out-dir results_candidates_light_30k --max-users 30000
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
from src import data as D, preprocess as P
from src.metrics import RankAccumulator, topk_from_scores
from src.models import RerankHybrid
from run_pipeline import fit_all

KS = (3, 5, 10, 20)
BASELINE = {'km': 0.3, 'ar': 0.3, 'cb': 0.3}
LIGHT = {
    'cf_only': {'km': 0., 'ar': 0., 'cb': 0.},
    'cf_cb_0.1': {'km': 0., 'ar': 0., 'cb': 0.1},
    'cf_cb_0.3': {'km': 0., 'ar': 0., 'cb': 0.3},
    'cf_ar_0.1': {'km': 0., 'ar': 0.1, 'cb': 0.},
    'cf_km_0.1': {'km': 0.1, 'ar': 0., 'cb': 0.},
    'light_all_0.1': {'km': 0.1, 'ar': 0.1, 'cb': 0.1},
    'baseline_all_0.3': BASELINE,
}


def user_metrics(ranks, targets, ks=KS):
    """One row per user, same definitions as src.metrics.RankAccumulator."""
    rows = []
    disc = 1. / np.log2(np.arange(2, max(ks)+2))
    for r, rec in enumerate(ranks):
        truth = targets.indices[targets.indptr[r]:targets.indptr[r+1]]
        rel = np.isin(rec, truth)
        row = {}
        for k in ks:
            hits = int(rel[:k].sum())
            idcg = disc[:min(k, len(truth))].sum()
            row[f'recall@{k}'] = hits/len(truth)
            row[f'ndcg@{k}'] = float(np.dot(disc[:k], rel[:k]) / idcg)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', default='data/raw')
    ap.add_argument('--supplement', default='data/supplement/supplement_metadata.jsonl')
    ap.add_argument('--max-users', type=int, default=30000)
    ap.add_argument('--max-rows', type=int, default=None, help='Synthetic smoke only; default full Steam CSV')
    ap.add_argument('--min-user-pos', type=int, default=10)
    ap.add_argument('--min-item-pos', type=int, default=30)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--min-support', type=float, default=.005)
    ap.add_argument('--cf-neighbors', type=int, default=100)
    ap.add_argument('--candidate-sizes', type=int, nargs='+', default=[100,200,300,500])
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--out-dir', default='results_candidates_light_30k')
    args = ap.parse_args()
    ns = sorted(set(args.candidate_sizes) | {100})
    if args.max_users < 1 or args.batch_size < 1 or min(ns) < 20 or args.min_item_pos < 1:
        ap.error('Invalid users/batch-size/candidate-sizes/min-item-pos')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(data_dir=args.data_dir, out_dir=str(out), max_users=args.max_users,
                 max_rows=args.max_rows, min_user_pos=args.min_user_pos,
                 min_item_pos=args.min_item_pos, seed=args.seed,
                 supplement_path=args.supplement, split='temporal')
    (out/'config.json').write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding='utf-8')
    print('1/3 Preprocessing Steam data (Train and Validation only)...', flush=True)
    reviews, titles, meta, _ = P.run(cfg, str(out))
    ds = D.build_dataset_from_reviews(reviews, titles, meta)
    del reviews
    X = ds.confidence(['train'])
    seen = ds.seen(['train'])
    targets = ds.targets('val')
    users = np.flatnonzero(np.diff(targets.indptr)>0)
    if len(users)==0 or max(ns) >= ds.n_items or min(ns)<max(KS):
        ap.error(f'Insufficient Validation users/items: users={len(users)}, games={ds.n_items}, candidates={ns}')
    print(f'  Users={ds.n_users:,}, games={ds.n_items:,}, Validation users={len(users):,}', flush=True)
    print('2/3 Fitting fixed components using Train only...', flush=True)
    comps = fit_all(cfg, ds, X, args.k, args.min_support, args.cf_neighbors)
    counts = np.asarray((X>0).sum(axis=0)).ravel()
    cold = counts < np.quantile(counts, cfg.cold_quantile)
    hybs = {n:RerankHybrid(comps['cf'], comps, seen, n, cold, cfg.cold_boost, BASELINE) for n in ns}
    candidates = {n: {'hits':0,'total':0,'actual':0} for n in ns}
    labels = ['cf_only'] + [f'cand_{n}_baseline' for n in ns] + [f'light_{key}' for key in LIGHT if key not in ('baseline_all_0.3','cf_only')]
    accum = {s: RankAccumulator(KS, ds.n_items) for s in labels}
    user_rows=[]
    print('3/3 Comparing candidates, light weights, and final K on Validation...',flush=True)
    for start in range(0, len(users), args.batch_size):
        ub = users[start:start+args.batch_size]
        tb = targets[ub]
        sb = seen[ub]
        cf_scores = comps['cf'].score(ub)
        cf_rank = topk_from_scores(cf_scores,sb,max(KS))
        accum['cf_only'].add(cf_rank,tb)
        per_batch = {'cf_only':cf_rank}
        for n in ns:
            prep = hybs[n].prepare(ub)
            rank = RerankHybrid.ranked_items(prep,BASELINE,max(KS))
            label = f'cand_{n}_baseline'
            accum[label].add(rank,tb)
            per_batch[label] = rank
            selected=prep['cand']; valid=prep['valid']
            for i in range(len(ub)):
                truth=tb.indices[tb.indptr[i]:tb.indptr[i+1]]
                cs=selected[i][valid[i]]
                candidates[n]['hits'] += int(np.isin(truth,cs).sum())
                candidates[n]['total'] += len(truth)
                candidates[n]['actual'] += len(cs)
            if n == 100:
                for key,w in LIGHT.items():
                    if key=='baseline_all_0.3':continue
                    if key=='cf_only':continue # score from original CF, not normalized candidate order
                    label=f'light_{key}'
                    r=RerankHybrid.ranked_items(prep,w,max(KS))
                    accum[label].add(r,tb)
                    per_batch[label]=r
        # per-user metrics provide paired comparisons and subgroup analyses later
        # Only store recall/ndcg for K=5,10 and train history to limit file size.
        cache={key:user_metrics(r,tb,ks=(5,10)) for key,r in per_batch.items()}
        for j,u in enumerate(ub):
            row={'user_id':int(ds.user_ids[u]),'train_pos':int(X.indptr[u+1]-X.indptr[u]),
                 'validation_positive':int(tb.indptr[j+1]-tb.indptr[j])}
            for label,met in cache.items():
                row[f'{label}__recall@5']=met[j]['recall@5']
                row[f'{label}__recall@10']=met[j]['recall@10']
                row[f'{label}__ndcg@10']=met[j]['ndcg@10']
            user_rows.append(row)
        if start==0 or (start//args.batch_size)%40==0:
            print(f'  {min(start+len(ub),len(users)):,}/{len(users):,}',flush=True)

    def to_row(label, d):
        return {'setting':label,'users':int(d['n_users']),**{k:float(d[k]) for k in
                [f'{m}@{n}' for n in KS for m in ('precision','recall','ndcg','hit')]},
                **{f'coverage@{n}':float(d[f'coverage@{n}']) for n in KS}}
    all_results = {label:acc.result()[0] for label,acc in accum.items()}
    df=pd.DataFrame([to_row(s,d) for s,d in all_results.items()])
    df.to_csv(out/'all_settings_validation.csv',index=False,encoding='utf-8-sig')
    base=all_results['cand_100_baseline']; cf=all_results['cf_only']
    cand_rows=[]
    for n in ns:
        d=all_results[f'cand_{n}_baseline']
        cand_rows.append({'candidate_size':n,'candidate_recall_micro':candidates[n]['hits']/candidates[n]['total'],
                          'avg_actual_candidates':candidates[n]['actual']/len(users),
                          **{x:float(d[x]) for x in ('recall@5','ndcg@5','recall@10','ndcg@10','recall@20','ndcg@20')},
                          'delta_recall@10_vs_100':float(d['recall@10']-base['recall@10']),
                          'delta_ndcg@10_vs_100':float(d['ndcg@10']-base['ndcg@10'])})
    cand_df=pd.DataFrame(cand_rows)
    cand_df.to_csv(out/'candidate_sizes_validation.csv',index=False,encoding='utf-8-sig')
    light_rows=[]
    for key,w in LIGHT.items():
        label = 'cf_only' if key=='cf_only' else ('cand_100_baseline' if key=='baseline_all_0.3' else f'light_{key}')
        d=all_results[label]
        light_rows.append({'variant':key,**{f'w_{p}':v for p,v in w.items()},
                           **{x:float(d[x]) for x in ('recall@5','ndcg@5','recall@10','ndcg@10','recall@20','ndcg@20')},
                           'delta_recall@10_vs_cf':float(d['recall@10']-cf['recall@10']),
                           'delta_ndcg@10_vs_cf':float(d['ndcg@10']-cf['ndcg@10'])})
    light_df=pd.DataFrame(light_rows)
    light_df.to_csv(out/'light_hybrid_validation.csv',index=False,encoding='utf-8-sig')
    k_rows=[]
    for label in ('cf_only','cand_100_baseline'):
        d=all_results[label]
        for k in KS:
            k_rows.append({'model':label,'final_k':k, 'precision':float(d[f'precision@{k}']),
                           'recall':float(d[f'recall@{k}']), 'ndcg':float(d[f'ndcg@{k}']),
                           'hit_rate':float(d[f'hit@{k}']), 'coverage':float(d[f'coverage@{k}'])})
    k_df=pd.DataFrame(k_rows)
    k_df.to_csv(out/'topk_validation.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(user_rows).to_csv(out/'user_level_validation.csv',index=False,encoding='utf-8-sig')
    info={'evaluation':'Validation only (no Test target scoring)','fixed_hyperparameters':{
           'k':args.k,'min_support':args.min_support,'cf_neighbors':args.cf_neighbors,
           'cold_boost':cfg.cold_boost,'normalization':'candidate-wise Min-Max'},
          'candidate_sizes':ns,'final_k':KS,'baseline_weights':BASELINE,'light_weights':LIGHT,
          'notes':['Candidate-size comparison fixes weights at .3/.3/.3',
                   'Lightweight-weights comparison fixes candidate count to 100',
                   'The project changes sample composition with max_users; these results do not isolate dataset-size effects',
                   'Precision/Recall/NDCG use observed Validation positives; unrated games are not known negatives']}
    (out/'experiment_info.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n=== CANDIDATE-SIZE COMPARISON ===')
    print(cand_df.round(5).to_string(index=False))
    print('\n=== LIGHTWEIGHT HYBRID (CF reference) ===')
    print(light_df.round(5).to_string(index=False))
    print('\n=== FINAL RECOMMENDATION COUNT: Top-K ===')
    print(k_df.round(5).to_string(index=False))
    print('\nSaved:',out.resolve(),flush=True)

if __name__=='__main__': main()

"""30K Steam validation-only baselines and fixed candidate Min-Max weight sensitivity.

Run from repository root:
  python scripts/experiment_30k_baselines.py --data-dir data/raw --out-dir results_baselines_30k

Uses full recommendations.csv unless --max-rows is supplied. Never uses Test labels.
Fixed hyperparameters reproduce the prior large-normalization comparison; this is
NOT an independent optimization/tuning of the five components.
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

WEIGHTS = {
    'baseline': {'km': .3, 'ar': .3, 'cb': .3},
    'cf_only': {'km': 0., 'ar': 0., 'cb': 0.},
    'km_0': {'km': 0., 'ar': .3, 'cb': .3},
    'km_0.1': {'km': .1, 'ar': .3, 'cb': .3},
    'km_0.6': {'km': .6, 'ar': .3, 'cb': .3},
    'ar_0': {'km': .3, 'ar': 0., 'cb': .3},
    'ar_0.1': {'km': .3, 'ar': .1, 'cb': .3},
    'ar_0.6': {'km': .3, 'ar': .6, 'cb': .3},
    'ar_1': {'km': .3, 'ar': 1., 'cb': .3},
    'cb_0': {'km': .3, 'ar': .3, 'cb': 0.},
    'cb_0.1': {'km': .3, 'ar': .3, 'cb': .1},
    'cb_0.6': {'km': .3, 'ar': .3, 'cb': .6},
    'cb_1': {'km': .3, 'ar': .3, 'cb': 1.},
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data/raw')
    p.add_argument('--supplement', default='data/supplement/supplement_metadata.jsonl')
    p.add_argument('--out-dir', default='results_baselines_30k')
    p.add_argument('--max-users', type=int, default=30000)
    p.add_argument('--max-rows', type=int, default=None, help='Smoke-only; default reads all reviews')
    p.add_argument('--min-user-pos', type=int, default=10)
    p.add_argument('--min-item-pos', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--min-support', type=float, default=.005)
    p.add_argument('--cf-neighbors', type=int, default=100)
    p.add_argument('--candidates', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=64)
    args=p.parse_args()
    if args.batch_size < 1 or args.candidates < 20 or args.max_users < 1:
        p.error('batch-size/max-users >= 1 and candidates >= 20 are required')
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    cfg=Config(data_dir=args.data_dir, out_dir=str(out), seed=args.seed,
               max_rows=args.max_rows, max_users=args.max_users,
               min_user_pos=args.min_user_pos, min_item_pos=args.min_item_pos,
               supplement_path=args.supplement, split='temporal')
    (out/'config.json').write_text(json.dumps(asdict(cfg),indent=2,ensure_ascii=False),encoding='utf-8')
    info={'split':'Train fit, Validation scoring only, Test labels unused',
          'fixed_params':{'k':args.k,'min_support':args.min_support,'cf_neighbors':args.cf_neighbors,
                          'candidates':args.candidates,'weight_variants':WEIGHTS},
          'warning':'Fixed previous 2K hyperparameters. Select final model only using Validation; no held-out Test evaluation.'}
    (out/'experiment_info.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    print('1/3 Reading and preprocessing Steam reviews...',flush=True)
    reviews,titles,metadata,_ = P.run(cfg,str(out))
    ds=D.build_dataset_from_reviews(reviews,titles,metadata)
    del reviews
    X=ds.confidence(['train']); seen=ds.seen(['train']); targets=ds.targets('val')
    users=np.flatnonzero(np.diff(targets.indptr)>0)
    print(f'  Users={ds.n_users:,}, Games={ds.n_items:,}, Validation users={len(users):,}',flush=True)
    if not len(users) or ds.n_items <= args.candidates:
        raise ValueError('Not enough eligible validation users or items for this candidate count')
    print('2/3 Fitting components on Train only...',flush=True)
    comps=fit_all(cfg,ds,X,args.k,args.min_support,args.cf_neighbors)
    counts=np.asarray((X>0).sum(axis=0)).ravel()
    cold=counts<np.quantile(counts,cfg.cold_quantile)
    hybrid=RerankHybrid(comps['cf'],comps,seen,args.candidates,cold,cfg.cold_boost,WEIGHTS['baseline'])
    methods=[('Popularity','pop'),('K-means','km'),('Apriori','ar'),('Item-CF','cf'),('CBF','cb')]
    acc={name:RankAccumulator((10,20),ds.n_items) for name,_ in methods}
    acc.update({f'Hybrid/{v}':RankAccumulator((10,20),ds.n_items) for v in WEIGHTS})
    hit=tot=0
    print('3/3 Validation evaluation for component baselines and fixed Min-Max weights...',flush=True)
    for start in range(0,len(users),args.batch_size):
        ub=users[start:start+args.batch_size]
        tb=targets[ub]; sb=seen[ub]
        for name,key in methods:
            scores=comps[key].score(ub)
            ranking=topk_from_scores(scores,sb,20)
            acc[name].add(ranking,tb)
        prep=hybrid.prepare(ub)
        for r in range(len(ub)):
            relevant=tb.indices[tb.indptr[r]:tb.indptr[r+1]]
            included=prep['cand'][r][prep['valid'][r]]
            hit+=int(np.isin(relevant,included).sum()); tot+=len(relevant)
        for variant,weights in WEIGHTS.items():
            ranking=RerankHybrid.ranked_items(prep,weights,20)
            acc[f'Hybrid/{variant}'].add(ranking,tb)
        if start==0 or (start//args.batch_size)%40==0:
            print(f'  {min(start+len(ub),len(users)):,}/{len(users):,}',flush=True)
    results={name:a.result()[0] for name,a in acc.items()}
    def row(name,d):
        fields=['precision@10','recall@10','ndcg@10','precision@20','recall@20','ndcg@20','coverage@10','coverage@20','n_users']
        return {'model':name, **{field:float(d[field]) if field!='n_users' else int(d[field]) for field in fields}}
    pd.DataFrame([row(name,results[name]) for name,_ in methods]+[row('Hybrid/baseline',results['Hybrid/baseline'])]).to_csv(
        out/'baseline_validation.csv',index=False,encoding='utf-8-sig')
    ref=results['Hybrid/baseline']
    w_rows=[]
    for name,w in WEIGHTS.items():
        d=results[f'Hybrid/{name}']
        w_rows.append({'variant':name,**{f'w_{key}':w[key] for key in ('km','ar','cb')},
                      **{m:float(d[m]) for m in ('recall@10','ndcg@10','recall@20','ndcg@20')},
                      **{f'delta_{m}_vs_baseline':float(d[m]-ref[m]) for m in ('recall@10','ndcg@10','recall@20','ndcg@20')}})
    pd.DataFrame(w_rows).to_csv(out/'weight_sensitivity_validation.csv',index=False,encoding='utf-8-sig')
    summary={'n_users':ds.n_users,'n_games':ds.n_items,'n_validation_users':int(len(users)),
             'candidate_recall_micro':float(hit/tot), 'validation_positive_count':int(tot)}
    (out/'diagnostic_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n=== VALIDATION BASELINES ===')
    print(pd.read_csv(out/'baseline_validation.csv')[['model','recall@10','ndcg@10','recall@20','ndcg@20','coverage@10']].round(5).to_string(index=False))
    print('\n=== WEIGHT SENSITIVITY: TOP 8 BY NDCG@10 ===')
    print(pd.read_csv(out/'weight_sensitivity_validation.csv').sort_values('ndcg@10',ascending=False).head(8)[['variant','w_km','w_ar','w_cb','recall@10','ndcg@10','delta_ndcg@10_vs_baseline']].round(5).to_string(index=False))
    print(f'\nCandidate Recall@{args.candidates}:',round(summary['candidate_recall_micro'],5))
    print('Saved:',out.resolve(),flush=True)

if __name__=='__main__': main()

"""Large-sample, Validation-only, paired Min-Max vs Percentile comparison.

Run at the repository root:
  python scripts/experiment_large_normalization.py --max-users 10000 --out-dir results_norm_10k
  python scripts/experiment_large_normalization.py --max-users 30000 --out-dir results_norm_30k

Reads all raw recommendation rows by default; no Test evaluation, fitting, tuning, or label access.
Hyperparameters are predeclared and fixed in both branches. Does NOT modify src/.
"""
from __future__ import annotations
import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon, binomtest

from src.config import Config
from src import preprocess as P, data as D
from src.models import RerankHybrid
from run_pipeline import fit_all

METRICS = ('recall@10', 'ndcg@10', 'recall@20', 'ndcg@20')


def score_metrics(items: np.ndarray, truth: np.ndarray, k: int):
    top = items[:k]
    found = np.isin(top, truth)
    recall = float(found.sum() / max(len(truth), 1))
    discount = 1.0 / np.log2(np.arange(2, len(top) + 2))
    ideal = (1.0 / np.log2(np.arange(2, min(len(truth), k) + 2))).sum()
    return recall, float((found * discount).sum() / ideal) if ideal else 0.0


def percentile_rows(scores: np.ndarray):
    # Same tied-score handling as the previous experiment_hybrid_weights.py.
    r = rankdata(scores, method='average', axis=1)
    return (r - 1.0) / max(scores.shape[1] - 1, 1)


def paired_stats(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int):
    difference = b - a
    n = len(difference)
    boot = np.empty(n_boot)
    # Keep bootstrap memory bounded even at 30k users.
    for i in range(n_boot):
        boot[i] = difference[rng.integers(n, size=n)].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    better = int(np.sum(difference > 1e-12))
    worse = int(np.sum(difference < -1e-12))
    changed = better + worse
    # Wilcoxon tests signed-rank distribution; not a direct test of mean difference.
    w_p = float(wilcoxon(difference, zero_method='wilcox').pvalue) if changed else 1.0
    sign_p = float(binomtest(better, changed, 0.5).pvalue) if changed else 1.0
    return dict(mean_minmax=float(a.mean()), mean_percentile=float(b.mean()),
                mean_difference=float(difference.mean()), ci95_low=float(lo), ci95_high=float(hi),
                wilcoxon_p=w_p, sign_test_p=sign_p,
                users_better=better, users_worse=worse, users_unchanged=n-changed)


def history_bucket(n: int) -> str:
    if n <= 3: return '01-03'
    if n <= 5: return '04-05'
    if n <= 10: return '06-10'
    return '11+'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data/raw')
    p.add_argument('--supplement', default='data/supplement/supplement_metadata.jsonl')
    p.add_argument('--out-dir', default='results_norm_10k')
    p.add_argument('--max-users', type=int, default=10000)
    p.add_argument('--max-rows', type=int, default=None, help='Debug only; default reads entire recommendations.csv')
    p.add_argument('--min-user-pos', type=int, default=10)
    p.add_argument('--min-item-pos', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--k', type=int, default=4, help='Predeclared K-means k, not tuned here')
    p.add_argument('--min-support', type=float, default=0.005, help='Predeclared Apriori support')
    p.add_argument('--cf-neighbors', type=int, default=100)
    p.add_argument('--candidates', type=int, default=100)
    p.add_argument('--w-km', type=float, default=0.3)
    p.add_argument('--w-ar', type=float, default=0.3)
    p.add_argument('--w-cb', type=float, default=0.3)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--bootstrap', type=int, default=2000)
    args = p.parse_args()
    if args.max_users < 1 or args.batch_size < 1 or args.bootstrap < 1:
        p.error('max-users, batch-size and bootstrap must be >= 1')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(data_dir=args.data_dir, out_dir=str(out), seed=args.seed,
                 max_rows=args.max_rows, max_users=args.max_users,
                 min_user_pos=args.min_user_pos, min_item_pos=args.min_item_pos,
                 supplement_path=args.supplement, split='temporal')
    (out/'config.json').write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding='utf-8')
    weights = {'km':args.w_km,'ar':args.w_ar,'cb':args.w_cb}
    info = {'validation_only':True,'hyperparameters_fixed':True,
            'predeclared_components':{'k':args.k,'min_support':args.min_support,
                'cf_neighbors':args.cf_neighbors,'n_candidates':args.candidates,
                'weights':weights},
            'comparison':['minmax','percentile'], 'original_test_untouched':True,
            'bootstrap_resamples':args.bootstrap,
            'warning':'Large-sample observational replication, not a fresh external dataset. Predeclared parameters from small-data experiments may not be optimal at larger scale. This script does NOT use Test labels.'}
    (out/'experiment_info.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    print('1/3 Preprocessing original Steam data (Train/Validation; Test labels never evaluated)...',flush=True)
    reviews,titles,meta,_ = P.run(cfg,str(out))
    ds = D.build_dataset_from_reviews(reviews,titles,meta)
    del reviews
    X=ds.confidence(['train'])
    seen=ds.seen(['train'])
    truth=ds.targets('val')
    users=np.flatnonzero(np.diff(truth.indptr)>0)
    counts=np.asarray((X>0).sum(axis=0)).ravel()
    cold=(counts < np.quantile(counts,cfg.cold_quantile))
    print(f'  Users: {ds.n_users:,}  Games: {ds.n_items:,}  Validation users: {len(users):,}',flush=True)
    print('2/3 Fitting components to Train only (same components and weights for both normalizations)...',flush=True)
    comps=fit_all(cfg,ds,X,args.k,args.min_support,args.cf_neighbors)
    hyb=RerankHybrid(comps['cf'],comps,seen,args.candidates,cold,cfg.cold_boost,weights)
    records=[]
    print('3/3 Comparing Min-Max vs Percentile for every Validation user...',flush=True)
    for offset in range(0,len(users),args.batch_size):
        ub=users[offset:offset+args.batch_size]
        prep=hyb.prepare(ub)
        cand=prep['cand']; valid=prep['valid'].astype(bool)
        # The original baseline is EXACTLY the repository RerankHybrid ranking.
        original=RerankHybrid.ranked_items(prep,weights,20)
        raw_cf=comps['cf'].score(ub).astype(np.float64)
        r,c=seen[ub].nonzero()
        raw_cf[r,c]=-np.inf
        raw={'cf':np.take_along_axis(raw_cf,cand,axis=1)}
        for key in ('km','ar','cb'):
            m=comps[key]
            s=m.score(ub,tie_break=False) if key in ('km','ar') else m.score(ub)
            raw[key]=np.take_along_axis(s.astype(np.float64),cand,axis=1)
            if key=='cb': raw[key]*=(1.0+cfg.cold_boost*cold[cand])
        for key in raw: raw[key][~valid]=0.0
        norm={key:percentile_rows(val) for key,val in raw.items()}
        combined=norm['cf']+sum(weights[key]*norm[key] for key in ('km','ar','cb'))
        combined[~valid]=-np.inf
        ix=np.argsort(-combined,axis=1,kind='stable')[:,:20]
        improved=np.take_along_axis(cand,ix,axis=1)
        for j,u in enumerate(ub):
            target=truth.indices[truth.indptr[u]:truth.indptr[u+1]]
            row={'user_id':int(ds.user_ids[u]), 'train_positive':int(np.diff(X.indptr)[u]),
                 'val_positive':len(target),'history_group':history_bucket(int(np.diff(X.indptr)[u]))}
            for k in (10,20):
                for method,ranked in (('minmax',original),('percentile',improved)):
                    rec,ndcg=score_metrics(ranked[j],target,k)
                    row[f'{method}_recall@{k}']=rec
                    row[f'{method}_ndcg@{k}']=ndcg
            records.append(row)
        if offset==0 or (offset//args.batch_size)%20==0:
            print(f'  {min(offset+len(ub),len(users)):,}/{len(users):,} users',flush=True)
    tab=pd.DataFrame(records)
    tab.to_csv(out/'user_level_validation.csv',index=False,encoding='utf-8-sig')
    rng=np.random.default_rng(args.seed+1000)
    rows=[]
    for group,df in [('all',tab)]+list(tab.groupby('history_group',sort=True)):
        for metric in METRICS:
            a=df[f'minmax_{metric}'].to_numpy()
            b=df[f'percentile_{metric}'].to_numpy()
            rows.append(dict(group=group,metric=metric,users=len(df),
                             **paired_stats(a,b,rng,args.bootstrap)))
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'normalization_comparison.csv',index=False,encoding='utf-8-sig')
    print('\n=== LARGE-SAMPLE VALIDATION COMPARISON ===')
    print(summary[summary.group=='all'][['metric','users','mean_minmax','mean_percentile','mean_difference','ci95_low','ci95_high','users_better','users_worse','wilcoxon_p']].round(6).to_string(index=False))
    print(f'\nSaved: {out.resolve()}',flush=True)


if __name__=='__main__':
    logging.basicConfig(level=logging.WARNING)
    main()

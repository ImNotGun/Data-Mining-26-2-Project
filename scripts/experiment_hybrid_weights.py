"""Validation-only experiment 4: Hybrid weights / normalisation sensitivity.

Run from repository root:
  python scripts/experiment_hybrid_weights.py --results-dir results_smoke --out-dir results_weight_experiment

Keeps train, CF top-N candidates, fitted components fixed. No Test labels are read.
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
from scipy.stats import rankdata
from src.config import Config
from src import data as D, preprocess as P
from src.models import RerankHybrid
from run_pipeline import fit_all


def norm_scores(a, mode):
    """Scores in [0,1], independently per user and component, on identical candidates."""
    a = np.asarray(a, dtype=np.float64)
    if mode == 'minmax':
        lo = np.min(a, axis=1, keepdims=True)
        hi = np.max(a, axis=1, keepdims=True)
        return (a - lo) / np.maximum(hi-lo, 1e-12)
    if mode == 'percentile':
        # Average ranks for ties: equal scores must remain equal after scaling.
        ranks = rankdata(a, axis=1, method='average')
        return (ranks - 1.0) / max(a.shape[1]-1, 1)
    if mode == 'zsigmoid':
        mean = a.mean(axis=1, keepdims=True)
        sd = a.std(axis=1, keepdims=True)
        z = np.clip((a-mean) / np.maximum(sd, 1e-12), -12, 12)
        return 1.0 / (1.0+np.exp(-z))
    raise ValueError(mode)


def ndcg(ranked, truth, k):
    good = np.isin(ranked[:k], truth)
    dcg = float(np.sum(good / np.log2(np.arange(2, len(good)+2))))
    ideal = float(np.sum(1.0/np.log2(np.arange(2, min(len(truth),k)+2))))
    return dcg/ideal if ideal else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-dir', default='results_smoke')
    ap.add_argument('--out-dir', default='results_weight_experiment')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--weights', choices=['accuracy','tail_aware'], default='accuracy')
    ap.add_argument('--no-normalization-test', action='store_true', help='Only minmax; skip percentile and zsigmoid')
    args = ap.parse_args()
    src = Path(args.results_dir)
    for filename in ('config.json','chosen_params.json'):
        if not (src/filename).exists():
            ap.error(f'Missing {src/filename}')
    if args.batch_size < 1: ap.error('--batch-size must be positive')
    cfg = Config(**json.loads((src/'config.json').read_text(encoding='utf-8')))
    chosen = json.loads((src/'chosen_params.json').read_text(encoding='utf-8'))
    weights = {k:float(v) for k,v in chosen[f'weights_{args.weights}'].items()}
    for k in ('km','ar','cb'): weights.setdefault(k,0.0)
    budget = int(chosen['n_candidates'])
    out = Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True)

    # A deliberately small, interpretable one-factor-at-a-time sweep.
    settings = [('baseline', dict(weights))]
    for key in ('km','ar','cb'):
        for w in (0.0, 0.1, 0.6, 1.0):
            vv = dict(weights)
            vv[key] = w
            settings.append((f'{key}_{w:g}', vv))
    # A cross-model calibration control: no auxiliary model.
    settings.append(('cf_only',{'km':0.,'ar':0.,'cb':0.}))
    # Explicitly label normalization changes; same numeric weights are not guaranteed comparable.
    modes = ['minmax'] if args.no_normalization_test else ['minmax','percentile','zsigmoid']
    configs = [(f'{mode}__{name}',mode,name,ww) for mode in modes for name,ww in settings]

    print('1/3 Rebuilding train/validation from smoke configuration...', flush=True)
    reviews, titles, meta, _ = P.run(cfg, str(out))
    ds = D.build_dataset_from_reviews(reviews,titles,meta)
    del reviews
    X, seen, val = ds.confidence(['train']), ds.seen(['train']), ds.targets('val')
    users = np.flatnonzero(np.diff(val.indptr)>0)
    cnt = np.asarray((X>0).sum(axis=0)).ravel()
    cold = (cnt < np.quantile(cnt, cfg.cold_quantile)).astype(np.float32)
    print('2/3 Fitting same Train-only components...',flush=True)
    comps = fit_all(cfg,ds,X,int(chosen['k']),float(chosen['min_support']),int(chosen['cf_neighbors']))
    base = RerankHybrid(comps['cf'],comps,seen,budget,cold,cfg.cold_boost,weights)
    print(f'3/3 Comparing {len(configs)} configurations on {len(users)} Validation users...',flush=True)
    totals={name:{'r10':0.,'r20':0.,'n10':0.,'n20':0.,'enter':0,'leave':0,'better':0,'worse':0} for name,*_ in configs}
    per_user=[]
    for start in range(0,len(users),args.batch_size):
        batch=users[start:start+args.batch_size]
        pp=base.prepare(batch)
        cand=pp['cand']
        valid=pp['valid'].astype(bool)
        # minmax exactly as original RerankHybrid.prepare; raw scores recomputed for alternatives.
        arrays={'minmax':{k:pp[k].astype(np.float64) for k in ('cf','km','ar','cb')}}
        if not args.no_normalization_test:
            r, c = seen[batch].nonzero()
            cfraw=comps['cf'].score(batch).astype(float)
            cfraw[r,c]=-np.inf
            raw={'cf':np.take_along_axis(cfraw,cand,axis=1)}
            raw['cf'][~valid] = 0.0
            for k in ('km','ar','cb'):
                model=comps[k]
                if k in ('km','ar'):
                    scored=model.score(batch,tie_break=False)
                else: scored=model.score(batch)
                raw[k]=np.take_along_axis(scored.astype(float),cand,axis=1)
                if k=='cb': raw[k] *= (1.0+cfg.cold_boost*cold[cand])
                raw[k][~valid]=0.0
            for mode in ('percentile','zsigmoid'):
                arrays[mode]={k:norm_scores(raw[k],mode) for k in raw}

        candidate_sets=[]
        for i,u in enumerate(batch):
            actual=val.indices[val.indptr[u]:val.indptr[u+1]]
            candidate_sets.append((int(ds.user_ids[u]),actual))
        for mode in modes:
            scores=arrays[mode]
            for name,_,setting,ws in configs:
                if _!=mode: continue
                value = scores['cf'].copy()
                for k in ('km','ar','cb'):
                    if ws[k]!=0: value += ws[k]*scores[k]
                value[~valid]=-np.inf
                order=np.argsort(-value,axis=1,kind='stable')[:,:20]
                items=np.take_along_axis(cand,order,axis=1)
                for j,(uid,truth) in enumerate(candidate_sets):
                    truth=np.asarray(truth)
                    r10=float(np.isin(items[j,:10],truth).sum()/len(truth))
                    r20=float(np.isin(items[j,:20],truth).sum()/len(truth))
                    n10=ndcg(items[j],truth,10)
                    n20=ndcg(items[j],truth,20)
                    per_user.append((name,uid,len(truth),r10,n10,r20,n20))
                    acc=totals[name]
                    acc['r10']+=r10;acc['r20']+=r20;acc['n10']+=n10;acc['n20']+=n20
        if start==0 or (start//args.batch_size)%5==0:
            print(f'  {min(start+len(batch),len(users))}/{len(users)} users',flush=True)
    ud=pd.DataFrame(per_user,columns=['setting','user_id','val_positive','recall@10','ndcg@10','recall@20','ndcg@20'])
    ud.to_csv(out/'user_level_validation.csv',index=False,encoding='utf-8-sig')
    ref=ud[ud.setting=='minmax__baseline'].set_index('user_id')
    rows=[]
    for name,mode,setting,ws in configs:
        d=ud[ud.setting==name].set_index('user_id')
        dr=d['recall@10']-ref['recall@10']
        dn=d['ndcg@10']-ref['ndcg@10']
        rows.append({'setting':name,'normalization':mode,'variant':setting,
                     'w_km':ws['km'],'w_ar':ws['ar'],'w_cb':ws['cb'],
                     'users':len(d),'recall@10':d['recall@10'].mean(),'ndcg@10':d['ndcg@10'].mean(),
                     'recall@20':d['recall@20'].mean(),'ndcg@20':d['ndcg@20'].mean(),
                     'delta_recall@10_vs_baseline':dr.mean(),'delta_ndcg@10_vs_baseline':dn.mean(),
                     'users_better_recall@10':int((dr>1e-12).sum()),
                     'users_worse_recall@10':int((dr< -1e-12).sum()),
                     'users_better_ndcg@10':int((dn>1e-12).sum()),
                     'users_worse_ndcg@10':int((dn< -1e-12).sum())})
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'weight_sensitivity_summary.csv',index=False,encoding='utf-8-sig')
    (out/'experiment_info.json').write_text(json.dumps({
        'validation_only':True,'results_dir':str(src),'n_users':len(users),'n_candidates':budget,
        'chosen_weights':weights,'modes':modes,
        'warning':'Normalization changes modify effective component scale; numerical weights held constant, but influence differs. Variants compare the same fixed CF candidates. Test is not accessed. Model selection based on this Validation set may overfit; final evaluation requires held-out Test.'
    },indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n=== MINMAX COMPONENT WEIGHT SENSITIVITY ===')
    print(summary[summary.normalization=='minmax'][['variant','recall@10','ndcg@10','delta_recall@10_vs_baseline','delta_ndcg@10_vs_baseline']].round(6).to_string(index=False))
    print('\n=== NORMALISATION BASELINES ===')
    print(summary[summary.variant=='baseline'][['normalization','recall@10','ndcg@10','delta_recall@10_vs_baseline']].round(6).to_string(index=False))
    print(f'\nSaved to: {out.resolve()}',flush=True)

if __name__=='__main__':
    logging.basicConfig(level=logging.WARNING)
    main()

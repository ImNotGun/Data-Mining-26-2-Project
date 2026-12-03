"""Validation-only rank/score diagnosis of original CF->Hybrid and CF70+CBF30.

Run from repository root:
  python scripts/diagnose_reranking.py --results-dir results_smoke --out-dir results_rank_diagnosis

Requires scripts/experiment_cf_cbf_candidates.py from the preceding experiment for mixed candidates.
Uses Train-only model fitting. Never evaluates Test positives or tunes on Test.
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


def ndcg_at_k(ranks, n_truth, k):
    rr = np.asarray(ranks)
    gains = (1.0 / np.log2(rr[(rr > 0) & (rr <= k)] + 1)).sum()
    denom = (1.0 / np.log2(np.arange(2, min(n_truth, k) + 2))).sum()
    return float(gains / denom) if denom else 0.0


def summarize(s):
    x = pd.Series(s).dropna()
    return (float(x.median()) if len(x) else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', default='results_smoke')
    p.add_argument('--out-dir', default='results_rank_diagnosis')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--weights', choices=['accuracy', 'tail_aware'], default='accuracy')
    p.add_argument('--cf-count', type=int, default=70, help='CF count in mixed candidates (CBF makes up remainder)')
    p.add_argument('--skip-mixed', action='store_true', help='Only diagnose the original CF-only Hybrid')
    args = p.parse_args()
    orig = Path(args.results_dir)
    for name in ('config.json', 'chosen_params.json'):
        if not (orig / name).exists():
            p.error(f'Missing {orig / name}')
    if args.batch_size < 1:
        p.error('batch-size must be >= 1')
    cfg = Config(**json.loads((orig / 'config.json').read_text(encoding='utf-8')))
    chosen = json.loads((orig / 'chosen_params.json').read_text(encoding='utf-8'))
    weights = {k: float(v) for k, v in chosen[f'weights_{args.weights}'].items()}
    budget = int(chosen['n_candidates'])
    if not 0 <= args.cf_count <= budget:
        p.error(f'cf-count must be in [0, {budget}]')
    if not args.skip_mixed:
        try:
            from scripts.experiment_cf_cbf_candidates import prepare_mixed
        except ImportError as e:
            p.error(f'Cannot load previous mixed-candidate script: {e}. Use --skip-mixed or place it in scripts/.')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print('1/3 Rebuilding Train/Validation (using existing smoke configuration)...', flush=True)
    reviews, titles, metadata, _ = P.run(cfg, str(out))
    ds = D.build_dataset_from_reviews(reviews, titles, metadata)
    del reviews
    X, seen, val = ds.confidence(['train']), ds.seen(['train']), ds.targets('val')
    users = np.flatnonzero(np.diff(val.indptr) > 0)
    cnt = np.asarray((X > 0).sum(axis=0)).ravel()
    cold = (cnt < np.quantile(cnt, cfg.cold_quantile)).astype(np.float32)
    print(f'2/3 Fitting original Train-only components on {ds.n_items} games...', flush=True)
    comps = fit_all(cfg, ds, X, int(chosen['k']), float(chosen['min_support']), int(chosen['cf_neighbors']))
    original = RerankHybrid(comps['cf'], comps, seen, budget, cold, cfg.cold_boost, weights)
    scenarios = ['cf_only'] + ([] if args.skip_mixed else ['mixed'])
    row_users, row_targets, row_candidates = [], [], []
    print(f'3/3 Tracking CF/Hybrid rank shifts for {len(users)} validation users...', flush=True)

    for start in range(0, len(users), args.batch_size):
        batch = users[start:start + args.batch_size]
        orig_prep = original.prepare(batch)
        preps = {'cf_only': orig_prep}
        if not args.skip_mixed:
            preps['mixed'] = prepare_mixed(batch, args.cf_count, budget-args.cf_count,
                                           comps['cf'], comps['cb'], comps, seen, cold, cfg.cold_boost)
        for j, u in enumerate(batch):
            target = val.indices[val.indptr[u]:val.indptr[u+1]]
            tset = set(map(int, target))
            userrow = {'user_id': int(ds.user_ids[u]), 'train_positive': int(X.indptr[u+1] - X.indptr[u]),
                       'val_positive': len(target)}
            for sc in scenarios:
                pp = preps[sc]
                valid = pp['valid'][j].astype(bool)
                candidates = pp['cand'][j][valid].astype(int)
                source = pp.get('source', np.ones_like(pp['cand'], dtype=np.int8))[j][valid]
                # EXACT component scores supplied to RerankHybrid.combine (per-candidate minmax).
                v = {key: pp[key][j][valid].astype(float) for key in ('cf','km','ar','cb')}
                total = v['cf'].copy()
                for key in ('km', 'ar', 'cb'):
                    total += weights.get(key, 0) * v[key]
                # stable sort for ties, as in RerankHybrid.ranked_items
                order_cf = np.argsort(-v['cf'], kind='stable')
                order_h = np.argsort(-total, kind='stable')
                rank_cf = np.empty(len(candidates), dtype=int)
                rank_h = np.empty(len(candidates), dtype=int)
                rank_cf[order_cf] = np.arange(1, len(candidates)+1)
                rank_h[order_h] = np.arange(1, len(candidates)+1)
                loc = {it: i for i, it in enumerate(candidates)}
                tar_cf, tar_h = [], []
                for t in target:
                    it = int(t)
                    if it not in loc:
                        continue
                    ix = loc[it]
                    tar_cf.append(rank_cf[ix]); tar_h.append(rank_h[ix])
                userrow[f'{sc}_candidate_hits'] = len(tar_cf)
                userrow[f'{sc}_candidate_recall'] = len(tar_cf)/len(target)
                userrow[f'{sc}_cf_recall@10'] = sum(r<=10 for r in tar_cf)/len(target)
                userrow[f'{sc}_hybrid_recall@10'] = sum(r<=10 for r in tar_h)/len(target)
                userrow[f'{sc}_cf_ndcg@10'] = ndcg_at_k(tar_cf, len(target), 10)
                userrow[f'{sc}_hybrid_ndcg@10'] = ndcg_at_k(tar_h, len(target), 10)
                userrow[f'{sc}_rank_improved_targets'] = sum(h < c for c,h in zip(tar_cf,tar_h))
                userrow[f'{sc}_rank_worsened_targets'] = sum(h > c for c,h in zip(tar_cf,tar_h))
                for it in target:
                    ix = loc.get(int(it))
                    r = {'scenario':sc, 'user_id':int(ds.user_ids[u]), 'app_id':int(ds.item_ids[it]),
                         'game':str(ds.titles[it]), 'in_candidates': int(ix is not None),
                         'rank_cf': int(rank_cf[ix]) if ix is not None else np.nan,
                         'rank_hybrid': int(rank_h[ix]) if ix is not None else np.nan,
                         'rank_change_cf_minus_hybrid': int(rank_cf[ix]-rank_h[ix]) if ix is not None else np.nan,
                         'cbf_only_candidate':int(source[ix]==2) if ix is not None else 0}
                    for key in ('cf','km','ar','cb'):
                        r[f'normalized_{key}'] = float(v[key][ix]) if ix is not None else np.nan
                        if key!='cf':
                            r[f'weighted_{key}'] = float(weights.get(key,0)*v[key][ix]) if ix is not None else np.nan
                    r['hybrid_score'] = float(total[ix]) if ix is not None else np.nan
                    row_targets.append(r)
                # Candidate-level rows to allow target-vs-unobserved-score distribution comparison.
                # Do not label every unobserved candidate as a true negative.
                for ix, it in enumerate(candidates):
                    row_candidates.append({'scenario':sc, 'user_id':int(ds.user_ids[u]),
                                           'app_id':int(ds.item_ids[it]), 'is_validation_positive':int(it in tset),
                                           'source':int(source[ix]),'rank_cf':int(rank_cf[ix]),
                                           'rank_hybrid':int(rank_h[ix]), 'normalized_cf':v['cf'][ix],
                                           'normalized_km':v['km'][ix], 'normalized_ar':v['ar'][ix],
                                           'normalized_cb':v['cb'][ix], 'hybrid_score':total[ix]})
            row_users.append(userrow)
        if start==0 or (start // args.batch_size)%5==0:
            print(f'  {min(start+len(batch),len(users))}/{len(users)} users', flush=True)

    ud, td, cd = pd.DataFrame(row_users), pd.DataFrame(row_targets), pd.DataFrame(row_candidates)
    ud.to_csv(out/'user_level_rank_diagnosis.csv',index=False,encoding='utf-8-sig')
    td.to_csv(out/'validation_target_ranks.csv',index=False,encoding='utf-8-sig')
    cd.to_csv(out/'candidate_scores.csv',index=False,encoding='utf-8-sig')
    summary=[]; bins=[]; score_rows=[]
    edges=[(1,10),(11,20),(21,50),(51,budget)]
    for sc in scenarios:
        ut=td[td.scenario==sc]
        inc=ut[ut.in_candidates==1]
        u=ud
        gain=inc['rank_change_cf_minus_hybrid']
        summary.append({'scenario':sc,'users':len(u),'validation_positives':int(u.val_positive.sum()),
          'candidate_hits':int(u[f'{sc}_candidate_hits'].sum()),
          'candidate_recall_micro':float(u[f'{sc}_candidate_hits'].sum()/u.val_positive.sum()),
          'cf_recall@10':float(u[f'{sc}_cf_recall@10'].mean()),
          'hybrid_recall@10':float(u[f'{sc}_hybrid_recall@10'].mean()),
          'cf_ndcg@10':float(u[f'{sc}_cf_ndcg@10'].mean()),
          'hybrid_ndcg@10':float(u[f'{sc}_hybrid_ndcg@10'].mean()),
          'target_rank_cf_median':summarize(inc.rank_cf),
          'target_rank_hybrid_median':summarize(inc.rank_hybrid),
          'target_rank_improved_count':int((gain>0).sum()),
          'target_rank_worsened_count':int((gain<0).sum()),
          'target_rank_unchanged_count':int((gain==0).sum()),
          'targets_entered_top10':int(((inc.rank_cf>10)&(inc.rank_hybrid<=10)).sum()),
          'targets_left_top10':int(((inc.rank_cf<=10)&(inc.rank_hybrid>10)).sum()),
          'cbf_only_target_in_candidates':int(inc.cbf_only_candidate.sum())})
        for low, high in edges:
            if low>high: continue
            bins.append({'scenario':sc,'range':f'{low}-{high}',
              'cf_target_count':int(((inc.rank_cf>=low)&(inc.rank_cf<=high)).sum()),
              'hybrid_target_count':int(((inc.rank_hybrid>=low)&(inc.rank_hybrid<=high)).sum())})
        cand=cd[cd.scenario==sc]
        for group, subset in [('validation_positive',cand[cand.is_validation_positive==1]),
                              ('unobserved_candidate',cand[cand.is_validation_positive==0])]:
            d={'scenario':sc, 'group':group, 'n':len(subset)}
            for key in ('normalized_cf','normalized_km','normalized_ar','normalized_cb','hybrid_score'):
                d[f'{key}_mean']=float(subset[key].mean()) if len(subset) else None
                d[f'{key}_median']=float(subset[key].median()) if len(subset) else None
            score_rows.append(d)
    pd.DataFrame(summary).to_csv(out/'rank_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(bins).to_csv(out/'rank_bins.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(score_rows).to_csv(out/'score_distribution.csv',index=False,encoding='utf-8-sig')
    td[td.in_candidates==1].sort_values('rank_change_cf_minus_hybrid',ascending=False).head(30).to_csv(out/'top_rank_improvements.csv',index=False,encoding='utf-8-sig')
    td[td.in_candidates==1].sort_values('rank_change_cf_minus_hybrid').head(30).to_csv(out/'top_rank_declines.csv',index=False,encoding='utf-8-sig')
    info={'dataset':'Train-only fit / Validation-only evaluation', 'original_results_dir':str(orig),
          'candidate_budget':budget,'weights':weights,'scenarios':scenarios,
          'mixed_cf_count':args.cf_count if not args.skip_mixed else None,
          'note':'CF rank within same scenario candidate set is not the global CF rank for mixed candidates. No Test targets used. Non-positive observed status means unobserved, NOT negative preference.'}
    (out/'experiment_info.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n=== RANK DIAGNOSIS ===')
    print(pd.DataFrame(summary).round(5).to_string(index=False))
    print(f'\nSaved to: {out.resolve()}',flush=True)

if __name__=='__main__':
    logging.basicConfig(level=logging.WARNING)
    main()

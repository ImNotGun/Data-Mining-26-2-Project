"""Export a compact, safe-to-load CF/CBF snapshot for the Streamlit demo.

Run from repository root after the held-out Test experiment:
  python scripts/export_streamlit_model.py --data-dir data/raw --out-dir models/steam_demo

Frozen setup matches experiment_final_test_30k.py: 30k sampling, seed 42,
10/30 k-core, Train+Val fit only, ItemCF n_neighbors=100, ContentBased defaults.
Only the anonymous selected-cohort user indices and Train+Val history are exported;
Test labels are NEVER exported or used for fitting.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy import sparse
from src.config import Config
from src import preprocess as P, data as D
from src.models import ItemCF, ContentBased


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', default='data/raw')
    ap.add_argument('--supplement', default='data/supplement/supplement_metadata.jsonl')
    ap.add_argument('--out-dir', default='models/steam_demo')
    ap.add_argument('--max-users', type=int, default=30000)
    ap.add_argument('--max-rows', type=int, default=None, help='debug on synthetic data only')
    ap.add_argument('--min-user-pos', type=int, default=10)
    ap.add_argument('--min-item-pos', type=int, default=30)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(data_dir=args.data_dir, max_users=args.max_users,
                 max_rows=args.max_rows, min_user_pos=args.min_user_pos,
                 min_item_pos=args.min_item_pos, seed=args.seed,
                 supplement_path=args.supplement, split='temporal')
    print('1/3 Rebuilding frozen 30K cohort...', flush=True)
    reviews, titles, meta, _ = P.run(cfg, str(out))
    ds = D.build_dataset_from_reviews(reviews, titles, meta)
    del reviews
    X = ds.confidence(['train','val'])
    seen = ds.seen(['train','val'])
    print(f'  {ds.n_users:,} users; {ds.n_items:,} games', flush=True)
    print('2/3 Training original Item-CF and TF-IDF Content-Based on Train+Val...', flush=True)
    cf = ItemCF(n_neighbors=100).fit(X)
    cb = ContentBased(use_description=cfg.use_description,
                      desc_weight=cfg.desc_weight,
                      max_desc_features=cfg.max_desc_features).fit(X, ds.item_tags, ds.item_desc)
    counts = np.asarray((X > 0).sum(axis=0)).ravel()
    cold = counts < np.quantile(counts, cfg.cold_quantile)
    print('3/3 Saving sparse matrices and game metadata...', flush=True)
    sparse.save_npz(out/'cf_user_weights.npz', X, compressed=True)
    sparse.save_npz(out/'cf_item_similarity_transposed.npz', cf.WT, compressed=True)
    sparse.save_npz(out/'seen_train_val.npz', seen, compressed=True)
    sparse.save_npz(out/'content_item_vectors.npz', cb.V, compressed=True)
    with (out/'games.json').open('w', encoding='utf-8') as f:
        json.dump([{'app_id': int(ds.item_ids[i]), 'title': str(ds.titles[i]),
                    'tags': list(ds.item_tags[i])[:30]}
                   for i in range(ds.n_items)], f, ensure_ascii=False)
    with (out/'model_info.json').open('w', encoding='utf-8') as f:
        json.dump({'users': ds.n_users, 'games': ds.n_items,
                   'training': ['train','val'], 'test_labels_used': False,
                   'min_user_pos': args.min_user_pos, 'min_item_pos': args.min_item_pos,
                   'max_users': args.max_users, 'seed': args.seed,
                   'cf_neighbors': 100, 'cf_candidates': 100, 'cold_boost': cfg.cold_boost,
                   'cold_items': np.flatnonzero(cold).tolist(),
                   'content_tag_vocab': [str(x) for x in cb.tag_vocab],
                   'note': 'Same Train+Validation model family as final Test; demo includes only the sampled users/items.'},
                  f, indent=2, ensure_ascii=False)
    print('Saved model snapshot to:', out.resolve(), flush=True)
    print('Files:', ', '.join(p.name for p in sorted(out.iterdir())), flush=True)


if __name__ == '__main__':
    main()

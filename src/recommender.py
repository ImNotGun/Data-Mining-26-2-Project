"""Production-facing recommendation helpers for the frozen 30K Steam snapshot.

The *primary* model was chosen on Validation: Item-CF (100 neighbours).
The CF+CBF 0.3 reranker is an optional comparison, not a post-Test re-selection.
All item indices refer to the games.json order in the frozen model snapshot.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from .config import Config


class SnapshotError(ValueError):
    """Invalid or incompatible exported model files."""


def load_snapshot(directory: str | Path) -> dict:
    """Load existing Train+Validation snapshot; never load Test labels."""
    p = Path(directory)
    try:
        games = json.loads((p / 'games.json').read_text(encoding='utf-8'))
        info = json.loads((p / 'model_info.json').read_text(encoding='utf-8'))
        model = {
            'games': games, 'info': info,
            'X': sparse.load_npz(p / 'cf_user_weights.npz').tocsr(),
            'WT': sparse.load_npz(p / 'cf_item_similarity_transposed.npz').tocsr(),
            'seen': sparse.load_npz(p / 'seen_train_val.npz').tocsr(),
            'V': sparse.load_npz(p / 'content_item_vectors.npz').tocsr(),
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SnapshotError(f'모델을 불러올 수 없습니다: {exc}') from exc
    X, WT, seen, V = (model[key] for key in ('X', 'WT', 'seen', 'V'))
    n_users, n_games = X.shape
    if (n_games != len(games) or WT.shape != (n_games, n_games)
            or seen.shape != X.shape or V.shape[0] != n_games):
        raise SnapshotError('모델 파일 간 행렬 크기가 일치하지 않습니다.')
    if info.get('test_labels_used') is not False or info.get('training') != ['train', 'val']:
        raise SnapshotError('Train+Validation으로 학습한 스냅샷이 아닙니다.')
    if int(info.get('users', -1)) != n_users or int(info.get('games', -1)) != n_games:
        raise SnapshotError('모델 메타데이터의 사용자/게임 수가 다릅니다.')
    cold = np.zeros(n_games, dtype=np.float32)
    cold[np.asarray(info.get('cold_items', []), dtype=int)] = 1.0
    model['cold'] = cold
    return model


def _minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return values
    lo = float(np.min(values))
    return (values - lo) / max(float(np.max(values)) - lo, 1e-12)


def _topk(scores: np.ndarray, blocked: Iterable[int], k: int) -> list[tuple[int, float]]:
    arr = np.asarray(scores, dtype=np.float64).copy().ravel()
    excluded = np.fromiter(blocked, dtype=np.int64)
    if excluded.size:
        arr[excluded] = -np.inf
    available = np.flatnonzero(np.isfinite(arr))
    if not len(available) or k <= 0:
        return []
    order = np.argsort(-arr[available], kind='stable')[:k]
    return [(int(i), float(arr[i])) for i in available[order]]


def _profile_content(model: dict, history: sparse.csr_matrix) -> np.ndarray:
    """Equivalent to ContentBased.score for the supplied weighted history."""
    prof = normalize(history @ model['V'])
    return np.asarray((prof @ model['V'].T).toarray()).ravel()


def _history_recommend(model: dict, history: sparse.csr_matrix,
                       blocked: Iterable[int], k: int, strategy: str) -> list[tuple[int, float]]:
    if strategy not in ('Item-CF', 'CF + CBF 0.3', 'CBF'):
        raise ValueError(f'지원하지 않는 모델: {strategy}')
    if history.shape != (1, model['X'].shape[1]):
        raise ValueError('사용자 이력 벡터의 게임 수가 일치하지 않습니다.')
    blocked = set(int(i) for i in blocked)
    if strategy == 'CBF':
        return _topk(_profile_content(model, history), blocked, k)

    cf = np.asarray((history @ model['WT']).toarray()).ravel().astype(np.float64)
    if strategy == 'Item-CF':
        return _topk(cf, blocked, k)

    # Preserve the frozen experiment's two-stage CF top-100 + Min-Max CBF rerank.
    masked = cf.copy()
    if blocked:
        masked[list(blocked)] = -np.inf
    n = min(int(model['info'].get('cf_candidates', 100)), int(np.isfinite(masked).sum()))
    if n <= 0:
        return []
    # same argpartition candidate rule as RerankHybrid.prepare()
    candidates = np.argpartition(-masked, n - 1)[:n]
    cf_part = _minmax(masked[candidates])
    cb = _profile_content(model, history)[candidates]
    cb *= 1.0 + float(model['info'].get('cold_boost', 1.0)) * model['cold'][candidates]
    total = cf_part + Config().demo_comparison_cb_weight * _minmax(cb)
    order = np.argsort(-total, kind='stable')[:k]
    return [(int(candidates[j]), float(total[j])) for j in order]


def recommend_known_user(model: dict, user_index: int, k: int = 5,
                         strategy: str = 'Item-CF') -> list[tuple[int, float]]:
    if not 0 <= user_index < model['X'].shape[0]:
        raise IndexError('사용자 인덱스가 범위를 벗어났습니다.')
    return _history_recommend(model, model['X'][user_index],
                              model['seen'][user_index].indices, k, strategy)


def recommend_selected_games(model: dict, game_indices: list[int], k: int = 5,
                              strategy: str = 'Item-CF') -> list[tuple[int, float]]:
    """Build a new *demo* user from positively liked games, without retraining.

    This is a fold-in/pseudo-user inference, *not* a validated user cold-start model.
    Equal confidence 1.0 is used for each selection; unlike reviewed users, no
    hours-played weights or negative feedback are available.
    """
    ids = sorted(set(int(i) for i in game_indices))
    if not ids:
        return []
    n = model['X'].shape[1]
    if any(i < 0 or i >= n for i in ids):
        raise ValueError('게임 번호가 범위를 벗어났습니다.')
    x = sparse.csr_matrix((np.ones(len(ids), dtype=np.float32),
                           (np.zeros(len(ids), dtype=int), ids)), shape=(1, n))
    return _history_recommend(model, x, ids, k, strategy)


def recommend_tags(model: dict, tags: list[str], k: int = 5) -> list[tuple[int, float]]:
    """Cold-start fallback: match exact tag TF-IDF columns (no CF history)."""
    vocab = {str(tag): i for i, tag in enumerate(model['info']['content_tag_vocab'])}
    indices = [vocab[t] for t in set(tags) if t in vocab]
    if not indices:
        return []
    scores = np.asarray(model['V'][:, indices].sum(axis=1)).ravel()
    return _topk(scores, (), k)

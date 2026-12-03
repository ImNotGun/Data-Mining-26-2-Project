"""Cold-start experiments, run AFTER the final test evaluation (they never touch model selection).

(A) User cold start  - how does each model do when a user has only m positive reviews?
    * cold users = random sample of users; they are REMOVED from model fitting
      (item stats, rules, centroids come from the other users only).
    * at scoring time a cold user is "folded in" with only his/her EARLIEST m positive reviews
      (m = 1, 3, 5, 10, full). Candidate set and targets are identical for every m, so only
      the visible history changes.
    * NEW - history-aware hybrid ("Cold-aware hybrid"): every component is scaled by its
      per-user maximum and blended over ALL unseen games,
          score = CF + w_pop*Pop + w_ar*AR + w_km*KM + w_cb*CB,
      with one weight vector per history length m. With 1 review CF is unreliable (popularity
      wins), with 10+ reviews CF dominates; the weights are TUNED ON VALIDATION users with the
      same simulation (fit on train, targets = validation), then applied once on test.

(B) Item cold start  - how does each model rank NEW games?
    * cold games = random fraction of all games. In the fitting data each cold game keeps only
      its c EARLIEST positive reviews (c = 0, 5, 20); tags/description stay available.
    * "new-release shelf" protocol: candidates are the cold games only (minus games the user
      already reviewed), targets are test positives on cold games. A Random baseline calibrates
      the chance level.
    * the main hybrid re-ranks only CF's top-N, so it can never surface a game CF has no data
      for. Here the hybrid is computed over the whole cold pool (min-max inside the pool,
      CF + w_km*KM + w_ar*AR + cb_weight*CB). Weights are fixed a priori, not tuned on test.
"""
import itertools
import json
import logging
import os
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from . import kmeans as km
from .metrics import evaluate, RankAccumulator
from .models import RerankHybrid, _binary

log = logging.getLogger(__name__)

# search grid of the cold-aware hybrid (CF weight is fixed to 1; 6*3*2*3 = 108 combinations)
COLD_KEYS = ("pop", "ar", "km", "cb")
COLD_GRID = {"pop": (0.0, 0.5, 1.0, 2.0, 4.0, 8.0), "ar": (0.0, 0.5, 1.0),
             "km": (0.0, 0.5), "cb": (0.0, 0.5, 1.0)}


# ------------------------------------------------------------------ helpers
def _fit_positives(ds, parts=("train", "val")):
    """Positive reviews of the given parts, oldest first (stable, so ties keep file order)."""
    d = ds.df[ds.df.part.isin(parts) & ds.df.is_recommended]
    return d.sort_values("date", kind="stable")


def _conf(d, rows, n_rows, n_items):
    """confidence = 1 + log1p(hours), same definition as Dataset.confidence()."""
    hours = d.hours.clip(lower=0).fillna(0).to_numpy(np.float32)
    return sparse.csr_matrix((1.0 + np.log1p(hours), (rows, d.i.to_numpy())),
                             shape=(n_rows, n_items), dtype=np.float32)


def _groups(X):
    cnt = np.asarray((X > 0).sum(axis=0)).ravel()
    order = np.argsort(-cnt, kind="stable")
    g = np.ones(len(cnt), int)
    g[order[: int(0.2 * len(cnt))]] = 0
    g[order[int(0.5 * len(cnt)):]] = 2
    return g, cnt


def _swap_users(comps, X_u):
    """Replace the user-side state of fitted models by the (cold) users' histories.
    Item-side state (similarities, rules, tag matrix, centroids, popularity) is untouched."""
    comps["cf"].X = X_u
    comps["cb"].X = X_u
    comps["ar"].B = _binary(X_u)
    k = comps["km"]
    F, _ = km.user_features(X_u, k.T, k.scaling, k.feat_stats)   # reuse fitted z-score stats
    k.labels, _ = km._assign(F, k.centers)                       # nearest fitted centroid


def _pool(fn, idx, n_items):
    """Restrict a dense score function to the columns in idx (everything else -1e9)."""
    def f(users):
        s = fn(users)
        out = np.full((len(users), n_items), -1e9, np.float32)
        out[:, idx] = s[:, idx]
        return out
    return f


def _pool_hybrid(comps, w, cb_weight, idx, seen):
    n_items = seen.shape[1]

    def f(users):
        r, c = seen[users].nonzero()
        total = 0.0
        for key, wk in (("cf", 1.0), ("km", w.get("km", 0.0)), ("ar", w.get("ar", 0.0)), ("cb", cb_weight)):
            if not wk:
                continue
            m = comps[key]
            s = (m.score(users, tie_break=False) if key in ("km", "ar") else m.score(users))
            s = s.astype(np.float32, copy=True)
            s[r, c] = np.nan                         # seen games must not shape the normalisation
            P = s[:, idx]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # a user who saw every pool game -> all-NaN row
                lo, hi = np.nanmin(P, axis=1, keepdims=True), np.nanmax(P, axis=1, keepdims=True)
            total = total + wk * np.nan_to_num((P - lo) / np.maximum(hi - lo, 1e-12))
        out = np.full((len(users), n_items), -1e9, np.float32)
        out[:, idx] = total
        return out
    return f


# ------------------------------------------------------------------ history-aware hybrid
def _norm_components(comps, users, seen_rows):
    """Every component divided by its per-user maximum over UNSEEN games (-> [0, 1])."""
    r, c = seen_rows.nonzero()
    out = {}
    for key in ("cf", "pop", "ar", "km", "cb"):
        m = comps[key]
        s = m.score(users, tie_break=False) if key in ("ar", "km") else m.score(users)
        s = np.array(s, dtype=np.float32, copy=True)
        s[r, c] = 0.0
        out[key] = s / np.maximum(s.max(axis=1, keepdims=True), 1e-12)
    return out


def _combine(comp, w):
    S = comp["cf"] + 1e-6 * comp["pop"]                    # tiny popularity term breaks ties
    for key in COLD_KEYS:
        if w.get(key):
            S = S + w[key] * comp[key]
    return S


class ColdAwareHybrid:
    """CF + weighted popularity / Apriori / K-means / content, weights chosen per history length."""
    name = "Cold-aware hybrid"

    def __init__(self, comps, seen, weights):
        self.comps, self.seen, self.weights = comps, seen.tocsr(), weights

    def score(self, users):
        return _combine(_norm_components(self.comps, users, self.seen[users]), self.weights)


def _topk(S, K):
    top = np.argpartition(-S, K - 1, axis=1)[:, :K]
    order = np.argsort(-np.take_along_axis(S, top, axis=1), axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1)


# ------------------------------------------------------------------ shared cold-user setup
def _cold_context(ds, fit_fn, cfg, parts, T_target, n_cold, seed):
    """Sample cold users, fit all models WITHOUT them, keep their review history for fold-in."""
    rng = np.random.default_rng(seed)
    d = _fit_positives(ds, parts)
    with_targets = np.flatnonzero(np.diff(T_target.indptr) > 0)
    pool = np.intersect1d(with_targets, np.unique(d.u.to_numpy()))
    cold = np.sort(rng.choice(pool, min(n_cold, len(pool) // 2), replace=False))   # keep >= half for fitting
    is_cold = np.zeros(ds.n_users, bool)
    is_cold[cold] = True
    d_other = d[~is_cold[d.u.to_numpy()]]
    X_other = _conf(d_other, d_other.u.to_numpy(), ds.n_users, ds.n_items)[~is_cold]
    comps = fit_fn(X_other)
    groups, cnt = _groups(X_other)
    d_c = d[is_cold[d.u.to_numpy()]]
    return {"comps": comps, "cold": cold, "groups": groups, "cnt": cnt, "d_c": d_c,
            "local": np.searchsorted(cold, d_c.u.to_numpy()),
            "rank": d_c.groupby("u").cumcount().to_numpy(),      # 0 = oldest review of that user
            "T": T_target.tocsr()[cold], "n_fit_users": int((~is_cold).sum())}


def _fold(ctx, ds, m):
    """Give the cold users only their earliest m positive reviews (m='full' -> everything)."""
    d_c, local = ctx["d_c"], ctx["local"]
    sel = np.ones(len(d_c), bool) if m == "full" else ctx["rank"] < m
    _swap_users(ctx["comps"], _conf(d_c[sel], local[sel], len(ctx["cold"]), ds.n_items))


def _label(m):
    return "full" if m == "full" else str(m)


# ------------------------------------------------------------------ (A0) tune on validation
def tune_cold_weights(ds, fit_fn, cfg, seen_tr, T_val, hist_sizes=(1, 3, 5, 10), n_cold=2000, seed=1):
    """Same cold simulation as the test, but fit on TRAIN and score validation targets."""
    ctx = _cold_context(ds, fit_fn, cfg, ("train",), T_val, n_cold, seed)
    comps, K, tk = ctx["comps"], max(cfg.k_list), f"ndcg@{cfg.tune_k}"
    n = len(ctx["cold"])
    seen, T = seen_tr.tocsr()[ctx["cold"]], ctx["T"]
    combos = [dict(zip(COLD_KEYS, v)) for v in itertools.product(*(COLD_GRID[k] for k in COLD_KEYS))]
    # combos[0] has every weight 0 -> CF only (ties are resolved in favour of fewer components)
    chosen, rows = {}, []
    for m in list(hist_sizes) + ["full"]:
        _fold(ctx, ds, m)
        accs = [RankAccumulator((cfg.tune_k,), ds.n_items) for _ in combos]
        for b0 in range(0, n, cfg.batch_size):
            ub = np.arange(b0, min(b0 + cfg.batch_size, n))
            sb = seen[ub]
            r, c = sb.nonzero()
            comp = _norm_components(comps, ub, sb)
            Tb = T[ub]
            for w, acc in zip(combos, accs):
                S = _combine(comp, w)
                S[r, c] = -np.inf
                acc.add(_topk(S, K), Tb)
        scores = np.array([np.mean(a.per[tk]) for a in accs])
        best = int(np.argmax(scores))
        chosen[_label(m)] = combos[best]
        rows.append({"history": _label(m), **{f"w_{k}": combos[best][k] for k in COLD_KEYS},
                     f"val_{tk}": scores[best], f"val_{tk}_cf_only": scores[0], "n_users": n})
        log.info("cold-aware tuning: history=%s best=%s val %s=%.4f (CF only %.4f)",
                 _label(m), combos[best], tk, scores[best], scores[0])
    return chosen, pd.DataFrame(rows)


# ------------------------------------------------------------------ (A) user cold start
def user_coldstart(ds, fit_fn, cfg, weights, seen_fit, T_test, cold_weights=None,
                   hist_sizes=(1, 3, 5, 10), n_cold=3000, seed=0):
    ctx = _cold_context(ds, fit_fn, cfg, ("train", "val"), T_test, n_cold, seed)
    comps = ctx["comps"]
    cold_items = ctx["cnt"] < np.quantile(ctx["cnt"], cfg.cold_quantile)
    seen = seen_fit.tocsr()[ctx["cold"]]
    T = ctx["T"]
    users = np.arange(len(ctx["cold"]))

    rows, per_user = [], {}
    for m in list(hist_sizes) + ["full"]:
        _fold(ctx, ds, m)
        models = {"Popularity": comps["pop"].score, "K-means cluster-pop": comps["km"].score,
                  "Apriori rules": comps["ar"].score, "Item-based CF": comps["cf"].score,
                  "Content-based": comps["cb"].score}
        for name, key in (("Hybrid (accuracy)", "acc"), ("Hybrid (tail-aware)", "tail")):
            models[name] = RerankHybrid(comps["cf"], comps, seen, cfg.n_candidates, cold_items,
                                        cfg.cold_boost, weights[key]).score
        if cold_weights:
            models["Cold-aware hybrid (val-tuned)"] = ColdAwareHybrid(comps, seen, cold_weights[_label(m)]).score
        for name, fn in models.items():
            s, per = evaluate(fn, users, T, seen, cfg.k_list, cfg.batch_size, ctx["groups"])
            hist = "full (fold-in)" if m == "full" else str(m)
            rows.append({"history": hist, "model": name, **s})
            per_user[(hist, name)] = np.asarray(per[f"ndcg@{cfg.tune_k}"])
        log.info("user cold start: history=%s done", m)
    return (pd.DataFrame(rows), {"n_cold_users": int(len(ctx["cold"])), "hist_sizes": list(hist_sizes),
                                 "n_fit_users": ctx["n_fit_users"]}, _paired_tests(per_user))


def _paired_tests(per_user, target="Cold-aware hybrid (val-tuned)",
                  others=("Hybrid (accuracy)", "Item-based CF", "Apriori rules", "Popularity")):
    """Paired Wilcoxon on per-user NDCG (same cold users for every model).
    mean_diff > 0 means the cold-aware hybrid is better; ci95 is for the mean difference."""
    from scipy import stats
    rows = []
    for (hist, name), a in per_user.items():
        if name != target:
            continue
        for o in others:
            b = per_user[(hist, o)]
            d = a - b
            p = stats.wilcoxon(a, b, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
            rows.append({"history": hist, "comparison": f"{target} vs {o}", "mean_diff": d.mean(),
                         "ci95": 1.96 * d.std(ddof=1) / np.sqrt(len(d)), "wilcoxon_p": p, "n_users": len(d)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ (B) item cold start
def item_coldstart(ds, fit_fn, cfg, weights, seen_fit, T_test, frac=0.1, keep_grid=(0, 5, 20),
                   cb_weight=1.0, max_users=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = _fit_positives(ds)
    cold_idx = np.sort(rng.choice(ds.n_items, int(frac * ds.n_items), replace=False))
    is_ci = np.zeros(ds.n_items, bool)
    is_ci[cold_idx] = True
    rec_is_cold = is_ci[d.i.to_numpy()]
    rank_in_item = d.groupby("i").cumcount().to_numpy()        # 0 = earliest reviewer of the game

    T_c = (T_test.tocsr() @ sparse.diags(is_ci.astype(np.float32))).tocsr()
    T_c.eliminate_zeros()                                      # explicit zeros would count as targets
    users = np.flatnonzero(np.diff(T_c.indptr) > 0)
    if len(users) > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    seen = seen_fit.tocsr()
    n_targets = int(T_c[users].nnz)
    rs = np.random.default_rng(seed + 1)

    rows = []
    for c in keep_grid:
        dk = d[~rec_is_cold | (rank_in_item < c)]              # cold games keep only c reviews
        comps = fit_fn(_conf(dk, dk.u.to_numpy(), ds.n_users, ds.n_items))
        models = {"Random": lambda u: rs.random((len(u), ds.n_items)).astype(np.float32),
                  "Popularity": comps["pop"].score, "K-means cluster-pop": comps["km"].score,
                  "Apriori rules": comps["ar"].score, "Item-based CF": comps["cf"].score,
                  "Content-based": comps["cb"].score}
        for name, fn in models.items():
            s, _ = evaluate(_pool(fn, cold_idx, ds.n_items), users, T_c, seen, cfg.k_list, cfg.batch_size)
            rows.append({"reviews_kept": str(c), "model": name, **s})
        hyb = _pool_hybrid(comps, weights["acc"], cb_weight, cold_idx, seen)
        s, _ = evaluate(hyb, users, T_c, seen, cfg.k_list, cfg.batch_size)
        rows.append({"reviews_kept": str(c), "model": "Hybrid (re-rank pool)", **s})
        log.info("item cold start: kept=%s done", c)
    return pd.DataFrame(rows), {"n_cold_items": int(len(cold_idx)), "n_eval_users": int(len(users)),
                                "n_target_interactions": n_targets, "keep_grid": list(keep_grid),
                                "cb_weight": cb_weight}


# ------------------------------------------------------------------ plots + entry point
def _curve(df, xcol, metric, path, title, xlabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plots import SERIES
    xs = list(dict.fromkeys(df[xcol]))
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for c, (name, g) in enumerate(df.groupby("model", sort=False)):
        g = g.set_index(xcol)
        ax.plot(range(len(xs)), [g.loc[x, metric] for x in xs], marker="o", lw=2,
                color=SERIES[c % len(SERIES)], label=name)
    ax.set_xticks(range(len(xs)), xs)
    ax.set(title=title, xlabel=xlabel, ylabel=metric)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def run_coldstart(cfg, ds, fit_fn, w_acc, w_tail, seen_fit, T_test, out_dir, seen_tr=None, T_val=None):
    """fit_fn(X) -> dict of fitted components (the pipeline's fit_all with the tuned params).
    seen_tr / T_val (train-only 'seen' matrix, validation targets) enable the validation-tuned
    cold-aware hybrid; without them that model is skipped."""
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    weights = {"acc": w_acc, "tail": w_tail}
    tk = f"ndcg@{cfg.tune_k}"

    cold_weights = None
    if seen_tr is not None and T_val is not None:
        cold_weights, vdf = tune_cold_weights(ds, fit_fn, cfg, seen_tr, T_val)
        vdf.to_csv(os.path.join(out_dir, "coldstart_val_tuning.csv"), index=False)
        with open(os.path.join(out_dir, "coldstart_weights.json"), "w", encoding="utf-8") as f:
            json.dump(cold_weights, f, indent=2)
        print("\n=== COLD-AWARE WEIGHTS (chosen on validation) ===")
        print(vdf.round(4).to_string(index=False))

    udf, uinfo, usig = user_coldstart(ds, fit_fn, cfg, weights, seen_fit, T_test, cold_weights)
    udf.to_csv(os.path.join(out_dir, "coldstart_user.csv"), index=False)
    if len(usig):
        usig.to_csv(os.path.join(out_dir, "coldstart_user_significance.csv"), index=False)
        print("\n=== COLD-AWARE vs OTHERS (paired Wilcoxon on per-user NDCG) ===")
        print(usig.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    _curve(udf, "history", tk, os.path.join(fig_dir, "coldstart_user.png"),
           f"User cold start: {tk.upper()} vs. visible history", "positive reviews visible (earliest m)")

    idf, iinfo = item_coldstart(ds, fit_fn, cfg, weights, seen_fit, T_test)
    idf.to_csv(os.path.join(out_dir, "coldstart_item.csv"), index=False)
    _curve(idf, "reviews_kept", tk, os.path.join(fig_dir, "coldstart_item.png"),
           f"Item cold start (new-release pool): {tk.upper()} vs. reviews of the new game", "positive reviews kept per new game")

    with open(os.path.join(out_dir, "coldstart_info.json"), "w", encoding="utf-8") as f:
        json.dump({"user": uinfo, "item": iinfo}, f, indent=2)
    show = ["model", "recall@20", tk, "hit@20"]
    print("\n=== USER COLD START ===")
    print(udf[["history"] + show].round(4).to_string(index=False))
    print("\n=== ITEM COLD START ===")
    print(idf[["reviews_kept"] + show].round(4).to_string(index=False))

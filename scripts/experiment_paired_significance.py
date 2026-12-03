"""Experiment 5: paired inference on experiment 4's Validation per-user metrics.

No model retraining, Test evaluation, or modification of project sources.
Run from the repository root:
  python scripts/experiment_paired_significance.py --results-dir results_weight_experiment --out-dir results_significance

PRIMARY (pre-specified): percentile__baseline versus minmax__baseline.
EXPLORATORY: percentile__ar_1 versus minmax__baseline, and versus percentile__baseline.

Bootstrap resamples *users*, not individual games/recommendations. Two-sided paired
Wilcoxon p-values are descriptive/exploratory; secondary endpoints and post-hoc
selected variants require caution about multiple testing and selection bias.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

METRICS = ("recall@10", "ndcg@10", "recall@20", "ndcg@20")
COMPARISONS = (
    ("primary_normalization", "minmax__baseline", "percentile__baseline"),
    ("exploratory_ar1_vs_original", "minmax__baseline", "percentile__ar_1"),
    ("exploratory_ar1_vs_percentile", "percentile__baseline", "percentile__ar_1"),
    ("alternative_zsigmoid", "minmax__baseline", "zsigmoid__baseline"),
)


def prepare_paired(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    left = df.loc[df["setting"].eq(a), ["user_id", "val_positive", *METRICS]].copy()
    right = df.loc[df["setting"].eq(b), ["user_id", "val_positive", *METRICS]].copy()
    for name, subset in ((a, left), (b, right)):
        if subset.empty:
            raise ValueError(f"Setting not present in input file: {name}")
        if subset["user_id"].duplicated().any():
            raise ValueError(f"Duplicate user_id in setting {name}")
    joined = left.merge(right, on="user_id", how="outer", suffixes=("_a", "_b"), indicator=True,
                        validate="one_to_one")
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Settings have different users: {a} vs {b}; don't silently drop users")
    if not joined["val_positive_a"].eq(joined["val_positive_b"]).all():
        raise ValueError(f"The number of validation positives differs between {a} and {b}")
    if not joined["val_positive_a"].gt(0).all():
        raise ValueError("All evaluated users must have at least one positive validation target")
    for metric in METRICS:
        for suffix in ("a", "b"):
            joined[f"{metric}_{suffix}"] = pd.to_numeric(joined[f"{metric}_{suffix}"], errors="raise")
            if not np.isfinite(joined[f"{metric}_{suffix}"]).all():
                raise ValueError(f"NaN/inf values for {metric}_{suffix}")
    return joined.drop(columns=["_merge"]).sort_values("user_id").reset_index(drop=True)


def paired_bootstrap_ci(diff: np.ndarray, rng: np.random.Generator, repeats: int, chunk: int = 200):
    n = len(diff)
    means = np.empty(repeats)
    for start in range(0, repeats, chunk):
        k = min(chunk, repeats - start)
        indices = rng.integers(0, n, size=(k, n))
        means[start:start + k] = diff[indices].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def infer_metric(paired: pd.DataFrame, metric: str, rng: np.random.Generator, repeats: int) -> dict:
    x = paired[f"{metric}_a"].to_numpy(dtype=float)
    y = paired[f"{metric}_b"].to_numpy(dtype=float)
    d = y - x
    tol = 1e-12
    better = int(np.count_nonzero(d > tol))
    worse = int(np.count_nonzero(d < -tol))
    unchanged = len(d) - better - worse
    # For ties in metric changes, exclude exact zeros from signed-rank test.
    nonzero = d[np.abs(d) > tol]
    p_wilcoxon = float(wilcoxon(nonzero, alternative="two-sided", method="auto").pvalue) if len(nonzero) else 1.0
    p_sign = float(binomtest(better, better + worse, p=0.5, alternative="two-sided").pvalue) if better + worse else 1.0
    low, high = paired_bootstrap_ci(d, rng, repeats)
    return {
        "metric": metric,
        "users": len(d),
        "mean_original": float(x.mean()),
        "mean_new": float(y.mean()),
        "mean_difference": float(d.mean()),
        "relative_change_pct": float(100 * d.mean() / x.mean()) if x.mean() else np.nan,
        "ci95_low": float(low), "ci95_high": float(high),
        "users_better": better, "users_worse": worse, "users_unchanged": unchanged,
        "wilcoxon_two_sided_p": p_wilcoxon,
        "sign_test_two_sided_p": p_sign,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", default="results_weight_experiment")
    p.add_argument("--out-dir", default="results_significance")
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.bootstrap < 100:
        p.error("--bootstrap must be >= 100")
    inpath = Path(args.results_dir) / "user_level_validation.csv"
    if not inpath.is_file():
        p.error(f"Missing {inpath}; run experiment_hybrid_weights.py first")
    df = pd.read_csv(inpath, encoding="utf-8-sig")
    needed = {"setting", "user_id", "val_positive", *METRICS}
    if not needed.issubset(df.columns):
        p.error(f"Missing required columns: {sorted(needed-set(df.columns))}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    results = []
    detail = []
    available = set(df.setting)
    for label, original, new in COMPARISONS:
        if original not in available or new not in available:
            print(f"Skipping {label}: required setting missing ({original}, {new})")
            continue
        paired = prepare_paired(df, original, new)
        print(f"Comparing {label}: {original} -> {new} ({len(paired):,} users)", flush=True)
        for metric in METRICS:
            row = infer_metric(paired, metric, rng, args.bootstrap)
            results.append({"comparison": label, "original_setting": original, "new_setting": new, **row})
            if metric in ("recall@10", "ndcg@10"):
                print(f"  {metric}: {row['mean_original']:.6f} -> {row['mean_new']:.6f}, "
                      f"diff={row['mean_difference']:+.6f}, "
                      f"95% CI=[{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}], "
                      f"better/worse/same={row['users_better']}/{row['users_worse']}/{row['users_unchanged']}, "
                      f"Wilcoxon p={row['wilcoxon_two_sided_p']:.5g}")
        if label == "primary_normalization":
            for metric in METRICS:
                paired[f"delta_{metric}"] = paired[f"{metric}_b"] - paired[f"{metric}_a"]
            detail = paired[["user_id", "val_positive_a", *[f"delta_{m}" for m in METRICS]]].rename(columns={"val_positive_a":"val_positive"})
    if not results:
        p.error("No comparisons could run; check setting names in user_level_validation.csv")
    result = pd.DataFrame(results)
    result.to_csv(out / "paired_significance_summary.csv", index=False, encoding="utf-8-sig")
    if isinstance(detail, pd.DataFrame):
        detail.to_csv(out / "primary_user_differences.csv", index=False, encoding="utf-8-sig")
    (out / "experiment_info.json").write_text(json.dumps({
        "input": str(inpath), "seed": args.seed, "bootstrap_repetitions": args.bootstrap,
        "unit_of_analysis": "user", "confidence_interval": "paired user bootstrap percentile 95%",
        "test": "two-sided paired Wilcoxon (nonzero changes) and exact sign test",
        "primary_comparison": "percentile__baseline vs minmax__baseline",
        "notes": [
            "Same Validation users, candidates, and original component weights for primary comparison.",
            "Exploratory ar_1 was chosen after observing Validation results: p-values and CI are descriptive, not confirmatory.",
            "No Test labels evaluated. Repeated inspection of same Validation can still overfit.",
            "Unobserved games are not necessarily dislikes; offline metrics are based on observed positive reviews.",
            "Bootstrap CI assumes users are the sampling units; metric values are bounded and can have many ties.",
            "No automatic correction for selection from all 42 configurations; avoid treating exploratory p-values as confirmation."
        ]
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()

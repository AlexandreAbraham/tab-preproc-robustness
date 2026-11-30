"""Aggregate the benchmark cache into results/benchmark_results.csv.

Walks cache/<dataset>/<knob>/<operator>/<model>/fold_<i>/results_<model>.json
(written by scripts/run_benchmark.py) and writes one row per
(dataset, model, knob, operator, fold) with the fold's test accuracy, AUROC
and cross-entropy, plus their mean, std and 95% Student-t CI across folds.
Rows already in the output CSV are kept for configurations the cache does not
cover; cache rows replace them otherwise.

Usage (from the repository root):
    python scripts/gather_results.py [--cache PATH] [--out-csv PATH]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

N_FOLDS = 5
CI_LEVEL = 0.95


# Metrics to extract from each results_*.json's classifier sub-dict.
# All are stored per-fold + per-config-mean, so downstream can pick any of them.
_METRIC_KEYS = ("test_accuracy", "test_roc_auc", "test_cross_entropy")


def _extract_metrics(results_json: dict) -> dict:
    """Return {metric_key: value or None} for every metric in _METRIC_KEYS."""
    for key, value in results_json.items():
        if "classifier" in key and isinstance(value, dict):
            return {m: value.get(m) for m in _METRIC_KEYS}
    return {m: None for m in _METRIC_KEYS}


SKIP_DATASETS: set = set()


def scan_cache(cache_dir: Path) -> pd.DataFrame:
    """Walk cache_dir and return per-fold rows for all present result files."""
    rows = []
    for dataset_dir in sorted(cache_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue
        if dataset_dir.name in SKIP_DATASETS:
            continue
        for exp_dir in sorted(dataset_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            for meth_dir in sorted(exp_dir.iterdir()):
                if not meth_dir.is_dir():
                    continue
                for model_dir in sorted(meth_dir.iterdir()):
                    if not model_dir.is_dir():
                        continue

                    # Per-fold metric extraction: {fold_idx: {metric: value}}
                    fold_metrics: dict[int, dict] = {}
                    for fold_idx in range(N_FOLDS):
                        result_file = model_dir / f"fold_{fold_idx}" / f"results_{model_dir.name}.json"
                        if not result_file.exists():
                            continue
                        try:
                            with open(result_file) as f:
                                results = json.load(f)
                        except (json.JSONDecodeError, OSError):
                            continue
                        m = _extract_metrics(results)
                        if m.get("test_accuracy") is not None:  # gate on accuracy presence
                            fold_metrics[fold_idx] = m

                    if not fold_metrics:
                        continue

                    # Per-metric mean/std/CI across the folds present.
                    per_metric_agg: dict[str, dict] = {}
                    for mkey in _METRIC_KEYS:
                        vals = [fm[mkey] for fm in fold_metrics.values() if fm.get(mkey) is not None]
                        if not vals:
                            per_metric_agg[mkey] = {"mean": float("nan"), "std": float("nan"),
                                                     "lo": float("nan"), "hi": float("nan")}
                            continue
                        n = len(vals)
                        mn = float(np.mean(vals))
                        if n >= 2:
                            sd = float(np.std(vals, ddof=1))
                            se = sd / np.sqrt(n)
                            t_crit = stats.t.ppf((1 + CI_LEVEL) / 2, df=n - 1)
                            lo, hi = mn - t_crit * se, mn + t_crit * se
                        else:
                            sd, lo, hi = float("nan"), mn, mn
                        per_metric_agg[mkey] = {"mean": mn, "std": sd, "lo": lo, "hi": hi}

                    for fold_idx, fm in fold_metrics.items():
                        row = {
                            "dataset": dataset_dir.name,
                            "model": model_dir.name,
                            "experiment_type": exp_dir.name,
                            "preprocessing_method": meth_dir.name,
                            "fold": fold_idx,
                            # Back-compat: legacy accuracy column names (mirror per_metric_agg["test_accuracy"]).
                            "accuracy":         fm.get("test_accuracy"),
                            "average_accuracy": per_metric_agg["test_accuracy"]["mean"],
                            "std_accuracy":     per_metric_agg["test_accuracy"]["std"],
                            "ci_low":           per_metric_agg["test_accuracy"]["lo"],
                            "ci_high":          per_metric_agg["test_accuracy"]["hi"],
                        }
                        # New metric columns.
                        for short, mkey in [("roc_auc", "test_roc_auc"),
                                             ("cross_entropy", "test_cross_entropy")]:
                            row[short] = fm.get(mkey)
                            row[f"average_{short}"] = per_metric_agg[mkey]["mean"]
                            row[f"std_{short}"]     = per_metric_agg[mkey]["std"]
                            row[f"ci_low_{short}"]  = per_metric_agg[mkey]["lo"]
                            row[f"ci_high_{short}"] = per_metric_agg[mkey]["hi"]
                        rows.append(row)
    return pd.DataFrame(rows)


def merge_with_existing(new_df: pd.DataFrame, old_csv: Path) -> pd.DataFrame:
    """Merge new rows into old CSV. New rows overwrite old ones on config match."""
    key_cols = ["dataset", "model", "experiment_type", "preprocessing_method", "fold"]
    if not old_csv.exists():
        print(f"  (no existing CSV at {old_csv}; using cache-only rows)")
        return new_df

    old_df = pd.read_csv(old_csv)
    # Drop rows for datasets we now explicitly skip (e.g. click-prediction-small).
    if SKIP_DATASETS:
        before = len(old_df)
        old_df = old_df[~old_df["dataset"].isin(SKIP_DATASETS)]
        if before != len(old_df):
            print(f"  dropped {before - len(old_df)} rows for SKIP_DATASETS={sorted(SKIP_DATASETS)}")
    # Configs newly covered by cache
    new_keys = set(map(tuple, new_df[key_cols].values.tolist()))
    old_kept = old_df[~old_df[key_cols].apply(tuple, axis=1).isin(new_keys)]
    merged = pd.concat([old_kept, new_df], ignore_index=True)
    merged = merged.sort_values(by=key_cols).reset_index(drop=True)
    print(f"  merged: {len(old_df)} old + {len(new_df)} new -> "
          f"{len(merged)} rows (replaced {len(old_df) - len(old_kept)})")
    return merged


def main():
    ap = argparse.ArgumentParser()
    repo = Path(__file__).resolve().parents[1]
    ap.add_argument("--cache", type=Path, default=repo / "cache")
    ap.add_argument("--out-csv", type=Path, default=repo / "results" / "benchmark_results.csv")
    args = ap.parse_args()

    print(f"Scanning cache at {args.cache} ...")
    new_df = scan_cache(args.cache)
    print(f"  cache produced {len(new_df)} rows "
          f"({new_df[['dataset','model','experiment_type','preprocessing_method']].drop_duplicates().shape[0]} unique configs)")

    print(f"\nMerging with {args.out_csv} ...")
    merged = merge_with_existing(new_df, args.out_csv)
    merged.to_csv(args.out_csv, index=False)
    print(f"\nWrote {len(merged)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()

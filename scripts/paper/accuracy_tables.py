"""Per-(dataset, model) reference / best / worst raw-accuracy table (Table 16).

Ref (%)   = mean over the 6 knobs of the model's classic-reference-method
            raw accuracy for that knob (a fixed single-configuration value
            per knob, so unlike Sens/Vol this is NOT an average over noisy
            alternatives and does not need the NewDS exclusion).
Best/Worst = max/min raw accuracy over every non-reference (knob, method)
            alternative, pooled across all 6 knobs. NewDS-excluded: a
            knob-no-op cell (dataset lacks that column type) is dropped from
            this pool, matching the paper's stated methodology (Appendix D.1)
            — otherwise HPO-retuning noise on an empty knob could spuriously
            win the top or bottom rank.
Delta_best/worst = Best/Worst - Ref, accuracy points.

NICL redaction: per publication restrictions, NICL's absolute Ref/Best/Worst
values are not reported. This is applied UNIFORMLY to every NICL row
regardless of the underlying number — never only to unfavorable ones — so
the redaction itself carries no information about performance. Delta_best/
Delta_worst (relative, not absolute) are unaffected and still reported.

Split into two halves by dataset (two-page layout).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

from paper_metrics import (
    FEATURE_ORDER, METRIC_COL, MODEL_FAMILIES, REFERENCE_PREPROCESSING_PER_MODEL,
    knob_applicable, load_data, output_path,
)

MODEL_ORDER = [
    "xgboost", "lightgbm", "catboost",      # Tree-based
    "modernnca", "realmlp", "tabm",         # MLP-based
    "tabicl", "tabpfn", "nicl",             # TFMs (nicl)
]
MODEL_DISPLAY = {
    "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
    "modernnca": "ModernNCA", "realmlp": "RealMLP", "tabm": "TabM",
    "tabicl": "TabICL", "tabpfn": "TabPFN", "nicl": "NICL",
}
REDACTED_MODELS = {"nicl"}  # NICL: not permitted to publish absolute accuracy
REDACT_TOKEN = "\\textemdash"

DATASET_ORDER = [
    "aivshuman-batch2", "clear-batch2", "complaints-batch1", "jobai-batch2",
    "jobfraud-batch2", "kickstarter-batch1", "spotify-complete-batch1",
    "diabetes-130us", "traffic-violations",
]
DATASET_DISPLAY = {
    "aivshuman-batch2": "aivshuman", "clear-batch2": "clear",
    "complaints-batch1": "complaints", "jobai-batch2": "jobai",
    "jobfraud-batch2": "jobfraud", "kickstarter-batch1": "kickstarter",
    "spotify-complete-batch1": "spotify", "diabetes-130us": "diabetes",
    "traffic-violations": "traffic",
}


def ref_best_worst(df, dataset, model):
    ref_vals = []
    pool = []
    for feature in FEATURE_ORDER:
        ref_prep = REFERENCE_PREPROCESSING_PER_MODEL[model][feature]
        sub = df.filter(
            (pl.col("dataset") == dataset)
            & (pl.col("experiment_type") == feature)
            & (pl.col("model") == model)
        )
        if sub.is_empty():
            continue
        ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
        if ref_row.is_empty():
            continue
        ref_vals.append(ref_row.select(METRIC_COL).item())

        if not knob_applicable(dataset, feature):
            continue
        for r in sub.iter_rows(named=True):
            if r["preprocessing_method"] == ref_prep:
                continue
            pool.append(r[METRIC_COL])

    if not ref_vals:
        return None
    ref = float(np.mean(ref_vals)) * 100
    best = max(pool) * 100 if pool else ref
    worst = min(pool) * 100 if pool else ref
    return ref, best, best - ref, worst, worst - ref


def fmt_delta(d: float) -> str:
    sign = "+" if d >= 0 else "$-$"
    return f"{sign}{abs(d):.1f}"


NO_DATA_TOKEN = "\\textit{n/a}"


def to_latex_rows(df, datasets):
    """Returns (lines, no_data_pairs) -- no_data_pairs lists every
    (dataset, model) that had zero cached rows at all, so the caller can
    footnote them rather than have them silently vanish from the table.
    """
    lines = []
    no_data_pairs = []
    for dataset in datasets:
        rows = []
        for model in MODEL_ORDER:
            result = ref_best_worst(df, dataset, model)
            if result is None:
                # Genuinely no cached runs for this (dataset, model) pair --
                # show it explicitly (NO_DATA_TOKEN) rather than silently
                # dropping the row, which previously made e.g. TabPFN on
                # spotify look like an oversight instead of a documented gap.
                no_data_pairs.append((dataset, model))
                rows.append((model, NO_DATA_TOKEN, NO_DATA_TOKEN, None, NO_DATA_TOKEN, None))
                continue
            ref, best, dbest, worst, dworst = result
            if model in REDACTED_MODELS:
                ref_s, best_s, worst_s = REDACT_TOKEN, REDACT_TOKEN, REDACT_TOKEN
            else:
                ref_s, best_s, worst_s = f"{ref:.1f}", f"{best:.1f}", f"{worst:.1f}"
            rows.append((model, ref_s, best_s, dbest, worst_s, dworst))

        for i, (model, ref_s, best_s, dbest, worst_s, dworst) in enumerate(rows):
            label = DATASET_DISPLAY[dataset] if i == 0 else ""
            dbest_s = NO_DATA_TOKEN if dbest is None else fmt_delta(dbest)
            dworst_s = NO_DATA_TOKEN if dworst is None else fmt_delta(dworst)
            lines.append(
                f"{label:<12} & {MODEL_DISPLAY[model]:<10} & {ref_s} & {best_s} & "
                f"{dbest_s} & {worst_s} & {dworst_s} \\\\"
            )
        lines.append("\\midrule")
    if lines and lines[-1] == "\\midrule":
        lines.pop()
    return lines, no_data_pairs


HEADER = [
    "% Auto-generated by scripts/paper/accuracy_tables.py",
    "% DO NOT EDIT.",
    "% ref = reference-pipeline accuracy (mean over knobs of ref-method acc)",
    "% best/worst = highest / lowest single-knob-swap accuracy (Delta rel. ref)",
    "% NICL absolute values redacted (publication restriction); deltas unaffected.",
    "% n/a = zero cached runs exist for this (dataset, model) pair (a real data",
    "% gap, not a redaction) -- see the caption for which pairs are affected.",
    "\\begin{tabular}{l l r r r r r}",
    "\\toprule",
    "Dataset & Model & Ref (\\%) & Best (\\%) & $\\Delta_{\\mathrm{best}}$ & "
    "Worst (\\%) & $\\Delta_{\\mathrm{worst}}$ \\\\",
    "\\midrule",
]
FOOTER = ["\\bottomrule", "\\end{tabular}", ""]


def main():
    raw = load_data()
    df = raw.df

    mid = (len(DATASET_ORDER) + 1) // 2
    half1, half2 = DATASET_ORDER[:mid], DATASET_ORDER[mid:]

    all_no_data = []
    for suffix, half in [("1", half1), ("2", half2)]:
        rows, no_data_pairs = to_latex_rows(df, half)
        all_no_data.extend(no_data_pairs)
        body = "\n".join(HEADER + rows + FOOTER)
        name = f"tab_accuracy_ref_best_worst_{suffix}.tex"
        with open(output_path("tables", name), "w") as f:
            f.write(body)
        print("  wrote tables/" + name)

    if all_no_data:
        print("\n  n/a cells (zero cached runs -- a real data gap, not redaction):")
        for d, m in all_no_data:
            print(f"    {d} / {m}")
    else:
        print("\n  No n/a cells: every (dataset, model) pair has at least one cached run.")


if __name__ == "__main__":
    main()

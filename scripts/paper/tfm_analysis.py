"""TFM-specific analyses (appendix).

- tables/tab_tfm_public_only.tex: TFM family Sens/Vol with and without NICL,
  i.e. restricted to the publicly available TFMs (TabPFN, TabICL).
- tables/tab_cross_family_per_knob.tex, tables/tab_cross_family_share.tex:
  per-knob family Sens, and the share of each family's Vol coming from each
  knob (with its Herfindahl concentration index).
- tables/tfm_case_studies.md: largest accuracy changes caused by a single
  preprocessing switch for each TFM, in raw accuracy points.

All under the paper's default reference (modelwise_classic).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from paper_metrics import (
    FAMILIES, FEATURE_ORDER, METRIC_COL, MODEL_FAMILIES, REFERENCE_PREPROCESSING_PER_MODEL,
    knob_applicable, load_data, output_path, relative_score_models,
    sensitivity_family_feature, sensitivity_model_feature,
    volatility_per_family, volatility_per_model, write_tex,
)

GEN = "scripts/paper/tfm_analysis.py"
REF_MODE = "modelwise_classic"
TFMS = MODEL_FAMILIES["TFMs"]
PUBLIC_TFMS = [m for m in TFMS if m != "nicl"]


def _mean_sens(df, models, feature) -> float:
    vals = [s for s in (sensitivity_model_feature(df, m, feature, REF_MODE) for m in models)
            if not np.isnan(s)]
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------------------
# With and without NICL
# ---------------------------------------------------------------------------

def public_only(df):
    model_vol = volatility_per_model(df, ref_mode=REF_MODE)
    vol_full = volatility_per_family(model_vol)["TFMs"]
    vol_public = float(np.nanmean([model_vol[m] for m in PUBLIC_TFMS]))
    vol_nicl = model_vol.get("nicl", float("nan"))

    lines = [
        "\\begin{tabular}{l r r r r}",
        "\\toprule",
        "Knob & Sens (baseline) & Sens (public TFMs) & $\\Delta$ & NICL alone \\\\",
        "\\midrule",
    ]
    for f in FEATURE_ORDER:
        s_full = sensitivity_family_feature(df, "TFMs", f, REF_MODE)
        s_pub = _mean_sens(df, PUBLIC_TFMS, f)
        s_nicl = sensitivity_model_feature(df, "nicl", f, REF_MODE)
        lines.append(f"{f:<12} & {s_full:.4f} & {s_pub:.4f} & {s_pub - s_full:+.4f} & "
                     f"{s_nicl:.4f} \\\\")
    lines.append("\\midrule")
    lines.append(
        f"\\textbf{{Vol (family)}} & \\textbf{{{vol_full:.4f}}} & "
        f"\\textbf{{{vol_public:.4f}}} & \\textbf{{{vol_public - vol_full:+.4f}}} & "
        f"{vol_nicl:.4f} \\\\"
    )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write_tex("tab_tfm_public_only.tex", lines, GEN)


# ---------------------------------------------------------------------------
# TFMs vs the other families
# ---------------------------------------------------------------------------

def cross_family(df):
    sens = {fam: {f: sensitivity_family_feature(df, fam, f, REF_MODE) for f in FEATURE_ORDER}
            for fam in FAMILIES}
    sens["TFMs (public only)"] = {f: _mean_sens(df, PUBLIC_TFMS, f) for f in FEATURE_ORDER}

    lines = [
        "\\begin{tabular}{l r r r r}",
        "\\toprule",
        "Knob & TFMs & TFMs (public) & Tree-based & MLP-based \\\\",
        "\\midrule",
    ]
    for f in FEATURE_ORDER:
        vals = {fam: sens[fam][f] for fam in FAMILIES if not np.isnan(sens[fam][f])}
        top = max(vals, key=vals.get) if vals else None
        cell = {fam: (f"\\textbf{{{sens[fam][f]:.3f}}}" if fam == top else f"{sens[fam][f]:.3f}")
                for fam in FAMILIES}
        lines.append(f"{f:<12} & {cell['TFMs']} & {sens['TFMs (public only)'][f]:.3f} & "
                     f"{cell['Tree-based']} & {cell['MLP-based']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write_tex("tab_cross_family_per_knob.tex", lines, GEN)

    # Share of a family's total Vol coming from each knob.
    share, herfindahl = {}, {}
    for fam, per_knob in sens.items():
        total = sum(v for v in per_knob.values() if not np.isnan(v))
        share[fam] = {f: (v / total) if (total > 0 and not np.isnan(v)) else float("nan")
                      for f, v in per_knob.items()}
        s = np.array([v for v in share[fam].values() if not np.isnan(v)])
        herfindahl[fam] = float(np.sum(s ** 2))

    cols = ["TFMs", "TFMs (public only)", "Tree-based", "MLP-based"]
    lines = [
        "\\begin{tabular}{l r r r r}",
        "\\toprule",
        "Knob & TFMs & TFMs (public) & Tree-based & MLP-based \\\\",
        "\\midrule",
    ]
    for f in FEATURE_ORDER:
        lines.append(f"{f:<12} & " + " & ".join(f"{share[c][f]:.2f}" for c in cols) + " \\\\")
    lines.append("\\midrule")
    lines.append("Herfindahl   & " + " & ".join(f"{herfindahl[c]:.2f}" for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write_tex("tab_cross_family_share.tex", lines, GEN)


# ---------------------------------------------------------------------------
# Case studies
# ---------------------------------------------------------------------------

def signed_deltas(df) -> pd.DataFrame:
    """One row per (TFM, dataset, knob, alternative): raw-accuracy change vs reference."""
    relative = relative_score_models()  # absolute accuracies not published for these
    rows = []
    for model in TFMS:
        for feature in FEATURE_ORDER:
            ref_prep = REFERENCE_PREPROCESSING_PER_MODEL[model][feature]
            datasets = df.filter(pl.col("experiment_type") == feature)["dataset"].unique().to_list()
            for dataset in datasets:
                if not knob_applicable(dataset, feature):
                    continue
                sub = df.filter((pl.col("dataset") == dataset)
                                & (pl.col("experiment_type") == feature)
                                & (pl.col("model") == model))
                ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
                if sub.is_empty() or ref_row.is_empty():
                    continue
                ref_val = ref_row.select(METRIC_COL).item()
                for r in sub.iter_rows(named=True):
                    if r["preprocessing_method"] == ref_prep:
                        continue
                    rows.append({
                        "model": model, "dataset": dataset, "knob": feature,
                        "ref_method": ref_prep, "alt_method": r["preprocessing_method"],
                        "ref_accuracy": float("nan") if model in relative else ref_val,
                        "alt_accuracy": float("nan") if model in relative else r[METRIC_COL],
                        "delta_acc_pts": r[METRIC_COL] - ref_val,
                    })
    return pd.DataFrame(rows)


def _acc(v) -> str:
    return "n/p" if pd.isna(v) else f"{v:.3f}"  # n/p: not published


def case_studies(df, k: int = 15):
    deltas = signed_deltas(df)
    md = ["# TFM case studies", "",
          "Raw accuracy change when switching one knob away from the model's "
          "reference pipeline.", ""]
    header = ["| model | dataset | knob | ref | -> | alt | ref_acc | alt_acc | delta |",
              "|:---|:---|:---|:---|:---|:---|---:|---:|---:|"]
    for title, ascending in [(f"Top {k} losses", True), (f"Top {k} gains", False)]:
        md += [f"## {title}", ""] + header
        for _, r in deltas.sort_values("delta_acc_pts", ascending=ascending).head(k).iterrows():
            md.append(f"| {r['model']} | {r['dataset']} | {r['knob']} | `{r['ref_method']}` | "
                      f"-> | `{r['alt_method']}` | {_acc(r['ref_accuracy'])} | "
                      f"{_acc(r['alt_accuracy'])} | {r['delta_acc_pts']:+.3f} |")
        md.append("")

    md += ["## Largest loss and gain per (TFM, knob)", "",
           "| model | knob | direction | dataset | ref | -> | alt | delta |",
           "|:---|:---|:---|:---|:---|:---|:---|---:|"]
    for (model, knob), g in sorted(deltas.groupby(["model", "knob"])):
        for label, idx in [("best_upside", g["delta_acc_pts"].idxmax()),
                           ("worst_downside", g["delta_acc_pts"].idxmin())]:
            r = g.loc[idx]
            md.append(f"| {model} | {knob} | {label} | {r['dataset']} | `{r['ref_method']}` | "
                      f"-> | `{r['alt_method']}` | {r['delta_acc_pts']:+.3f} |")
    md.append("")
    with open(output_path("tables", "tfm_case_studies.md"), "w") as f:
        f.write("\n".join(md))
    print("  wrote tables/tfm_case_studies.md")


def main():
    df = load_data().df
    public_only(df)
    cross_family(df)
    case_studies(df)


if __name__ == "__main__":
    main()

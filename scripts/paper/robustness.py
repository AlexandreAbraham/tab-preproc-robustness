"""Robustness checks of the Sens/Vol rankings (appendix).

- Leave-one-alternative-out (LOAO): drop one operator of a knob at a time and
  compare the resulting rankings with the full-catalogue ones
  (tables/tab_loao.tex, plots/fig_loao_summary.pdf).
- Weight perturbation: replace the uniform average over a knob's operators by
  Dirichlet(alpha) weights (tables/tab_weight_perturbation.tex).
- Normalization: Vol under global, within-model and no normalization
  (tables/tab_norm_check.tex).
- Comparison counts: number of comparisons at each reporting scale and the
  Bonferroni CI inflation it would imply (tables/tab_comparison_counts.tex).

All under the paper's default reference (modelwise_classic).
"""

from __future__ import annotations

from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import t

from paper_metrics import (
    FAMILIES, FEATURE_ORDER, FULL_OPERATOR_SPACE, METRIC_COL, MODEL_FAMILIES,
    REFERENCE_PREPROCESSING_PER_MODEL, N_FOLDS,
    kendall_tau, knob_applicable, load_data, output_path, rank_from_dict,
    sensitivity_family_feature, sensitivity_model_feature,
    volatility_per_family, volatility_per_model, write_tex,
)

GEN = "scripts/paper/robustness.py"
REF_MODE = "modelwise_classic"


# ---------------------------------------------------------------------------
# Leave-one-alternative-out
# ---------------------------------------------------------------------------

def loao_baseline(df):
    model_vol = volatility_per_model(df, ref_mode=REF_MODE)
    per_knob_model = {f: {m: sensitivity_model_feature(df, m, f, REF_MODE) for m in model_vol}
                      for f in FEATURE_ORDER}
    per_knob_family = {f: {fam: sensitivity_family_feature(df, fam, f, REF_MODE)
                           for fam in MODEL_FAMILIES}
                       for f in FEATURE_ORDER}
    return {
        "model_vol": model_vol,
        "family_vol": volatility_per_family(model_vol),
        "per_knob_model": per_knob_model,
        "per_knob_family": per_knob_family,
    }


def loao_variants(df, base):
    """For each (knob, dropped operator), recompute Vol and the knob's Sens."""
    all_models = list(base["model_vol"].keys())
    variants = []
    for knob in FEATURE_ORDER:
        ops = FULL_OPERATOR_SPACE[knob]
        if len(ops) < 3:
            continue  # dropping one would leave a single alternative
        for drop in ops:
            kept = [o for o in ops if o != drop]
            allowed = {f: None for f in FEATURE_ORDER}
            allowed[knob] = kept
            model_vol = volatility_per_model(df, ref_mode=REF_MODE,
                                             allowed_methods_by_feature=allowed)
            variants.append({
                "knob": knob,
                "dropped": drop,
                "model_vol": model_vol,
                "family_vol": volatility_per_family(model_vol),
                "per_model_knob": {m: sensitivity_model_feature(df, m, knob, REF_MODE,
                                                                allowed_methods=kept)
                                   for m in all_models},
                "per_family_knob": {fam: sensitivity_family_feature(df, fam, knob, REF_MODE,
                                                                    allowed_methods=kept)
                                    for fam in MODEL_FAMILIES},
            })
    return variants


def loao_summary(base, variants) -> pd.DataFrame:
    base_model_rank = rank_from_dict(base["model_vol"])
    base_family_rank = rank_from_dict(base["family_vol"])
    rows = []
    for v in variants:
        m_rank = rank_from_dict(v["model_vol"])
        f_rank = rank_from_dict(v["family_vol"])
        rows.append({
            "knob": v["knob"],
            "dropped": v["dropped"],
            "tau_model_vol": kendall_tau(base_model_rank, m_rank),
            "tau_family_vol": kendall_tau(base_family_rank, f_rank),
            "tau_model_knob": kendall_tau(rank_from_dict(base["per_knob_model"][v["knob"]]),
                                          rank_from_dict(v["per_model_knob"])),
            "max_shift_model_vol": max(abs(m_rank[k] - base_model_rank[k])
                                       for k in m_rank if k in base_model_rank),
            "max_shift_family_vol": max(abs(f_rank[k] - base_family_rank[k])
                                        for k in f_rank if k in base_family_rank),
            "top1_model_preserved": (min(base_model_rank, key=base_model_rank.get)
                                     == min(m_rank, key=m_rank.get)),
        })
    return pd.DataFrame(rows)


def loao_per_knob(summary: pd.DataFrame) -> pd.DataFrame:
    return summary.groupby("knob").agg(
        mean_tau_model_vol=("tau_model_vol", "mean"),
        mean_tau_family_vol=("tau_family_vol", "mean"),
        max_shift_model_vol=("max_shift_model_vol", "max"),
        frac_top1_model_preserved=("top1_model_preserved", "mean"),
    ).reset_index()


def plot_loao_summary(summary: pd.DataFrame, per_knob: pd.DataFrame, out_pdf: str):
    """One point per LOAO trial; red crosses mark a change of the top-1 model."""
    order = per_knob.sort_values("mean_tau_model_vol", ascending=False)
    knobs = order["knob"].tolist()
    knob_x = {k: i for i, k in enumerate(knobs)}

    fig, ax = plt.subplots(figsize=(10, 5))
    rng = np.random.default_rng(0)
    for _, r in summary.iterrows():
        xi = knob_x[r["knob"]] + rng.uniform(-0.12, 0.12)
        preserved = bool(r["top1_model_preserved"])
        ax.scatter(xi, r["tau_model_vol"],
                   color="#4472c4" if preserved else "#c00000",
                   marker="o" if preserved else "X",
                   s=70, zorder=3, edgecolor="black", linewidth=0.5)
        if not preserved:
            ax.annotate(r["dropped"], (xi, r["tau_model_vol"]),
                        textcoords="offset points", xytext=(8, -3),
                        fontsize=8, color="#c00000")
    for k in knobs:
        i = knob_x[k]
        mean_tau = per_knob.loc[per_knob["knob"] == k, "mean_tau_model_vol"].iloc[0]
        ax.plot([i - 0.2, i + 0.2], [mean_tau, mean_tau], color="black", linewidth=1.5, zorder=2)

    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8)
    ax.set_ylim(0.6, 1.03)
    ax.set_xticks(range(len(knobs)))
    ax.set_xticklabels(knobs, rotation=30, ha="right")
    ax.set_ylabel("Kendall $\\tau$ vs full-WC model ranking\n(one point = dropping one operator)")
    ax.set_title("Leave-one-alternative-out (LOAO): per-operator model-ranking impact",
                 fontsize=13, fontweight="bold")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4472c4",
               markeredgecolor="black", markersize=9, label="Top-1 model preserved"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#c00000",
               markeredgecolor="black", markersize=9, label="Top-1 model changed"),
        Line2D([0], [0], color="black", linewidth=1.5, label="Mean (= Table 8)"),
    ], loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def loao(df):
    base = loao_baseline(df)
    summary = loao_summary(base, loao_variants(df, base))
    per_knob = loao_per_knob(summary)

    lines = [
        "\\begin{tabular}{l r r r r}",
        "\\toprule",
        "Knob & mean $\\tau$ model-Vol & mean $\\tau$ family-Vol & "
        "max shift model-Vol & frac top-1 model preserved \\\\",
        "\\midrule",
    ]
    for _, r in per_knob.sort_values("mean_tau_model_vol", ascending=False).iterrows():
        lines.append(
            f"{r['knob']:<12} & {r['mean_tau_model_vol']:.2f} & "
            f"{r['mean_tau_family_vol']:.2f} & {int(r['max_shift_model_vol'])} & "
            f"{r['frac_top1_model_preserved']:.2f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write_tex("tab_loao.tex", lines, GEN)

    plot_loao_summary(summary, per_knob, output_path("plots", "fig_loao_summary.pdf"))
    print("  wrote plots/fig_loao_summary.pdf")


# ---------------------------------------------------------------------------
# Weight perturbation
# ---------------------------------------------------------------------------

N_SAMPLES = 1000
SEED = 20260909
ALPHAS = [10.0, 3.0, 1.0]  # decreasing = stronger perturbation


def _uniform_weights() -> Dict[str, Dict[str, float]]:
    return {f: {op: 1.0 / len(FULL_OPERATOR_SPACE[f]) for op in FULL_OPERATOR_SPACE[f]}
            for f in FEATURE_ORDER}


def _dirichlet_weights(rng, alpha: float, only_knob: Optional[str] = None):
    w = _uniform_weights()
    for f in FEATURE_ORDER:
        if only_knob is not None and f != only_knob:
            continue
        ops = FULL_OPERATOR_SPACE[f]
        draw = rng.dirichlet([alpha] * len(ops))
        w[f] = {op: float(draw[i]) for i, op in enumerate(ops)}
    return w


def _top1(rank: Dict[str, int]) -> str:
    return min(rank, key=rank.get)


def _perturb(df, base_model_rank, base_family_rank, alpha, only_knob, rng) -> dict:
    taus_m, taus_f, top1_m, top1_f = [], [], 0, 0
    for _ in range(N_SAMPLES):
        w = _dirichlet_weights(rng, alpha, only_knob)
        mv = volatility_per_model(df, ref_mode=REF_MODE, weights_by_feature_method=w)
        mr, fr = rank_from_dict(mv), rank_from_dict(volatility_per_family(mv))
        taus_m.append(kendall_tau(base_model_rank, mr))
        taus_f.append(kendall_tau(base_family_rank, fr))
        top1_m += _top1(mr) == _top1(base_model_rank)
        top1_f += _top1(fr) == _top1(base_family_rank)
    return {
        "alpha": alpha,
        "tau_model_mean": float(np.mean(taus_m)),
        "tau_model_p05": float(np.quantile(taus_m, 0.05)),
        "tau_family_mean": float(np.mean(taus_f)),
        "frac_top1_model_preserved": top1_m / N_SAMPLES,
        "frac_top1_family_preserved": top1_f / N_SAMPLES,
    }


def weight_perturbation(df):
    mv = volatility_per_model(df, ref_mode=REF_MODE)
    base_model_rank = rank_from_dict(mv)
    base_family_rank = rank_from_dict(volatility_per_family(mv))
    rng = np.random.default_rng(SEED)
    # All knobs perturbed jointly.
    rows = [_perturb(df, base_model_rank, base_family_rank, a, None, rng) for a in ALPHAS]

    lines = [
        "\\begin{tabular}{r r r r r r}",
        "\\toprule",
        "$\\alpha$ & mean $\\tau$ model & p05 $\\tau$ model & mean $\\tau$ family & "
        "top-1 model preserved & top-1 family preserved \\\\",
        "\\midrule",
    ]
    for r in sorted(rows, key=lambda r: -r["alpha"]):
        lines.append(
            f"{r['alpha']:.1f} & {r['tau_model_mean']:.2f} & {r['tau_model_p05']:.2f} & "
            f"{r['tau_family_mean']:.2f} & {r['frac_top1_model_preserved']:.2f} & "
            f"{r['frac_top1_family_preserved']:.2f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write_tex("tab_weight_perturbation.tex", lines, GEN)


# ---------------------------------------------------------------------------
# Normalization check
# ---------------------------------------------------------------------------

def _sens_unnormalized(df, model, feature, within_model: bool) -> float:
    """Sens with min-max over the model's own pipelines, or on raw accuracy."""
    ref_prep = REFERENCE_PREPROCESSING_PER_MODEL[model][feature]
    datasets = df.filter(pl.col("experiment_type") == feature)["dataset"].unique().to_list()
    abs_deltas = []
    for dataset in datasets:
        if not knob_applicable(dataset, feature):
            continue
        sub = df.filter((pl.col("dataset") == dataset)
                        & (pl.col("experiment_type") == feature)
                        & (pl.col("model") == model))
        ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
        if sub.is_empty() or ref_row.is_empty():
            continue
        if within_model:
            fmin, fmax, eps = sub[METRIC_COL].min(), sub[METRIC_COL].max(), 1e-8
            scale = lambda v: (v - fmin) / (fmax - fmin + eps)  # noqa: E731
        else:
            scale = lambda v: v  # noqa: E731
        ref_val = scale(ref_row.select(METRIC_COL).item())
        abs_deltas += [abs(scale(r[METRIC_COL]) - ref_val) for r in sub.iter_rows(named=True)]
    return float(np.mean(abs_deltas)) if abs_deltas else float("nan")


def _family_vol(df, models, sens_fn) -> Dict[str, float]:
    model_vol = {}
    for m in models:
        vals = [s for s in (sens_fn(df, m, f) for f in FEATURE_ORDER) if not np.isnan(s)]
        model_vol[m] = float(np.mean(vals)) if vals else float("nan")
    out = {}
    for fam, members in MODEL_FAMILIES.items():
        vals = [model_vol[m] for m in members if m in model_vol and not np.isnan(model_vol[m])]
        out[fam] = float(np.mean(vals)) if vals else float("nan")
    return out


def normalization_check(df):
    models = sorted(df["model"].unique().to_list())
    fam_global = _family_vol(df, models, lambda d, m, f: sensitivity_model_feature(d, m, f))
    fam_within = _family_vol(df, models, lambda d, m, f: _sens_unnormalized(d, m, f, True))
    fam_raw = _family_vol(df, models, lambda d, m, f: _sens_unnormalized(d, m, f, False))

    lines = [
        "\\begin{tabular}{l r r r}",
        "\\toprule",
        "Family & Vol (global) & Vol (within-model) & Vol (raw acc.\\ pts) \\\\",
        "\\midrule",
    ]
    for fam in ["TFMs", "MLP-based", "Tree-based"]:  # x100 scale, as in the main tables
        lines.append(f"{fam:<12}& {fam_global[fam]*100:.2f} & {fam_within[fam]*100:.2f} & "
                     f"{fam_raw[fam]*100:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write_tex("tab_norm_check.tex", lines, GEN)


# ---------------------------------------------------------------------------
# Comparison counts
# ---------------------------------------------------------------------------

def comparison_counts(df):
    """Each alternative is compared with one reference, so a cell of k
    alternatives contributes k-1 comparisons (not C(k, 2))."""
    dof = N_FOLDS - 1
    t95 = float(t.ppf(0.975, dof))
    keep = [knob_applicable(d, k) for d, k in zip(df["dataset"], df["experiment_type"])]
    g = df.filter(pl.Series(keep))
    cells = g.group_by(["dataset", "model", "experiment_type"]).len().to_pandas()
    m_alt_vs_ref = int(sum(int(n) - 1 for n in cells["len"]))
    n_model_knob = len(g.group_by(["model", "experiment_type"]).len())

    scales = [
        ("Per-family Vol (headline)", len(FAMILIES)),
        ("Per-model Vol", sum(len(ms) for ms in MODEL_FAMILIES.values())),
        ("Per-(model, knob) Sens indices", n_model_knob),
        ("Alt-vs-reference within-cell (widest)", m_alt_vs_ref),
    ]
    lines = [
        "\\begin{tabular}{l r r r}",
        "\\toprule",
        "Reporting scale & $m$ & $t_{\\mathrm{Bonf}}$ & CI-inflation \\\\",
        "\\midrule",
    ]
    for label, m in scales:
        alpha = 0.05 / m if m > 1 else 0.05
        tc = float(t.ppf(1 - alpha / 2, dof))
        m_fmt = f"{m:,}".replace(",", "{,}")
        lines.append(f"{label:<42} & {m_fmt} & {tc:.2f} & {tc / t95:.1f}$\\times$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write_tex("tab_comparison_counts.tex", lines, GEN)


def main():
    df = load_data().df
    loao(df)
    weight_perturbation(df)
    normalization_check(df)
    comparison_counts(df)


if __name__ == "__main__":
    main()

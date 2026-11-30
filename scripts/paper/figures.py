"""Paper figures.

Recomputes Sens / Vol under every reference mode from the benchmark results
and writes the figures used in the paper to ``paper_outputs/figures/`` and
``paper_outputs/plots/``.

Usage:
    python scripts/paper/figures.py
"""

import os
import shutil
import sys
from dataclasses import dataclass
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
import matplotlib.patheffects as patheffects

# =====================================================================
# B. Constants & Configuration
# =====================================================================
from paper_metrics import (  # noqa: E402
    CSV_PATH_CI, OUTPUT_DIR as _OUT,
    METRIC_COL, N_FOLDS, FEATURE_ORDER, MODEL_FAMILIES, MODEL_TO_FAMILY, FAMILIES,
    GLOBAL_CLASSIC_REF, REFERENCE_PREPROCESSING_PER_MODEL,
    _min_max as min_max_per_dataset_feature, _normalize as normalize,
    attach_cell_range, _value_cols, relative_score_models,
    ci_from_samples,
    sensitivity_model_feature as _pm_sensitivity_model_feature,
    sensitivity_family_feature as _pm_sensitivity_family_feature,
)

OUTPUT_DIR = os.path.join(_OUT, "plots")
FIGURES_DIR = os.path.join(_OUT, "figures")

S = 100  # display scale factor: sensitivity values are [0,1], display as [0,100]

MODEL_DISPLAY = {
    "catboost": "CatBoost", "lightgbm": "LightGBM", "modernnca": "ModernNCA",
    "nicl": "NICL", "realmlp": "RealMLP", "tabicl": "TabICL", "tabm": "TabM",
    "tabpfn": "TabPFN", "xgboost": "XGBoost",
}
def _dn(m): return MODEL_DISPLAY.get(m, m)

FEATURE_SHORT = {
    "augmentation": "Augment.", "categorical": "Categ.", "numerical": "Numer.",
    "reduction": "Reduc.", "selection": "Select.", "text": "Text",
}
def _fs(f): return FEATURE_SHORT.get(f, f)

REF_MODES = ["global_classic", "global_best", "modelwise_classic", "modelwise_best"]

STRATEGY_LABELS = {
    "global_classic": "Classic",
    "global_best": "Global Best",
    "modelwise_classic": "Model-wise\nClassic",
    "modelwise_best": "Model-wise\nBest",
}

# GLOBAL_CLASSIC_REF and REFERENCE_PREPROCESSING_PER_MODEL imported from paper_metrics.

BEST_PRACTICE_METHODS = {
    "Tree-based": {
        "numerical": ["none", "standard", "power"],
        "categorical": ["integer", "target"],
        "text": ["tfidf", "textencoder"],
        "augmentation": ["none", "pca", "svd"],
        "reduction": ["none", "pca_var", "svd"],
        "selection": ["none", "shuffle"],
    },
    "TFMs": {
        "numerical": ["none", "standard", "power"],
        "categorical": ["integer", "target"],
        "text": ["tfidf", "textencoder"],
        "augmentation": ["none", "pca", "svd"],
        "reduction": ["none", "pca_var", "svd"],
        "selection": ["none", "shuffle"],
    },
    "MLP-based": {
        "numerical": ["standard", "power", "ple"],
        "categorical": ["integer", "onehot", "target"],
        "text": ["tfidf", "textencoder"],
        "augmentation": ["none", "log", "polynomial"],
        "reduction": ["none", "pca_var", "svd"],
        "selection": ["none", "shuffle"],
    },
}

BEST_PRACTICE_PER_MODEL: Dict[str, dict] = {}
for _fam, _models in MODEL_FAMILIES.items():
    for _m in _models:
        BEST_PRACTICE_PER_MODEL[_m] = BEST_PRACTICE_METHODS[_fam]

# --- Color palettes ---
R_MODEL_COLORS = {
    "tabicl":    "#2166AC",
    "tabpfn":    "#67A9CF",
    "nicl":      "#4393C3",
    "xgboost":   "#1B7837",
    "lightgbm":  "#5AAE61",
    "catboost":  "#74B648",
    "modernnca": "#B2182B",
    "realmlp":   "#EF8A62",
    "tabm":      "#E8926A",
}

FAMILY_MARKERS = {
    "TFMs": "^",         # triangle
    "Tree-based": "s",   # square
    "MLP-based": "o",    # circle
}
MODEL_MARKERS = {m: FAMILY_MARKERS[f] for f, ms in MODEL_FAMILIES.items() for m in ms}
R_FAMILY_COLORS = {
    "TFMs":       "#2166AC",
    "Tree-based": "#1B7837",
    "MLP-based":  "#B2182B",
}
_FEAT_COLORS = {
    "numerical":    "#1f77b4",
    "categorical":  "#ff7f0e",
    "text":         "#2ca02c",
    "augmentation": "#d62728",
    "reduction":    "#9467bd",
    "selection":    "#8c564b",
}
_FEAT_MARKERS = {
    "numerical":    "o",
    "categorical":  "s",
    "text":         "^",
    "augmentation": "D",
    "reduction":    "v",
    "selection":    "P",
}

_COMP_INDICES = [i for i, m in enumerate(REF_MODES) if m != "global_best"]
_COMP_LABELS = [STRATEGY_LABELS[REF_MODES[i]] for i in _COMP_INDICES]

STYLE = {
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
}


# =====================================================================
# C. Data Loading
# =====================================================================
@dataclass
class RawData:
    df: Any               # polars DataFrame (main data)
    fold_dfs: Dict[int, Any]  # {fold_i: polars DataFrame}
    all_models: List[str]
    all_features: List[str]


def load_data() -> RawData:
    print("Loading CI data...")
    df_ci = pl.read_csv(CSV_PATH_CI)

    # Filter to known model families only
    known_models = [m for fam in MODEL_FAMILIES.values() for m in fam]
    df_ci = df_ci.filter(pl.col("model").is_in(known_models))

    # Derive the main df (one row per combination) from CI data
    # The CI CSV already has average_accuracy (mean over folds) — just deduplicate
    group_cols = ["dataset", "model", "experiment_type", "preprocessing_method"]
    df_mean = attach_cell_range(df_ci, METRIC_COL)
    df = df_mean.group_by(group_cols).agg(
        pl.col(c).first() for c in _value_cols(df_mean)
    )

    all_models = sorted(df["model"].unique().to_list())
    all_features = sorted(df["experiment_type"].unique().to_list())
    print(f"  Models   : {all_models}")
    print(f"  Features : {all_features}")
    print(f"  Total rows: {len(df)}")

    # Build per-fold DataFrames
    fold_dfs: Dict[int, Any] = {}
    for fold_i in range(N_FOLDS):
        fold_data = attach_cell_range(df_ci.filter(pl.col("fold") == fold_i), "accuracy")
        fold_data = fold_data.drop(
            [METRIC_COL, "fold", "std_accuracy", "ci_low", "ci_high"],
            strict=False,
        ).rename({"accuracy": METRIC_COL})
        fold_dfs[fold_i] = fold_data
    print(f"  Built {N_FOLDS} fold DataFrames (rows per fold: {[len(fold_dfs[i]) for i in range(N_FOLDS)]})")

    return RawData(df=df, fold_dfs=fold_dfs, all_models=all_models, all_features=all_features)


# =====================================================================
# D. Computation Engine
# =====================================================================

# --- Pure helpers ---
#
# min_max_per_dataset_feature, normalize, ci_from_samples are imported
# directly from paper_metrics (see import block above) — no local copies.
# sensitivity_model_feature / sensitivity_family_feature below are thin
# wrappers preserving this file's (sens, oriented_sens) tuple return, so
# every call site downstream is unchanged; the actual formula (including
# ref_mode branches and the nested per-dataset-mean aggregation) lives
# only in paper_metrics.py.

def sensitivity_model_feature(df, model, feature, ref_mode="modelwise_classic",
                               allowed_methods=None):
    return _pm_sensitivity_model_feature(
        df, model, feature, ref_mode, allowed_methods, return_signed=True,
    )


def sensitivity_family_feature(df, family, feature, ref_mode="modelwise_classic",
                                allowed_methods=None):
    return _pm_sensitivity_family_feature(
        df, family, feature, ref_mode, allowed_methods, return_signed=True,
    )


# --- Orchestration ---

def compute_all(ref_mode, data, all_models, all_features):
    model_rows = []
    for model in all_models:
        for feature in all_features:
            s, o = sensitivity_model_feature(data, model, feature, ref_mode)
            model_rows.append({
                "model": model,
                "family": MODEL_TO_FAMILY[model],
                "feature_type": feature,
                "sensitivity": s,
                "oriented_sensitivity": o,
            })
    model_df = pd.DataFrame(model_rows)

    fam_rows = []
    for family in FAMILIES:
        for feature in all_features:
            s, o = sensitivity_family_feature(data, family, feature, ref_mode)
            fam_rows.append({
                "family": family,
                "feature_type": feature,
                "sensitivity": s,
                "oriented_sensitivity": o,
            })
    fam_df = pd.DataFrame(fam_rows)
    return model_df, fam_df


def compute_all_with_ci(ref_mode, raw: RawData):
    fold_model_dfs = []
    fold_fam_dfs = []
    for fold_i in range(N_FOLDS):
        mdf_f, fdf_f = compute_all(ref_mode, raw.fold_dfs[fold_i],
                                    raw.all_models, raw.all_features)
        fold_model_dfs.append(mdf_f)
        fold_fam_dfs.append(fdf_f)

    mdf_base, fdf_base = compute_all(ref_mode, raw.df,
                                      raw.all_models, raw.all_features)

    # CI for each (model, feature_type)
    sens_ci, ori_ci = [], []
    for _, row in mdf_base.iterrows():
        samples_s = [fold_model_dfs[f].loc[
            (fold_model_dfs[f]["model"] == row["model"]) &
            (fold_model_dfs[f]["feature_type"] == row["feature_type"]),
            "sensitivity"
        ].values[0] for f in range(N_FOLDS)
            if not fold_model_dfs[f].loc[
                (fold_model_dfs[f]["model"] == row["model"]) &
                (fold_model_dfs[f]["feature_type"] == row["feature_type"]),
                "sensitivity"
            ].empty]
        samples_o = [fold_model_dfs[f].loc[
            (fold_model_dfs[f]["model"] == row["model"]) &
            (fold_model_dfs[f]["feature_type"] == row["feature_type"]),
            "oriented_sensitivity"
        ].values[0] for f in range(N_FOLDS)
            if not fold_model_dfs[f].loc[
                (fold_model_dfs[f]["model"] == row["model"]) &
                (fold_model_dfs[f]["feature_type"] == row["feature_type"]),
                "oriented_sensitivity"
            ].empty]
        _, ci_s = ci_from_samples(samples_s)
        _, ci_o = ci_from_samples(samples_o)
        sens_ci.append(ci_s)
        ori_ci.append(ci_o)
    mdf_base["sensitivity_ci"] = sens_ci
    mdf_base["oriented_sensitivity_ci"] = ori_ci

    fam_sens_ci, fam_ori_ci = [], []
    for _, row in fdf_base.iterrows():
        samples_s = [fold_fam_dfs[f].loc[
            (fold_fam_dfs[f]["family"] == row["family"]) &
            (fold_fam_dfs[f]["feature_type"] == row["feature_type"]),
            "sensitivity"
        ].values[0] for f in range(N_FOLDS)
            if not fold_fam_dfs[f].loc[
                (fold_fam_dfs[f]["family"] == row["family"]) &
                (fold_fam_dfs[f]["feature_type"] == row["feature_type"]),
                "sensitivity"
            ].empty]
        samples_o = [fold_fam_dfs[f].loc[
            (fold_fam_dfs[f]["family"] == row["family"]) &
            (fold_fam_dfs[f]["feature_type"] == row["feature_type"]),
            "oriented_sensitivity"
        ].values[0] for f in range(N_FOLDS)
            if not fold_fam_dfs[f].loc[
                (fold_fam_dfs[f]["family"] == row["family"]) &
                (fold_fam_dfs[f]["feature_type"] == row["feature_type"]),
                "oriented_sensitivity"
            ].empty]
        _, ci_s = ci_from_samples(samples_s)
        _, ci_o = ci_from_samples(samples_o)
        fam_sens_ci.append(ci_s)
        fam_ori_ci.append(ci_o)
    fdf_base["sensitivity_ci"] = fam_sens_ci
    fdf_base["oriented_sensitivity_ci"] = fam_ori_ci

    return mdf_base, fdf_base, fold_model_dfs, fold_fam_dfs


# --- ComputedData container ---

@dataclass
class ComputedData:
    all_results: Dict[str, Dict[str, pd.DataFrame]]
    all_fold_results: Dict[str, Dict[str, list]]
    volatility_results: Dict[str, Dict[str, dict]]
    volatility_ci: Dict[str, Dict[str, dict]]
    bp_model_vol: Dict[str, float]
    bp_model_vol_ci: Dict[str, float]
    bp_family_vol: Dict[str, float]
    bp_family_vol_ci: Dict[str, float]
    oc_model_vol: Dict[str, float]
    oc_model_vol_ci: Dict[str, float]
    oc_family_vol: Dict[str, float]
    oc_family_vol_ci: Dict[str, float]
    strategy_profiles: Dict[str, Dict[str, list]]
    df: Any               # polars DataFrame (needed by plots 6/9/10/11)
    all_models: List[str]
    all_features: List[str]
    fold_dfs: Dict[int, Any]  # needed for BP CI computation


def compute_everything(raw: RawData) -> ComputedData:
    print("\nComputing sensitivities (4 ref modes with CI)...")
    all_results: Dict[str, Dict[str, pd.DataFrame]] = {}
    all_fold_results: Dict[str, Dict[str, list]] = {}
    for mode in REF_MODES:
        print(f"  Computing {mode} (with CI)...")
        mdf, fdf, fold_mdfs, fold_fdfs = compute_all_with_ci(mode, raw)
        all_results[mode] = {"model": mdf, "family": fdf}
        all_fold_results[mode] = {"model": fold_mdfs, "family": fold_fdfs}

    # --- Strategy profiles ---
    strategy_profiles: Dict[str, Dict[str, list]] = {}
    for fam in FAMILIES:
        strategy_profiles[fam] = {}
        for feature in FEATURE_ORDER:
            strategy_profiles[fam][feature] = []
            for mode in REF_MODES:
                fdf = all_results[mode]["family"]
                row = fdf[(fdf["family"] == fam) & (fdf["feature_type"] == feature)]
                if not row.empty and not pd.isna(row["sensitivity"].values[0]):
                    strategy_profiles[fam][feature].append(row["sensitivity"].values[0])
                else:
                    strategy_profiles[fam][feature].append(float("nan"))

    # --- Volatility ---
    print("\nComputing volatility...")
    volatility_results: Dict[str, Dict[str, dict]] = {}
    volatility_ci: Dict[str, Dict[str, dict]] = {}
    for mode in REF_MODES:
        mdf = all_results[mode]["model"]
        fold_mdfs = all_fold_results[mode]["model"]
        model_vol = {}
        model_vol_ci = {}
        for model in raw.all_models:
            sub = mdf[mdf["model"] == model]
            valid = sub["sensitivity"].dropna()
            model_vol[model] = float(valid.mean()) if len(valid) > 0 else float("nan")
            fold_vols = []
            for fold_i in range(N_FOLDS):
                sub_f = fold_mdfs[fold_i][fold_mdfs[fold_i]["model"] == model]
                valid_f = sub_f["sensitivity"].dropna()
                fold_vols.append(float(valid_f.mean()) if len(valid_f) > 0 else float("nan"))
            _, ci_hw = ci_from_samples(fold_vols)
            model_vol_ci[model] = ci_hw

        fam_vol = {}
        fam_vol_ci = {}
        for fam in FAMILIES:
            members_vals = [model_vol[m] for m in MODEL_FAMILIES[fam]
                            if not np.isnan(model_vol.get(m, float("nan")))]
            fam_vol[fam] = float(np.mean(members_vals)) if members_vals else float("nan")
            fold_fam_vols = []
            for fold_i in range(N_FOLDS):
                m_vols = []
                for m in MODEL_FAMILIES[fam]:
                    sub_f = fold_mdfs[fold_i][fold_mdfs[fold_i]["model"] == m]
                    valid_f = sub_f["sensitivity"].dropna()
                    if len(valid_f) > 0:
                        m_vols.append(float(valid_f.mean()))
                fold_fam_vols.append(float(np.mean(m_vols)) if m_vols else float("nan"))
            _, ci_hw = ci_from_samples(fold_fam_vols)
            fam_vol_ci[fam] = ci_hw

        volatility_results[mode] = {"model": model_vol, "family": fam_vol}
        volatility_ci[mode] = {"model": model_vol_ci, "family": fam_vol_ci}

    # --- Best-Practice comparison ---
    print("Computing Best-Practice sensitivities...")
    bp_mode = "modelwise_classic"
    bp_model_vol: Dict[str, float] = {}
    bp_model_vol_ci: Dict[str, float] = {}
    for model in raw.all_models:
        bp_sens_vals = {}
        for feature in FEATURE_ORDER:
            am = BEST_PRACTICE_PER_MODEL[model].get(feature)
            s, _ = sensitivity_model_feature(raw.df, model, feature, bp_mode, allowed_methods=am)
            bp_sens_vals[feature] = s
        valid = [v for v in bp_sens_vals.values() if not np.isnan(v)]
        bp_model_vol[model] = float(np.mean(valid)) if valid else float("nan")
        fold_bp_vols = []
        for fold_i in range(N_FOLDS):
            fold_sens_vals = []
            for feature in FEATURE_ORDER:
                am = BEST_PRACTICE_PER_MODEL[model].get(feature)
                s_f, _ = sensitivity_model_feature(raw.fold_dfs[fold_i], model, feature, bp_mode, allowed_methods=am)
                if not np.isnan(s_f):
                    fold_sens_vals.append(s_f)
            fold_bp_vols.append(float(np.mean(fold_sens_vals)) if fold_sens_vals else float("nan"))
        _, ci_hw = ci_from_samples(fold_bp_vols)
        bp_model_vol_ci[model] = ci_hw

    bp_family_vol: Dict[str, float] = {}
    bp_family_vol_ci: Dict[str, float] = {}
    for fam in FAMILIES:
        members_vals = [bp_model_vol[m] for m in MODEL_FAMILIES[fam]
                        if not np.isnan(bp_model_vol.get(m, float("nan")))]
        bp_family_vol[fam] = float(np.mean(members_vals)) if members_vals else float("nan")
        fold_mdfs = all_fold_results[bp_mode]["model"]
        fold_fam_bp_vols = []
        for fold_i in range(N_FOLDS):
            m_vols = []
            for m in MODEL_FAMILIES[fam]:
                fold_sens_vals = []
                for feature in FEATURE_ORDER:
                    am = BEST_PRACTICE_PER_MODEL[m].get(feature)
                    s_f, _ = sensitivity_model_feature(raw.fold_dfs[fold_i], m, feature, bp_mode, allowed_methods=am)
                    if not np.isnan(s_f):
                        fold_sens_vals.append(s_f)
                if fold_sens_vals:
                    m_vols.append(float(np.mean(fold_sens_vals)))
            fold_fam_bp_vols.append(float(np.mean(m_vols)) if m_vols else float("nan"))
        _, ci_hw = ci_from_samples(fold_fam_bp_vols)
        bp_family_vol_ci[fam] = ci_hw

    # OC aliases (Wrong-Choices = modelwise_classic baseline)
    oc_model_vol = volatility_results[bp_mode]["model"]
    oc_family_vol = volatility_results[bp_mode]["family"]
    oc_model_vol_ci = volatility_ci[bp_mode]["model"]
    oc_family_vol_ci = volatility_ci[bp_mode]["family"]

    return ComputedData(
        all_results=all_results,
        all_fold_results=all_fold_results,
        volatility_results=volatility_results,
        volatility_ci=volatility_ci,
        bp_model_vol=bp_model_vol,
        bp_model_vol_ci=bp_model_vol_ci,
        bp_family_vol=bp_family_vol,
        bp_family_vol_ci=bp_family_vol_ci,
        oc_model_vol=oc_model_vol,
        oc_model_vol_ci=oc_model_vol_ci,
        oc_family_vol=oc_family_vol,
        oc_family_vol_ci=oc_family_vol_ci,
        strategy_profiles=strategy_profiles,
        df=raw.df,
        all_models=raw.all_models,
        all_features=raw.all_features,
        fold_dfs=raw.fold_dfs,
    )


# =====================================================================
# E. Plotting Functions
# =====================================================================

def _save(fig, output_dir, name):
    path = os.path.join(output_dir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")


def _short_dataset(name):
    return name.split("-")[0]


# --- 1. Family-level sensitivity ---


# --- 2. Per-model sensitivity ---


# --- 3. Volatility ranking ---
def plot_volatility_ranking(data: ComputedData, output_dir: str, show_ci=True):
    mc_vol = data.volatility_results["modelwise_classic"]["model"]
    mc_vol_ci = data.volatility_ci["modelwise_classic"]["model"]
    sorted_items = sorted(mc_vol.items(),
                          key=lambda x: x[1] if not np.isnan(x[1]) else -1, reverse=True)
    sorted_items = [(m, v) for m, v in sorted_items if not np.isnan(v)]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    names = [m for m, _ in sorted_items]
    vals = [v * S for _, v in sorted_items]
    ci_vals = [mc_vol_ci.get(m, 0) * S for m in names]
    colors = [R_MODEL_COLORS.get(m, "#999") for m in names]

    bar_kw = dict(color=colors, edgecolor="white", linewidth=0.5)
    if show_ci:
        bar_kw.update(xerr=ci_vals, capsize=2.5, error_kw={"linewidth": 0.8})
    ax.barh(range(len(names)), vals, **bar_kw)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([_dn(m) for m in names], fontsize=11)
    ax.set_xlabel("Volatility (mean abs. sensitivity across feature types)", fontsize=11)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    for i, v in enumerate(vals):
        fam = MODEL_TO_FAMILY[names[i]]
        x_offset = (ci_vals[i] if show_ci else 0) + 0.3
        ax.text(v + x_offset, i, f"{v:.1f}", va="center", fontsize=9.5)
        ax.text(0.5, i, fam, va="center", ha="left", fontsize=9, color="black", fontweight="bold", zorder=5)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.15)

    fig.tight_layout()
    suffix = "" if show_ci else "_no_ci"
    _save(fig, output_dir, f"volatility_ranking{suffix}.pdf")


# --- 4. WC vs BP volatility (model-level) ---


# --- 5. WC vs BP family-level ---
def plot_wc_vs_bp_family(data: ComputedData, output_dir: str, show_ci=True):
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    x = np.arange(len(FAMILIES))
    bw = 0.35

    oc_vals = [data.oc_family_vol.get(f, 0) * S for f in FAMILIES]
    oc_vals = [v if not np.isnan(v) else 0 for v in oc_vals]
    bp_vals = [data.bp_family_vol.get(f, 0) * S for f in FAMILIES]
    bp_vals = [v if not np.isnan(v) else 0 for v in bp_vals]
    oc_ci_vals = [data.oc_family_vol_ci.get(f, 0) * S for f in FAMILIES]
    bp_ci_vals = [data.bp_family_vol_ci.get(f, 0) * S for f in FAMILIES]

    oc_kw = dict(label="Wrong-Choices", color="#AAAAAA", edgecolor="white", linewidth=0.5)
    bp_kw = dict(label="Best-Practice",
                 color=[R_FAMILY_COLORS[f] for f in FAMILIES], edgecolor="white", linewidth=0.5)
    if show_ci:
        oc_kw.update(yerr=oc_ci_vals, capsize=2, error_kw={"linewidth": 0.7})
        bp_kw.update(yerr=bp_ci_vals, capsize=2, error_kw={"linewidth": 0.7})

    ax.bar(x - bw / 2, oc_vals, bw, **oc_kw)
    ax.bar(x + bw / 2, bp_vals, bw, **bp_kw)

    for i in range(len(FAMILIES)):
        delta = bp_vals[i] - oc_vals[i]
        bp_top = bp_vals[i] + (bp_ci_vals[i] if show_ci else 0)
        color = "#1B7837" if delta < 0 else "#B2182B"
        ax.text(x[i] + bw/2, bp_top + 0.4, f"{delta:+.1f}", ha="center", va="bottom",
                fontsize=9, color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(FAMILIES, fontsize=11)
    ax.set_ylabel("Volatility", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    suffix = "" if show_ci else "_no_ci"
    _save(fig, output_dir, f"wc_vs_bp_family{suffix}.pdf")


# --- 6. Dataset-level model variance ---
def plot_dataset_model_variance(data: ComputedData, output_dir: str):
    dataset_model_sens: Dict[str, Dict[str, list]] = {}
    for model in data.all_models:
        for feature in FEATURE_ORDER:
            datasets_feat = data.df.filter(
                pl.col("experiment_type") == feature
            )["dataset"].unique().to_list()
            for dataset in datasets_feat:
                sub = data.df.filter(
                    (pl.col("dataset") == dataset)
                    & (pl.col("experiment_type") == feature)
                    & (pl.col("model") == model)
                )
                if sub.is_empty():
                    continue
                fmin, fmax = min_max_per_dataset_feature(data.df, dataset, feature)
                ref_prep = REFERENCE_PREPROCESSING_PER_MODEL.get(model, GLOBAL_CLASSIC_REF)[feature]
                ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
                if ref_row.is_empty():
                    continue
                ref_norm = normalize(ref_row.select(METRIC_COL).item(), fmin, fmax)
                deltas = []
                for row in sub.iter_rows(named=True):
                    val_norm = normalize(row[METRIC_COL], fmin, fmax)
                    deltas.append(abs(val_norm - ref_norm))
                mean_delta = np.mean(deltas)
                if dataset not in dataset_model_sens:
                    dataset_model_sens[dataset] = {}
                if model not in dataset_model_sens[dataset]:
                    dataset_model_sens[dataset][model] = []
                dataset_model_sens[dataset][model].append(mean_delta)

    dataset_model_mean: Dict[str, Dict[str, float]] = {}
    for ds in dataset_model_sens:
        dataset_model_mean[ds] = {}
        for model in dataset_model_sens[ds]:
            dataset_model_mean[ds][model] = float(np.mean(dataset_model_sens[ds][model]))

    ds_range: Dict[str, float] = {}
    for ds in dataset_model_mean:
        vals = list(dataset_model_mean[ds].values())
        ds_range[ds] = (max(vals) - min(vals)) if len(vals) >= 2 else 0.0

    sorted_ds = sorted(ds_range.keys(), key=lambda d: ds_range[d], reverse=True)
    n_ds = len(sorted_ds)

    fig, ax = plt.subplots(figsize=(max(6.3, 1.0 * n_ds), 4.0))
    x = np.arange(n_ds)

    for i, ds in enumerate(sorted_ds):
        vals = [v * S for v in dataset_model_mean[ds].values()]
        ax.fill_between([i - 0.3, i + 0.3], min(vals), max(vals),
                        color="#DDDDDD", edgecolor="#BBBBBB", linewidth=0.5, zorder=1)

    rng = np.random.RandomState(42)
    for model in data.all_models:
        y_vals, x_vals = [], []
        for i, ds in enumerate(sorted_ds):
            if model in dataset_model_mean.get(ds, {}):
                jx = i + rng.uniform(-0.15, 0.15)
                y_vals.append(dataset_model_mean[ds][model] * S)
                x_vals.append(jx)
        if y_vals:
            ax.scatter(x_vals, y_vals, color=R_MODEL_COLORS.get(model, "#999"),
                       label=_dn(model), s=55, zorder=3, edgecolor="white", linewidth=0.5,
                       marker=MODEL_MARKERS.get(model, "o"))

    for i, ds in enumerate(sorted_ds):
        vals = [v * S for v in dataset_model_mean[ds].values()]
        ax.text(i, max(vals) + 0.8, f"{ds_range[ds] * S:.1f}",
                ha="center", va="bottom", fontsize=10, color="#555555", style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels([_short_dataset(ds) for ds in sorted_ds],
                       rotation=45, ha="right", fontsize=13, fontweight="bold")
    ax.set_ylabel("Mean Abs. Sensitivity", fontsize=13)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.15)
    ax.grid(axis="y", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=10, loc="lower center",
               ncol=min(len(data.all_models), 5), framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    _save(fig, output_dir, "dataset_model_variance.pdf")


# --- 7. Family heatmap ---
def plot_family_heatmap(data: ComputedData, output_dir: str, show_ci=True):
    mode = "modelwise_classic"
    fdf = data.all_results[mode]["family"]

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=True)

    for ax, metric, subtitle in zip(
        axes,
        ["sensitivity", "oriented_sensitivity"],
        ["Absolute Sensitivity", "Oriented Sensitivity"],
    ):
        pivot = fdf.pivot_table(index="family", columns="feature_type", values=metric)
        ci_col = metric + "_ci"
        pivot_ci = fdf.pivot_table(index="family", columns="feature_type", values=ci_col)
        cols = [c for c in FEATURE_ORDER if c in pivot.columns]
        pivot = pivot[cols]
        pivot = pivot.reindex(FAMILIES)
        pivot_ci = pivot_ci[[c for c in cols if c in pivot_ci.columns]].reindex(FAMILIES)

        is_oriented = "oriented" in metric
        vmin = (-0.4 * S) if is_oriented else 0
        vmax = 0.4 * S
        cmap = "RdBu_r" if is_oriented else "YlOrRd"

        im = ax.imshow(pivot.values * S, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([_fs(c) for c in cols], rotation=40, ha="right", fontsize=10)
        ax.set_yticks(range(len(FAMILIES)))
        ax.set_yticklabels(FAMILIES, fontsize=11)
        ax.set_title(subtitle, fontsize=11, fontweight="bold")

        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j] * S
                ci_val = (pivot_ci.values[i, j] * S) if j < pivot_ci.shape[1] else 0
                if np.isnan(val):
                    ax.text(j, i, "N/A", ha="center", va="center", fontsize=8,
                            color="gray", style="italic")
                else:
                    txt = f"{val:+.1f}" if is_oriented else f"{val:.1f}"
                    if show_ci and not np.isnan(ci_val) and ci_val > 0:
                        txt += f"\n\u00b1{ci_val:.1f}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                            fontweight="bold", color="black",
                            path_effects=[
                                patheffects.withStroke(linewidth=2.5, foreground="white")
                            ])

        fig.colorbar(im, ax=ax, shrink=0.85, pad=0.03)

    fig.tight_layout()
    suffix = "" if show_ci else "_no_ci"
    _save(fig, output_dir, f"family_heatmap{suffix}.pdf")


# --- 8. Strategy comparison ---
def plot_strategy_comparison(data: ComputedData, output_dir: str, show_ci=True):
    # Build CI profiles locally (lightweight)
    strategy_ci_profiles: Dict[str, Dict[str, list]] = {}
    for fam in FAMILIES:
        strategy_ci_profiles[fam] = {}
        for feature in FEATURE_ORDER:
            strategy_ci_profiles[fam][feature] = []
            for mode in REF_MODES:
                fdf = data.all_results[mode]["family"]
                row = fdf[(fdf["family"] == fam) & (fdf["feature_type"] == feature)]
                if not row.empty and "sensitivity_ci" in row.columns and not pd.isna(row["sensitivity_ci"].values[0]):
                    strategy_ci_profiles[fam][feature].append(row["sensitivity_ci"].values[0])
                else:
                    strategy_ci_profiles[fam][feature].append(0)

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.2), sharey=True)

    for ax, fam in zip(axes, FAMILIES):
        for feature in FEATURE_ORDER:
            all_vals = data.strategy_profiles[fam][feature]
            all_cis = strategy_ci_profiles[fam][feature]
            valid = [(xi, all_vals[orig_i], all_cis[orig_i]) for xi, orig_i in enumerate(_COMP_INDICES)
                     if not np.isnan(all_vals[orig_i])]
            if valid:
                xs, ys, cis = zip(*valid)
                xs, ys, cis = np.array(xs), np.array(ys) * S, np.array(cis) * S
                ax.plot(xs, ys, marker=_FEAT_MARKERS[feature], linestyle="-",
                        markersize=5, linewidth=1.4, label=_fs(feature),
                        color=_FEAT_COLORS[feature])
                if show_ci:
                    ax.fill_between(xs, np.maximum(ys - cis, 0), ys + cis,
                                    alpha=0.12, color=_FEAT_COLORS[feature])
        ax.set_xticks(range(len(_COMP_INDICES)))
        ax.set_xticklabels([_COMP_LABELS[i].replace("\n", "\n") for i in range(len(_COMP_LABELS))],
                           fontsize=10, rotation=30, ha="right")
        ax.set_title(fam, fontsize=14, fontweight="bold", color=R_FAMILY_COLORS[fam])
        ax.set_ylabel("Abs. Sensitivity" if fam == FAMILIES[0] else "", fontsize=13)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)

    # Single legend outside the plots, centered below
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=11, loc="lower center",
               ncol=len(FEATURE_ORDER), framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    suffix = "" if show_ci else "_no_ci"
    _save(fig, output_dir, f"strategy_comparison{suffix}.pdf")


# --- Helper: scatter vol vs y (error-bar variant, tabm excluded) ---
def _scatter_vol_vs_y(data: ComputedData, output_dir: str, y_mean, y_std, ylabel, filename):
    fig, ax = plt.subplots(figsize=(6.3, 4.5))
    for model in data.all_models:
        if model == "tabm":
            continue
        x = data.volatility_results["modelwise_classic"]["model"].get(model, float("nan")) * S
        y = y_mean.get(model, float("nan"))
        s = y_std.get(model, 0)
        if np.isnan(x) or np.isnan(y):
            continue
        color = R_MODEL_COLORS.get(model, "#999")
        ax.errorbar(x, y, yerr=s, fmt="none", ecolor=color, elinewidth=1.2,
                    capsize=3, capthick=1, alpha=0.5, zorder=2)
        ax.scatter(x, y, c=color, s=100, edgecolors="black", linewidths=0.6, zorder=3,
                   marker=MODEL_MARKERS.get(model, "o"))
        ax.annotate(_dn(model), (x, y), textcoords="offset points", xytext=(6, 4),
                    fontsize=10, color=color, fontweight="bold")

    handles = [Line2D([0], [0], marker=FAMILY_MARKERS[f],
               color="w", markerfacecolor=R_FAMILY_COLORS[f],
               markeredgecolor="black", markersize=8, label=f) for f in FAMILIES]
    ax.legend(handles=handles, fontsize=10, loc="best")
    ax.set_xlabel("Model Volatility (mean abs. sensitivity across feature types)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, output_dir, filename)


# --- 9. Vol vs raw mean accuracy ---
def plot_vol_vs_raw_mean(data: ComputedData, output_dir: str):
    raw_mean, raw_std = {}, {}
    for model in data.all_models:
        per_dk = []
        for feature in FEATURE_ORDER:
            datasets_m = data.df.filter(
                (pl.col("experiment_type") == feature) & (pl.col("model") == model)
            )["dataset"].unique().to_list()
            for dataset in datasets_m:
                sub = data.df.filter(
                    (pl.col("dataset") == dataset)
                    & (pl.col("experiment_type") == feature)
                    & (pl.col("model") == model)
                )
                if not sub.is_empty():
                    per_dk.append(float(np.mean(sub[METRIC_COL].to_list())))
        raw_mean[model] = (float(np.mean(per_dk)) if per_dk and model not in relative_score_models()
                      else float("nan"))  # relative-score models: no absolute accuracy
        raw_std[model] = float(np.std(per_dk, ddof=1)) if len(per_dk) >= 2 else 0.0
    _scatter_vol_vs_y(data, output_dir, raw_mean, raw_std,
                      "Raw Mean Accuracy\n(avg over all methods, knobs & datasets)",
                      "vol_vs_raw_mean_acc.pdf")


# --- 10. Vol vs raw max accuracy ---
def plot_vol_vs_raw_max(data: ComputedData, output_dir: str):
    raw_max, raw_max_std = {}, {}
    for model in data.all_models:
        per_dk = []
        for feature in FEATURE_ORDER:
            datasets_m = data.df.filter(
                (pl.col("experiment_type") == feature) & (pl.col("model") == model)
            )["dataset"].unique().to_list()
            for dataset in datasets_m:
                sub = data.df.filter(
                    (pl.col("dataset") == dataset)
                    & (pl.col("experiment_type") == feature)
                    & (pl.col("model") == model)
                )
                if not sub.is_empty():
                    per_dk.append(float(sub[METRIC_COL].max()))
        raw_max[model] = (float(np.mean(per_dk)) if per_dk and model not in relative_score_models()
                      else float("nan"))  # relative-score models: no absolute accuracy
        raw_max_std[model] = float(np.std(per_dk, ddof=1)) if len(per_dk) >= 2 else 0.0
    _scatter_vol_vs_y(data, output_dir, raw_max, raw_max_std,
                      "Raw Max Accuracy\n(best method per dataset+knob, then averaged)",
                      "vol_vs_raw_max_acc.pdf")


# --- 11. Vol vs tuning gain ---
def plot_vol_vs_tuning_gain(data: ComputedData, output_dir: str):
    gain_mean, gain_std = {}, {}
    for model in data.all_models:
        per_dk = []
        for feature in FEATURE_ORDER:
            datasets_m = data.df.filter(
                (pl.col("experiment_type") == feature) & (pl.col("model") == model)
            )["dataset"].unique().to_list()
            for dataset in datasets_m:
                sub = data.df.filter(
                    (pl.col("dataset") == dataset)
                    & (pl.col("experiment_type") == feature)
                    & (pl.col("model") == model)
                )
                if sub.is_empty():
                    continue
                ref_prep = REFERENCE_PREPROCESSING_PER_MODEL.get(model, GLOBAL_CLASSIC_REF)[feature]
                ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
                if ref_row.is_empty():
                    continue
                ref_acc = ref_row.select(METRIC_COL).item()
                best_acc = float(sub[METRIC_COL].max())
                if ref_acc > 1e-8:
                    per_dk.append((best_acc - ref_acc) / ref_acc * 100)
        gain_mean[model] = float(np.mean(per_dk)) if per_dk else float("nan")
        gain_std[model] = float(np.std(per_dk, ddof=1)) if len(per_dk) >= 2 else 0.0
    _scatter_vol_vs_y(data, output_dir, gain_mean, gain_std,
                      "Relative Tuning Gain (%)\n((best \u2212 default) / default, avg over knobs & datasets)",
                      "vol_vs_tuning_gain.pdf")


# --- 12. Ellipse variants (tabm included) ---
def _compute_ellipse_data(data: ComputedData):
    gain_mean_e, gain_ci_e = {}, {}
    for model in data.all_models:
        per_dk = []
        for feature in FEATURE_ORDER:
            datasets_m = data.df.filter(
                (pl.col("experiment_type") == feature) & (pl.col("model") == model)
            )["dataset"].unique().to_list()
            for dataset in datasets_m:
                sub = data.df.filter(
                    (pl.col("dataset") == dataset)
                    & (pl.col("experiment_type") == feature)
                    & (pl.col("model") == model)
                )
                if sub.is_empty():
                    continue
                ref_prep = REFERENCE_PREPROCESSING_PER_MODEL.get(model, GLOBAL_CLASSIC_REF)[feature]
                ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
                if ref_row.is_empty():
                    continue
                ref_acc = ref_row.select(METRIC_COL).item()
                best_acc = float(sub[METRIC_COL].max())
                if ref_acc > 1e-8:
                    per_dk.append((best_acc - ref_acc) / ref_acc * 100)
        mean_y, ci_y = ci_from_samples(per_dk)
        gain_mean_e[model] = mean_y
        gain_ci_e[model] = ci_y
    return gain_mean_e, gain_ci_e


def _ellipse_plot(data: ComputedData, output_dir: str,
                  gain_mean_e, gain_ci_e, filename, mode="clip"):
    all_x_ci, all_y_ci = [], []
    for model in data.all_models:
        x = data.volatility_results["modelwise_classic"]["model"].get(model, float("nan")) * S
        y = gain_mean_e.get(model, float("nan"))
        if np.isnan(x) or np.isnan(y):
            continue
        all_x_ci.append(data.volatility_ci["modelwise_classic"]["model"].get(model, 0.0) * S)
        all_y_ci.append(gain_ci_e.get(model, 0.0))

    if mode == "clip":
        max_x_ci = float(np.percentile(all_x_ci, 75)) * 1.5 if all_x_ci else 1.0
        max_y_ci = float(np.percentile(all_y_ci, 75)) * 1.5 if all_y_ci else 1.0

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    _label_data = []
    for model in data.all_models:
        x = data.volatility_results["modelwise_classic"]["model"].get(model, float("nan")) * S
        x_ci = data.volatility_ci["modelwise_classic"]["model"].get(model, 0.0) * S
        y = gain_mean_e.get(model, float("nan"))
        y_ci = gain_ci_e.get(model, 0.0)
        if np.isnan(x) or np.isnan(y):
            continue
        color = R_MODEL_COLORS.get(model, "#999")

        if mode == "clip":
            clipped = x_ci > max_x_ci or y_ci > max_y_ci
            draw_x_ci = min(x_ci, max_x_ci)
            draw_y_ci = min(y_ci, max_y_ci)
            ls = "--" if clipped else "-"
        else:
            draw_x_ci, draw_y_ci = x_ci, y_ci
            ls = "-"

        ell = Ellipse((x, y), width=2 * draw_x_ci, height=2 * draw_y_ci,
                       facecolor=color, alpha=0.18, edgecolor="none",
                       linewidth=0, zorder=1)
        ax.add_patch(ell)
        ell_border = Ellipse((x, y), width=2 * draw_x_ci, height=2 * draw_y_ci,
                              facecolor="none", edgecolor=color,
                              alpha=0.55, linewidth=1.2, linestyle=ls, zorder=2)
        ax.add_patch(ell_border)
        ax.scatter(x, y, c=color, s=120, edgecolors="black", linewidths=0.6, zorder=3,
                   marker=MODEL_MARKERS.get(model, "o"))
        _label_data.append((x, y, model, color))

    # Hand-tuned label offsets (dx_pts, dy_pts, ha) per model
    _label_offsets = {
        "tabm":      ( 40,  40, "left"),      # far upper-right, out of realmlp ellipse
        "modernnca": (  0, -36, "center"),    # below-left
        "realmlp":   ( -2,  16, "left"),     # above-right
        "tabpfn":    (-14,  16, "left"),     # above-left, away from x-axis
        "tabicl":    ( 18, -20, "left"),     # below-right
        "nicl":      (  0,  10, "center"),     # above-right
        "lightgbm":  (  0, -22, "center"),     # far left, out of ellipse
        "xgboost":   (  0,  12, "center"),    # above-left, out of ellipse
        "catboost":  (  0, -22, "center"),     # below-right, out of ellipse
    }
    for x, y, model, color in _label_data:
        dx, dy, ha = _label_offsets.get(model, (12, 10, "left"))
        ax.annotate(_dn(model), (x, y), textcoords="offset points",
                    xytext=(dx, dy), fontsize=12, color=color, fontweight="bold",
                    ha=ha, arrowprops=dict(arrowstyle="-", color=color, alpha=0.3, lw=0.8))

    if mode == "symlog":
        ax.set_yscale("symlog", linthresh=0.5)
        ax.set_ylim(bottom=0, top=60)  # extended to accommodate high-gain models (e.g. TabM ~20%)

    handles = [Line2D([0], [0], marker=FAMILY_MARKERS[f],
               color="w", markerfacecolor=R_FAMILY_COLORS[f],
               markeredgecolor="black", markersize=10, label=f) for f in FAMILIES]
    ax.legend(handles=handles, fontsize=12, loc="best")
    ax.set_xlabel("Model Volatility", fontsize=13)
    ax.set_ylabel("Relative Tuning Gain (%)", fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.autoscale_view(scaley=False)
    fig.tight_layout()
    _save(fig, output_dir, filename)


# =====================================================================
# E2. Paper Figure Functions (fig_ prefix, saved to FIGURES_DIR)
# =====================================================================

_STRATEGY_COLORS = {
    "global_classic": "#2ca02c",
    "global_best": "#ff7f0e",
    "modelwise_classic": "#9467bd",
    "modelwise_best": "#e377c2",
}


# --- fig 1/2: Overview heatmap (all 4 strategies, abs or oriented) ---
def plot_fig_overview_heatmap(data: ComputedData, output_dir: str, metric_type="abs"):
    """2x2 grid of family-level heatmaps for all 4 ref strategies."""
    is_abs = metric_type == "abs"
    metric = "sensitivity" if is_abs else "oriented_sensitivity"
    suptitle = ("Family-level Absolute Sensitivity — All Strategies" if is_abs
                else "Family-level Oriented Sensitivity — All Strategies")
    cbar_label = "Absolute Sensitivity" if is_abs else "Oriented Sensitivity"

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes_flat = axes.flatten()
    mode_order = ["global_classic", "global_best", "modelwise_classic", "modelwise_best"]

    vmin = 0 if is_abs else -0.4 * S
    vmax = 0.4 * S
    cmap = "YlOrRd" if is_abs else "RdBu_r"

    for idx, mode in enumerate(mode_order):
        ax = axes_flat[idx]
        fdf = data.all_results[mode]["family"]
        pivot = fdf.pivot_table(index="family", columns="feature_type", values=metric)
        cols = [c for c in FEATURE_ORDER if c in pivot.columns]
        pivot = pivot[cols].reindex(FAMILIES)

        im = ax.imshow(pivot.values * S, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([_fs(c) for c in cols], rotation=40, ha="right", fontsize=10)
        ax.set_yticks(range(len(FAMILIES)))
        ax.set_yticklabels(FAMILIES, fontsize=11)
        ax.set_title(STRATEGY_LABELS[mode], fontsize=12, fontweight="bold")

        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j] * S
                if np.isnan(val):
                    ax.text(j, i, "N/A", ha="center", va="center", fontsize=8,
                            color="gray", style="italic")
                else:
                    txt = f"{val:+.1f}" if not is_abs else f"{val:.1f}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                            fontweight="bold", color="black",
                            path_effects=[
                                patheffects.withStroke(linewidth=2.5, foreground="white")
                            ])

    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.98)
    cbar = fig.colorbar(im, ax=axes_flat.tolist(), shrink=0.6, pad=0.02, label=cbar_label)
    fig.tight_layout(rect=[0, 0, 0.92, 0.95])
    suffix = "abs" if is_abs else "ori"
    _save(fig, output_dir, f"fig_overview_heatmap_{suffix}.pdf")


# --- fig 3-10: Per-mode model and family bar charts ---
def _plot_fig_model_bars(data: ComputedData, output_dir: str, mode: str):
    """Per-model bar chart with absolute + oriented side by side for given mode."""
    mdf = data.all_results[mode]["model"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=False)
    fig.suptitle(f"Per-model — {STRATEGY_LABELS[mode]}", fontsize=12, fontweight="bold")

    for ax, metric, ylabel in zip(
        axes,
        ["sensitivity", "oriented_sensitivity"],
        ["Absolute Sensitivity", "Oriented Sensitivity"],
    ):
        features_present = [f for f in FEATURE_ORDER if f in mdf["feature_type"].values]
        models_present = sorted(mdf["model"].unique())
        x = np.arange(len(features_present))
        n_models = len(models_present)
        bar_width = 0.8 / max(n_models, 1)
        is_oriented = "oriented" in metric

        for i, model in enumerate(models_present):
            vals = []
            for feat in features_present:
                row = mdf[(mdf["model"] == model) & (mdf["feature_type"] == feat)]
                if row.empty or pd.isna(row[metric].values[0]):
                    vals.append(0)
                else:
                    vals.append(row[metric].values[0] * S)
            offset = (i - n_models / 2 + 0.5) * bar_width
            bars = ax.bar(x + offset, vals, bar_width, label=_dn(model),
                          color=R_MODEL_COLORS.get(model, "#999"),
                          edgecolor="white", linewidth=0.3)
            if is_oriented:
                for bar, v in zip(bars, vals):
                    if v < 0:
                        bar.set_hatch("//")
                        bar.set_edgecolor("#444444")

        ax.set_xticks(x)
        ax.set_xticklabels([_fs(f) for f in features_present], rotation=40, ha="right", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7.5, ncol=2, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    mode_short = mode.replace("_", "_")
    _save(fig, output_dir, f"fig_{mode_short}_model_bars.pdf")


def _plot_fig_family_bars(data: ComputedData, output_dir: str, mode: str):
    """Per-family bar chart with absolute + oriented side by side for given mode."""
    fdf = data.all_results[mode]["family"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    fig.suptitle(f"Family-level — {STRATEGY_LABELS[mode]}", fontsize=12, fontweight="bold")

    for ax, metric, ylabel in zip(
        axes,
        ["sensitivity", "oriented_sensitivity"],
        ["Absolute Sensitivity", "Oriented Sensitivity"],
    ):
        features_present = [f for f in FEATURE_ORDER if f in fdf["feature_type"].values]
        x = np.arange(len(features_present))
        n_fam = len(FAMILIES)
        bar_width = 0.75 / n_fam
        is_oriented = "oriented" in metric

        for i, fam in enumerate(FAMILIES):
            vals = []
            for feat in features_present:
                row = fdf[(fdf["family"] == fam) & (fdf["feature_type"] == feat)]
                if row.empty or pd.isna(row[metric].values[0]):
                    vals.append(0)
                else:
                    vals.append(row[metric].values[0] * S)
            offset = (i - n_fam / 2 + 0.5) * bar_width
            bars = ax.bar(x + offset, vals, bar_width, label=fam,
                          color=R_FAMILY_COLORS[fam], edgecolor="white", linewidth=0.3)
            if is_oriented:
                for bar, v in zip(bars, vals):
                    if v < 0:
                        bar.set_hatch("//")
                        bar.set_edgecolor("#444444")

        ax.set_xticks(x)
        ax.set_xticklabels([_fs(f) for f in features_present], rotation=40, ha="right", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    mode_short = mode.replace("_", "_")
    _save(fig, output_dir, f"fig_{mode_short}_family_bars.pdf")


# --- fig 11: Radar / spider chart (two panels: global_classic + modelwise_classic) ---
def plot_fig_radar_comparison(data: ComputedData, output_dir: str):
    """Radar chart comparing family sensitivity profiles for global_classic and modelwise_classic."""
    modes_to_show = ["global_classic", "modelwise_classic"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), subplot_kw=dict(polar=True))
    fig.suptitle("Family Sensitivity Profiles (Absolute)", fontsize=12, fontweight="bold", y=0.98)

    for ax, mode in zip(axes, modes_to_show):
        fdf = data.all_results[mode]["family"]
        features_present = [f for f in FEATURE_ORDER if f in fdf["feature_type"].values]
        n = len(features_present)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angles += angles[:1]

        for fam in FAMILIES:
            vals = []
            for feat in features_present:
                row = fdf[(fdf["family"] == fam) & (fdf["feature_type"] == feat)]
                if row.empty or pd.isna(row["sensitivity"].values[0]):
                    vals.append(0)
                else:
                    vals.append(row["sensitivity"].values[0] * S)
            vals_closed = vals + vals[:1]
            ax.plot(angles, vals_closed, "-o", markersize=4, linewidth=1.5,
                    label=fam, color=R_FAMILY_COLORS[fam])
            ax.fill(angles, vals_closed, alpha=0.08, color=R_FAMILY_COLORS[fam])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([_fs(f) for f in features_present], fontsize=10)
        ax.set_title(STRATEGY_LABELS[mode], fontsize=12, fontweight="bold", pad=15)
        ax.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.25, 1.1))
        ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, output_dir, "fig_radar_comparison.pdf")


# --- fig 12: Strategy comparison (line plots, 3 strategies excl global_best) ---
def plot_fig_ref_strategy_comparison(data: ComputedData, output_dir: str):
    """Line plots per family showing sensitivity across 3 ref strategies (excl global_best)."""
    modes_to_show = ["global_classic", "modelwise_classic", "modelwise_best"]
    mode_labels = [STRATEGY_LABELS[m].replace(" ", "\n") for m in modes_to_show]

    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    fig.suptitle("Sensitivity Profiles Across Reference Strategies",
                 fontsize=12, fontweight="bold")

    for ax, fam in zip(axes, FAMILIES):
        fdf_all = {m: data.all_results[m]["family"] for m in modes_to_show}
        for feature in FEATURE_ORDER:
            vals = []
            valid_xs = []
            for xi, mode in enumerate(modes_to_show):
                fdf = fdf_all[mode]
                row = fdf[(fdf["family"] == fam) & (fdf["feature_type"] == feature)]
                if not row.empty and not pd.isna(row["sensitivity"].values[0]):
                    vals.append(row["sensitivity"].values[0] * S)
                    valid_xs.append(xi)
            if vals:
                ax.plot(valid_xs, vals, "-o", markersize=5, linewidth=1.5,
                        label=_fs(feature), color=_FEAT_COLORS[feature])

        ax.set_xticks(range(len(modes_to_show)))
        ax.set_xticklabels(mode_labels, fontsize=9)
        ax.set_title(fam, fontsize=12, fontweight="bold", color=R_FAMILY_COLORS[fam])
        if fam == FAMILIES[0]:
            ax.set_ylabel("Abs. Sensitivity", fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, output_dir, "fig_ref_strategy_comparison.pdf")


# --- fig 13: Dataset variability (boxplots per model per knob) ---
def plot_fig_dataset_variability(data: ComputedData, output_dir: str):
    """Boxplots: per model per knob, showing |delta| distribution across datasets."""
    mode = "modelwise_classic"

    # Collect per-model, per-feature, per-dataset |delta| values
    model_feat_deltas: Dict[str, Dict[str, Dict[str, list]]] = {}
    for model in data.all_models:
        model_feat_deltas[model] = {}
        for feature in FEATURE_ORDER:
            model_feat_deltas[model][feature] = {}
            datasets_feat = data.df.filter(
                pl.col("experiment_type") == feature
            )["dataset"].unique().to_list()
            for dataset in datasets_feat:
                sub = data.df.filter(
                    (pl.col("dataset") == dataset)
                    & (pl.col("experiment_type") == feature)
                    & (pl.col("model") == model)
                )
                if sub.is_empty():
                    continue
                fmin, fmax = min_max_per_dataset_feature(data.df, dataset, feature)
                ref_prep = REFERENCE_PREPROCESSING_PER_MODEL.get(model, GLOBAL_CLASSIC_REF)[feature]
                ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
                if ref_row.is_empty():
                    continue
                ref_norm = normalize(ref_row.select(METRIC_COL).item(), fmin, fmax)
                for row in sub.iter_rows(named=True):
                    val_norm = normalize(row[METRIC_COL], fmin, fmax)
                    delta = abs(val_norm - ref_norm)
                    if dataset not in model_feat_deltas[model][feature]:
                        model_feat_deltas[model][feature][dataset] = []
                    model_feat_deltas[model][feature][dataset].append(delta)

    n_features = len(FEATURE_ORDER)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4.5 * n_rows))
    fig.suptitle(f"Dataset-level Variability per Model ({STRATEGY_LABELS[mode]})",
                 fontsize=13, fontweight="bold", y=0.99)
    axes_flat = axes.flatten() if n_rows > 1 else (axes if n_cols > 1 else [axes])

    for feat_idx, feature in enumerate(FEATURE_ORDER):
        ax = axes_flat[feat_idx]
        # Gather models that have data for this feature
        models_with_data = []
        for model in sorted(data.all_models):
            if model_feat_deltas[model][feature]:
                models_with_data.append(model)

        if not models_with_data:
            ax.set_title(feature, fontsize=10, fontweight="bold")
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue

        box_data = []
        box_labels = []
        box_colors = []
        scatter_x = []
        scatter_y = []
        scatter_c = []
        scatter_labels = []

        for mi, model in enumerate(models_with_data):
            all_deltas = []
            ds_deltas = {}
            for ds, deltas in model_feat_deltas[model][feature].items():
                mean_d = float(np.mean(deltas)) * S
                all_deltas.append(mean_d)
                ds_deltas[ds] = mean_d
            box_data.append(all_deltas)
            box_labels.append(model)
            box_colors.append(R_MODEL_COLORS.get(model, "#999"))

            # Scatter individual datasets
            rng = np.random.RandomState(42 + mi)
            for ds, val in ds_deltas.items():
                jx = mi + 1 + rng.uniform(-0.2, 0.2)
                scatter_x.append(jx)
                scatter_y.append(val)
                scatter_c.append(R_MODEL_COLORS.get(model, "#999"))
                scatter_labels.append(_short_dataset(ds))

        bp = ax.boxplot(box_data, positions=range(1, len(models_with_data) + 1),
                        widths=0.5, patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.4)
        for median in bp["medians"]:
            median.set_color("darkorange")
            median.set_linewidth(1.5)

        ax.scatter(scatter_x, scatter_y, c=scatter_c, s=20, alpha=0.5,
                   edgecolors="white", linewidths=0.3, zorder=3)

        # Label outliers
        for xi, yi, lbl, ci in zip(scatter_x, scatter_y, scatter_labels, scatter_c):
            if yi > 30:
                ax.text(xi + 0.05, yi, lbl, fontsize=5, color=ci, alpha=0.8,
                        ha="left", va="center")

        ax.set_xticks(range(1, len(models_with_data) + 1))
        ax.set_xticklabels([_dn(m) for m in models_with_data], rotation=40, ha="right", fontsize=9)
        ax.set_ylabel("|Delta|", fontsize=10)
        ax.set_title(feature, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    # Hide unused axes
    for idx in range(n_features, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, output_dir, "fig_dataset_variability.pdf")


# --- fig 14: Model volatility across all 4 ref strategies (horizontal bars) ---
def plot_fig_volatility_model(data: ComputedData, output_dir: str):
    """Horizontal bar chart of model volatility, one bar group per strategy."""
    # Sort by global_best volatility (descending)
    gb_vol = data.volatility_results["global_best"]["model"]
    sorted_models = sorted(data.all_models,
                           key=lambda m: gb_vol.get(m, 0) if not np.isnan(gb_vol.get(m, 0)) else 0,
                           reverse=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    n_modes = len(REF_MODES)
    bar_height = 0.8 / n_modes
    y = np.arange(len(sorted_models))

    for mi, mode in enumerate(REF_MODES):
        vol = data.volatility_results[mode]["model"]
        vals = [(vol.get(m, 0) if not np.isnan(vol.get(m, 0)) else 0) * S for m in sorted_models]
        offset = (mi - n_modes / 2 + 0.5) * bar_height
        ax.barh(y + offset, vals, bar_height, label=STRATEGY_LABELS[mode],
                color=_STRATEGY_COLORS[mode], edgecolor="white", linewidth=0.3)

    ax.set_yticks(y)
    ax.set_yticklabels([_dn(m) for m in sorted_models], fontsize=11)
    ax.set_xlabel("Volatility (mean abs. sensitivity across feature types)", fontsize=11)
    ax.set_title("Model Volatility across Reference Strategies", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=10, loc="lower right")
    fig.tight_layout()
    _save(fig, output_dir, "fig_volatility_model.pdf")


# --- fig 15: Family volatility across all 4 ref strategies ---
def plot_fig_volatility_family(data: ComputedData, output_dir: str):
    """Grouped bar chart of family volatility across all strategies + cross-strategy avg."""
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(FAMILIES))
    modes_plus = REF_MODES + ["cross_avg"]
    n_bars = len(modes_plus)
    bw = 0.75 / n_bars

    colors = {**_STRATEGY_COLORS, "cross_avg": "#555555"}
    labels = {**STRATEGY_LABELS, "cross_avg": "Cross-strategy Avg"}

    for mi, mode in enumerate(modes_plus):
        vals = []
        for fam in FAMILIES:
            if mode == "cross_avg":
                fam_vals = [data.volatility_results[m]["family"].get(fam, float("nan"))
                            for m in REF_MODES]
                fam_vals = [v for v in fam_vals if not np.isnan(v)]
                vals.append((float(np.mean(fam_vals)) if fam_vals else 0) * S)
            else:
                v = data.volatility_results[mode]["family"].get(fam, 0)
                vals.append((v if not np.isnan(v) else 0) * S)
        offset = (mi - n_bars / 2 + 0.5) * bw
        ax.bar(x + offset, vals, bw, label=labels[mode],
               color=colors[mode], edgecolor="white", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(FAMILIES, fontsize=12)
    ax.set_ylabel("Volatility", fontsize=11)
    ax.set_title("Family Volatility across Reference Strategies", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, ncol=3)
    fig.tight_layout()
    _save(fig, output_dir, "fig_volatility_family.pdf")


# --- fig 16: Volatility breakdown by knob per model ---
def plot_fig_volatility_breakdown(data: ComputedData, output_dir: str):
    """Per-feature sensitivity contributions per model (modelwise_classic)."""
    mode = "modelwise_classic"
    mdf = data.all_results[mode]["model"]

    # Sort models by total volatility
    mc_vol = data.volatility_results[mode]["model"]
    sorted_models = sorted(data.all_models,
                           key=lambda m: mc_vol.get(m, 0) if not np.isnan(mc_vol.get(m, 0)) else 0,
                           reverse=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(sorted_models))
    n_feat = len(FEATURE_ORDER)
    bw = 0.8 / n_feat

    for fi, feat in enumerate(FEATURE_ORDER):
        vals = []
        for model in sorted_models:
            row = mdf[(mdf["model"] == model) & (mdf["feature_type"] == feat)]
            if row.empty or pd.isna(row["sensitivity"].values[0]):
                vals.append(0)
            else:
                vals.append(row["sensitivity"].values[0] * S)
        offset = (fi - n_feat / 2 + 0.5) * bw
        ax.bar(x + offset, vals, bw, label=_fs(feat), color=_FEAT_COLORS[feat],
               edgecolor="white", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels([_dn(m) for m in sorted_models], rotation=35, ha="right", fontsize=11)
    ax.set_ylabel("Absolute Sensitivity", fontsize=11)
    ax.set_title(f"Volatility Breakdown: Per-Feature Sensitivity Contributions\n"
                 f"({STRATEGY_LABELS[mode]})", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, ncol=3)
    fig.tight_layout()
    _save(fig, output_dir, "fig_volatility_breakdown.pdf")


# --- fig 17: OC vs BP volatility (model-level, same as wc_vs_bp but named differently) ---
def plot_fig_oc_vs_bp_volatility(data: ComputedData, output_dir: str):
    """Wrong-Choices vs Best-Practice volatility per model."""
    models_with_data = [m for m in data.all_models
                        if not np.isnan(data.oc_model_vol.get(m, float("nan")))
                        and not np.isnan(data.bp_model_vol.get(m, float("nan")))]
    models_with_data.sort(key=lambda m: data.oc_model_vol[m], reverse=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(models_with_data))
    bw = 0.35

    oc_vals = [data.oc_model_vol[m] * S for m in models_with_data]
    bp_vals = [data.bp_model_vol[m] * S for m in models_with_data]

    ax.bar(x - bw / 2, oc_vals, bw, label="Wrong-Choices", color="#AAAAAA",
           edgecolor="white", linewidth=0.5)
    bp_colors = [R_MODEL_COLORS.get(m, "#555") for m in models_with_data]
    ax.bar(x + bw / 2, bp_vals, bw, label="Best-Practice", color=bp_colors,
           edgecolor="white", linewidth=0.5)

    for i in range(len(models_with_data)):
        delta = bp_vals[i] - oc_vals[i]
        y_top = max(oc_vals[i], bp_vals[i])
        color = "#1B7837" if delta < 0 else "#B2182B"
        ax.text(i, y_top + 0.3, f"{delta:+.1f}", ha="center", va="bottom",
                fontsize=9, color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([_dn(m) for m in models_with_data], rotation=35, ha="right", fontsize=11)
    ax.set_ylabel("Volatility", fontsize=11)
    ax.set_title("Wrong-Choices vs Best-Practice Volatility\n(Model-wise Classic)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, output_dir, "fig_oc_vs_bp_volatility.pdf")


# --- fig 18: OC vs BP heatmap (sensitivity difference per model per knob) ---
def plot_fig_oc_vs_bp_heatmap(data: ComputedData, output_dir: str):
    """Heatmap of sensitivity change: Best-Practice minus Wrong-Choices, per model per knob."""
    mode = "modelwise_classic"
    mdf_oc = data.all_results[mode]["model"]

    # Compute BP sensitivities per model per feature
    bp_sens: Dict[str, Dict[str, float]] = {}
    for model in data.all_models:
        bp_sens[model] = {}
        for feature in FEATURE_ORDER:
            am = BEST_PRACTICE_PER_MODEL[model].get(feature)
            s, _ = sensitivity_model_feature(data.df, model, feature, mode, allowed_methods=am)
            bp_sens[model][feature] = s

    # Sort models by total OC volatility
    mc_vol = data.volatility_results[mode]["model"]
    sorted_models = sorted(data.all_models,
                           key=lambda m: mc_vol.get(m, 0) if not np.isnan(mc_vol.get(m, 0)) else 0,
                           reverse=True)

    # Build delta matrix
    n_models = len(sorted_models)
    n_feat = len(FEATURE_ORDER)
    delta_matrix = np.full((n_models, n_feat), np.nan)

    for i, model in enumerate(sorted_models):
        for j, feat in enumerate(FEATURE_ORDER):
            oc_row = mdf_oc[(mdf_oc["model"] == model) & (mdf_oc["feature_type"] == feat)]
            oc_val = oc_row["sensitivity"].values[0] if not oc_row.empty and not pd.isna(oc_row["sensitivity"].values[0]) else float("nan")
            bp_val = bp_sens[model].get(feat, float("nan"))
            if not np.isnan(oc_val) and not np.isnan(bp_val):
                delta_matrix[i, j] = bp_val - oc_val

    fig, ax = plt.subplots(figsize=(8, 5))
    vabs = 0.15 * S
    scaled_matrix = delta_matrix * S
    im = ax.imshow(scaled_matrix, cmap="RdBu_r", vmin=-vabs, vmax=vabs, aspect="auto")

    ax.set_xticks(range(n_feat))
    ax.set_xticklabels([_fs(f) for f in FEATURE_ORDER], rotation=40, ha="right", fontsize=11)
    ax.set_yticks(range(n_models))
    ax.set_yticklabels([_dn(m) for m in sorted_models], fontsize=11)

    for i in range(n_models):
        for j in range(n_feat):
            val = scaled_matrix[i, j]
            if np.isnan(val):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=8,
                        color="gray", style="italic")
            else:
                ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=7.5,
                        fontweight="bold", color="black",
                        path_effects=[
                            patheffects.withStroke(linewidth=2.5, foreground="white")
                        ])

    ax.set_title("Sensitivity Change: Best-Practice vs Wrong-Choices\n"
                 "(blue = BP less sensitive, red = BP more sensitive)",
                 fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03,
                 label=r"$\Delta$ Sensitivity (BP $-$ OC)")
    fig.tight_layout()
    _save(fig, output_dir, "fig_oc_vs_bp_heatmap.pdf")


# --- fig 19: OC vs BP family level ---
def plot_fig_oc_vs_bp_family(data: ComputedData, output_dir: str):
    """Family-level Wrong-Choices vs Best-Practice volatility."""
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(FAMILIES))
    bw = 0.35

    oc_vals = [data.oc_family_vol.get(f, 0) for f in FAMILIES]
    oc_vals = [(v if not np.isnan(v) else 0) * S for v in oc_vals]
    bp_vals = [data.bp_family_vol.get(f, 0) for f in FAMILIES]
    bp_vals = [(v if not np.isnan(v) else 0) * S for v in bp_vals]

    ax.bar(x - bw / 2, oc_vals, bw, label="Wrong-Choices", color="#AAAAAA",
           edgecolor="white", linewidth=0.5)
    fam_colors = [R_FAMILY_COLORS[f] for f in FAMILIES]
    ax.bar(x + bw / 2, bp_vals, bw, label="Best-Practice", color=fam_colors,
           edgecolor="white", linewidth=0.5)

    for i in range(len(FAMILIES)):
        delta = bp_vals[i] - oc_vals[i]
        y_top = max(oc_vals[i], bp_vals[i])
        color = "#1B7837" if delta < 0 else "#B2182B"
        ax.text(i, y_top + 0.3, f"{delta:+.1f}", ha="center", va="bottom",
                fontsize=9.5, color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(FAMILIES, fontsize=12)
    ax.set_ylabel("Volatility", fontsize=11)
    ax.set_title("Family Volatility: Wrong-Choices vs Best-Practice\n(Model-wise Classic)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, output_dir, "fig_oc_vs_bp_family.pdf")


# --- fig 20: Within-family variance ---
def plot_fig_within_family_variance(data: ComputedData, output_dir: str):
    """Intra-family std dev of model sensitivities per feature type."""
    mode = "modelwise_classic"
    mdf = data.all_results[mode]["model"]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    features_present = [f for f in FEATURE_ORDER if f in mdf["feature_type"].values]
    x = np.arange(len(features_present))
    n_fam = len(FAMILIES)
    bw = 0.75 / n_fam

    for fi, fam in enumerate(FAMILIES):
        stds = []
        for feat in features_present:
            member_vals = []
            for model in MODEL_FAMILIES[fam]:
                row = mdf[(mdf["model"] == model) & (mdf["feature_type"] == feat)]
                if not row.empty and not pd.isna(row["sensitivity"].values[0]):
                    member_vals.append(row["sensitivity"].values[0])
            if len(member_vals) >= 2:
                stds.append(float(np.std(member_vals, ddof=0)) * S)
            else:
                stds.append(0)
        offset = (fi - n_fam / 2 + 0.5) * bw
        ax.bar(x + offset, stds, bw, label=fam, color=R_FAMILY_COLORS[fam],
               edgecolor="white", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels([_fs(f) for f in features_present], rotation=40, ha="right", fontsize=11)
    ax.set_ylabel("Intra-family Std Dev", fontsize=11)
    ax.set_title(f"Within-Family Variance ({STRATEGY_LABELS[mode]})",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    _save(fig, output_dir, "fig_within_family_variance.pdf")


# --- fig 21: Model contribution within families ---
def plot_fig_model_contribution(data: ComputedData, output_dir: str):
    """Per-family subplots showing each model's sensitivity contribution per knob."""
    mode = "modelwise_classic"
    mdf = data.all_results[mode]["model"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
    fig.suptitle("Model Contributions Within Families", fontsize=12, fontweight="bold")

    for ax, fam in zip(axes, FAMILIES):
        members = MODEL_FAMILIES[fam]
        features_present = [f for f in FEATURE_ORDER if f in mdf["feature_type"].values]
        x = np.arange(len(features_present))
        n_m = len(members)
        bw = 0.75 / max(n_m, 1)

        for mi, model in enumerate(members):
            vals = []
            for feat in features_present:
                row = mdf[(mdf["model"] == model) & (mdf["feature_type"] == feat)]
                if row.empty or pd.isna(row["sensitivity"].values[0]):
                    vals.append(0)
                else:
                    vals.append(row["sensitivity"].values[0] * S)
            offset = (mi - n_m / 2 + 0.5) * bw
            ax.bar(x + offset, vals, bw, label=_dn(model),
                   color=R_MODEL_COLORS.get(model, "#999"),
                   edgecolor="white", linewidth=0.3)

        ax.set_xticks(x)
        ax.set_xticklabels([_fs(f) for f in features_present], rotation=40, ha="right", fontsize=9)
        ax.set_title(fam, fontsize=12, fontweight="bold", color=R_FAMILY_COLORS[fam])
        if fam == FAMILIES[0]:
            ax.set_ylabel("Absolute Sensitivity", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, output_dir, "fig_model_contribution.pdf")


# =====================================================================
# E3. New Analysis Plots
# =====================================================================

def _sensitivity_family_feature_per_dataset(df, family, feature, dataset,
                                            ref_mode="modelwise_classic"):
    """Sensitivity for a single family/feature/dataset combination.

    Thin wrapper: restricting df to one dataset before calling the canonical
    sensitivity_family_feature makes its per-dataset-mean aggregation trivial
    (exactly one dataset in the loop), so this is numerically identical to
    the family-level formula, just scoped to one dataset.
    """
    return _pm_sensitivity_family_feature(
        df.filter(pl.col("dataset") == dataset), family, feature, ref_mode,
        return_signed=True,
    )


def plot_per_dataset_sensitivity(data: ComputedData, output_dir: str):
    """3-panel heatmap: one per family, rows=datasets, cols=knobs. Absolute sensitivity."""
    datasets = sorted(data.df["dataset"].unique().to_list())
    knobs = [f for f in FEATURE_ORDER if f in data.all_features]

    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(5 * len(FAMILIES), max(3.5, 0.55 * len(datasets))),
                             sharey=True)
    if len(FAMILIES) == 1:
        axes = [axes]

    for ax, family in zip(axes, FAMILIES):
        matrix = np.full((len(datasets), len(knobs)), np.nan)
        for i, ds in enumerate(datasets):
            for j, knob in enumerate(knobs):
                s, _ = _sensitivity_family_feature_per_dataset(data.df, family, knob, ds)
                matrix[i, j] = s * 100  # percent

        mask = np.isnan(matrix)
        display = np.where(mask, 0, matrix)
        im = ax.imshow(display, cmap="YlOrRd", aspect="auto",
                        vmin=0, vmax=np.nanmax(matrix) if not np.all(mask) else 1)
        ax.set_xticks(range(len(knobs)))
        ax.set_xticklabels([_fs(k) for k in knobs], rotation=45, ha="right", fontsize=12)
        ax.set_yticks(range(len(datasets)))
        ax.set_yticklabels([_short_dataset(d) for d in datasets], fontsize=12)
        ax.set_title(family, fontsize=15, fontweight="bold")

        for i in range(len(datasets)):
            for j in range(len(knobs)):
                if mask[i, j]:
                    ax.text(j, i, "N/A", ha="center", va="center", fontsize=10, color="gray")
                else:
                    ax.text(j, i, f"{matrix[i, j]:.1f}%", ha="center", va="center", fontsize=9.5,
                            color="white" if matrix[i, j] > np.nanmax(matrix) * 0.6 else "black")

    fig.suptitle("Per-Dataset Absolute Sensitivity by Family", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.93, 0.95])
    cbar_ax = fig.add_axes([0.95, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Absolute Sensitivity (%)", fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    _save(fig, output_dir, "per_dataset_sensitivity.pdf")


def plot_per_dataset_sensitivity_oriented(data: ComputedData, output_dir: str):
    """3-panel heatmap: one per family, rows=datasets, cols=knobs. Oriented sensitivity."""
    datasets = sorted(data.df["dataset"].unique().to_list())
    knobs = [f for f in FEATURE_ORDER if f in data.all_features]

    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(5 * len(FAMILIES), max(3.5, 0.55 * len(datasets))),
                             sharey=True)
    if len(FAMILIES) == 1:
        axes = [axes]

    all_vals = []
    matrices = {}
    for family in FAMILIES:
        matrix = np.full((len(datasets), len(knobs)), np.nan)
        for i, ds in enumerate(datasets):
            for j, knob in enumerate(knobs):
                _, o = _sensitivity_family_feature_per_dataset(data.df, family, knob, ds)
                matrix[i, j] = o * 100  # percent
                if not np.isnan(o):
                    all_vals.append(o * 100)
        matrices[family] = matrix

    vlim = max(abs(np.nanmin(all_vals)), abs(np.nanmax(all_vals))) if all_vals else 1
    for ax, family in zip(axes, FAMILIES):
        matrix = matrices[family]
        mask = np.isnan(matrix)
        display = np.where(mask, 0, matrix)
        im = ax.imshow(display, cmap="RdBu_r", aspect="auto", vmin=-vlim, vmax=vlim)
        ax.set_xticks(range(len(knobs)))
        ax.set_xticklabels([_fs(k) for k in knobs], rotation=45, ha="right", fontsize=12)
        ax.set_yticks(range(len(datasets)))
        ax.set_yticklabels([_short_dataset(d) for d in datasets], fontsize=12)
        ax.set_title(family, fontsize=15, fontweight="bold")

        for i in range(len(datasets)):
            for j in range(len(knobs)):
                if mask[i, j]:
                    ax.text(j, i, "N/A", ha="center", va="center", fontsize=10, color="gray")
                else:
                    sign = "+" if matrix[i, j] > 0 else ""
                    ax.text(j, i, f"{sign}{matrix[i, j]:.1f}%", ha="center", va="center",
                            fontsize=9.5, color="black")

    fig.suptitle("Per-Dataset Oriented Sensitivity by Family", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.93, 0.95])
    cbar_ax = fig.add_axes([0.95, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Oriented Sensitivity (%)", fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    _save(fig, output_dir, "per_dataset_sensitivity_oriented.pdf")


def plot_ranking_stability(data: ComputedData, output_dir: str):
    """Two side-by-side plots: family bump chart + model ranking heatmap, based on volatility."""
    datasets_unsorted = sorted(data.df["dataset"].unique().to_list())
    # Will sort datasets after computing per-dataset family volatility for smoother ranking lines

    # --- Compute per-dataset volatility for families ---
    fam_vol_per_ds_raw = {fam: {} for fam in FAMILIES}
    for ds in datasets_unsorted:
        for fam in FAMILIES:
            abs_vals = []
            for model in MODEL_FAMILIES[fam]:
                for feature in FEATURE_ORDER:
                    if feature not in data.all_features:
                        continue
                    sub = data.df.filter(
                        (pl.col("dataset") == ds)
                        & (pl.col("experiment_type") == feature)
                        & (pl.col("model") == model)
                    )
                    if sub.is_empty():
                        continue
                    fmin, fmax = min_max_per_dataset_feature(data.df, ds, feature)
                    ref_prep = REFERENCE_PREPROCESSING_PER_MODEL[model][feature]
                    ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
                    if ref_row.is_empty():
                        continue
                    ref_norm = normalize(ref_row.select(METRIC_COL).item(), fmin, fmax)
                    for row in sub.iter_rows(named=True):
                        val_norm = normalize(row[METRIC_COL], fmin, fmax)
                        abs_vals.append(abs(val_norm - ref_norm))
            fam_vol_per_ds_raw[fam][ds] = float(np.mean(abs_vals)) if abs_vals else float("nan")

    # Data-driven dataset order: harmonize ranks by sorting on average rank spread
    # across families. Datasets are ordered so that adjacent columns have similar
    # family-ranking profiles, minimizing zigzag transitions.
    # Pin jobfraud FIRST (text-heavy outlier where TFMs collapse); then sort the
    # rest by (rank_TFMs, rank_Tree-based) so the bump chart reads left-to-right
    # from the outlier through the main pattern.
    _fam_ranks_ds = {}
    for ds in datasets_unsorted:
        vols = [(fam, fam_vol_per_ds_raw[fam].get(ds, float("nan"))) for fam in FAMILIES]
        vols.sort(key=lambda x: x[1] if not np.isnan(x[1]) else 1e9)
        for rank, (fam, _) in enumerate(vols, 1):
            _fam_ranks_ds.setdefault(fam, {})[ds] = rank
    def _key(ds):
        r_tfm = _fam_ranks_ds.get("TFMs", {}).get(ds, 99)
        r_tree = _fam_ranks_ds.get("Tree-based", {}).get(ds, 99)
        return (r_tfm, r_tree, ds)
    _pinned_first = [ds for ds in datasets_unsorted if "jobfraud" in ds]
    _rest = sorted([ds for ds in datasets_unsorted if ds not in _pinned_first], key=_key)
    datasets = _pinned_first + _rest
    columns = [_short_dataset(d) for d in datasets] + ["Global"]

    # Rebuild as ordered lists
    fam_vol_per_ds = {fam: [fam_vol_per_ds_raw[fam].get(ds, float("nan")) for ds in datasets]
                      for fam in FAMILIES}

    # Global volatility per family
    mc_fam_vol = data.volatility_results["modelwise_classic"]["family"]
    for fam in FAMILIES:
        fam_vol_per_ds[fam].append(mc_fam_vol.get(fam, float("nan")))

    # Rank families per column (lower volatility = rank 1)
    fam_ranks = {fam: [] for fam in FAMILIES}
    for col_idx in range(len(columns)):
        col_vals = [(fam, fam_vol_per_ds[fam][col_idx]) for fam in FAMILIES]
        col_vals.sort(key=lambda x: x[1] if not np.isnan(x[1]) else 1e9)
        for rank, (fam, _) in enumerate(col_vals, 1):
            fam_ranks[fam].append(rank)

    # --- Compute per-dataset volatility for models ---
    model_vol_per_ds = {m: [] for m in data.all_models}
    for ds in datasets:
        for model in data.all_models:
            abs_vals = []
            for feature in FEATURE_ORDER:
                if feature not in data.all_features:
                    continue
                sub = data.df.filter(
                    (pl.col("dataset") == ds)
                    & (pl.col("experiment_type") == feature)
                    & (pl.col("model") == model)
                )
                if sub.is_empty():
                    continue
                fmin, fmax = min_max_per_dataset_feature(data.df, ds, feature)
                ref_prep = REFERENCE_PREPROCESSING_PER_MODEL[model][feature]
                ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
                if ref_row.is_empty():
                    continue
                ref_norm = normalize(ref_row.select(METRIC_COL).item(), fmin, fmax)
                for row in sub.iter_rows(named=True):
                    val_norm = normalize(row[METRIC_COL], fmin, fmax)
                    abs_vals.append(abs(val_norm - ref_norm))
            model_vol_per_ds[model].append(float(np.mean(abs_vals)) if abs_vals else float("nan"))

    mc_model_vol = data.volatility_results["modelwise_classic"]["model"]
    for model in data.all_models:
        model_vol_per_ds[model].append(mc_model_vol.get(model, float("nan")))

    # Rank models per column
    model_ranks = {m: [] for m in data.all_models}
    for col_idx in range(len(columns)):
        col_vals = [(m, model_vol_per_ds[m][col_idx]) for m in data.all_models]
        col_vals.sort(key=lambda x: x[1] if not np.isnan(x[1]) else 1e9)
        for rank, (m, _) in enumerate(col_vals, 1):
            model_ranks[m].append(rank)

    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5),
                                    gridspec_kw={"width_ratios": [1, 1.3]})

    # Left: Bump chart for families
    x_pos = np.arange(len(columns))
    for fam in FAMILIES:
        ax1.plot(x_pos, fam_ranks[fam], marker="o", color=R_FAMILY_COLORS[fam],
                 linewidth=2.5, markersize=8, label=fam, zorder=3)
        for xi, r in zip(x_pos, fam_ranks[fam]):
            ax1.annotate(str(r), (xi, r), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=10, color=R_FAMILY_COLORS[fam], fontweight="bold")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(columns, rotation=45, ha="right", fontsize=10)
    ax1.set_ylabel("Rank (1 = lowest volatility)", fontsize=11)
    ax1.set_ylim(0.5, len(FAMILIES) + 0.5)
    ax1.invert_yaxis()
    ax1.set_yticks(range(1, len(FAMILIES) + 1))
    ax1.tick_params(axis="y", labelsize=10)
    ax1.legend(fontsize=10, loc="lower right")
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_title("Family Ranking (Bump Chart)", fontsize=13, fontweight="bold")

    # Right: Model ranking heatmap
    sorted_models = sorted(data.all_models,
                           key=lambda m: model_ranks[m][-1])  # sort by global rank
    rank_matrix = np.array([model_ranks[m] for m in sorted_models])
    n_models = len(sorted_models)
    from matplotlib.colors import BoundaryNorm
    bounds = np.arange(0.5, n_models + 1.5, 1)  # [0.5, 1.5, 2.5, ..., n+0.5]
    cmap_disc = plt.cm.get_cmap("YlOrRd", n_models)
    norm = BoundaryNorm(bounds, cmap_disc.N)
    im = ax2.imshow(rank_matrix, cmap=cmap_disc, norm=norm, aspect="auto")
    ax2.set_xticks(range(len(columns)))
    ax2.set_xticklabels(columns, rotation=45, ha="right", fontsize=10)
    ax2.set_yticks(range(n_models))
    ax2.set_yticklabels([_dn(m) for m in sorted_models], fontsize=10)
    for i in range(n_models):
        for j in range(len(columns)):
            ax2.text(j, i, str(rank_matrix[i, j]), ha="center", va="center",
                     fontsize=9, color="white" if rank_matrix[i, j] > n_models * 0.6 else "black")
    cbar = fig.colorbar(im, ax=ax2, shrink=0.7, label="Rank", ticks=range(1, n_models + 1))
    cbar.set_label("Rank", fontsize=11)
    cbar.ax.set_yticklabels([str(i) for i in range(1, n_models + 1)])
    cbar.ax.tick_params(labelsize=10)
    ax2.set_title("Model Ranking (Heatmap)", fontsize=13, fontweight="bold")

    fig.tight_layout()
    _save(fig, output_dir, "ranking_stability.pdf")


def plot_signal_to_noise(data: ComputedData, output_dir: str):
    """Scatter: X=signal (std across methods), Y=noise (mean per-fold std). One dot per model."""
    # Load CI CSV for per-fold std
    df_ci = pd.read_csv(CSV_PATH_CI)
    known_models = [m for fam in MODEL_FAMILIES.values() for m in fam]
    df_ci = df_ci[df_ci["model"].isin(known_models)]

    signal = {}  # std of accuracy across preprocessing methods, avg over datasets+knobs
    noise = {}   # mean of std_accuracy (per-fold std) from CI CSV

    for model in data.all_models:
        # Signal: std of accuracy across methods per (dataset, knob), then average
        stds = []
        for feature in FEATURE_ORDER:
            if feature not in data.all_features:
                continue
            ds_list = data.df.filter(
                (pl.col("experiment_type") == feature) & (pl.col("model") == model)
            )["dataset"].unique().to_list()
            for ds in ds_list:
                sub = data.df.filter(
                    (pl.col("dataset") == ds)
                    & (pl.col("experiment_type") == feature)
                    & (pl.col("model") == model)
                )
                if not sub.is_empty():
                    vals = sub[METRIC_COL].to_list()
                    if len(vals) >= 2:
                        stds.append(float(np.std(vals, ddof=1)))
        signal[model] = float(np.mean(stds)) * 100 if stds else float("nan")

        # Noise: mean of std_accuracy from CI CSV
        model_ci = df_ci[df_ci["model"] == model]
        # std_accuracy is per (dataset, experiment_type, preprocessing_method) -- get unique combos
        grouped = model_ci.groupby(["dataset", "experiment_type", "preprocessing_method"])["std_accuracy"].first()
        noise_vals = grouped.dropna().values
        noise[model] = float(np.mean(noise_vals)) * 100 if len(noise_vals) > 0 else float("nan")

    fig, ax = plt.subplots(figsize=(6, 5))

    # Diagonal line
    all_vals = [v for v in list(signal.values()) + list(noise.values()) if not np.isnan(v)]
    if all_vals:
        max_val = max(all_vals) * 1.15
        ax.plot([0, max_val], [0, max_val], "--", color="gray", linewidth=1, alpha=0.7, zorder=1)
        # Green region below diagonal (signal > noise)
        ax.fill_between([0, max_val], [0, 0], [0, max_val], color="green", alpha=0.05, zorder=0)
        # Red region above diagonal (noise > signal)
        ax.fill_between([0, max_val], [0, max_val], [max_val, max_val], color="red", alpha=0.05, zorder=0)

    for model in data.all_models:
        x = signal.get(model, float("nan"))
        y = noise.get(model, float("nan"))
        if np.isnan(x) or np.isnan(y):
            continue
        fam = MODEL_TO_FAMILY[model]
        ax.scatter(x, y, c=R_MODEL_COLORS.get(model, "#999"), s=90,
                   edgecolors="black", linewidths=0.6, zorder=3,
                   marker=MODEL_MARKERS.get(model, "o"))
        ax.annotate(_dn(model), (x, y), textcoords="offset points", xytext=(5, 5),
                    fontsize=10, color=R_MODEL_COLORS.get(model, "#999"), fontweight="bold")

    handles = [Line2D([0], [0], marker=FAMILY_MARKERS[f],
               color="w", markerfacecolor=R_FAMILY_COLORS[f],
               markeredgecolor="black", markersize=8, label=f) for f in FAMILIES]
    ax.legend(handles=handles, fontsize=10)
    ax.set_xlabel("Signal: Std across methods (%)", fontsize=12)
    ax.set_ylabel("Noise: Mean std across folds (%)", fontsize=12)
    ax.set_title("Signal vs Noise per Model", fontsize=13, fontweight="bold")
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, output_dir, "signal_to_noise.pdf")


def plot_risk_vs_uplift(data: ComputedData, output_dir: str):
    """Two panels: per-model and per-family risk (worst vs ref) vs uplift (best vs ref)."""
    # Compute per-model downside risk and upside potential
    model_downside = {}
    model_upside = {}
    for model in data.all_models:
        downsides, upsides = [], []
        for feature in FEATURE_ORDER:
            if feature not in data.all_features:
                continue
            ds_list = data.df.filter(
                (pl.col("experiment_type") == feature) & (pl.col("model") == model)
            )["dataset"].unique().to_list()
            for ds in ds_list:
                sub = data.df.filter(
                    (pl.col("dataset") == ds)
                    & (pl.col("experiment_type") == feature)
                    & (pl.col("model") == model)
                )
                if sub.is_empty():
                    continue
                ref_prep = REFERENCE_PREPROCESSING_PER_MODEL.get(model, GLOBAL_CLASSIC_REF)[feature]
                ref_row = sub.filter(pl.col("preprocessing_method") == ref_prep)
                if ref_row.is_empty():
                    continue
                ref_acc = ref_row.select(METRIC_COL).item()
                worst_acc = float(sub[METRIC_COL].min())
                best_acc = float(sub[METRIC_COL].max())
                downsides.append((ref_acc - worst_acc) * 100)
                upsides.append((best_acc - ref_acc) * 100)
        model_downside[model] = float(np.mean(downsides)) if downsides else float("nan")
        model_upside[model] = float(np.mean(upsides)) if upsides else float("nan")

    # Aggregate per family
    fam_downside = {}
    fam_upside = {}
    for fam in FAMILIES:
        ds_vals = [model_downside[m] for m in MODEL_FAMILIES[fam] if not np.isnan(model_downside.get(m, float("nan")))]
        us_vals = [model_upside[m] for m in MODEL_FAMILIES[fam] if not np.isnan(model_upside.get(m, float("nan")))]
        fam_downside[fam] = float(np.mean(ds_vals)) if ds_vals else float("nan")
        fam_upside[fam] = float(np.mean(us_vals)) if us_vals else float("nan")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # --- Left: Per-Model ---
    all_vals = []
    for model in data.all_models:
        x = model_downside.get(model, float("nan"))
        y = model_upside.get(model, float("nan"))
        if not np.isnan(x) and not np.isnan(y):
            all_vals.extend([x, y])
    if all_vals:
        max_val = max(all_vals) * 1.15
        ax1.plot([0, max_val], [0, max_val], "--", color="gray", linewidth=1, alpha=0.7, zorder=1)
        ax1.fill_between([0, max_val], [0, max_val], [max_val, max_val],
                         color="green", alpha=0.05, zorder=0)
        ax1.fill_between([0, max_val], [0, 0], [0, max_val],
                         color="red", alpha=0.05, zorder=0)

    for model in data.all_models:
        x = model_downside.get(model, float("nan"))
        y = model_upside.get(model, float("nan"))
        if np.isnan(x) or np.isnan(y):
            continue
        ax1.scatter(x, y, c=R_MODEL_COLORS.get(model, "#999"), s=90,
                    edgecolors="black", linewidths=0.6, zorder=3,
                    marker=MODEL_MARKERS.get(model, "o"))
        ax1.annotate(_dn(model), (x, y), textcoords="offset points", xytext=(5, 5),
                     fontsize=10, color=R_MODEL_COLORS.get(model, "#999"), fontweight="bold")

    handles = [Line2D([0], [0], marker=FAMILY_MARKERS[f],
               color="w", markerfacecolor=R_FAMILY_COLORS[f],
               markeredgecolor="black", markersize=8, label=f) for f in FAMILIES]
    ax1.legend(handles=handles, fontsize=10)
    ax1.set_xlabel("Downside Risk (%)", fontsize=12)
    ax1.set_ylabel("Upside Potential (%)", fontsize=12)
    ax1.set_title("Per-Model", fontsize=13, fontweight="bold")
    ax1.tick_params(axis="both", labelsize=10)
    ax1.grid(True, alpha=0.3)

    # --- Right: Per-Family ---
    all_fam_vals = []
    for fam in FAMILIES:
        x = fam_downside.get(fam, float("nan"))
        y = fam_upside.get(fam, float("nan"))
        if not np.isnan(x) and not np.isnan(y):
            all_fam_vals.extend([x, y])
    if all_fam_vals:
        max_val = max(all_fam_vals) * 1.15
        ax2.plot([0, max_val], [0, max_val], "--", color="gray", linewidth=1, alpha=0.7, zorder=1)
        ax2.fill_between([0, max_val], [0, max_val], [max_val, max_val],
                         color="green", alpha=0.05, zorder=0)
        ax2.fill_between([0, max_val], [0, 0], [0, max_val],
                         color="red", alpha=0.05, zorder=0)

    for fam in FAMILIES:
        x = fam_downside.get(fam, float("nan"))
        y = fam_upside.get(fam, float("nan"))
        if np.isnan(x) or np.isnan(y):
            continue
        ax2.scatter(x, y, c=R_FAMILY_COLORS[fam], s=120,
                    edgecolors="black", linewidths=0.6, zorder=3)
        ax2.annotate(fam, (x, y), textcoords="offset points", xytext=(5, 5),
                     fontsize=11, color=R_FAMILY_COLORS[fam], fontweight="bold")

    ax2.set_xlabel("Downside Risk (%)", fontsize=12)
    ax2.set_ylabel("Upside Potential (%)", fontsize=12)
    ax2.set_title("Per-Family", fontsize=13, fontweight="bold")
    ax2.tick_params(axis="both", labelsize=10)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Risk vs Uplift", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, output_dir, "risk_vs_uplift.pdf")


# =====================================================================
# F. Main entry point
# =====================================================================


if __name__ == "__main__":
    main()


# =====================================================================
# F. Main entry point
# =====================================================================
# The plots/ and figures/ sets were styled separately in the paper; the only
# difference that spans both is TabM's colour.
TABM_COLOR = {"plots": "#8C3712", "figures": R_MODEL_COLORS["tabm"]}


def main():
    with plt.rc_context(STYLE):
        _main()


def _main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    data = compute_everything(load_data())

    print(f"\nWriting {OUTPUT_DIR}/")
    R_MODEL_COLORS["tabm"] = TABM_COLOR["plots"]
    plot_volatility_ranking(data, OUTPUT_DIR, show_ci=True)
    plot_wc_vs_bp_family(data, OUTPUT_DIR, show_ci=True)
    plot_dataset_model_variance(data, OUTPUT_DIR)
    plot_family_heatmap(data, OUTPUT_DIR, show_ci=True)
    plot_strategy_comparison(data, OUTPUT_DIR, show_ci=True)
    plot_vol_vs_raw_mean(data, OUTPUT_DIR)
    plot_vol_vs_raw_max(data, OUTPUT_DIR)
    plot_vol_vs_tuning_gain(data, OUTPUT_DIR)
    gain_mean_e, gain_ci_e = _compute_ellipse_data(data)
    _ellipse_plot(data, OUTPUT_DIR, gain_mean_e, gain_ci_e,
                  "vol_vs_tuning_gain_ellipse_clip.pdf", mode="clip")
    _ellipse_plot(data, OUTPUT_DIR, gain_mean_e, gain_ci_e,
                  "vol_vs_tuning_gain_ellipse_symlog.pdf", mode="symlog")
    plot_per_dataset_sensitivity(data, OUTPUT_DIR)
    plot_per_dataset_sensitivity_oriented(data, OUTPUT_DIR)
    plot_ranking_stability(data, OUTPUT_DIR)
    plot_signal_to_noise(data, OUTPUT_DIR)
    plot_risk_vs_uplift(data, OUTPUT_DIR)

    print(f"\nWriting {FIGURES_DIR}/")
    R_MODEL_COLORS["tabm"] = TABM_COLOR["figures"]
    plot_fig_overview_heatmap(data, FIGURES_DIR, metric_type="abs")
    plot_fig_overview_heatmap(data, FIGURES_DIR, metric_type="ori")
    for mode in REF_MODES:
        _plot_fig_model_bars(data, FIGURES_DIR, mode)
        _plot_fig_family_bars(data, FIGURES_DIR, mode)
    plot_fig_radar_comparison(data, FIGURES_DIR)
    plot_fig_ref_strategy_comparison(data, FIGURES_DIR)
    plot_fig_dataset_variability(data, FIGURES_DIR)
    plot_fig_volatility_model(data, FIGURES_DIR)
    plot_fig_volatility_family(data, FIGURES_DIR)
    plot_fig_volatility_breakdown(data, FIGURES_DIR)
    plot_fig_oc_vs_bp_volatility(data, FIGURES_DIR)
    plot_fig_oc_vs_bp_heatmap(data, FIGURES_DIR)
    plot_fig_oc_vs_bp_family(data, FIGURES_DIR)
    plot_fig_within_family_variance(data, FIGURES_DIR)
    plot_fig_model_contribution(data, FIGURES_DIR)


if __name__ == "__main__":
    main()

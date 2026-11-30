"""Vol = Vol- (fragility) + Vol+ (opportunity) (appendix).

- tables/tab_vol_decomposition.tex: family-level decomposition and fragility
  ratio rho = Vol- / Vol.
- plots/per_dataset_fragility.pdf: rho per (dataset, knob) for each family.

The decomposition itself (per_alternative_deltas,
volatility_decomposition_per_model, fragility_ratio_family_dataset_knob)
lives in paper_metrics.py.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from paper_metrics import (
    FEATURE_ORDER, MODEL_FAMILIES, fragility_ratio_family_dataset_knob, load_data,
    output_path, per_alternative_deltas, volatility_decomposition_per_model, write_tex,
)

GEN = "scripts/paper/vol_decomposition.py"
FAMILIES = list(MODEL_FAMILIES.keys())

DATASETS = [
    "aivshuman-batch2", "clear-batch2", "complaints-batch1",
    "jobai-batch2", "jobfraud-batch2", "kickstarter-batch1",
    "spotify-complete-batch1", "diabetes-130us", "traffic-violations",
]
FEATURE_SHORT = {
    "augmentation": "Augment.", "categorical": "Categ.", "numerical": "Numer.",
    "reduction": "Reduc.", "selection": "Select.", "text": "Text",
}


def family_table(deltas: pd.DataFrame):
    per_model = volatility_decomposition_per_model(deltas)
    per_family = per_model.groupby("family")[["vol", "vol_down", "vol_up", "fragility_ratio"]].mean()

    lines = [
        "\\begin{tabular}{l r r r r}",
        "\\toprule",
        "Family & Vol & $\\operatorname{Vol}^{-}$ (fragility) & "
        "$\\operatorname{Vol}^{+}$ (opportunity) & fragility ratio $\\rho$ \\\\",
        "\\midrule",
    ]
    for fam in ["TFMs", "MLP-based", "Tree-based"]:
        r = per_family.loc[fam]
        rho = r["fragility_ratio"]
        rho_cell = f"\\textbf{{{rho:.2f}}}" if rho >= 0.90 else f"{rho:.2f}"
        lines.append(f"{fam:<10} & {r['vol']:.4f} & {r['vol_down']:.4f} & "
                     f"{r['vol_up']:.4f} & {rho_cell} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write_tex("tab_vol_decomposition.tex", lines, GEN)


def _short_dataset(d: str) -> str:
    return d.replace("-batch1", "").replace("-batch2", "").replace("-complete", "")


def plot_per_dataset_fragility(deltas: pd.DataFrame, out_pdf: str):
    knobs = FEATURE_ORDER
    fig, axes = plt.subplots(1, len(FAMILIES),
                             figsize=(5 * len(FAMILIES), max(3.5, 0.55 * len(DATASETS))),
                             sharey=True)
    for ax, family in zip(axes, FAMILIES):
        matrix = np.full((len(DATASETS), len(knobs)), np.nan)
        status = np.full((len(DATASETS), len(knobs)), "ok", dtype=object)
        for i, ds in enumerate(DATASETS):
            for j, knob in enumerate(knobs):
                matrix[i, j], status[i, j] = fragility_ratio_family_dataset_knob(
                    deltas, family, knob, ds)

        display = np.where(np.isnan(matrix), 0.5, matrix)
        # 1 = red (all fragility), 0 = blue (all opportunity)
        im = ax.imshow(display, cmap="RdBu_r", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(knobs)))
        ax.set_xticklabels([FEATURE_SHORT.get(k, k) for k in knobs],
                           rotation=45, ha="right", fontsize=12)
        ax.set_yticks(range(len(DATASETS)))
        ax.set_yticklabels([_short_dataset(d) for d in DATASETS], fontsize=12)
        ax.set_title(family, fontsize=15, fontweight="bold")
        for i in range(len(DATASETS)):
            for j in range(len(knobs)):
                if status[i, j] == "inapplicable":  # dataset has no column of that type
                    ax.text(j, i, "N/A", ha="center", va="center", fontsize=10, color="gray")
                elif status[i, j] == "no_variation":  # Vol == 0: rho undefined
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                               hatch="////", edgecolor="gray", linewidth=0))
                    ax.text(j, i, "N/S", ha="center", va="center", fontsize=10,
                            color="gray", style="italic")
                else:
                    val = matrix[i, j]
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=10,
                            color="white" if (val > 0.75 or val < 0.25) else "black",
                            fontweight="bold")

    fig.suptitle(r"Per-Dataset Fragility Ratio $\rho = \operatorname{Vol}^{-} / "
                 r"\operatorname{Vol}$ by Family", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.93, 0.95])
    cbar = fig.colorbar(im, cax=fig.add_axes([0.95, 0.15, 0.015, 0.7]))
    cbar.set_label(r"$\rho$: 0 = pure opportunity, 1 = pure fragility", fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("  wrote plots/per_dataset_fragility.pdf")


def main():
    df = load_data().df
    family_table(per_alternative_deltas(df))
    deltas = per_alternative_deltas(df.filter(pl.col("dataset").is_in(DATASETS)))
    plot_per_dataset_fragility(deltas, output_path("plots", "per_dataset_fragility.pdf"))


if __name__ == "__main__":
    main()

"""Regenerate every figure and table of the paper from results/benchmark_results.csv.

Outputs go to paper_outputs/{figures,plots,tables}/, mirroring the LaTeX
source layout.

Usage (from the repository root):
    python scripts/make_paper.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper"))

import figures  # noqa: E402
import accuracy_tables  # noqa: E402
import metric_parity  # noqa: E402
import vol_decomposition  # noqa: E402
import tfm_analysis  # noqa: E402
import robustness  # noqa: E402
from paper_metrics import OUTPUT_DIR  # noqa: E402

STEPS = [
    ("Main figures", figures.main),
    ("Accuracy tables", accuracy_tables.main),
    ("Metric parity (accuracy / AUROC / log-loss)", metric_parity.main),
    ("Vol decomposition and fragility", vol_decomposition.main),
    ("TFM analyses", tfm_analysis.main),
    ("Ranking robustness (LOAO, weights, normalization, comparison counts)", robustness.main),
]


def main():
    for title, step in STEPS:
        print(f"\n=== {title} ===")
        t0 = time.time()
        step()
        print(f"--- done in {time.time() - t0:.0f}s")
    print(f"\nAll outputs written to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()

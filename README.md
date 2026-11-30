# Preprocessing Robustness in Heterogeneous Tabular Learning

Code and results for the TMLR paper *Preprocessing Robustness in Heterogeneous
Tabular Learning: Sensitivity and Volatility Indices Across Model Families*.

Six preprocessing knobs (numerical, categorical, text, augmentation,
reduction, selection), each with a catalogue of operators, are ablated one at
a time for nine models from three families on nine public classification
datasets. Two indices summarise the results:

- **Sensitivity** `Sens(m, k)`: how much knob `k` moves model `m`.
- **Volatility** `Vol(m)`: sensitivity averaged over knobs, decomposed as
  `Vol = Vol⁻ + Vol⁺` (downside fragility vs. exploitable upside).

| Family | Models |
|---|---|
| Tree-based | XGBoost, LightGBM, CatBoost |
| TFMs | TabICL, TabPFN, NICL |
| MLP-based | ModernNCA, RealMLP, TabM |

## Reproducing the figures and tables

Every figure and table of the paper is computed from the aggregated results in
`results/benchmark_results.csv`; no model needs to be re-run.

```bash
pip install polars pandas numpy scipy matplotlib
python scripts/make_paper.py
```

Outputs are written to `paper_outputs/{figures,plots,tables}/`, mirroring
the paper's LaTeX sources. A full run takes about 10 minutes, most of it the
1,000-sample weight-perturbation analysis.

The metric definitions (Sec. 3.2) live in one module,
`scripts/paper/paper_metrics.py`, which every figure and table uses.

### NICL results

NICL is a proprietary model whose absolute scores we are not permitted to
publish. Its rows in the results CSV are given **relative to NICL's own
reference pipeline** for each (dataset, knob, metric): its reference reads 0
and every other entry is the difference from it. These rows are flagged by
`values_relative_to_reference = True`.

The paper normalises scores within each (dataset, knob) cell using the
min–max over all models, so the true cell ranges are included as
`cell_min_*` / `cell_max_*` columns and used by `paper_metrics.py`. As a
result, Sensitivity, Volatility and Vol⁻/Vol⁺ reproduce exactly for every
model, NICL included, under the paper's default reference
(`modelwise_classic`) and under `global_classic` and `modelwise_best`.

Anything that needs NICL's absolute score is reported as missing for NICL
(NaN, or `n/p` for "not published"):

- its absolute accuracies (accuracy tables, case studies, and the
  `vol_vs_raw_*_acc` plots);
- its relative tuning gain, `(best − reference) / reference` (the NICL point
  of the `vol_vs_tuning_gain*` plots);
- the `global_best` reference mode, which compares each score with the best
  score across all models. TFM-family values in that mode are averaged over
  TabPFN and TabICL only.

All other models' results are unaffected.

## Re-running the benchmark

```bash
python -m scripts.run_benchmark                 # everything
python -m scripts.run_benchmark --models xgboost --knobs numerical
python scripts/gather_results.py               # cache/ -> results/benchmark_results.csv
```

`run_benchmark.py` runs every (dataset, model, knob, operator) over 5 folds
and caches one JSON per run under `cache/`; finished runs are skipped.
Pipelines are built with the Neuralk Foundry CE and TabBench workflow
frameworks (`neuralk_foundry_ce`, `tabbench`), which must be installed
separately. `my_foundry_ce/` and `my_tabbench/` add the preprocessing
operators and model wrappers used in the paper. Loaders for seven of the
datasets are in `data/datasets/`; they expect the raw files, which you can
get from the datasets' original public sources. Diabetes-130US and Traffic
Violations are loaded through TabBench. Running NICL requires access to NICL
itself (the `neuralk` package).

## Layout

| Path | Content |
|---|---|
| `results/benchmark_results.csv` | Aggregated benchmark results (per fold, with across-fold mean, std and 95% CI) |
| `scripts/make_paper.py` | Regenerates every figure and table |
| `scripts/paper/paper_metrics.py` | Sens / Vol definitions, reference pipelines, operator catalogues |
| `scripts/paper/figures.py` | Main-paper figures and appendix sensitivity plots |
| `scripts/paper/accuracy_tables.py` | Reference / best / worst accuracy per (dataset, model) |
| `scripts/paper/metric_parity.py` | Sens / Vol under accuracy, AUROC and log-loss |
| `scripts/paper/vol_decomposition.py` | Vol⁻ / Vol⁺ decomposition and per-dataset fragility |
| `scripts/paper/tfm_analysis.py` | TFMs with and without NICL, cross-family profiles, case studies |
| `scripts/paper/robustness.py` | Leave-one-operator-out, weight perturbation, normalization check, comparison counts |
| `scripts/run_benchmark.py`, `scripts/gather_results.py` | Benchmark runner and result aggregation |
| `my_foundry_ce/`, `my_tabbench/` | Preprocessing operators (one module per knob) and model wrappers |
| `data/datasets/` | Dataset loaders |

## Citation

```bibtex
@article{ledain2026,
 title = {Preprocessing Robustness in Heterogeneous Tabular Learning:
 Sensitivity and Volatility Indices Across Model Families},
 author = {Le Dain, Louis and Abraham, Alexandre and Papotti, Paolo},
 journal = {Transactions on Machine Learning Research},
 year = {2026},
 month = {December},
 url = {https://openreview.net/forum?id=1JhhSxdBS1}
}
```

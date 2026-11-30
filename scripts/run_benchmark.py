"""Run the preprocessing-ablation benchmark.

For every (dataset, model, knob, operator, fold) it builds one classification
workflow, runs it, and caches the metrics as
``cache/<dataset>/<knob>/<operator>/<model>/fold_<i>/results_<model>.json``.
Finished runs are skipped, so the script can be interrupted and resumed.
``scripts/gather_results.py`` then aggregates the cache into the result CSV.

Usage (from the repository root):
    python -m scripts.run_benchmark                       # everything
    python -m scripts.run_benchmark --models xgboost tabicl --knobs numerical
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = REPO_ROOT / "data" / "datasets"
CACHE_DIR = REPO_ROOT / "cache"

# dataset name -> (loader directory under data/datasets/, loader module), or
# None for datasets that TabBench provides itself.
DATASETS = {
    "spotify-complete-batch1": ("spotify_complete_batch1", "spotify_complete_batch1"),
    "complaints-batch1": ("complaints_cat_batch1", "complaints_cat_batch1"),
    "kickstarter-batch1": ("kickstarter_batch1", "kickstarter_batch1"),
    "aivshuman-batch2": ("aivshuman_batch2", "aivshuman_batch2"),
    "clear-batch2": ("clear_batch2", "clear_batch2"),
    "jobai-batch2": ("jobai_batch2", "jobai_batch2"),
    "jobfraud-batch2": ("fake_job_postings_batch2", "jobfraud_batch2"),
    "diabetes-130us": None,
    "traffic-violations": None,
}

N_FOLDS = 5
N_HYPEROPT_TRIALS = 10

# Operator catalogue per knob (mirrored in scripts/paper_metrics.py).
KNOBS = {
    "numerical": ("numerical_encoding", ["none", "standard", "power", "squash", "ple"]),
    "categorical": ("categorical_encoding", ["onehot", "integer", "target", "carte", "carte_fast"]),
    "text": ("text_vectorizer", ["fasttext", "tfidf", "textencoder"]),
    "reduction": ("reduction_method", ["none", "pca_var", "pca_comp", "svd", "random"]),
    "selection": ("selection_method", ["none", "shuffle", "shap"]),
    "augmentation": ("augmentation_method", ["none", "svd", "pca", "log", "polynomial"]),
}

# Pipeline used for every knob except the one being varied.
DEFAULT_PIPELINE = {
    "categorical_encoding": "integer",
    "numerical_encoding": "none",
    "text_vectorizer": "tfidf",
    "reduction_method": "none",
    "selection_method": "none",
    "augmentation_method": "none",
}
# The text knob is run with standardised numerical features.
KNOB_OVERRIDES = {"text": {"numerical_encoding": "standard"}}

MODELS = ["xgboost", "lightgbm", "catboost",
          "tabicl", "tabpfn", "nicl",
          "modernnca", "realmlp", "tabm"]


def model_class(name: str):
    import neuralk_foundry_ce.models.classifier as base
    import my_foundry_ce.models.classifier as ours
    return {
        "xgboost": ours.XGBoostClassifier,
        "lightgbm": base.LightGBMClassifier,
        "catboost": base.CatBoostClassifier,
        "tabicl": base.TabICLClassifier,
        "tabpfn": base.TabPFNClassifier,
        "nicl": ours.NICLClassifier,
        "modernnca": base.ModernNCAClassifier,
        "realmlp": ours.RealMLPClassifier,
        "tabm": ours.TabMClassifier,
    }[name]


def skip(model: str, knob: str, operator: str) -> bool:
    return model == "tabicl" and knob == "numerical" and operator == "ple"


def run_one(dataset, model, fold, cache_path, params):
    from my_tabbench.workflow.use_cases import Classification
    from neuralk_foundry_ce.utils.data import make_json_serializable

    results_file = cache_path / f"results_{model}.json"
    if results_file.exists():
        return
    cache_path.mkdir(parents=True, exist_ok=True)

    workflow = Classification(dataset, cache_dir=cache_path)
    for key, value in params.items():
        workflow.set_parameter(key, value)
    workflow.set_classifier(model_class(model)())
    _, metrics = workflow.run(fold_index=fold)

    with open(results_file, "w") as f:
        json.dump(make_json_serializable(metrics), f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--knobs", nargs="+", default=list(KNOBS), choices=list(KNOBS))
    args = ap.parse_args()

    import tabbench.datasets  # noqa: F401
    import my_tabbench  # noqa: F401
    for loader in DATASETS.values():  # importing a loader registers its dataset
        if loader is not None:
            directory, module = loader
            sys.path.append(str(DATASETS_DIR / directory))
            __import__(module)

    from neuralk_foundry_ce.config import global_config
    global_config.set("n_hyperopt_trials", N_HYPEROPT_TRIALS)

    for knob in args.knobs:
        param, operators = KNOBS[knob]
        for dataset in args.datasets:
            for model in args.models:
                for op in operators:
                    if skip(model, knob, op):
                        continue
                    params = {**DEFAULT_PIPELINE, **KNOB_OVERRIDES.get(knob, {}), param: op}
                    print(f"[{knob}] {dataset} | {model} | {op}", flush=True)
                    for fold in range(N_FOLDS):
                        cache = CACHE_DIR / dataset / knob / op / model / f"fold_{fold}"
                        run_one(dataset, model, fold, cache, params)


if __name__ == "__main__":
    main()

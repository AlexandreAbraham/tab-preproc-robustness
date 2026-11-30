"""Models dedicated to classification tasks."""

from neuralk_foundry_ce.utils.docs import add_submodules_to_docstring
add_submodules_to_docstring(__name__)

from neuralk_foundry_ce.models.classifier.base import ClassifierModel
from neuralk_foundry_ce.models.classifier.tabicl import TabICLClassifier

from .xgboost import XGBoostClassifier
from .realmlp import RealMLPClassifier
from .tabm_clean import TabMClassifier
from .nicl import NICLClassifier

__all__ = [
    'XGBoostClassifier',
    'TabICLClassifier',
    'ClassifierModel',
    'RealMLPClassifier',
    'TabMClassifier',
    'NICLClassifier',
]

from neuralk_foundry_ce.models.classifier.base import ClassifierModel
from neuralk_foundry_ce.utils.splitting import with_masked_split
from neuralk_foundry_ce.config import global_config

from neuralk import NICLClassifier as _NICLClassifier

import pandas as pd
import numpy as np 

class NICLClassifier(ClassifierModel):
    """
    Apply a NICL classifier to tabular data.

    Inputs
    ------
    - X : Feature matrix for prediction.
    - y : Target labels for training.
    - splits : Optional train/val/test split masks (handled externally).

    Outputs
    -------
    - y_pred : Predicted class labels.
    - y_score : Class probabilities (stored in `extras`).

    Notes
    -----
    """  
    name = "nicl-classifier"

    def __init__(self):
        super().__init__()
        self.tunable = False

    def init_model(self, config):
        self.config = config
        self.model = _NICLClassifier()

    @with_masked_split
    def train(self, X, y):
        self.model.fit(X,y)

    @with_masked_split
    def forward(self, X):
        y_score = self.model.predict_proba(X)
        self.extras['y_score'] = y_score
        return np.argmax(y_score, axis=-1)

    def get_fixed_params(self, tags):
        return {}

    def get_model_params(self, trial, tags):
        return {}

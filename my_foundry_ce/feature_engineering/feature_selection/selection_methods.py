from neuralk_foundry_ce.workflow import Field, Step
from neuralk_foundry_ce.utils.splitting import Split
from neuralk_foundry_ce.utils.data import array_to_dataframe

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted
from sklearn.ensemble import RandomForestClassifier


class ShuffleSelection(BaseEstimator):
    """
    Feature selection using the shuffling (permutation) method.

    Each feature is randomly permuted and the resulting drop in model
    performance is used as a measure of feature importance.

    Attributes
    ----------
    name : str
        Name identifier of the selection method.

    estimator_ : object
        Fitted estimator used to evaluate feature importance.

    importances_ : np.ndarray
        Importance score for each feature.

    selected_features_ : list
        Names of selected features.
    """

    name = "shuffle-selection"

    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('y', 'Target of the dataset'),
    ]

    def __init__(
        self,
        estimator=RandomForestClassifier(n_estimators=100, random_state=42),
        scoring=None,
        n_repeats=1,
        top_k=None,
        max_rows=5000,
        random_state=None
    ):
        super().__init__()
        self.estimator = estimator
        self.scoring = scoring
        self.n_repeats = n_repeats
        self.top_k = top_k
        self.max_rows = max_rows
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)

        # Subsample rows if dataset is too large
        if self.max_rows is not None and len(X) > self.max_rows:
            idx = rng.choice(len(X), self.max_rows, replace=False)
            X = X.iloc[idx].reset_index(drop=True)
            y = np.asarray(y)[idx]

        # Fit estimator on original data
        self.estimator_ = self.estimator
        self.estimator_.fit(X, y)

        # Reference score
        if self.scoring is None:
            ref_score = self.estimator_.score(X, y)
        else:
            ref_score = self.scoring(self.estimator_, X, y)

        importances = np.zeros(X.shape[1])

        X_perm = X.copy()

        for col_idx, col_name in enumerate(X.columns):
            scores = []

            for _ in range(self.n_repeats):
                shuffled = X_perm[col_name].values.copy()
                rng.shuffle(shuffled)
                X_perm[col_name] = shuffled

                if self.scoring is None:
                    score = self.estimator_.score(X_perm, y)
                else:
                    score = self.scoring(self.estimator_, X_perm, y)

                scores.append(ref_score - score)

            importances[col_idx] = np.mean(scores)

            # restore column
            X_perm[col_name] = X[col_name]

        self.importances_ = importances

        # Feature selection
        if self.top_k is not None:
            idx = np.argsort(importances)[::-1][:self.top_k]
        else:
            idx = np.where(importances > 0)[0]

        self.selected_features_ = list(X.columns[idx])
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_features_")
        return X[self.selected_features_]

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_features_")
        return np.array(self.selected_features_)


import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted


class SHAPSelection(BaseEstimator):
    """
    Feature selection using SHAP (SHapley Additive exPlanations).

    Feature importance is computed as the mean absolute SHAP value
    for each feature.

    Attributes
    ----------
    name : str
        Name identifier of the selection method.

    estimator_ : object
        Fitted estimator.

    explainer_ : shap.Explainer
        SHAP explainer object.

    shap_importances_ : np.ndarray
        Mean absolute SHAP values per feature.

    selected_features_ : list
        Names of selected features.
    """

    name = "shap-selection"

    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('y', 'Target of the dataset'),
    ]

    def __init__(
        self,
        estimator=RandomForestClassifier(n_estimators=100, random_state=42),
        top_k=None,
        max_samples=200,
        max_rows=5000,
        random_state=None
    ):
        super().__init__()
        self.estimator = estimator
        self.top_k = top_k
        self.max_samples = max_samples
        self.max_rows = max_rows
        self.random_state = random_state

    def fit(self, X, y):
        import shap

        # Subsample rows for fitting if dataset is too large
        if self.max_rows is not None and len(X) > self.max_rows:
            rng = np.random.RandomState(self.random_state)
            idx = rng.choice(len(X), self.max_rows, replace=False)
            X = X.iloc[idx].reset_index(drop=True)
            y = np.asarray(y)[idx]

        # Fit estimator
        self.estimator_ = self.estimator
        self.estimator_.fit(X, y)

        # Sample data for SHAP (speed & stability)
        if self.max_samples is not None and len(X) > self.max_samples:
            X_shap = X.sample(
                n=self.max_samples,
                random_state=self.random_state
            )
        else:
            X_shap = X

        # Build explainer (auto-detect)
        if True:
        #try:
            self.explainer_ = shap.TreeExplainer(self.estimator_, X_shap)
        # except Exception:
        #     self.explainer_ = shap.KernelExplainer(
        #         self.estimator_.predict,
        #         shap.sample(X_shap, 50, random_state=self.random_state)
        #     )

        # Compute SHAP values
        shap_values = self.explainer_(X_shap, check_additivity=False)

        # Handle multiclass / multi-output
        if shap_values.values.ndim == 3:
            values = np.mean(
                np.abs(shap_values.values),
                axis=(0, 1)
            )
        else:
            values = np.mean(
                np.abs(shap_values.values),
                axis=0
            )

        self.shap_importances_ = values

        # Feature selection
        if self.top_k is not None:
            idx = np.argsort(values)[::-1][:self.top_k]
        else:
            idx = np.where(values > 0)[0]
        
        idx = idx[idx < X.shape[1]]
        self.selected_features_ = list(X.columns[idx])
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_features_")
        return X[self.selected_features_]

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_features_")
        return np.array(self.selected_features_)

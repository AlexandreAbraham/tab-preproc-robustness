import pandas as pd
import numpy as np

from .selection_methods import ShuffleSelection, SHAPSelection
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import mutual_info_classif

from neuralk_foundry_ce.workflow import Field, Step

class BaseSelection(Step):
    """
    Base class for all selection steps in the pipeline.

    This class provides a template for transforming vectorized input features `X`
    (optionally using target `y`) into selected representations. Subclasses
    should implement the `forward` method to define the actual selection logic.

    Attributes
    ----------
    name : str
        Name of the step, set to 'selection'.

    Inputs
    ------
    X : array-like or DataFrame
        The input feature matrix.
    y : array-like, optional
        The target labels (may be used in supervised vectorization).

    Outputs
    -------
    X : array-like or DataFrame
        The transformed feature matrix.
    num_features : int
        The number of output features (columns) in the transformed matrix.

    Methods
    -------
    forward(X, y=None):
        To be implemented by subclasses. Applies the selection logic.
    """
    name = 'selection'
    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('y', 'Target variable to predict'),
    ]
    outputs = [
        Field('X', 'Input features with reduced features'),
    ]

    def _execute(self, inputs: dict):
        """
        Run the selection step.

        Parameters
        ----------
        inputs : dict
            Dictionary with keys "X" (input features) and optionally "y" (target labels).

        Returns
        -------
        dict
            Dictionary containing the transformed "X" and "num_features".
        """
        X = inputs['X']
        y = inputs.get('y', None)
        X = self.forward(X, y)
        self.output("X", X)


class MIPreFilter(BaseSelection):
    """
    Coarse mutual-information pre-filter.

    Drops the bottom 25 % of features by MI score, then enforces a hard
    cap (default 100) so that downstream expensive selectors (SHAP,
    permutation importance) operate on a manageable feature set.
    """
    name = "mi-prefilter"

    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('y', 'Target variable to predict'),
    ]
    outputs = [
        Field('X', 'Filtered input features'),
    ]
    params = [
        Field('mi_drop_quantile', 'Bottom quantile of MI scores to drop', default=0.25),
        Field('mi_max_features', 'Hard cap on number of features to keep', default=100),
    ]

    def _execute(self, inputs: dict):
        X = inputs['X']
        y = inputs['y']

        if X.shape[1] <= self.mi_max_features:
            self.output("X", X)
            return

        X_mi = X.astype(float)
        if X_mi.isnull().any().any():
            X_mi = X_mi.fillna(X_mi.median()).fillna(0)
        # Subsample rows for MI computation to avoid OOM on large datasets
        max_mi_rows = 5000
        if X_mi.shape[0] > max_mi_rows:
            rng = np.random.RandomState(42)
            idx = rng.choice(X_mi.shape[0], max_mi_rows, replace=False)
            mi_scores = mutual_info_classif(
                X_mi.iloc[idx], y.iloc[idx] if hasattr(y, 'iloc') else y[idx],
                random_state=42, n_neighbors=5,
            )
        else:
            mi_scores = mutual_info_classif(
                X_mi, y, random_state=42, n_neighbors=5,
            )
        mi_series = pd.Series(mi_scores, index=X.columns)

        # Step 1: drop bottom quantile
        threshold = mi_series.quantile(self.mi_drop_quantile)
        keep = mi_series[mi_series >= threshold]

        # Step 2: hard cap
        if len(keep) > self.mi_max_features:
            keep = keep.nlargest(self.mi_max_features)

        X = X[keep.index]
        self.output("X", X)


class SelectionPreprocessor(BaseSelection):
    """
    Preprocessing step for tabular data.

    Applies configurable reduction transformations to input features.

    Inputs
    ------
    X : pd.DataFrame
        Input features.
    y : array-like
        Target values (used for supervised encoders like target encoding).

    Outputs
    -------
    X : pd.DataFrame
        Fully transformed DataFrame with flat column names and original passthrough columns.
    """
    name = "selection-preprocessing"

    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('y', 'Target variable to predict'),
    ]
    outputs = [
        Field('X', 'Preprocessed input features'),
    ]
    params = [
        Field('selection_method', 'Reduction method for input features', default='none'),
    ]

    def _build_pipeline(self, X, y):
        #reduction pipeline

        if self.selection_method == "none":
            return None

        selection_pipeline = []
        if self.selection_method == "shuffle":
            selection_pipeline.append(("selection", ShuffleSelection()))
        elif self.selection_method == "shap":
            selection_pipeline.append(("selection", SHAPSelection()))
        else:
            raise ValueError(f"Unsupported feature selection : {self.selection_method}")

        pipeline = Pipeline(selection_pipeline)
        pipeline.fit(X, y)
        return pipeline


    def _execute(self, inputs: dict):
        X = inputs['X']
        y = inputs['y']
        print(X.dtypes)
        print(X.head())
        # Transform input features
        pipeline = self._build_pipeline(X.astype(float), y)
        if pipeline is None:
            self.output("X", X)
        else:
            X_red = pipeline.transform(X)
            col_out = [f"{x}" for x in pipeline.get_feature_names_out()]
            X_red = pd.DataFrame(X_red, columns=col_out, index=X.index)
            X_red = X_red.astype(np.float64)

            X = X_red
            self.output("X", X)
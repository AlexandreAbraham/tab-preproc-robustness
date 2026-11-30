import pandas as pd
import numpy as np

from .decomposition import PCAReduction, SVDReduction, GaussianRandomReduction, PCAStdCompReduction, PCAStdVarReduction
from sklearn.pipeline import Pipeline

from neuralk_foundry_ce.workflow import Field, Step

class BaseReduction(Step):
    """
    Base class for all reduction steps in the pipeline.

    This class provides a template for transforming vectorized input features `X`
    (optionally using target `y`) into reduced representations. Subclasses
    should implement the `forward` method to define the actual reduction logic.

    Attributes
    ----------
    name : str
        Name of the step, set to 'reduction'.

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
        To be implemented by subclasses. Applies the reduction logic.
    """
    name = 'reduction'
    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('y', 'Target variable to predict'),
    ]
    outputs = [
        Field('X', 'Input features with reduced features'),
    ]

    def _execute(self, inputs: dict):
        """
        Run the reduction step.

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


class ReductionPreprocessor(BaseReduction):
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
    name = "reduction-preprocessing"

    inputs = [
        Field('X', 'Input features of the dataset'),
    ]
    outputs = [
        Field('X', 'Preprocessed input features'),
    ]
    params = [
        Field('reduction_method', 'Reduction method for input features', default='none'),
    ]

    def _build_pipeline(self, X):
        #reduction pipeline
        
        if self.reduction_method == "none":
            return None

        reduction_pipeline = []
        if self.reduction_method == "pca_var":
            reduction_pipeline.append(("reduction", PCAStdVarReduction()))
        elif self.reduction_method == "pca_comp":
            reduction_pipeline.append(("reduction", PCAStdCompReduction()))
        elif self.reduction_method == "svd":
            reduction_pipeline.append(("reduction", SVDReduction()))
        elif self.reduction_method == "random":
            reduction_pipeline.append(("reduction", GaussianRandomReduction()))
        else:
            raise ValueError(f"Unsupported feature reduction : {self.reduction_method}")

        pipeline = Pipeline(reduction_pipeline)
        pipeline.fit(X)
        return pipeline


    def _execute(self, inputs: dict):
        X = inputs['X']

        # Transform input features
        pipeline = self._build_pipeline(X)
        if pipeline is None:
            self.output("X", X)
        else:
            X_red = pipeline.transform(X)
            col_out = [f"{x}" for x in pipeline.get_feature_names_out()]
            X_red = pd.DataFrame(X_red, columns=col_out, index=X.index)
            X_red = X_red.astype(np.float64)

            X = X_red
            self.output("X", X)
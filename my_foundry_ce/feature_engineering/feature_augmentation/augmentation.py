import pandas as pd
import numpy as np

from .augmentation_methods import SVDAugmentation, PCAAugmentation, PolyAugmentation, LogAugmentation
from sklearn.pipeline import Pipeline

from neuralk_foundry_ce.workflow import Field, Step

class BaseAugmentation(Step):
    """
    Base class for all augmentation steps in the pipeline.

    This class provides a template for transforming vectorized input features `X`
    (optionally using target `y`) into augmented representations. Subclasses
    should implement the `forward` method to define the actual augmentation logic.

    Attributes
    ----------
    name : str
        Name of the step, set to 'augmentation'.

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
        To be implemented by subclasses. Applies the augmentation logic.
    """
    name = 'augmentation'
    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('y', 'Target variable to predict'),
    ]
    outputs = [
        Field('X', 'Input features with reduced features'),
    ]

    def _execute(self, inputs: dict):
        """
        Run the augmentation step.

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


class AugmentationPreprocessor(BaseAugmentation):
    """
    Preprocessing step for tabular data.

    Applies configurable augmentation transformations to input features.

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
    name = "augmentation-preprocessing"

    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('y', 'Target variable to predict'),
    ]
    outputs = [
        Field('X', 'Preprocessed input features'),
    ]
    params = [
        Field('augmentation_method', 'Augmentation method for input features', default='none'),
    ]

    def _build_pipeline(self, X, y):
        #reduction pipeline

        if self.augmentation_method == "none":
            return None

        augmentation_pipeline = []
        if self.augmentation_method == "svd":
            augmentation_pipeline.append(("augmentation", SVDAugmentation()))
        elif self.augmentation_method == "pca":
            augmentation_pipeline.append(("augmentation", PCAAugmentation()))
        elif self.augmentation_method == "polynomial":
            augmentation_pipeline.append(("augmentation", PolyAugmentation()))
        elif self.augmentation_method == 'log':
            augmentation_pipeline.append(("augmentation", LogAugmentation()))
        else:
            raise ValueError(f"Unsupported feature augmentation : {self.augmentation_method}")

        pipeline = Pipeline(augmentation_pipeline)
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
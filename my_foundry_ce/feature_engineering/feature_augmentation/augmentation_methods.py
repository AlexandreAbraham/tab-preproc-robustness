from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

import pandas as pd
import numpy as np
from math import floor


class SVDAugmentation(BaseEstimator):
    """
    Augment input features by appending the first 5 SVD components to the original features.

    Attributes
    ----------
    name : str
        Name identifier of the augmentation method. Set to "svd-augmentation".

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> np.ndarray
        Fit SVD and transform by appending the first 5 components to original features.
    """

    name = "svd-augmentation"

    def __init__(self):
        super().__init__()

    def _get_n_components(self, n_features):
        return min(5, n_features - 1)

    def fit(self, X, y=None):
        from sklearn.decomposition import TruncatedSVD
        X_arr = X.values if hasattr(X, 'values') else X
        n_components = self._get_n_components(X_arr.shape[1])
        self.svd_ = TruncatedSVD(n_components=n_components)
        self.svd_.fit(X_arr, y)
        self.n_input_features_ = X_arr.shape[1]
        if hasattr(X, 'columns'):
            self.input_feature_names_ = list(X.columns)
        else:
            self.input_feature_names_ = [f"x{i}" for i in range(X_arr.shape[1])]
        return self

    def transform(self, X):
        check_is_fitted(self, "svd_")
        X_arr = X.values if hasattr(X, 'values') else X
        X_svd = self.svd_.transform(X_arr)
        X_aug = np.hstack([X_arr, X_svd])
        svd_names = [f"svd_{i}" for i in range(X_svd.shape[1])]
        self.features_names_out_ = self.input_feature_names_ + svd_names
        return X_aug

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_


class PCAAugmentation(BaseEstimator):
    """
    Augment input features by appending the first 5 PCA components to the original features.

    Attributes
    ----------
    name : str
        Name identifier of the augmentation method. Set to "pca-augmentation".

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> np.ndarray
        Fit PCA and transform by appending the first 5 components to original features.
    """

    name = "pca-augmentation"

    def __init__(self):
        super().__init__()

    def _get_n_components(self, n_features):
        return min(5, n_features)

    def fit(self, X, y=None):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        X_arr = X.values if hasattr(X, 'values') else X
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_arr)
        n_components = self._get_n_components(X_arr.shape[1])
        self.pca_ = PCA(n_components=n_components, svd_solver='full')
        self.pca_.fit(X_scaled, y)
        self.n_input_features_ = X_arr.shape[1]
        if hasattr(X, 'columns'):
            self.input_feature_names_ = list(X.columns)
        else:
            self.input_feature_names_ = [f"x{i}" for i in range(X_arr.shape[1])]
        return self

    def transform(self, X):
        check_is_fitted(self, "pca_")
        X_arr = X.values if hasattr(X, 'values') else X
        X_scaled = self.scaler_.transform(X_arr)
        X_pca = self.pca_.transform(X_scaled)
        X_aug = np.hstack([X_arr, X_pca])
        pca_names = [f"pca_{i}" for i in range(X_pca.shape[1])]
        self.features_names_out_ = self.input_feature_names_ + pca_names
        return X_aug

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_


class PolyAugmentation(BaseEstimator):
    """
    Augment input features by adding squared features (x^2).

    Attributes
    ----------
    name : str
        Name identifier of the augmentation method. Set to "poly-augmentation".

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> np.ndarray
        Transform by appending squared features to original features.
    """

    name = "poly-augmentation"

    def __init__(self):
        super().__init__()

    def fit(self, X, y=None):
        X_arr = X.values if hasattr(X, 'values') else X
        self.n_input_features_ = X_arr.shape[1]
        if hasattr(X, 'columns'):
            self.input_feature_names_ = list(X.columns)
        else:
            self.input_feature_names_ = [f"x{i}" for i in range(X_arr.shape[1])]
        return self

    def transform(self, X):
        check_is_fitted(self, "n_input_features_")
        X_arr = X.values if hasattr(X, 'values') else X
        X_squared = X_arr ** 2
        X_aug = np.hstack([X_arr, X_squared])
        squared_names = [f"{name}_squared" for name in self.input_feature_names_]
        self.features_names_out_ = self.input_feature_names_ + squared_names
        return X_aug

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_


class LogAugmentation(BaseEstimator):
    """
    Augment input features by appending log-transformed features.

    Attributes
    ----------
    name : str
        Name identifier of the augmentation method. Set to "log-augmentation".
    epsilon : float
        Small constant added before log to handle zeros and negative values.

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> np.ndarray
        Transform by appending log(X + epsilon) to original features.

    Notes
    -----
    - For features with negative values, log(|X| + epsilon) * sign(X) is used.
    """

    name = "log-augmentation"

    def __init__(self, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon

    def fit(self, X, y=None):
        X_arr = X.values if hasattr(X, 'values') else X
        self.n_input_features_ = X_arr.shape[1]
        if hasattr(X, 'columns'):
            self.input_feature_names_ = list(X.columns)
        else:
            self.input_feature_names_ = [f"x{i}" for i in range(X_arr.shape[1])]
        return self

    def transform(self, X):
        check_is_fitted(self, "n_input_features_")
        X_arr = X.values if hasattr(X, 'values') else X
        X_arr = np.asarray(X_arr, dtype=np.float64)
        X_log = np.sign(X_arr) * np.log(np.abs(X_arr) + self.epsilon)
        X_aug = np.hstack([X_arr, X_log])
        log_names = [f"log_{name}" for name in self.input_feature_names_]
        self.features_names_out_ = self.input_feature_names_ + log_names
        return X_aug

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_

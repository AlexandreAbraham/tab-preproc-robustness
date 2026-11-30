from neuralk_foundry_ce.workflow import Field, Step
from neuralk_foundry_ce.utils.splitting import Split
from neuralk_foundry_ce.utils.data import array_to_dataframe

from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted
from sklearn.impute import SimpleImputer

import pandas as pd
import numpy as np
from math import floor

class PCAReduction(BaseEstimator):
    """
    Reduce input features to a number of features corresponding to a percentage of explained variance.
    
    Attributes
    ----------
    name : str
        Name identifier of the reduction method. Set to "pca-reduction".

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> pd.DataFrame
        Transform the input DataFrame by applying PCA reduction to input features.
    
    Notes
    -----
    - The number of output features is set with the parameter 'n_components=0.9'.
    - At this point of the preprocessing, missing values have been handled, therefore no imputation is integrated here.
    """

    name = "pca-reduction"

    inputs = [
        Field('X', 'Input features of the dataset'),
    ]

    def __init__(self, *args):
        super().__init__()

    def fit(self, X, y=None):
        from sklearn.decomposition import PCA
        self.red_ = PCA(n_components=0.9, svd_solver='full')
        self.red_.fit(X, y)

    def transform(self, X):
        check_is_fitted(self, "red_")
        X_red = self.red_.transform(X)
        self.features_names_out_ = self.red_.get_feature_names_out()
        return X_red

    def fit_transform(self, X, y=None):
        self.fit(X,y)
        X_emb = self.transform(X)
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_

class SVDReduction(BaseEstimator):
    """
    Reduce input features to a number of features corresponding to a percentage of the number of input features.
    
    Attributes
    ----------
    name : str
        Name identifier of the reduction method. Set to "svd-reduction".

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> pd.DataFrame
        Transform the input DataFrame by applying sklearn's Truncated_SVD reduction to input features.
    
    Notes
    -----
    - The number of output features is set with the parameter 'n_components=floor(0.9*X.shape[1])'.
    - At this point of the preprocessing, missing values have been handled, therefore no imputation is integrated here.
    """

    name = "svd-reduction"

    inputs = [
        Field('X', 'Input features of the dataset'),
    ]

    def __init__(self, *args):
        super().__init__()

    def fit(self, X, y=None):
        from sklearn.decomposition import TruncatedSVD
        n_components = floor(0.9*X.shape[1])
        self.red_ = TruncatedSVD(n_components=n_components)
        self.red_.fit(X.to_numpy(), y)

    def transform(self, X):
        check_is_fitted(self, "red_")
        X_red = self.red_.transform(X.to_numpy())
        self.features_names_out_ = self.red_.get_feature_names_out()
        return X_red

    def fit_transform(self, X, y=None):
        self.fit(X.to_numpy(),y)
        X_emb = self.transform(X.to_numpy())
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_

class GaussianRandomReduction(BaseEstimator):
    """
    Reduce input features to a number of features corresponding to a percentage of the number of input features.
    
    Attributes
    ----------
    name : str
        Name identifier of the reduction method. Set to "gauss-reduction".

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> pd.DataFrame
        Transform the input DataFrame by applying sklearn's GaussianRandomProjection reduction to input features.
    
    Notes
    -----
    - The number of output features is set with the parameter 'n_components=floor(0.9*X.shape[1])'.
    - At this point of the preprocessing, missing values have been handled, therefore no imputation is integrated here.
    """

    name = "gauss-reduction"

    inputs = [
        Field('X', 'Input features of the dataset'),
    ]

    def __init__(self, *args):
        super().__init__()

    def fit(self, X, y=None):
        from sklearn.random_projection import GaussianRandomProjection
        n_components = floor(0.9*X.shape[1])
        self.red_ = GaussianRandomProjection(n_components=n_components)
        self.red_.fit(X.to_numpy(), y)

    def transform(self, X):
        check_is_fitted(self, "red_")
        X_red = self.red_.transform(X.to_numpy())
        self.features_names_out_ = self.red_.get_feature_names_out()
        return X_red

    def fit_transform(self, X, y=None):
        self.fit(X.to_numpy(),y)
        X_emb = self.transform(X.to_numpy())
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_

class PCAStdVarReduction(BaseEstimator):
    """
    Reduce input features to a number of features corresponding to a percentage of explained variance.
    
    Attributes
    ----------
    name : str
        Name identifier of the reduction method. Set to "pca-reduction".

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> pd.DataFrame
        Transform the input DataFrame by applying PCA reduction to input features.
    
    Notes
    -----
    - The number of output features is set with the parameter 'n_components=0.9'.
    - At this point of the preprocessing, missing values have been handled, therefore no imputation is integrated here.
    """

    name = "pca-std-var-reduction"

    inputs = [
        Field('X', 'Input features of the dataset'),
    ]

    def __init__(self, *args):
        super().__init__()

    def fit(self, X, y=None):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        self.red_ = PCA(n_components=0.95, svd_solver='full')
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.red_.fit(X_scaled, y)

    def transform(self, X):
        check_is_fitted(self, "red_")
        X_scaled = self.scaler.transform(X)
        X_red = self.red_.transform(X_scaled)
        self.features_names_out_ = self.red_.get_feature_names_out()
        return X_red

    def fit_transform(self, X, y=None):
        self.fit(X,y)
        X_emb = self.transform(X)
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_


class PCAStdCompReduction(BaseEstimator):
    """
    Reduce input features to a number of features corresponding to a percentage of explained variance.
    
    Attributes
    ----------
    name : str
        Name identifier of the reduction method. Set to "pca-reduction".

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> pd.DataFrame
        Transform the input DataFrame by applying PCA reduction to input features.
    
    Notes
    -----
    - The number of output features is set with the parameter 'n_components=0.9'.
    - At this point of the preprocessing, missing values have been handled, therefore no imputation is integrated here.
    """

    name = "pca-std-comp-reduction"

    inputs = [
        Field('X', 'Input features of the dataset'),
    ]

    def __init__(self, *args):
        super().__init__()

    def _get_n_components(self, n_features: int) -> int:
        if n_features > 100:
            return 100
        elif n_features > 50:
            return 50
        else:
            return n_features

    def fit(self, X, y=None):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        n_components = self._get_n_components(X.shape[1])
        self.red_ = PCA(n_components=n_components, svd_solver='full')
        
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.red_.fit(X_scaled, y)

    def transform(self, X):
        check_is_fitted(self, "red_")
        X_scaled = self.scaler.transform(X)
        X_red = self.red_.transform(X_scaled)
        self.features_names_out_ = self.red_.get_feature_names_out()
        return X_red

    def fit_transform(self, X, y=None):
        self.fit(X,y)
        X_emb = self.transform(X)
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_

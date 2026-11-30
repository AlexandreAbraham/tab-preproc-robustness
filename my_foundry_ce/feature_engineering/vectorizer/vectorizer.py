from neuralk_foundry_ce.feature_engineering.vectorizer.base import BaseVectorizer
from neuralk_foundry_ce.workflow import Field, Step
from neuralk_foundry_ce.utils.splitting import Split
from neuralk_foundry_ce.utils.data import array_to_dataframe

from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer as _TfidfVectorizer

import pandas as pd
import numpy as np
import fasttext
import fasttext.util
from sklearn.decomposition import PCA

class TfidfVectorizer(BaseEstimator):
    """
    Encode string columns in a DataFrame using TF-IDF vectorization.
    
    Attributes
    ----------
    name : str
        Name identifier of the vectorizer. Set to "tfidf-vectorizer".

    Methods
    -------
    fit_transform(X : pd.DataFrame, y=None) -> pd.DataFrame
        Transform the input DataFrame by applying TF-IDF encoding to string columns.
        Non-text columns are retained as-is.
    
    Notes
    -----
    - The number of TF-IDF features per column is limited to `max_features=20`.
    - Missing values in text columns are replaced with empty strings before vectorization.
    """

    name = "my-tfidf-vectorizer"

    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('text_features', 'Names of the text feature columns'),
    ]

    def __init__(self, *args):
        super().__init__()

    def fit(self, X, y=None):
        from sklearn.feature_extraction.text import TfidfVectorizer as _TfidfVectorizer
        self.vec_ = _TfidfVectorizer(max_features=20)
        self.vec_.fit(X, y)

    def transform(self, X):
        check_is_fitted(self, "vec_")
        X_emb = self.vec_.transform(X)
        self.features_names_out_ = self.vec_.get_feature_names_out()
        return X_emb.toarray()

    def fit_transform(self, X, y=None):
        self.fit(X,y)
        X_emb = self.transform(X)
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_


class TextVectorizer(BaseEstimator):
    """
    Encode textual columns in a DataFrame using e5-small-v2.

    Attributes
    ----------
    name : str
        Identifier of the transformer, set to `"text-vectorizer"`.

    Methods
    -------
    fit_transform(X, y=None):
        Fit and transform the textual columns of `X` using `TextEncoder`, and
        concatenate the result with the untouched non-text columns.
    """
    name = "my-text-vectorizer"

    def __init__(self, *args):
        super().__init__()

    def fit(self, X, y=None):
        from skrub import TextEncoder as _TextEncoder
        self.vec_ = _TextEncoder(n_components=20)
        self.vec_.fit(X, y)

    def transform(self, X):
        check_is_fitted(self, "vec_")
        X_emb = self.vec_.transform(X)
        self.features_names_out_ = self.vec_.get_feature_names_out()
        return X_emb

    def fit_transform(self, X, y=None):
        self.fit(X,y)
        X_emb = self.transform(X)
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_


class FastTextVectorizer(BaseEstimator):
    """
    Encode string columns using FastText sentence embeddings, then reduce dimension with PCA.
    """

    name = "my-fasttext-vectorizer"

    def __init__(self, fasttext_model_path="cc.en.300.bin", n_components=30):
        self.fasttext_model_path = fasttext_model_path
        self.n_components = n_components

    def fit(self, X, y=None):
        # Load FT model only once
        fasttext.util.download_model('en', if_exists='ignore')
        self._model = fasttext.load_model(self.fasttext_model_path)
        self.emb_dim_ = self._model.get_dimension()

        # Fit PCA on training embeddings so transform() can project new data.
        X_ser = pd.Series(X).astype(str)
        train_embs = np.vstack([self._model.get_sentence_vector(txt) for txt in X_ser])
        n_comp = min(self.n_components, train_embs.shape[1], train_embs.shape[0])
        self.pca_ = PCA(n_components=n_comp, random_state=42)
        self.pca_.fit(train_embs)
        return self

    def transform(self, X):
        check_is_fitted(self, ["emb_dim_", "pca_"])
        X = pd.Series(X).astype(str)
        embs = np.vstack([self._model.get_sentence_vector(txt) for txt in X])
        return self.pca_.transform(embs)

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "pca_")
        return [f"emb_{i}" for i in range(self.pca_.n_components_)]


class TableVectorizer(BaseVectorizer):
    """
    Vectorizer based on `skrub`'s TableVectorizer for automatic preprocessing
    of heterogeneous tabular data.

    This step performs automatic encoding of categorical variables, imputation,
    and scaling using a pipeline built by `skrub.TableVectorizer`. It expects
    a target `y` during the first call to fit the encoder in a supervised manner.

    Attributes
    ----------
    name : str
        Name of the step, set to "table_vectorizer".
    vectorizer : skrub.TableVectorizer
        The underlying vectorization pipeline.
    imputer : sklearn.impute.SimpleImputer
        Imputer used to fill missing values in the transformed features.
    is_fitted : bool
        Flag indicating whether the vectorizer has been fitted.

    Methods
    -------
    forward(X, y=None):
        Transform the input features using the fitted pipeline.
    """
    name = "my-table_vectorizer"

    def __init__(self, *args):
        super().__init__()

    def fit(self, X, y=None):
        from skrub import TableVectorizer as _TableVectorizer
        self.vec_ = _TableVectorizer()
        self.vec_.fit(X, y)

    def transform(self, X):
        check_is_fitted(self, "vec_")
        X_emb = self.vec_.transform(X)
        self.features_names_out_ = self.vec_.get_feature_names_out()
        return X_emb

    def fit_transform(self, X, y=None):
        self.fit(X,y)
        X_emb = self.transform(X)
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_

class IdentityVectorizer(BaseVectorizer):
    """
    A no-op vectorizer that returns the input data unchanged.

    This vectorizer can be used when the input features are already in a
    numerical format suitable for downstream models. It also ensures compatibility
    with pipeline interfaces that expect a vectorizer.

    Attributes
    ----------
    name : str
        Name of the step, set to 'identity_vectorizer'.
    is_fitted : bool
        Always True, as no fitting is required.

    Methods
    -------
    forward(X, y=None):
        Returns the input X as-is, converting from DataFrame to ndarray if needed.
    """

    name = "my-identity_vectorizer"

    def __init__(self):
        super().__init__()
    
    def fit(self, X, y=None):
        self.is_fitted_ = True

    def transform(self, X):
        check_is_fitted(self, "is_fitted_")
        self.features_names_out_ = [f"txt_{i}" for i in range(X.shape[1])]
        return X

    def fit_transform(self, X, y=None):
        self.fit(X,y)
        X_emb = self.transform(X)
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_



class TabPfnVectorizer(Step):
    """
    Vectorizer that uses TabPFN embeddings for tabular data.

    This step replaces raw input features with embeddings extracted using
    the TabPFN model (either classifier or regressor). Embeddings are computed
    in a transductive way using both training and test folds.

    Attributes
    ----------
    name : str
        Name of the step, set to "tabpfn_vectorizer".

    Inputs
    ------
    X : ndarray
        Input features of shape (n_samples, n_features).
    y : ndarray
        Target labels or values.
    folds : ndarray
        Fold assignment for each sample, must contain values from `Split` enum.
    task : str
        Task type, must be either "classification" or "regression".
    seed : int
        Random seed for reproducibility.

    Outputs
    -------
    X : ndarray
        Transformed feature matrix (embeddings).
    num_features : int
        Dimensionality of the output embeddings.
    """
    name = "my-tabpfn_vectorizer"

    def __init__(self):
        super().__init__(inputs=['X', 'y', 'folds', 'task', 'seed'], outputs=['X'])

    def _execute(self, inputs: dict):
        """
        Run TabPFN embedding generation on the input data.

        Parameters
        ----------
        inputs : dict
            Dictionary containing 'X', 'y', 'folds', 'task', and 'seed'.

        Raises
        ------
        ValueError
            If the provided task is not supported.
        """
        from tabpfn_extensions.embedding import TabPFNEmbedding
        from tabpfn_extensions import TabPFNClassifier, TabPFNRegressor

        X = inputs['X']
        y = inputs['y']
        task = inputs['task']
        seed = inputs['seed']
        folds = inputs['folds']
        if task == 'regression':
            reg = TabPFNRegressor(n_estimators=1, random_seed=seed)
            embedding_extractor = TabPFNEmbedding(tabpfn_reg=reg, n_fold=0)
        elif task == 'classification':
            clf = TabPFNClassifier(n_estimators=1, random_seed=seed)
            embedding_extractor = TabPFNEmbedding(tabpfn_clf=clf, n_fold=0)
        else:
            raise ValueError('Task not suported by the TabPFN vectorizer')

        train_mask = np.isin(np.array(folds), [Split.TRAIN, Split.VAL])
        test_mask = np.isin(np.array(folds), [Split.TEST])

        X_train, y_train, X_test = X[train_mask], y[train_mask], X[test_mask]

        train_embeddings = embedding_extractor.get_embeddings(
            X_train, y_train, X_test,
            data_source="train",
        )

        test_embeddings = embedding_extractor.get_embeddings(
            X_train, y_train, X_test,
            data_source="test",
        )

        embeddings = np.empty((X.shape[0], train_embeddings.shape[1]))
        embeddings[train_mask] = train_embeddings
        embeddings[test_mask] = test_embeddings

        self.output("X", array_to_dataframe(embeddings, prefix="pfn_embedding"))
        self.output("num_features", X.shape[1])
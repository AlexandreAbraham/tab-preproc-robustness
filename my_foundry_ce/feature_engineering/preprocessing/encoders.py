import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import gensim.downloader as api

from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted
from sklearn.decomposition import PCA

from rtdl_num_embeddings import (
    PeriodicEmbeddings,
    PiecewiseLinearEncoding,
    compute_bins
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PowerTransformer

class PleEncoding(BaseEstimator):
    '''
    Neuralk-Foundry-CE implementation for RTDL Piecewise Linear Encoding (PLE) embedding (https://github.com/yandex-research/rtdl-num-embeddings)
    '''
    def __init__(self, *args, **kwargs):
        pass

    def fit(self, X, y=None):
        X_torch = torch.tensor(X)
        bins = compute_bins(X_torch, n_bins=10)
        self.bins_ = bins
        return self


    def transform(self, X):
        check_is_fitted(self, "bins_")
        ple = PiecewiseLinearEncoding(bins = self.bins_)
        X_torch = torch.tensor(X)
        X_emb = ple(X_torch)
        self.features_names_out_ = np.array([f'num_col_{i}' for i in range(X_emb.shape[1])], dtype=object)
        return X_emb
        

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        X_emb = self.transform(X)
        return X_emb

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_


class PeriodicEncoding(BaseEstimator):
    '''
    Neuralk-Foundry-CE implementation for RTDL Periodic embedding (https://github.com/yandex-research/rtdl-num-embeddings)
    '''
    def __init__(self, *args, **kwargs):
        pass

    def fit(self, X, y=None):
        self.n_features_ = X.shape[1]
        return self


    def transform(self, X):
        check_is_fitted(self, "n_features_")
        X_torch = torch.tensor(X, dtype=torch.float32)
        emb = PeriodicEmbeddings(n_features=self.n_features_, d_embedding=10, lite=True)
        X_emb = emb(X_torch)
        X_emb = X_emb.detach().cpu().numpy().astype(np.float32)
        n_rows = X.shape[0]
        X_emb = X_emb.reshape((n_rows, -1))
        self.features_names_out_ = np.array([f'num_col_{i}' for i in range(X_emb.shape[1])], dtype=object)
        return X_emb
        

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        X_emb = self.transform(X)
        return X_emb

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_names_out_")
        return self.features_names_out_

class SimpleImputerColumn(BaseEstimator):
    """
    A custom wrapper around sklearn's SimpleImputer that:
      - preserves pandas DataFrame output,
      - retains column names,
      - drops columns automatically removed by SimpleImputer
        (e.g. with too few or all-missing values).
    """

    def __init__(self, strategy="mean", fill_value=None, missing_values=np.nan, **kwargs):
        self.strategy = strategy
        self.fill_value = fill_value
        self.missing_values = missing_values
        self.kwargs = kwargs
        self.imputer_ = SimpleImputer(
            strategy=self.strategy,
            fill_value=self.fill_value,
            missing_values=self.missing_values,
            **self.kwargs
        )

    def fit(self, X, y=None):
        # Check input type
        if not isinstance(X, pd.DataFrame):
            raise TypeError("SimpleImputerCarte expects a pandas DataFrame as input.")

        self.feature_names_in_ = X.columns

        # Fit internal SimpleImputer
        self.imputer_.fit(X)

        # After fitting, check which columns remain (SimpleImputer may drop some)
        n_out = self.imputer_.statistics_.shape[0]
        # Keep only columns that correspond to retained features
        if n_out < len(self.feature_names_in_):
            mask = ~np.isnan(self.imputer_.statistics_)
            self.valid_columns_ = self.feature_names_in_[mask]
        else:
            self.valid_columns_ = self.feature_names_in_

        return self

    def transform(self, X):
        check_is_fitted(self, "valid_columns_")
        if not hasattr(self, "imputer_"):
            raise RuntimeError("You must fit the imputer before transforming data.")

        # Transform using sklearn's SimpleImputer
        Xt = self.imputer_.transform(X)

        # Convert back to DataFrame with the valid column names
        Xt_df = pd.DataFrame(Xt, index=X.index, columns=self.valid_columns_)
        return Xt_df

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "valid_columns_")
        return self.valid_columns_

class CarteEncoding(BaseEstimator):
    '''
    Neuralk Implementation of Carte Initial value encoding : f(value)*emb(column_name) with f a PowerTransform and emb a language model embedding.
    '''
    def __init__(self, *args, **kwargs):
        self._tokenizer = AutoTokenizer.from_pretrained("intfloat/e5-small-v2")
        self._model = AutoModel.from_pretrained("intfloat/e5-small-v2")

    def fit(self, X, y=None):
        col_names = list(X.columns) # Here X is a pd dataframe thanks to SimpleImputerCarte
        self.col_names_ = col_names
        with torch.no_grad():
            enc = self._tokenizer(col_names, padding=True, truncation=True, return_tensors="pt")
            enc = {k: v for k, v in enc.items()}
            outputs = self._model(**enc)
            hidden = outputs.last_hidden_state  # (batch, seq_len, emb_dim)
            attn_mask = enc["attention_mask"].unsqueeze(-1)  # (batch, seq_len, 1)
            summed = (hidden * attn_mask).sum(dim=1)
            div = attn_mask.sum(dim=1).clamp(min=1e-9)
            emb = summed / div
            emb = emb.cpu().numpy()  # (n_cols, emb_dim)
        self.emb_col_ = {col_names[i] : emb[i] for i in range(emb.shape[0])}
        self.emb_dim_ = emb.shape[1]

        # Fiiting the PowerTransformer for X values
        pt = PowerTransformer()
        pt.fit(X.values)
        self.power_transform = pt
        return self

    def get_feature_names_out(self, input_features=None):
        """
        On renvoie des noms de colonnes comme "colname_emb_i"
        """
        check_is_fitted(self, "emb_col_")
        if len(self.emb_col_.keys())*self.emb_dim_ >50: # Si trop grand, a été redimensionné
            return np.array([f"emb_num_{i}" for i in range(50)])
        out = []
        for col in self.col_names_:
            for i in range(self.emb_dim_):
                out.append(f"{col}_emb_{i}")
        return np.array(out)

    def transform(self, X):
        """
        X : DataFrame ou numpy 2D (n_samples, n_cols)
        Retour : numpy array de forme (n_samples, n_cols * emb_dim)
        """
        check_is_fitted(self, "emb_col_")
        # convertir X en numpy
        
        arr = self.power_transform.transform(X.values)

        n_samples, n_cols = arr.shape
        if n_cols != len(self.col_names_):
            raise ValueError(f"Nombre de colonnes de X ({n_cols}) ne correspond pas à nombre de colonnes vu en fit ({len(self.col_names_)})")

        emb_matrix = np.stack([self.emb_col_[col] for col in X.columns], axis=0)  
        X_emb = arr @ emb_matrix
        # → shape (n_samples, emb_dim)
        X_emb = X_emb / X.shape[1]
        
        if X_emb.shape[1] > 50 : # Ramener le nb de features à 50 au max
            pca = PCA(n_components=50, random_state=42)
            X_emb = pca.fit_transform(X_emb)

        return X_emb
        

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        X_emb = self.transform(X)
        return X_emb


class CarteEncodingFastText(BaseEstimator):
    '''
    Version FastText : encode les noms de colonnes avec les embeddings FastText.
    '''
    def __init__(self, fasttext_model_name="fasttext-wiki-news-subwords-300"):
        # Charge un modèle FastText pré-entraîné via gensim
        self._model = api.load(fasttext_model_name)

    def fit(self, X, y=None):
        col_names = list(X.columns)
        self.col_names_ = col_names
        
        emb_list = []
        for col in col_names:
            words = col.replace("_", " ").split()
            # Moyenne des embeddings des mots présents dans le vocabulaire
            vecs = [self._model[w] for w in words if w in self._model.key_to_index]
            if len(vecs) == 0:
                # Si aucun mot connu, on met un vecteur nul
                vecs = [np.zeros(self._model.vector_size)]
            emb = np.mean(vecs, axis=0)
            emb_list.append(emb)
        
        emb = np.stack(emb_list)
        self.emb_col_ = {col_names[i]: emb[i] for i in range(emb.shape[0])}
        self.emb_dim_ = emb.shape[1]

        # Fit du PowerTransformer
        pt = PowerTransformer()
        pt.fit(X.values)
        self.power_transform = pt

        return self

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "emb_col_")
        if len(self.emb_col_.keys()) * self.emb_dim_ > 50:
            return np.array([f"emb_num_{i}" for i in range(50)])
        out = []
        for col in self.col_names_:
            for i in range(self.emb_dim_):
                out.append(f"{col}_emb_{i}")
        return np.array(out)

    def transform(self, X):
        check_is_fitted(self, "emb_col_")
        
        arr = self.power_transform.transform(X.values)
        n_samples, n_cols = arr.shape
        
        if n_cols != len(self.col_names_):
            raise ValueError(
                f"Nombre de colonnes de X ({n_cols}) ne correspond pas à fit ({len(self.col_names_)})"
            )

        emb_matrix = np.stack([self.emb_col_[col] for col in X.columns], axis=0)
        X_emb = arr @ emb_matrix
        X_emb = X_emb / X.shape[1]
        
        if X_emb.shape[1] > 50:
            pca = PCA(n_components=50, random_state=42)
            X_emb = pca.fit_transform(X_emb)

        return X_emb

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)


class LLMEncoding(BaseEstimator):
    def __init__(self, model_name="intfloat/e5-small-v2", device=None):
        self.model_name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
    
    def fit(self, X, y=None):
        self.shape_ = X.shape
        return self

    def transform(self, X):
        """
        Encode each cell as an embedding of the form:
        "the {column_name} is {value}"
        Returns a numpy array of shape (n_samples, n_features * embedding_dim)
        """
        check_is_fitted(self, "shape_")
        if not hasattr(X, "iterrows"):
            raise ValueError("X must be a pandas DataFrame")

        n_rows, n_cols = self.shape_
        embeddings = []

        for _, row in X.iterrows():
            row_embeddings = []
            for col in X.columns:
                sentence = f"the {col} is {row[col]}"
                inputs = self._tokenizer(sentence, return_tensors="pt", truncation=True)
                with torch.no_grad():
                    outputs = self._model(**inputs)
                    # moyenne sur les tokens (pooled mean)
                    emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
                row_embeddings.append(emb)
            
            # concatène tous les embeddings de la ligne
            row_vector = np.concatenate(row_embeddings)
            embeddings.append(row_vector)
        X_emb = np.stack(embeddings)
        self.emb_shape = X_emb.shape
        print(self.emb_shape)
        return X_emb
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "shape_")
        return [f"emb_{i}" for i in range(self.emb_shape[1])]
        
    def fit_transform(self, X, y=None):
        self.fit(X,y)
        return self.transform(X)

'''
==========================
Categorical Embedders
==========================
'''

class CategoricalEmbedderCARTE(BaseEstimator):
    """
    Neuralk-style Categorical Feature Embedder:
    For each categorical value, we compute an embedding of the form emb("{column} {category}").
    Then, we aggregate all categorical embeddings per row and project them down to 30 dims via PCA.
    """

    def __init__(self, model_name="intfloat/e5-small-v2", n_components=30):
        self.model_name = model_name
        self.n_components = n_components
        self._device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).to(self._device).eval()

    def fit(self, X, y=None):
        """
        X : pandas DataFrame of categorical columns
        """
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X must be a pandas DataFrame")

        self.col_names_ = list(X.columns)
        categories = {}
        for col in self.col_names_:
            categories[col] = X[col].astype(str).unique().tolist()

        # Build all "{col} {category}" strings
        all_texts = [f"{col} {cat}" for col, cats in categories.items() for cat in cats]

        # Compute embeddings
        with torch.no_grad():
            enc = self._tokenizer(all_texts, padding=True, truncation=True, return_tensors="pt")
            enc = {k: v.to(self._device) for k, v in enc.items()}
            outputs = self._model(**enc)
            hidden = outputs.last_hidden_state
            attn_mask = enc["attention_mask"].unsqueeze(-1)
            summed = (hidden * attn_mask).sum(dim=1)
            div = attn_mask.sum(dim=1).clamp(min=1e-9)
            emb = (summed / div).cpu().numpy()

        # Map embeddings to each (col, category)
        i = 0
        self.emb_map_ = {}
        for col in self.col_names_:
            self.emb_map_[col] = {}
            for cat in categories[col]:
                self.emb_map_[col][cat] = emb[i]
                i += 1

        # Determine embedding dimension
        self.emb_dim_ = emb.shape[1]

        # Build the per-row concatenated categorical embedding matrix
        row_embs = self._make_row_embeddings(X)

        # Fit PCA on the row-wise embeddings
        self.pca_ = PCA(n_components=self.n_components, random_state=42)
        self.pca_.fit(row_embs)

        return self

    def _make_row_embeddings(self, X):
        """
        Create per-row embeddings by concatenating embeddings for each categorical feature.
        """
        n_samples = X.shape[0]
        arrs = []
        for col in self.col_names_:
            col_embs = np.array([
                self.emb_map_[col].get(str(val), np.zeros(self.emb_dim_))
                for val in X[col]
            ])
            arrs.append(col_embs)
        return np.concatenate(arrs, axis=1)

    def transform(self, X):
        check_is_fitted(self, ["emb_map_", "pca_"])
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X must be a pandas DataFrame")

        X = X.copy()
        row_embs = self._make_row_embeddings(X)
        X_pca = self.pca_.transform(row_embs)
        return X_pca

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "pca_")
        return np.array([f"cat_emb_{i}" for i in range(self.n_components)])

class CategoricalEmbedderCARTEFast(BaseEstimator):
    """
    Encode categorical columns by embedding each category value as FastText("{column} + {category}")
    and then applying a PCA to reduce the overall dimensionality to 30.
    """

    def __init__(self, fasttext_model_name="fasttext-wiki-news-subwords-300", n_components=30):
        self.fasttext_model_name = fasttext_model_name
        self.n_components = n_components

    def fit(self, X, y=None):
        # Load FastText model
        self._model = api.load(self.fasttext_model_name)
        self.col_names_ = list(X.columns)

        # Build embeddings for each (column, category)
        self.embeddings_ = {}
        emb_list = []
        for col in self.col_names_:
            categories = X[col].astype(str).unique()
            for cat in categories:
                phrase = f"{col} {cat}"
                words = phrase.split()
                vecs = [self._model[w] for w in words if w in self._model.key_to_index]
                if len(vecs) == 0:
                    vecs = [np.zeros(self._model.vector_size)]
                emb = np.mean(vecs, axis=0)
                self.embeddings_[(col, cat)] = emb
            emb_list.append(np.stack([self.embeddings_[(col, cat)] for cat in categories]))

        # Store embedding dimension
        self.emb_dim_ = self._model.vector_size


        return self

    def transform(self, X):
        check_is_fitted(self, "embeddings_")

        X = X.astype(str)
        n_samples = X.shape[0]
        emb_dim = self.emb_dim_
        cat_embs = np.zeros((n_samples, len(self.col_names_) * emb_dim))

        # Encode each categorical value
        for i, col in enumerate(self.col_names_):
            for j, val in enumerate(X[col]):
                emb = self.embeddings_.get((col, val))
                if emb is None:
                    # Unknown category -> zero vector
                    emb = np.zeros(emb_dim)
                cat_embs[j, i * emb_dim : (i + 1) * emb_dim] = emb

        # Reduce dimensionality to n_components
        self.pca_ = PCA(n_components=self.n_components, random_state=42)
        self.pca_.fit(cat_embs)
        X_cat_pca = self.pca_.transform(cat_embs)

        return X_cat_pca

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
    
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "emb_dim_")
        return [f"emb_{i}" for i in range(self.n_components)]


class FrequentCenterEncoder(BaseEstimator):
    def __init__(self, center_proportion=0.3):
        self.center_proportion = center_proportion

    def fit(self, X, y=None):
        X = self._to_numpy(X)
        self.encodings_ = []

        for i in range(X.shape[1]):
            col = pd.Series(X[:, i])
            counts = col.value_counts()
            sorted_vals = counts.index.tolist()
            n = len(sorted_vals)

            if n == 1:
                self.encodings_.append({sorted_vals[0]: 0.5})
                continue

            n_center = max(1, int(n * self.center_proportion))

            center_pos = (
                [0.5]
                if n_center == 1
                else list(np.linspace(0.4, 0.6, n_center))
            )

            n_outer = n - n_center
            half = n_outer // 2
            left_pos = list(np.linspace(0, 0.35, half + 1)[:-1]) if half > 0 else []
            right_pos = list(np.linspace(0.65, 1.0, n_outer - half + 1)[1:])
            positions = left_pos + center_pos + right_pos

            self.encodings_.append(dict(zip(sorted_vals, positions)))

        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "encodings_")
        X = self._to_numpy(X)

        X_out = np.zeros_like(X, dtype=float)
        for i, mapping in enumerate(self.encodings_):
            default = 0.5
            X_out[:, i] = [mapping.get(v, default) for v in X[:, i]]

        return X_out

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"x{i}" for i in range(self.n_features_in_)])
        return np.asarray(input_features)

    @staticmethod
    def _to_numpy(X):
        if isinstance(X, pd.DataFrame):
            return X.values
        return X
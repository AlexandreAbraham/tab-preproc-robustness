import pandas as pd
import numpy as np

from .vectorizer import TfidfVectorizer, TextVectorizer, FastTextVectorizer, TableVectorizer, IdentityVectorizer, TabPfnVectorizer
from sklearn.pipeline import Pipeline

from neuralk_foundry_ce.feature_engineering.vectorizer.base import BaseVectorizer
from neuralk_foundry_ce.workflow import Field

class TextPreprocessor(BaseVectorizer):
    """
    Preprocessing step for tabular data with safe handling of datetimes and free-text.

    Applies configurable transformations to textual features.

    Inputs
    ------
    X : pd.DataFrame
        Raw input features.
    y : array-like
        Target values (used for supervised encoders like target encoding).

    Outputs
    -------
    X : pd.DataFrame
        Fully transformed DataFrame with flat column names and original passthrough columns.
    """
    name = "my-textual-preprocessing"

    inputs = [
        Field('X', 'Input features of the dataset'),
        Field('text_features', 'Names of the textual feature columns'),
    ]
    outputs = [
        Field('X', 'Preprocessed input features'),
    ]
    params = [
        Field('text_vectorizer', 'Encoding method for textual features', default='tfidf'),
    ]

    def _build_pipeline(self, X, text_feats):
        # Numerical pipeline
        text_pipeline = []

        if self.text_vectorizer == "tfidf":
            text_pipeline.append(("vectorizer", TfidfVectorizer()))
        elif self.text_vectorizer == "tablevec":
            text_pipeline.append(("vectorizer", TableVectorizer()))
        elif self.text_vectorizer == "textencoder":
            text_pipeline.append(("vectorizer", TextVectorizer()))
        elif self.text_vectorizer == "fasttext":
            text_pipeline.append(("vectorizer", FastTextVectorizer()))
        elif self.text_vectorizer == "none":
            pass
        else:
            raise ValueError(f"Unsupported text vectorizer : {self.text_vectorizer}")

        self.feature_structure = {"text": text_feats}
        pipeline = Pipeline(text_pipeline)
        pipeline.fit(X[text_feats])
        return pipeline


    def _execute(self, inputs: dict):
        X = inputs['X']

        text_columns = inputs['text_features']

        non_text_columns = [col for col in X.columns if col not in text_columns]
        df_parts = []

        # Transform text columns
        for col in text_columns:
            X[col] = X[col].fillna("")
            pipeline = self._build_pipeline(X, col)
            X_text = pipeline.transform(X[col])
            col_out = [f"{col}_{x}" for x in pipeline.get_feature_names_out()]
            X_text = pd.DataFrame(X_text, columns=col_out, index=X.index)
            X_text = X_text.astype(np.float64)
            df_parts.append(X_text)

        # Append non-text columns as-is
        df_parts.append(X[non_text_columns].reset_index(drop=True))
        X = pd.concat(df_parts, axis=1)
    
        self.output("X", X)
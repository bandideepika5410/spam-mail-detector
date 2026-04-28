"""
Feature Engineering Module for Spam Mail Detector
Combines TF-IDF / Bag-of-Words text features with handcrafted meta-features.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import joblib
import os

from src.preprocessor import TextPreprocessor


class FeatureEngineer:
    """
    Builds a combined feature matrix from:
    - TF-IDF or Bag-of-Words text features
    - Handcrafted meta-features (URL presence, uppercase ratio, etc.)
    """

    def __init__(
        self,
        vectorizer_type: str = "tfidf",   # "tfidf" or "bow"
        max_features: int = 5000,
        ngram_range: tuple = (1, 2),
        use_meta_features: bool = True,
    ):
        self.vectorizer_type = vectorizer_type
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.use_meta_features = use_meta_features

        self.preprocessor = TextPreprocessor()

        if vectorizer_type == "tfidf":
            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                sublinear_tf=True,        # log normalization
                min_df=2,
                strip_accents="unicode",
            )
        else:
            self.vectorizer = CountVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=2,
                strip_accents="unicode",
            )

        self.scaler = StandardScaler()
        self._is_fitted = False

    def _get_meta_matrix(self, texts) -> np.ndarray:
        """Build the meta-feature matrix from raw texts."""
        records = [self.preprocessor.extract_meta_features(t) for t in texts]
        return pd.DataFrame(records).values.astype(np.float32)

    def fit_transform(self, texts, raw_texts=None):
        """
        Fit on texts and return the combined feature matrix.

        Parameters
        ----------
        texts : list of str
            Pre-cleaned texts (output of TextPreprocessor).
        raw_texts : list of str, optional
            Original (uncleaned) texts, used for meta-feature extraction.
            If None, `texts` is used for both.
        """
        if raw_texts is None:
            raw_texts = texts

        text_features = self.vectorizer.fit_transform(texts)   # sparse matrix

        if self.use_meta_features:
            meta = self._get_meta_matrix(raw_texts)
            meta_scaled = self.scaler.fit_transform(meta)
            meta_sparse = csr_matrix(meta_scaled)
            combined = hstack([text_features, meta_sparse])
        else:
            combined = text_features

        self._is_fitted = True
        print(f"Feature matrix shape: {combined.shape}")
        print(f"  └─ Text features : {text_features.shape[1]}")
        if self.use_meta_features:
            print(f"  └─ Meta features : {meta.shape[1]}")
        return combined

    def transform(self, texts, raw_texts=None):
        """Transform new texts using the fitted vectorizer/scaler."""
        if not self._is_fitted:
            raise RuntimeError("Call fit_transform() before transform().")
        if raw_texts is None:
            raw_texts = texts

        text_features = self.vectorizer.transform(texts)

        if self.use_meta_features:
            meta = self._get_meta_matrix(raw_texts)
            meta_scaled = self.scaler.transform(meta)
            meta_sparse = csr_matrix(meta_scaled)
            return hstack([text_features, meta_sparse])

        return text_features

    def get_feature_names(self):
        """Return all feature names (text + meta)."""
        text_names = list(self.vectorizer.get_feature_names_out())
        if self.use_meta_features:
            meta_names = list(self.preprocessor.extract_meta_features("").keys())
            return text_names + meta_names
        return text_names

    def save(self, path: str):
        """Persist the fitted feature engineer."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        print(f"FeatureEngineer saved to {path}")

    @classmethod
    def load(cls, path: str):
        """Load a previously saved feature engineer."""
        obj = joblib.load(path)
        print(f"FeatureEngineer loaded from {path}")
        return obj

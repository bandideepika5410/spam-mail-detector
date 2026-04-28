"""
Unit Tests for Spam Mail Detector
Run with: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import numpy as np
import pandas as pd
from src.preprocessor import TextPreprocessor
from src.features import FeatureEngineer


# ── TextPreprocessor tests ─────────────────────────────────────────────────────

class TestTextPreprocessor:

    def setup_method(self):
        self.preprocessor = TextPreprocessor()

    def test_lowercase(self):
        result = self.preprocessor.clean_text("HELLO WORLD")
        assert result == result.lower()

    def test_url_replacement(self):
        text = "Visit http://example.com for details"
        result = self.preprocessor.clean_text(text)
        assert "url" in result
        assert "http" not in result

    def test_phone_replacement(self):
        text = "Call us at 08001234567 now"
        result = self.preprocessor.clean_text(text)
        assert "phonenumber" in result

    def test_currency_replacement(self):
        text = "Win $1000 today!"
        result = self.preprocessor.clean_text(text)
        assert "moneysymbol" in result

    def test_punctuation_removed(self):
        text = "Hello, world! How are you?"
        result = self.preprocessor.clean_text(text)
        assert "," not in result
        assert "!" not in result

    def test_stopwords_removed(self):
        text = "I am going to the store"
        result = self.preprocessor.clean_text(text)
        assert " i " not in f" {result} "
        assert " the " not in f" {result} "

    def test_empty_string(self):
        result = self.preprocessor.clean_text("")
        assert result == ""

    def test_none_input(self):
        result = self.preprocessor.clean_text(None)
        assert result == ""

    def test_meta_features_keys(self):
        meta = self.preprocessor.extract_meta_features("Test message")
        expected_keys = [
            "char_count", "word_count", "uppercase_ratio", "digit_ratio",
            "exclamation_count", "question_count", "has_url", "has_phone",
            "has_currency", "has_free", "has_winner", "has_urgent",
            "has_claim", "has_guaranteed", "has_offer"
        ]
        for key in expected_keys:
            assert key in meta, f"Missing meta feature: {key}"

    def test_spam_meta_features(self):
        spam = "WINNER!! FREE prize at http://spam.com Call 08001234567"
        meta = self.preprocessor.extract_meta_features(spam)
        assert meta["has_url"] == 1
        assert meta["has_phone"] == 1
        assert meta["has_free"] == 1
        assert meta["has_winner"] == 1
        assert meta["exclamation_count"] >= 2

    def test_ham_meta_features(self):
        ham = "Are you free for dinner tonight?"
        meta = self.preprocessor.extract_meta_features(ham)
        assert meta["has_url"] == 0
        assert meta["has_phone"] == 0

    def test_transform_list(self):
        texts = ["Hello world", "Spam message here"]
        result = self.preprocessor.transform(texts)
        assert isinstance(result, list)
        assert len(result) == 2


# ── FeatureEngineer tests ──────────────────────────────────────────────────────

class TestFeatureEngineer:

    def setup_method(self):
        self.fe = FeatureEngineer(max_features=100, use_meta_features=True)
        self.sample_texts = [
            "hello world free money winner claim",
            "going dinner tonight meet friends",
            "urgent call now win prize free gift",
            "please pick milk way home thanks",
            "congratulations selected lucky winner",
            "meeting tomorrow morning office okay",
        ]
        self.raw_texts = [
            "WINNER!! FREE money! Call NOW 08001234",
            "Going to dinner tonight, want to meet?",
            "URGENT: Call NOW to WIN FREE prize!!!",
            "Please pick up milk on the way home, thanks!",
            "Congratulations! You've been selected as lucky winner",
            "Meeting tomorrow morning at the office, is that okay?",
        ]

    def test_fit_transform_shape(self):
        X = self.fe.fit_transform(self.sample_texts, raw_texts=self.raw_texts)
        assert X.shape[0] == len(self.sample_texts)
        assert X.shape[1] > 0

    def test_transform_same_shape(self):
        self.fe.fit_transform(self.sample_texts, raw_texts=self.raw_texts)
        new_texts = ["free prize winner", "hello friend dinner"]
        new_raw = ["WIN FREE prize now!!!", "Hello friend, dinner tonight?"]
        X_new = self.fe.transform(new_texts, raw_texts=new_raw)
        assert X_new.shape[1] == self.fe.transform(
            self.sample_texts, raw_texts=self.raw_texts
        ).shape[1]

    def test_transform_before_fit_raises(self):
        fe_new = FeatureEngineer(max_features=100)
        with pytest.raises(RuntimeError):
            fe_new.transform(["some text"])

    def test_feature_names_length(self):
        self.fe.fit_transform(self.sample_texts, raw_texts=self.raw_texts)
        names = self.fe.get_feature_names()
        X = self.fe.transform(self.sample_texts, raw_texts=self.raw_texts)
        assert len(names) == X.shape[1]

    def test_bow_vectorizer(self):
        fe_bow = FeatureEngineer(
            vectorizer_type="bow", max_features=100, use_meta_features=False
        )
        X = fe_bow.fit_transform(self.sample_texts)
        assert X.shape[0] == len(self.sample_texts)

    def test_no_meta_features(self):
        fe_no_meta = FeatureEngineer(max_features=100, use_meta_features=False)
        X = fe_no_meta.fit_transform(self.sample_texts)
        fe_meta = FeatureEngineer(max_features=100, use_meta_features=True)
        X_meta = fe_meta.fit_transform(self.sample_texts, raw_texts=self.raw_texts)
        # meta version should have more features
        assert X_meta.shape[1] > X.shape[1]


# ── Integration test ───────────────────────────────────────────────────────────

class TestEndToEnd:

    def test_spam_ham_separable(self):
        """Models should be able to separate obvious spam from ham."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import LabelEncoder

        preprocessor = TextPreprocessor()
        fe = FeatureEngineer(max_features=500, use_meta_features=True)

        texts = [
            "WINNER!! FREE gift card $500. Call 08001234567 NOW!!!",
            "Congratulations! Click http://spam.com WIN FREE prize",
            "URGENT: Claim your reward at suspicious-site.com",
            "FREE money! Text YES to 80808 to claim NOW!!!",
            "Hey, are you free for dinner tonight?",
            "Meeting at 3pm, is that okay with you?",
            "Don't forget to pick up the kids from school",
            "Happy birthday! Hope you have a great day",
        ]
        labels = [1, 1, 1, 1, 0, 0, 0, 0]

        cleaned = preprocessor.transform(texts)
        X = fe.fit_transform(cleaned, raw_texts=texts)

        clf = LogisticRegression(C=1.0, max_iter=200, random_state=42)
        clf.fit(X, labels)
        preds = clf.predict(X)

        # Should perfectly classify this simple training set
        accuracy = np.mean(preds == np.array(labels))
        assert accuracy >= 0.75, f"Expected >= 75% accuracy, got {accuracy:.2%}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""
Inference Module for Spam Mail Detector
Loads a trained model and makes predictions on new messages.
"""

import joblib
import os
import numpy as np
from src.preprocessor import TextPreprocessor
from src.features import FeatureEngineer


class SpamDetector:
    """
    High-level API for spam detection.
    Loads a trained pipeline and exposes predict() / predict_proba().
    """

    def __init__(self, model_path: str, feature_path: str):
        self.model = joblib.load(model_path)
        self.feature_engineer: FeatureEngineer = joblib.load(feature_path)
        self.preprocessor = TextPreprocessor()
        print(f"✅ SpamDetector loaded from:\n   model   → {model_path}\n   features→ {feature_path}")

    def predict(self, messages):
        """
        Predict spam (1) or ham (0) for a list of raw messages.

        Returns
        -------
        labels : list of str  ["spam" | "ham"]
        """
        if isinstance(messages, str):
            messages = [messages]

        cleaned = self.preprocessor.transform(messages)
        X = self.feature_engineer.transform(cleaned, raw_texts=messages)
        preds = self.model.predict(X)
        return ["spam" if p == 1 else "ham" for p in preds]

    def predict_proba(self, messages):
        """
        Return spam probability for each message.

        Returns
        -------
        probs : list of float (probability of being spam)
        """
        if isinstance(messages, str):
            messages = [messages]

        cleaned = self.preprocessor.transform(messages)
        X = self.feature_engineer.transform(cleaned, raw_texts=messages)

        try:
            probs = self.model.predict_proba(X)[:, 1]
        except AttributeError:
            # Fallback: decision function → sigmoid
            scores = self.model.decision_function(X)
            probs = 1 / (1 + np.exp(-scores))

        return probs.tolist()

    def analyze(self, message: str) -> dict:
        """
        Full analysis of a single message.

        Returns
        -------
        dict with keys: label, spam_probability, meta_features
        """
        label = self.predict([message])[0]
        prob  = self.predict_proba([message])[0]
        meta  = self.preprocessor.extract_meta_features(message)
        cleaned = self.preprocessor.clean_text(message)

        return {
            "label":            label,
            "spam_probability": round(prob, 4),
            "ham_probability":  round(1 - prob, 4),
            "confidence":       round(max(prob, 1 - prob) * 100, 1),
            "cleaned_text":     cleaned,
            "meta_features":    meta,
        }


if __name__ == "__main__":
    # Quick smoke-test (run after train_pipeline.py)
    MODEL_PATH   = "models/best_model.pkl"
    FEATURE_PATH = "models/feature_engineer.pkl"

    if not os.path.exists(MODEL_PATH):
        print("⚠️  Run train_pipeline.py first to generate the model.")
    else:
        detector = SpamDetector(MODEL_PATH, FEATURE_PATH)

        test_messages = [
            "Hey, are you free for dinner tonight?",
            "WINNER!! You have been selected to receive a $1000 gift card. Call NOW!",
            "Meeting postponed to 3pm, is that okay with you?",
            "Congratulations! Click here to claim your FREE prize: bit.ly/win-now",
            "I'll be home by 7, can you start cooking?",
            "URGENT: Your account is suspended. Verify at suspicious-site.com",
        ]

        print("\n" + "═" * 65)
        print("  SPAM DETECTOR — LIVE PREDICTIONS")
        print("═" * 65)

        for msg in test_messages:
            result = detector.analyze(msg)
            tag = "🔴 SPAM" if result["label"] == "spam" else "🟢 HAM "
            print(f"\n{tag} [{result['confidence']}% confidence]")
            print(f"  Message : {msg[:70]}{'...' if len(msg) > 70 else ''}")
            print(f"  Spam P  : {result['spam_probability']:.4f}")

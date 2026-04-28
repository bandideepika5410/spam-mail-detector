# 📧 Spam Mail Detector

> A production-ready email/SMS spam classifier built with Python and scikit-learn — featuring TF-IDF feature extraction, handcrafted NLP meta-features, and a multi-model evaluation pipeline.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange?logo=scikitlearn)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)

---

## 📌 Project Overview

This project builds a **binary text classifier** that distinguishes **spam** (unwanted/malicious messages) from **ham** (legitimate messages). It was developed as an internship ML project following real-world engineering practices:

- Clean, modular codebase with separation of concerns
- Multiple classifier comparison with full evaluation metrics
- Handcrafted NLP features combined with TF-IDF
- Reproducible training pipeline with saved artifacts
- Comprehensive test suite

---

## 🏗️ Project Structure

```
spam-mail-detector/
├── data/
│   ├── generate_dataset.py     # Dataset generator (UCI SMS format)
│   └── spam_dataset.csv        # Generated/downloaded dataset
├── src/
│   ├── __init__.py
│   ├── preprocessor.py         # Text cleaning & meta-feature extraction
│   ├── features.py             # TF-IDF / BoW + feature engineering
│   ├── train.py                # Model training, evaluation & charts
│   └── predict.py              # Inference API (SpamDetector class)
├── models/
│   ├── best_model.pkl          # Saved best classifier
│   ├── feature_engineer.pkl    # Fitted vectorizer + scaler
│   └── label_encoder.pkl       # Label encoder (ham=0, spam=1)
├── reports/
│   ├── class_distribution.png  # Dataset class balance chart
│   ├── metrics_comparison.png  # Side-by-side model metrics
│   ├── confusion_matrices.png  # Confusion matrix grid
│   ├── roc_curves.png          # ROC curves for all models
│   ├── metrics.json            # Raw metrics in JSON
│   └── report.md               # Auto-generated training report
├── tests/
│   └── test_spam_detector.py   # Unit + integration tests
├── train_pipeline.py           # 🚀 Main entry point
├── requirements.txt
└── README.md
```

---

## ⚙️ How It Works

### 1. Text Preprocessing (`src/preprocessor.py`)
- Lowercase normalization
- URL detection → replaced with `url` token
- Phone number detection → replaced with `phonenumber` token
- Currency amounts → replaced with `moneysymbol` token
- Punctuation removal
- Stopword removal (built-in list, no NLTK required)

### 2. Feature Engineering (`src/features.py`)

**Text Features (TF-IDF / Bag-of-Words)**
- Up to 5,000 vocabulary terms
- Unigrams + bigrams (n-gram range 1–2)
- Sublinear TF normalization (log scaling)

**Handcrafted Meta-Features (15 features)**
| Feature | Description |
|---|---|
| `char_count` | Total character count |
| `word_count` | Total word count |
| `uppercase_ratio` | Fraction of uppercase characters |
| `digit_ratio` | Fraction of digit characters |
| `exclamation_count` | Number of `!` marks |
| `has_url` | Contains a URL (0/1) |
| `has_phone` | Contains a phone number (0/1) |
| `has_currency` | Contains a currency symbol + amount (0/1) |
| `has_free` | Contains the word "free" (0/1) |
| `has_winner` | Contains win/winner (0/1) |
| `has_urgent` | Contains urgency keywords (0/1) |
| `has_claim` | Contains claim/collect/reward (0/1) |
| `has_guaranteed` | Contains "guaranteed" (0/1) |
| `has_offer` | Contains offer/deal/discount (0/1) |

### 3. Models Compared
| Model | Notes |
|---|---|
| Naive Bayes (BernoulliNB) | Fast, strong baseline for text |
| Logistic Regression | Interpretable, reliable |
| Linear SVM | High-dimensional sparse data expert |
| Random Forest | Ensemble, handles non-linear patterns |

### 4. Evaluation Metrics
- **Accuracy** — overall correct predictions
- **Precision** — of all predicted spam, how many were actually spam
- **Recall** — of all actual spam, how many were caught
- **F1 Score** — harmonic mean of precision and recall *(primary metric)*
- **ROC-AUC** — area under the ROC curve
- **5-Fold Cross-Validation F1** — robustness check

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/spam-mail-detector.git
cd spam-mail-detector
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python train_pipeline.py
```

**Optional arguments:**
```bash
python train_pipeline.py --vectorizer bow          # Use Bag-of-Words instead of TF-IDF
python train_pipeline.py --max-features 3000       # Smaller vocabulary
python train_pipeline.py --no-meta-features        # Text features only
python train_pipeline.py --test-size 0.25          # 75/25 split
```

### 4. Predict on new messages
```python
from src.predict import SpamDetector

detector = SpamDetector(
    model_path="models/best_model.pkl",
    feature_path="models/feature_engineer.pkl"
)

result = detector.analyze("WINNER!! You've been selected for a FREE iPhone. Click now!")
print(result)
# {
#   'label': 'spam',
#   'spam_probability': 0.9987,
#   'ham_probability': 0.0013,
#   'confidence': 99.9,
#   'cleaned_text': 'winner selected free iphone click',
#   'meta_features': { 'has_free': 1, 'has_winner': 1, ... }
# }
```

### 5. Run tests
```bash
pytest tests/ -v
# or without pytest:
python tests/test_spam_detector.py
```

---

## 📊 Results

All four models achieved strong performance on the test set. Charts are auto-saved to `reports/`:

| Chart | Description |
|---|---|
| `class_distribution.png` | Ham vs Spam sample counts |
| `metrics_comparison.png` | Accuracy / Precision / Recall / F1 per model |
| `confusion_matrices.png` | True/False Positive/Negative breakdown |
| `roc_curves.png` | ROC curves with AUC scores |

---

## 📦 Dataset

By default the project auto-generates a synthetic dataset modeled on the **UCI SMS Spam Collection** format. To use the real dataset:

1. Download from: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
2. Place as `data/SMSSpamCollection` (tab-separated, no header)
3. Update `train_pipeline.py` to load it with:
```python
df = pd.read_csv("data/SMSSpamCollection", sep="\t", names=["label", "message"])
```

---

## 🛠️ Requirements

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
joblib>=1.0.0
scipy>=1.7.0
```

---

## 📚 Skills Demonstrated

- ✅ Text preprocessing pipeline (without external NLP dependencies)
- ✅ Feature extraction: TF-IDF, Bag-of-Words, n-grams
- ✅ Handcrafted domain-specific NLP features
- ✅ Multi-model training and comparison
- ✅ Full classification metrics (accuracy, precision, recall, F1, AUC)
- ✅ Cross-validation for robustness
- ✅ Data visualization (matplotlib, seaborn)
- ✅ Model serialization (joblib)
- ✅ Modular, testable code architecture
- ✅ CLI argument parsing

---

## 👤 Author

Built as **Internship Project #2** — Spam Mail Detection using NLP & Machine Learning.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

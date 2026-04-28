"""
Main Training Pipeline — Spam Mail Detector
============================================
Run this script to:
  1. Generate / load the dataset
  2. Preprocess text
  3. Engineer features (TF-IDF + meta)
  4. Train & evaluate multiple classifiers
  5. Save the best model
  6. Generate a performance report

Usage:
    python train_pipeline.py
    python train_pipeline.py --vectorizer bow
    python train_pipeline.py --no-meta-features
"""

import argparse
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

# ── Local imports ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from data.generate_dataset import generate_dataset
from src.preprocessor import TextPreprocessor
from src.features import FeatureEngineer
from src.train import train_all_models


# ── Color palette (re-used for report chart) ───────────────────────────────────
PALETTE = {
    "bg": "#0D1117", "surface": "#161B22", "border": "#30363D",
    "accent": "#58A6FF", "green": "#3FB950", "red": "#F85149",
    "yellow": "#D29922", "purple": "#BC8CFF",
    "text": "#E6EDF3", "muted": "#8B949E",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Spam Mail Detector — Training Pipeline")
    parser.add_argument("--vectorizer", choices=["tfidf", "bow"], default="tfidf",
                        help="Feature vectorizer type (default: tfidf)")
    parser.add_argument("--max-features", type=int, default=5000,
                        help="Maximum vocabulary size (default: 5000)")
    parser.add_argument("--no-meta-features", action="store_true",
                        help="Disable handcrafted meta-features")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Fraction of data for testing (default: 0.2)")
    return parser.parse_args()


def load_or_generate_data(path="data/spam_dataset.csv"):
    """Load dataset from disk or generate it."""
    if os.path.exists(path):
        print(f"📂 Loading dataset from {path}")
        return pd.read_csv(path)
    else:
        print("🔧 Generating synthetic dataset …")
        return generate_dataset(save_path=path)


def plot_class_distribution(df, out_dir="reports"):
    """Save a bar chart of ham vs spam counts."""
    counts = df["label"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])

    colors = [PALETTE["green"], PALETTE["red"]]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor=PALETTE["bg"], width=0.5)

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
                str(val), ha="center", fontsize=13, color=PALETTE["text"], fontweight="bold")

    ax.set_title("Class Distribution", fontsize=14, fontweight="bold", color=PALETTE["text"], pad=12)
    ax.set_ylabel("Count", color=PALETTE["text"])
    ax.tick_params(colors=PALETTE["muted"])
    ax.spines[:].set_color(PALETTE["border"])
    ax.grid(axis="y", alpha=0.3, color=PALETTE["border"])
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   📊 Saved: {path}")


def save_final_report(results, best_name, args, elapsed, out_dir="reports"):
    """Write a human-readable Markdown report."""
    best_metrics = results[best_name]["metrics"]
    lines = [
        "# Spam Mail Detector — Training Report",
        "",
        "## Configuration",
        f"- Vectorizer    : `{args.vectorizer.upper()}`",
        f"- Max features  : `{args.max_features}`",
        f"- Meta features : `{'Yes' if not args.no_meta_features else 'No'}`",
        f"- Test split    : `{args.test_size * 100:.0f}%`",
        f"- Training time : `{elapsed:.1f}s`",
        "",
        "## Best Model",
        f"**{best_name}**",
        "",
        "| Metric    | Score  |",
        "|-----------|--------|",
    ]
    for k in ["accuracy", "precision", "recall", "f1", "cv_f1_mean"]:
        lines.append(f"| {k.capitalize():<9} | {best_metrics[k]:.4f} |")

    lines += [
        "",
        "## All Models",
        "",
        "| Model | Accuracy | Precision | Recall | F1 |",
        "|-------|----------|-----------|--------|----|",
    ]
    for name, res in results.items():
        m = res["metrics"]
        lines.append(
            f"| {name} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
        )

    lines += [
        "",
        "## Charts",
        "- `class_distribution.png`",
        "- `metrics_comparison.png`",
        "- `confusion_matrices.png`",
        "- `roc_curves.png`",
        "",
        "## Saved Artifacts",
        "- `models/best_model.pkl` — trained classifier",
        "- `models/feature_engineer.pkl` — fitted vectorizer + scaler",
        "- `reports/metrics.json` — raw metrics JSON",
    ]

    path = os.path.join(out_dir, "report.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"   📝 Saved: {path}")


def main():
    args = parse_args()
    start = time.time()

    print("\n" + "═" * 60)
    print("  SPAM MAIL DETECTOR — TRAINING PIPELINE")
    print("═" * 60)

    # ── 1. Load data ───────────────────────────────────────────────────────────
    df = load_or_generate_data()
    print(f"\n📊 Dataset: {len(df)} samples")
    print(df["label"].value_counts().to_string())
    plot_class_distribution(df)

    # ── 2. Encode labels ───────────────────────────────────────────────────────
    le = LabelEncoder()                      # ham=0, spam=1
    y = le.fit_transform(df["label"])
    joblib.dump(le, "models/label_encoder.pkl")

    # ── 3. Preprocess text ─────────────────────────────────────────────────────
    print("\n🔤 Preprocessing text …")
    preprocessor = TextPreprocessor()
    os.makedirs("models", exist_ok=True)

    cleaned_texts = preprocessor.fit_transform(df["message"].tolist())
    raw_texts     = df["message"].tolist()

    # ── 4. Train/test split ────────────────────────────────────────────────────
    (X_clean_train, X_clean_test,
     X_raw_train,   X_raw_test,
     y_train,       y_test) = train_test_split(
        cleaned_texts, raw_texts, y,
        test_size=args.test_size, random_state=42, stratify=y
    )
    print(f"   Train : {len(y_train)} | Test : {len(y_test)}")
    print(f"   Train spam ratio : {y_train.mean():.2%}")
    print(f"   Test  spam ratio : {y_test.mean():.2%}")

    # ── 5. Feature engineering ─────────────────────────────────────────────────
    print(f"\n⚙️  Building features ({args.vectorizer.upper()}) …")
    fe = FeatureEngineer(
        vectorizer_type=args.vectorizer,
        max_features=args.max_features,
        ngram_range=(1, 2),
        use_meta_features=not args.no_meta_features,
    )
    X_train = fe.fit_transform(X_clean_train, raw_texts=X_raw_train)
    X_test  = fe.transform(X_clean_test, raw_texts=X_raw_test)
    joblib.dump(fe, "models/feature_engineer.pkl")

    # ── 6. Train & evaluate all models ─────────────────────────────────────────
    results, best_name = train_all_models(
        X_train, y_train, X_test, y_test, reports_dir="reports"
    )

    # ── 7. Save best model ─────────────────────────────────────────────────────
    best_model = results[best_name]["model"]
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"\n💾 Best model saved → models/best_model.pkl")

    # ── 8. Final report ────────────────────────────────────────────────────────
    elapsed = time.time() - start
    save_final_report(results, best_name, args, elapsed)

    print(f"\n✅ Pipeline complete in {elapsed:.1f}s")
    print("   Run `python src/predict.py` to test predictions.\n")


if __name__ == "__main__":
    main()

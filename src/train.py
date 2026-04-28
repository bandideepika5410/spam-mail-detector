"""
Model Training Module for Spam Mail Detector
Trains, evaluates, and saves multiple classifiers with full metrics.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.preprocessing import MaxAbsScaler, Normalizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve
)
from sklearn.calibration import CalibratedClassifierCV
import joblib
import os
import json
import warnings
warnings.filterwarnings("ignore")


# ── Color palette ──────────────────────────────────────────────────────────────
PALETTE = {
    "bg":      "#0D1117",
    "surface": "#161B22",
    "border":  "#30363D",
    "accent":  "#58A6FF",
    "green":   "#3FB950",
    "red":     "#F85149",
    "yellow":  "#D29922",
    "purple":  "#BC8CFF",
    "text":    "#E6EDF3",
    "muted":   "#8B949E",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["surface"],
    "axes.edgecolor":    PALETTE["border"],
    "axes.labelcolor":   PALETTE["text"],
    "axes.titlecolor":   PALETTE["text"],
    "xtick.color":       PALETTE["muted"],
    "ytick.color":       PALETTE["muted"],
    "text.color":        PALETTE["text"],
    "grid.color":        PALETTE["border"],
    "grid.alpha":        0.5,
    "legend.facecolor":  PALETTE["surface"],
    "legend.edgecolor":  PALETTE["border"],
    "font.family":       "monospace",
})
# ───────────────────────────────────────────────────────────────────────────────


def get_models():
    """Return a dict of model name → sklearn estimator."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MaxAbsScaler
    return {
        "Naive Bayes": __import__("sklearn.naive_bayes", fromlist=["BernoulliNB"]).BernoulliNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs", random_state=42
        ),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(C=0.5, max_iter=2000, random_state=42)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=20, random_state=42, n_jobs=-1
        ),
    }


def evaluate_model(model, X_train, y_train, X_test, y_test, label_map=None):
    """Train and fully evaluate a single model."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Probability scores for ROC/PR curves (if supported)
    try:
        y_prob = model.predict_proba(X_test)[:, 1]
    except AttributeError:
        y_prob = None

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1),
        "recall":    recall_score(y_test, y_pred, pos_label=1),
        "f1":        f1_score(y_test, y_pred, pos_label=1),
    }

    # 5-fold cross-validation F1
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
    metrics["cv_f1_mean"] = cv_scores.mean()
    metrics["cv_f1_std"]  = cv_scores.std()

    return model, y_pred, y_prob, metrics


def train_all_models(X_train, y_train, X_test, y_test, reports_dir="reports"):
    """
    Train all models, collect metrics, save charts, and return results.

    Returns
    -------
    results : dict  {model_name: {"model", "metrics", "y_pred", "y_prob"}}
    best_name : str
    """
    os.makedirs(reports_dir, exist_ok=True)
    models = get_models()
    results = {}

    print("\n" + "═" * 60)
    print("  MODEL TRAINING & EVALUATION")
    print("═" * 60)

    for name, clf in models.items():
        print(f"\n▶  {name}")
        clf, y_pred, y_prob, metrics = evaluate_model(
            clf, X_train, y_train, X_test, y_test
        )
        results[name] = {
            "model": clf,
            "metrics": metrics,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }
        print(f"   Accuracy : {metrics['accuracy']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall   : {metrics['recall']:.4f}")
        print(f"   F1 Score : {metrics['f1']:.4f}")
        print(f"   CV F1    : {metrics['cv_f1_mean']:.4f} ± {metrics['cv_f1_std']:.4f}")

    # ── Pick best model by F1 ──────────────────────────────────────────────────
    best_name = max(results, key=lambda n: results[n]["metrics"]["f1"])
    print(f"\n✅  Best model: {best_name}  (F1 = {results[best_name]['metrics']['f1']:.4f})")

    # ── Save all charts ────────────────────────────────────────────────────────
    _plot_metrics_comparison(results, reports_dir)
    _plot_confusion_matrices(results, y_test, reports_dir)
    _plot_roc_curves(results, y_test, reports_dir)
    _save_metrics_json(results, reports_dir)

    return results, best_name


# ── Plotting helpers ───────────────────────────────────────────────────────────

def _plot_metrics_comparison(results, out_dir):
    names   = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    colors  = [PALETTE["accent"], PALETTE["green"], PALETTE["yellow"], PALETTE["purple"]]

    x      = np.arange(len(names))
    width  = 0.2
    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor(PALETTE["bg"])

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[n]["metrics"][metric] for n in names]
        bars = ax.bar(x + i * width, vals, width, label=metric.capitalize(),
                      color=color, alpha=0.85, edgecolor=PALETTE["bg"])
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8,
                    color=PALETTE["text"])

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Performance Comparison", fontsize=14, pad=15, fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, "metrics_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   📊 Saved: {path}")


def _plot_confusion_matrices(results, y_test, out_dir):
    names = list(results.keys())
    n     = len(names)
    cols  = 2
    rows  = (n + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 5))
    axes = axes.flatten()

    for i, name in enumerate(names):
        cm = confusion_matrix(y_test, results[name]["y_pred"])
        ax = axes[i]
        sns.heatmap(
            cm, annot=True, fmt="d", ax=ax, cmap="Blues",
            linewidths=0.5, linecolor=PALETTE["border"],
            annot_kws={"size": 14, "weight": "bold", "color": "white"},
            cbar=False,
        )
        ax.set_title(name, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)
        ax.set_xticklabels(["Ham", "Spam"], fontsize=9)
        ax.set_yticklabels(["Ham", "Spam"], fontsize=9, rotation=0)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Confusion Matrices", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(out_dir, "confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   📊 Saved: {path}")


def _plot_roc_curves(results, y_test, out_dir):
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = [PALETTE["accent"], PALETTE["green"], PALETTE["yellow"], PALETTE["purple"]]

    for (name, result), color in zip(results.items(), colors):
        if result["y_prob"] is not None:
            fpr, tpr, _ = roc_curve(y_test, result["y_prob"])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f"{name} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], color=PALETTE["muted"], lw=1, linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    plt.tight_layout()
    path = os.path.join(out_dir, "roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   📊 Saved: {path}")


def _save_metrics_json(results, out_dir):
    output = {}
    for name, result in results.items():
        output[name] = {k: round(v, 6) for k, v in result["metrics"].items()}
    path = os.path.join(out_dir, "metrics.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"   💾 Saved: {path}")

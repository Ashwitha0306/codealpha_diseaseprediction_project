"""
train_model.py
==============
Trains Logistic Regression, Random Forest, SVM, and Gradient Boosting
on all three disease datasets.  Saves models + scalers as .pkl files.
Run once: python train_model.py
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
import warnings
warnings.filterwarnings("ignore")

from preprocess_data import load_heart_disease, load_diabetes, load_breast_cancer_data

# ── output dirs ─────────────────────────────
MODEL_DIR = "models"
PLOT_DIR  = "plots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

# ── model definitions ────────────────────────
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM":                 SVC(probability=True, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

DATASET_LOADERS = {
    "heart":   load_heart_disease,
    "diabetes":load_diabetes,
    "cancer":  load_breast_cancer_data,
}

DISEASE_LABELS = {
    "heart":   ["No Disease", "Heart Disease"],
    "diabetes":["No Diabetes", "Diabetes"],
    "cancer":  ["Malignant",   "Benign"],
}


# ─────────────────────────────────────────────
def evaluate(model, X_test, y_test):
    """Return dict of all evaluation metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy":  round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "roc_auc":   round(roc_auc_score(y_test, y_prob) * 100, 2),
        "y_pred":    y_pred,
        "y_prob":    y_prob,
        "report":    classification_report(y_test, y_pred, zero_division=0),
        "cm":        confusion_matrix(y_test, y_pred),
    }


# ─────────────────────────────────────────────
def plot_confusion_matrix(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual",    fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_roc_curves(results, y_test, title, path):
    """Plot ROC curves for all models on one axes."""
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = ["#4361ee", "#f72585", "#4cc9f0", "#7209b7"]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random (AUC = 0.50)")
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name} ({res['roc_auc']:.1f}%)")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_accuracy_comparison(results, title, path):
    names = list(results.keys())
    accs  = [r["accuracy"] for r in results.values()]
    colors = ["#4361ee", "#f72585", "#4cc9f0", "#7209b7"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, accs, color=colors, width=0.5, edgecolor="white", linewidth=1.2)
    ax.set_ylim(60, 100)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{acc}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# ─────────────────────────────────────────────
def train_dataset(key, loader):
    print(f"\n{'='*50}")
    print(f"  Training on: {key.upper()} dataset")
    print(f"{'='*50}")

    X_train, X_test, y_train, y_test, scaler, features, df = loader()
    print(f"  Samples: {len(df)} | Features: {len(features)}")

    results = {}
    best_acc   = 0
    best_name  = None
    best_model = None

    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        res = evaluate(model, X_test, y_test)
        results[name] = res
        print(f"  {name:22s}  Acc={res['accuracy']}%  F1={res['f1']}%  AUC={res['roc_auc']}%")

        # confusion matrix per model
        cm_path = os.path.join(PLOT_DIR, f"{key}_{name.replace(' ','_')}_cm.png")
        plot_confusion_matrix(
            res["cm"], DISEASE_LABELS[key],
            f"{name} — {key.title()} Confusion Matrix", cm_path
        )

        if res["accuracy"] > best_acc:
            best_acc   = res["accuracy"]
            best_name  = name
            best_model = model

    print(f"\n  ✔ Best model: {best_name} ({best_acc}%)")

    # ROC + accuracy bar charts
    plot_roc_curves(results, y_test,
                    f"ROC Curves — {key.title()}",
                    os.path.join(PLOT_DIR, f"{key}_roc.png"))
    plot_accuracy_comparison(results,
                    f"Model Comparison — {key.title()}",
                    os.path.join(PLOT_DIR, f"{key}_accuracy.png"))

    # Save best model + scaler + meta
    bundle = {
        "model":    best_model,
        "scaler":   scaler,
        "features": features,
        "name":     best_name,
        "accuracy": best_acc,
        "results":  {k: {m: v for m, v in r.items()
                         if m not in ("y_pred","y_prob","cm","report")}
                     for k, r in results.items()},
    }
    pkl_path = os.path.join(MODEL_DIR, f"{key}_bundle.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"  Saved → {pkl_path}")

    return results, df, y_test


# ─────────────────────────────────────────────
def make_eda_plots(key, df):
    """Generate EDA visualizations saved to PLOT_DIR."""
    target_col = "target" if "target" in df.columns else "Outcome"
    num_df = df.select_dtypes(include=[np.number])

    # 1. Correlation heatmap
    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
    sns.heatmap(num_df.corr(), mask=mask, cmap="coolwarm",
                annot=False, linewidths=0.4, ax=ax)
    ax.set_title(f"Feature Correlation — {key.title()}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"{key}_corr.png"), dpi=110)
    plt.close()

    # 2. Target distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[target_col].value_counts()
    labels = DISEASE_LABELS[key]
    colors = ["#4cc9f0", "#f72585"]
    ax.bar([labels[i] for i in counts.index], counts.values, color=colors[:len(counts)])
    ax.set_title(f"Disease Distribution — {key.title()}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"{key}_dist.png"), dpi=110)
    plt.close()

    # 3. Age distribution (if exists)
    age_col = "age" if "age" in df.columns else ("Age" if "Age" in df.columns else None)
    if age_col:
        fig, ax = plt.subplots(figsize=(6, 4))
        for val, color, label in zip([0, 1], ["#4cc9f0", "#f72585"], labels):
            subset = df[df[target_col] == val][age_col]
            ax.hist(subset, bins=20, alpha=0.7, color=color, label=label, edgecolor="white")
        ax.set_title(f"Age Distribution by Outcome — {key.title()}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Age"); ax.set_ylabel("Count"); ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, f"{key}_age.png"), dpi=110)
        plt.close()


# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🩺  Disease Prediction Model Trainer")
    print("="*50)

    for key, loader in DATASET_LOADERS.items():
        results, df, y_test = train_dataset(key, loader)
        make_eda_plots(key, df)

    print("\n✅  All models trained and saved successfully!")
    print(f"   Models → {MODEL_DIR}/")
    print(f"   Plots  → {PLOT_DIR}/")

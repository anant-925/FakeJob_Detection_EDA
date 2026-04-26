"""
model_evaluation.py
--------------------
Comprehensive evaluation utilities for the fake-job detection model.

Covers
------
- Classification report (precision, recall, F1)
- Confusion matrix
- ROC-AUC and PR-AUC curves
- SHAP feature importance
- Business-level interpretation helpers
"""

import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def evaluate_model(model, X_test, y_test, threshold: float = 0.5) -> dict:
    """
    Compute a full set of evaluation metrics.

    Args:
        model:     Fitted sklearn-compatible classifier.
        X_test:    Test feature matrix.
        y_test:    True labels.
        threshold: Decision threshold for binary prediction.

    Returns:
        Dict with accuracy, precision, recall, f1, roc_auc, pr_auc,
        classification_report_str, confusion_matrix.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    report = classification_report(y_test, y_pred, output_dict=False)
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    logger.info("ROC-AUC: %.4f  |  PR-AUC: %.4f", roc_auc, pr_auc)
    logger.info("\n%s", report)

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "classification_report": report,
        "confusion_matrix": cm,
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# Confusion matrix plot
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm: np.ndarray, save_path: str = None):
    """Plot and optionally save a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Real", "Fake"]
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix – Fake Job Detection", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved to %s", save_path)
    return fig


# ---------------------------------------------------------------------------
# ROC & PR curves
# ---------------------------------------------------------------------------

def plot_roc_curve(y_test, y_prob, save_path: str = None):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {auc:.3f})", color="#e74c3c")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve – Fake Job Detection")
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_pr_curve(y_test, y_prob, save_path: str = None):
    """Plot Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, lw=2, label=f"PR (AUC = {pr_auc:.3f})", color="#3498db")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve – Fake Job Detection")
    ax.legend(loc="upper right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# SHAP explainability
# ---------------------------------------------------------------------------

def compute_shap_values(model, X_sample, model_type: str = "tree"):
    """
    Compute SHAP values for a sample.

    Args:
        model:      Fitted estimator (tree-based or linear).
        X_sample:   Feature matrix (dense numpy array recommended).
        model_type: 'tree' uses TreeExplainer, 'linear' uses LinearExplainer.

    Returns:
        SHAP explainer and shap_values array.
    """
    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_sample)

    shap_values = explainer.shap_values(X_sample)
    logger.info("SHAP values computed for %d samples.", X_sample.shape[0])
    return explainer, shap_values


def plot_shap_summary(shap_values, X_sample, feature_names: list, save_path: str = None):
    """
    Plot SHAP summary (beeswarm) for the positive class.
    """
    if isinstance(shap_values, list):
        vals = shap_values[1]  # positive class
    else:
        vals = shap_values

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        vals, X_sample, feature_names=feature_names,
        plot_type="dot", show=False, max_display=20,
    )
    plt.title("SHAP Feature Importance (Fake Class)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("SHAP summary plot saved to %s", save_path)
    return plt.gcf()


def explain_prediction(
    explainer,
    shap_values,
    sample_index: int,
    feature_names: list,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Return a DataFrame explaining why a single prediction was made.

    Positive SHAP values push toward "Fake"; negative toward "Real".
    """
    if isinstance(shap_values, list):
        vals = shap_values[1][sample_index]
    else:
        vals = shap_values[sample_index]

    result = pd.DataFrame({
        "feature": feature_names,
        "shap_value": vals,
    }).sort_values("shap_value", key=abs, ascending=False).head(top_n)

    result["direction"] = result["shap_value"].apply(
        lambda v: "→ FAKE" if v > 0 else "→ REAL"
    )
    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Risk score
# ---------------------------------------------------------------------------

def compute_risk_score(y_prob: float) -> dict:
    """
    Convert raw probability to a human-readable risk assessment.

    Args:
        y_prob: Probability that the posting is fraudulent (0–1).

    Returns:
        Dict with risk_score (0-100), risk_level, and explanation.
    """
    score = round(y_prob * 100, 1)
    if score >= 75:
        level = "HIGH RISK 🔴"
        explanation = (
            "Strong indicators of a fraudulent posting detected. "
            "Do NOT share personal/financial information."
        )
    elif score >= 50:
        level = "MEDIUM RISK 🟠"
        explanation = (
            "Several suspicious signals found. "
            "Verify the company independently before proceeding."
        )
    elif score >= 25:
        level = "LOW RISK 🟡"
        explanation = (
            "Minor inconsistencies detected. "
            "Exercise normal caution."
        )
    else:
        level = "SAFE 🟢"
        explanation = "Posting appears legitimate based on available signals."

    return {"risk_score": score, "risk_level": level, "explanation": explanation}

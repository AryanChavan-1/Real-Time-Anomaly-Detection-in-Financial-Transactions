"""
visualizations.py
-----------------
Advanced visualisation utilities for the anomaly detection pipeline.
Includes 2D PCA scatter plots, anomaly score distributions, and side-by-side
model comparison plots.

Usage:
    from src.visualizations import plot_pca_scatter, plot_score_distributions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.decomposition import PCA

# ── Palette ───────────────────────────────────────────────────────────────────
C_NORMAL   = "#2ecc71"   # green — correctly classified normals
C_FRAUD    = "#e74c3c"   # red   — true fraud
C_FP       = "#f39c12"   # amber — false positives (flagged but normal)
C_FN       = "#9b59b6"   # purple — false negatives (missed fraud)
IF_COLOR   = "#3498db"
LOF_COLOR  = "#e67e22"


# ── 2D PCA Scatter ────────────────────────────────────────────────────────────
def plot_pca_scatter(
    X: pd.DataFrame | np.ndarray,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: str | None = None,
    max_points: int = 15_000,
) -> plt.Figure:
    """
    2-component PCA scatter plot colour-coded by prediction outcome:
      • True Normal (TN)  — green
      • False Positive (FP) — amber
      • False Negative (FN) — purple
      • True Fraud (TP)   — red

    Parameters
    ----------
    X         : Feature matrix (before PCA)
    y_true    : Ground-truth labels
    y_pred    : Predicted labels from the anomaly detector
    model_name: Plot title suffix
    save_path : Save figure to this path if provided
    max_points: Subsample to this many points for readability (normals)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # PCA
    pca = PCA(n_components=2, random_state=42)
    X_arr = X.values if isinstance(X, pd.DataFrame) else X

    # Subsample normals to avoid overplotting
    normal_idx = np.where(y_true == 0)[0]
    fraud_idx  = np.where(y_true == 1)[0]
    if len(normal_idx) > max_points:
        rng = np.random.default_rng(42)
        normal_idx = rng.choice(normal_idx, max_points, replace=False)
    keep_idx = np.concatenate([normal_idx, fraud_idx])
    keep_idx.sort()

    X_sub  = X_arr[keep_idx]
    yt_sub = y_true[keep_idx]
    yp_sub = y_pred[keep_idx]

    coords = pca.fit_transform(X_sub)
    var_explained = pca.explained_variance_ratio_ * 100

    # Label each point by outcome
    tn = (yt_sub == 0) & (yp_sub == 0)
    fp = (yt_sub == 0) & (yp_sub == 1)
    fn = (yt_sub == 1) & (yp_sub == 0)
    tp = (yt_sub == 1) & (yp_sub == 1)

    fig, ax = plt.subplots(figsize=(11, 8))

    scatter_kwargs = dict(alpha=0.5, linewidths=0, s=20)
    ax.scatter(coords[tn, 0], coords[tn, 1], c=C_NORMAL, label=f"True Normal  (TN={tn.sum():,})", **scatter_kwargs)
    ax.scatter(coords[fp, 0], coords[fp, 1], c=C_FP,     label=f"False Alarm  (FP={fp.sum():,})", s=35, alpha=0.7)
    ax.scatter(coords[fn, 0], coords[fn, 1], c=C_FN,     label=f"Missed Fraud (FN={fn.sum():,})", s=60, alpha=0.9, marker="^")
    ax.scatter(coords[tp, 0], coords[tp, 1], c=C_FRAUD,  label=f"Caught Fraud (TP={tp.sum():,})", s=70, alpha=0.95, marker="*")

    ax.set_xlabel(f"PCA Component 1 ({var_explained[0]:.1f}% variance)", fontsize=11)
    ax.set_ylabel(f"PCA Component 2 ({var_explained[1]:.1f}% variance)", fontsize=11)
    ax.set_title(f"2D PCA Scatter — {model_name}\nAnomaly Detection Outcomes", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, markerscale=1.5, framealpha=0.9)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Anomaly Score Distribution ────────────────────────────────────────────────
def plot_score_distributions(
    scores_dict: dict[str, tuple[np.ndarray, np.ndarray]],
    save_path: str | None = None,
) -> plt.Figure:
    """
    For each model, plot the anomaly score distribution split by true class.

    Parameters
    ----------
    scores_dict : {'Model Name': (scores_array, y_true_array), ...}
    """
    n = len(scores_dict)
    colors = [IF_COLOR, LOF_COLOR]
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, (scores, y_true)), color in zip(axes, scores_dict.items(), colors):
        y_true = np.array(y_true)
        normal_scores = scores[y_true == 0]
        fraud_scores  = scores[y_true == 1]

        sns.kdeplot(normal_scores, ax=ax, color="#2ecc71", fill=True, alpha=0.5, label="Normal")
        sns.kdeplot(fraud_scores,  ax=ax, color="#e74c3c", fill=True, alpha=0.7, label="Fraud")

        # Vertical line at median fraud score
        thresh = np.median(fraud_scores)
        ax.axvline(thresh, color="#e74c3c", linestyle="--", lw=1.5,
                   label=f"Median fraud score: {thresh:.3f}")

        ax.set_title(f"{name} — Anomaly Score Distribution", fontsize=12, fontweight="bold")
        ax.set_xlabel("Anomaly Score (higher = more suspicious)", fontsize=10)
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Feature Importance Proxy (Mean Anomaly Score by Feature) ─────────────────
def plot_feature_contribution(
    X_test: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    feature_cols: list[str],
    save_path: str | None = None,
    top_n: int = 15,
) -> plt.Figure:
    """
    Compare mean absolute feature values for Normal vs Fraud samples.
    This serves as a proxy for 'which features drive the anomaly signal'.
    """
    y_true = np.array(y_true)
    df = X_test[feature_cols].copy()
    df["label"] = y_true

    mean_normal = df[df["label"] == 0][feature_cols].abs().mean()
    mean_fraud  = df[df["label"] == 1][feature_cols].abs().mean()

    diff = (mean_fraud - mean_normal).abs().sort_values(ascending=False)[:top_n]
    top_features = diff.index.tolist()

    x = np.arange(len(top_features))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - width / 2, mean_normal[top_features], width, label="Normal", color=C_NORMAL, alpha=0.8)
    ax.bar(x + width / 2, mean_fraud[top_features],  width, label="Fraud",  color=C_FRAUD,  alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(top_features, rotation=45, ha="right", fontsize=10)
    ax.set_title(f"Top {top_n} Features — Mean Absolute Value (Normal vs. Fraud)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Mean |Feature Value|")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Sweep Comparison Plot ─────────────────────────────────────────────────────
def plot_model_comparison_bars(
    results_list: list[dict],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Grouped bar chart comparing Precision / Recall / F1 across models.
    """
    models = [r["model"] for r in results_list]
    metrics = ["precision", "recall", "f1"]
    metric_labels = ["Precision", "Recall", "F1-Score"]
    colors = ["#2ecc71", "#e74c3c", "#3498db"]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (m, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        vals = [r[m] for r in results_list]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label, color=color, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison — Precision / Recall / F1", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

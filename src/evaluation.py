"""
evaluation.py
-------------
Evaluation metrics, threshold analysis, and confusion matrix utilities.

Usage:
    from src.evaluation import evaluate_model, plot_pr_curve, plot_confusion_matrix
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report,
)

# ── Colour palette ─────────────────────────────────────────────────────────────
IF_COLOR  = "#3498db"   # Isolation Forest — blue
LOF_COLOR = "#e67e22"   # LOF — orange
FP_COLOR  = "#e74c3c"   # False positives — red
FN_COLOR  = "#f39c12"   # False negatives — amber


# ── Single-model evaluation ───────────────────────────────────────────────────
def evaluate_model(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    model_name: str = "Model",
    verbose: bool = True,
) -> dict:
    """
    Compute Precision, Recall, F1, and support for the fraud (positive) class.

    Returns
    -------
    dict with keys: model, precision, recall, f1, support_fraud, support_total
    """
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    results = {
        "model": model_name,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "flagged": int(y_pred.sum()),
        "support_fraud": int((np.array(y_true) == 1).sum()),
        "support_total": len(y_true),
    }

    if verbose:
        print(f"\n{'═'*50}")
        print(f"  {model_name} — Evaluation Results")
        print(f"{'═'*50}")
        print(f"  Precision : {p:.4f}  ({p*100:.2f}% of flagged = real fraud)")
        print(f"  Recall    : {r:.4f}  ({r*100:.2f}% of all fraud caught)")
        print(f"  F1-Score  : {f1:.4f}")
        print(f"  Flagged   : {results['flagged']:,} / {results['support_total']:,}")
        print(f"  Fraud rows: {results['support_fraud']:,}")
        print(f"{'═'*50}\n")
        print(classification_report(y_true, y_pred, target_names=["Normal", "Fraud"]))

    return results


# ── Precision-Recall curve ────────────────────────────────────────────────────
def plot_pr_curve(
    y_true: np.ndarray | pd.Series,
    score_dict: dict[str, np.ndarray],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Plot overlaid Precision-Recall curves for multiple models.

    Parameters
    ----------
    y_true      : Ground-truth labels (0/1)
    score_dict  : {'Model Name': anomaly_scores_array, ...}
                  Scores must be oriented so higher = more anomalous.
    save_path   : If provided, save the figure to this path.

    Returns
    -------
    matplotlib Figure
    """
    colors = [IF_COLOR, LOF_COLOR, "#9b59b6", "#1abc9c"]
    fig, ax = plt.subplots(figsize=(10, 7))

    for (name, scores), color in zip(score_dict.items(), colors):
        prec, rec, thresholds = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)

        ax.plot(rec, prec, color=color, lw=2.5, label=f"{name}  (AP={ap:.3f})")

        # Mark best F1 point
        f1_scores = 2 * prec * rec / (prec + rec + 1e-9)
        best_idx = np.argmax(f1_scores)
        ax.scatter(
            rec[best_idx], prec[best_idx],
            marker="*", s=200, color=color, zorder=5,
            label=f"  Best F1={f1_scores[best_idx]:.3f} "
                  f"(P={prec[best_idx]:.2f}, R={rec[best_idx]:.2f})"
        )

    # No-skill baseline
    fraud_rate = np.mean(np.array(y_true) == 1)
    ax.axhline(y=fraud_rate, color="grey", linestyle="--", lw=1.5,
               label=f"No-skill baseline (fraud rate = {fraud_rate:.4f})")

    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision-Recall Curve — Anomaly Detectors", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Confusion Matrix ──────────────────────────────────────────────────────────
def plot_confusion_matrix(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Annotated confusion matrix heatmap with absolute counts and percentages.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(7, 6))

    # Custom colour map: TP/TN green shades, FP/FN red/amber
    annot = np.array([
        [f"TN\n{cm[0,0]:,}\n({cm_pct[0,0]:.1f}%)", f"FP\n{cm[0,1]:,}\n({cm_pct[0,1]:.1f}%)"],
        [f"FN\n{cm[1,0]:,}\n({cm_pct[1,0]:.1f}%)", f"TP\n{cm[1,1]:,}\n({cm_pct[1,1]:.1f}%)"],
    ])

    sns.heatmap(
        cm, annot=annot, fmt="", cmap="Blues",
        xticklabels=["Pred: Normal", "Pred: Fraud"],
        yticklabels=["True: Normal", "True: Fraud"],
        linewidths=1, linecolor="white",
        ax=ax, cbar=True, annot_kws={"size": 12},
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Actual Class", fontsize=11)
    ax.set_xlabel("Predicted Class", fontsize=11)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Side-by-side confusion matrices ──────────────────────────────────────────
def plot_confusion_matrices_side_by_side(
    y_true: np.ndarray | pd.Series,
    predictions: dict[str, np.ndarray],
    save_path: str | None = None,
) -> plt.Figure:
    """Plot two confusion matrices side-by-side for comparison."""
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_true, y_pred)
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        annot = np.array([
            [f"TN\n{cm[0,0]:,}\n({cm_pct[0,0]:.1f}%)", f"FP\n{cm[0,1]:,}\n({cm_pct[0,1]:.1f}%)"],
            [f"FN\n{cm[1,0]:,}\n({cm_pct[1,0]:.1f}%)", f"TP\n{cm[1,1]:,}\n({cm_pct[1,1]:.1f}%)"],
        ])
        sns.heatmap(
            cm, annot=annot, fmt="", cmap="Blues",
            xticklabels=["Pred: Normal", "Pred: Fraud"],
            yticklabels=["True: Normal", "True: Fraud"],
            linewidths=1, linecolor="white",
            ax=ax, cbar=False, annot_kws={"size": 11},
        )
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Actual Class")
        ax.set_xlabel("Predicted Class")

    fig.suptitle("Confusion Matrix Comparison", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Threshold sweep plot ──────────────────────────────────────────────────────
def plot_threshold_sweep(
    sweep_results: dict[str, pd.DataFrame],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Line plot of Precision / Recall / F1 vs. contamination threshold
    for each model.
    """
    n = len(sweep_results)
    colors = {"precision": "#2ecc71", "recall": "#e74c3c", "f1": "#3498db"}
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (name, df) in zip(axes, sweep_results.items()):
        for metric, color in colors.items():
            ax.plot(df["contamination"], df[metric], marker="o", color=color,
                    label=metric.capitalize(), lw=2)
        best_idx = df["f1"].idxmax()
        ax.axvline(df.loc[best_idx, "contamination"], color="grey",
                   linestyle="--", lw=1.5, label=f"Best F1 @ c={df.loc[best_idx,'contamination']:.3f}")
        ax.set_title(f"{name} — Threshold Sweep", fontsize=12, fontweight="bold")
        ax.set_xlabel("Contamination")
        ax.set_ylabel("Score")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Comparison summary table ──────────────────────────────────────────────────
def build_comparison_table(results_list: list[dict]) -> pd.DataFrame:
    """
    Build a clean comparison DataFrame from a list of evaluate_model dicts.
    """
    cols = ["model", "precision", "recall", "f1", "flagged", "support_fraud"]
    df = pd.DataFrame(results_list)[cols]
    df = df.rename(columns={
        "model": "Model",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-Score",
        "flagged": "Flagged Transactions",
        "support_fraud": "Total Fraud",
    })
    df["False Positive Rate"] = (
        (df["Flagged Transactions"] - df["Recall"] * df["Total Fraud"])
        / (df["Flagged Transactions"] + 1e-9)
    ).round(4)
    return df.set_index("Model")

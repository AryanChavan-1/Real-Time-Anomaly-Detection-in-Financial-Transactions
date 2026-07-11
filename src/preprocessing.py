"""
preprocessing.py
----------------
EDA helpers and feature scaling for the fraud detection pipeline.

Usage:
    from src.preprocessing import scale_features, run_eda
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA

# ── Styling ───────────────────────────────────────────────────────────────────
PALETTE = {"Normal": "#2ecc71", "Fraud": "#e74c3c"}


# ── Scaling ───────────────────────────────────────────────────────────────────
def scale_features(
    df: pd.DataFrame,
    fit: bool = True,
    scaler: RobustScaler | None = None,
) -> tuple[pd.DataFrame, RobustScaler]:
    """
    Apply RobustScaler to Amount and Time only.
    V1–V28 are already PCA-transformed and do not require re-scaling.

    Parameters
    ----------
    df     : Raw or partially processed DataFrame
    fit    : If True, fit a new scaler; if False, use the provided scaler
    scaler : Pre-fitted RobustScaler (used when fit=False)

    Returns
    -------
    (scaled_df, fitted_scaler)
    """
    df = df.copy()

    if fit:
        scaler = RobustScaler()
        df[["Amount_scaled", "Time_scaled"]] = scaler.fit_transform(df[["Amount", "Time"]])
    else:
        if scaler is None:
            raise ValueError("Must provide a fitted scaler when fit=False")
        df[["Amount_scaled", "Time_scaled"]] = scaler.transform(df[["Amount", "Time"]])

    # Drop raw columns; retain scaled versions
    df = df.drop(columns=["Amount", "Time"])
    print("[INFO] RobustScaler applied to Amount and Time.")
    return df, scaler


def get_feature_columns() -> list[str]:
    """Return the canonical list of model input features."""
    return [f"V{i}" for i in range(1, 29)] + ["Amount_scaled", "Time_scaled"]


# ── PCA for Visualization ─────────────────────────────────────────────────────
def compute_pca_2d(X: pd.DataFrame, n_components: int = 2) -> np.ndarray:
    """Reduce feature matrix to 2D for scatter-plot visualisation."""
    pca = PCA(n_components=n_components, random_state=42)
    return pca.fit_transform(X)


# ── EDA Functions ─────────────────────────────────────────────────────────────
def plot_class_imbalance(df: pd.DataFrame, save_path: str | None = None) -> plt.Figure:
    """Bar chart showing the extreme Normal vs. Fraud imbalance (log scale)."""
    counts = df["Class"].value_counts().rename({0: "Normal", 1: "Fraud"})
    total = counts.sum()
    pct = (counts / total * 100).round(3)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Class Distribution — Credit Card Transactions", fontsize=15, fontweight="bold")

    # Linear scale
    colors = [PALETTE["Normal"], PALETTE["Fraud"]]
    axes[0].bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    for i, (label, val) in enumerate(counts.items()):
        axes[0].text(i, val + 500, f"{val:,}\n({pct[label]:.3f}%)", ha="center", fontsize=10)
    axes[0].set_title("Linear Scale")
    axes[0].set_ylabel("Transaction Count")
    axes[0].set_xlabel("Class")
    axes[0].tick_params(axis="x", labelsize=11)

    # Log scale
    axes[1].bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    axes[1].set_yscale("log")
    axes[1].set_title("Log Scale (emphasizes the gap)")
    axes[1].set_ylabel("Transaction Count (log)")
    axes[1].set_xlabel("Class")
    axes[1].tick_params(axis="x", labelsize=11)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_amount_distribution(df: pd.DataFrame, save_path: str | None = None) -> plt.Figure:
    """KDE + violin of transaction Amount split by class."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Transaction Amount Distribution by Class", fontsize=14, fontweight="bold")

    normal = df[df["Class"] == 0]["Amount"]
    fraud = df[df["Class"] == 1]["Amount"]

    # KDE
    sns.kdeplot(normal, ax=axes[0], color=PALETTE["Normal"], fill=True, label="Normal", alpha=0.6)
    sns.kdeplot(fraud, ax=axes[0], color=PALETTE["Fraud"], fill=True, label="Fraud", alpha=0.6)
    axes[0].set_xlim(0, 1000)
    axes[0].set_title("KDE (Amount ≤ $1,000)")
    axes[0].set_xlabel("Amount ($)")
    axes[0].legend()

    # Violin
    plot_df = df[["Amount", "Class"]].copy()
    plot_df["Class"] = plot_df["Class"].map({0: "Normal", 1: "Fraud"})
    plot_df = plot_df[plot_df["Amount"] <= 2500]
    sns.violinplot(data=plot_df, x="Class", y="Amount", palette=PALETTE,
                   inner="quartile", ax=axes[1])
    axes[1].set_title("Violin Plot (Amount ≤ $2,500)")
    axes[1].set_ylabel("Amount ($)")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_time_distribution(df: pd.DataFrame, save_path: str | None = None) -> plt.Figure:
    """Histogram of transaction Time by class."""
    fig, ax = plt.subplots(figsize=(12, 5))

    normal = df[df["Class"] == 0]["Time"] / 3600  # convert to hours
    fraud = df[df["Class"] == 1]["Time"] / 3600

    ax.hist(normal, bins=96, color=PALETTE["Normal"], alpha=0.6, label="Normal", density=True)
    ax.hist(fraud, bins=96, color=PALETTE["Fraud"], alpha=0.8, label="Fraud", density=True)
    ax.set_title("Transaction Time Distribution (hours from start of observation window)", fontsize=13)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Density")
    ax.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_feature_distributions(df: pd.DataFrame, n_features: int = 8,
                                save_path: str | None = None) -> plt.Figure:
    """Grid of KDE plots for top-N PCA features split by class."""
    features = [f"V{i}" for i in range(1, n_features + 1)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()
    fig.suptitle(f"Feature Distributions: V1–V{n_features} (Normal vs. Fraud)", fontsize=14, fontweight="bold")

    for i, feat in enumerate(features):
        sns.kdeplot(df[df["Class"] == 0][feat], ax=axes[i], color=PALETTE["Normal"],
                    fill=True, label="Normal", alpha=0.6)
        sns.kdeplot(df[df["Class"] == 1][feat], ax=axes[i], color=PALETTE["Fraud"],
                    fill=True, label="Fraud", alpha=0.6)
        axes[i].set_title(feat)
        axes[i].set_ylabel("")
        if i == 0:
            axes[i].legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary statistics table split by class."""
    normal = df[df["Class"] == 0].describe().T.add_suffix("_normal")
    fraud = df[df["Class"] == 1].describe().T.add_suffix("_fraud")
    return pd.concat([normal, fraud], axis=1)

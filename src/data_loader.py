"""
data_loader.py
--------------
Handles loading, validating, and splitting the credit card fraud dataset.

Usage:
    from src.data_loader import load_dataset, split_data
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CSV = DATA_DIR / "creditcard.csv"

REQUIRED_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time", "Class"]
FRAUD_LABEL = 1
NORMAL_LABEL = 0


# ── Loader ────────────────────────────────────────────────────────────────────
def load_dataset(path: str | Path = DEFAULT_CSV, sample_size: int | None = None) -> pd.DataFrame:
    """
    Load the credit card fraud CSV from disk.

    Parameters
    ----------
    path        : Path to creditcard.csv
    sample_size : If set, randomly sample this many rows (preserving fraud rows).
                  Useful for faster LOF experimentation.

    Returns
    -------
    pd.DataFrame with columns V1..V28, Amount, Time, Class
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at: {path}\n"
            "Please download creditcard.csv from:\n"
            "  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            f"and place it in:  {DATA_DIR}/"
        )

    print(f"[INFO] Loading dataset from: {path}")
    df = pd.read_csv(path)

    # ── Validation ──────────────────────────────────────────────────────────
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"[ERROR] Dataset is missing columns: {missing}")

    null_counts = df[REQUIRED_COLUMNS].isnull().sum()
    if null_counts.any():
        print(f"[WARN] Null values detected:\n{null_counts[null_counts > 0]}")
        df = df.dropna(subset=REQUIRED_COLUMNS)

    df["Class"] = df["Class"].astype(int)

    print(f"[INFO] Loaded {len(df):,} rows | "
          f"Normal: {(df['Class'] == NORMAL_LABEL).sum():,} | "
          f"Fraud : {(df['Class'] == FRAUD_LABEL).sum():,}")

    # ── Optional sampling ────────────────────────────────────────────────────
    if sample_size is not None and sample_size < len(df):
        fraud_rows = df[df["Class"] == FRAUD_LABEL]
        normal_rows = df[df["Class"] == NORMAL_LABEL].sample(
            n=sample_size - len(fraud_rows), random_state=42
        )
        df = pd.concat([normal_rows, fraud_rows]).sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"[INFO] Sampled to {len(df):,} rows (all {len(fraud_rows)} fraud rows preserved)")

    return df


# ── Splitter ──────────────────────────────────────────────────────────────────
def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train/test split.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split

    feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount_scaled", "Time_scaled"]
    # Use whatever scaled columns exist; fall back to raw if not yet scaled
    available = [c for c in feature_cols if c in df.columns]
    if not available:
        available = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]

    X = df[available]
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    print(f"[INFO] Train: {len(X_train):,} | Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test


# ── Normal-only training set ──────────────────────────────────────────────────
def get_normal_train_set(
    X_train: pd.DataFrame, y_train: pd.Series
) -> pd.DataFrame:
    """
    Return only the normal (Class=0) rows from the training set.
    Used to teach models what 'normal' looks like.
    """
    mask = y_train == NORMAL_LABEL
    X_normal = X_train[mask]
    print(f"[INFO] Normal-only training set: {len(X_normal):,} rows")
    return X_normal

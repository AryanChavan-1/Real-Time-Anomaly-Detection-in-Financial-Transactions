"""
models.py
---------
Isolation Forest and Local Outlier Factor wrappers for anomaly detection.

Both models are trained ONLY on normal transactions to learn the baseline
of 'acceptable' behaviour. Anything deviating significantly is flagged.

Usage:
    from src.models import IsolationForestDetector, LOFDetector
"""

import time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

# ── Shared base ───────────────────────────────────────────────────────────────

class _BaseDetector:
    """Shared interface for all anomaly detectors."""

    def __init__(self):
        self.model = None
        self._train_time: float = 0.0
        self._predict_time: float = 0.0

    @property
    def train_time(self) -> float:
        return self._train_time

    @property
    def predict_time(self) -> float:
        return self._predict_time

    def fit(self, X_normal: pd.DataFrame | np.ndarray):
        raise NotImplementedError

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return binary labels: 1 = Fraud (anomaly), 0 = Normal."""
        raise NotImplementedError

    def score_samples(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return raw anomaly scores (lower = more anomalous)."""
        raise NotImplementedError


# ── Isolation Forest ──────────────────────────────────────────────────────────

class IsolationForestDetector(_BaseDetector):
    """
    Isolation Forest anomaly detector.

    Theory
    ------
    Anomalies are 'few and different' — they are isolated by random splits
    much faster than normal points. The anomaly score is the average path
    length in the ensemble of isolation trees.

    Parameters
    ----------
    n_estimators  : Number of trees in the forest (default: 200)
    contamination : Expected fraction of anomalies in the dataset.
                    Used only to set the decision threshold.
    max_samples   : Number of samples to draw for each tree ('auto' = min(256, n))
    random_state  : Reproducibility seed
    """

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.02,
        max_samples: str | int = "auto",
        random_state: int = 42,
    ):
        super().__init__()
        self.contamination = contamination
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=1,   # n_jobs=-1 triggers a joblib subprocess bug on Windows
        )

    def fit(self, X_normal: pd.DataFrame | np.ndarray) -> "IsolationForestDetector":
        """Train on normal-only data."""
        t0 = time.perf_counter()
        self.model.fit(X_normal)
        self._train_time = time.perf_counter() - t0
        print(f"[IF] Training complete in {self._train_time:.2f}s  "
              f"| contamination={self.contamination}")
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Returns 0 (Normal) or 1 (Fraud).
        sklearn IF returns +1 (inlier) / -1 (outlier) — we remap to 0/1.
        """
        t0 = time.perf_counter()
        raw = self.model.predict(X)          # +1 = normal, -1 = anomaly
        self._predict_time = time.perf_counter() - t0
        return np.where(raw == -1, 1, 0)     # 1 = fraud flagged

    def score_samples(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Raw anomaly scores.  sklearn returns negative avg path length;
        we negate so HIGHER = more anomalous (intuitive for thresholding).
        """
        return -self.model.score_samples(X)

    def __repr__(self):
        return f"IsolationForestDetector(contamination={self.contamination})"


# ── Local Outlier Factor ──────────────────────────────────────────────────────

class LOFDetector(_BaseDetector):
    """
    Local Outlier Factor anomaly detector.

    Theory
    ------
    LOF measures the local density deviation of a data point w.r.t. its
    k-nearest neighbours.  A point in a sparse region (low density relative
    to neighbours) gets a high LOF score → flagged as anomaly.

    Parameters
    ----------
    n_neighbors   : Number of neighbours k (default: 20)
    contamination : Expected fraction of outliers; sets the decision threshold
    novelty       : MUST be True so predict() works on unseen test data
    metric        : Distance metric (euclidean by default)
    """

    def __init__(
        self,
        n_neighbors: int = 20,
        contamination: float = 0.02,
        metric: str = "euclidean",
    ):
        super().__init__()
        self.contamination = contamination
        self.model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=contamination,
            novelty=True,          # Required for predict() on new data
            metric=metric,
            n_jobs=1,   # n_jobs=-1 triggers a joblib subprocess bug on Windows
        )

    def fit(self, X_normal: pd.DataFrame | np.ndarray) -> "LOFDetector":
        """Train on normal-only data."""
        t0 = time.perf_counter()
        self.model.fit(X_normal)
        self._train_time = time.perf_counter() - t0
        print(f"[LOF] Training complete in {self._train_time:.2f}s  "
              f"| n_neighbors={self.model.n_neighbors}, contamination={self.contamination}")
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Returns 0 (Normal) or 1 (Fraud)."""
        t0 = time.perf_counter()
        raw = self.model.predict(X)          # +1 = inlier, -1 = outlier
        self._predict_time = time.perf_counter() - t0
        return np.where(raw == -1, 1, 0)     # 1 = fraud flagged

    def score_samples(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Negative LOF scores — higher value = more anomalous.
        sklearn returns negative_outlier_factor_ (already negative);
        we negate again so the scale is positive and intuitive.
        """
        return -self.model.score_samples(X)

    def __repr__(self):
        return f"LOFDetector(contamination={self.contamination})"


# ── Hyperparameter sweep utilities ────────────────────────────────────────────

def sweep_contamination(
    detector_class,
    X_train_normal: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    contamination_values: list[float] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Train detector_class at multiple contamination levels and return
    a DataFrame of Precision / Recall / F1 results for each level.

    Parameters
    ----------
    detector_class      : IsolationForestDetector or LOFDetector
    X_train_normal      : Normal-only training features
    X_test              : Test features (mixed normal + fraud)
    y_test              : True labels for X_test
    contamination_values: List of contamination floats to sweep
    **kwargs            : Extra keyword arguments forwarded to the detector

    Returns
    -------
    pd.DataFrame with columns: contamination, precision, recall, f1
    """
    from sklearn.metrics import precision_score, recall_score, f1_score

    if contamination_values is None:
        contamination_values = [0.001, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05]

    records = []
    for c in contamination_values:
        det = detector_class(contamination=c, **kwargs)
        det.fit(X_train_normal)
        y_pred = det.predict(X_test)
        records.append({
            "contamination": c,
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "flagged": int(y_pred.sum()),
            "train_time_s": round(det.train_time, 3),
        })
        print(f"  c={c:.3f}  P={records[-1]['precision']:.3f}  "
              f"R={records[-1]['recall']:.3f}  F1={records[-1]['f1']:.3f}")

    return pd.DataFrame(records)

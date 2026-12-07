"""Unsupervised anomaly detection models, prediction helpers, tuning, and persistence.

Implements exactly three Scikit-learn anomaly detection algorithms:
1. Isolation Forest (ensemble tree isolation)
2. One-Class SVM (kernel-based boundary estimation)
3. Local Outlier Factor with novelty=True (local density deviation)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from .preprocessing import fit_and_apply_imputation_and_scaling


def train_isolation_forest(
    X_train: np.ndarray,
    n_estimators: int = 100,
    max_samples: Union[str, int, float] = "auto",
    contamination: Union[str, float] = 0.04,
    random_state: int = 42,
) -> Tuple[IsolationForest, float]:
    """Train an Isolation Forest model on unlabeled training features."""
    start = time.perf_counter()
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(X_train)
    elapsed = time.perf_counter() - start
    return model, elapsed


def train_one_class_svm(
    X_train: np.ndarray,
    kernel: str = "rbf",
    nu: float = 0.04,
    gamma: Union[str, float] = "scale",
) -> Tuple[OneClassSVM, float]:
    """Train a One-Class SVM model on unlabeled training features."""
    start = time.perf_counter()
    model = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)
    model.fit(X_train)
    elapsed = time.perf_counter() - start
    return model, elapsed


def train_lof(
    X_train: np.ndarray,
    n_neighbors: int = 20,
    contamination: Union[str, float] = 0.04,
) -> Tuple[LocalOutlierFactor, float]:
    """Train a Local Outlier Factor model with novelty=True for unseen test inference."""
    start = time.perf_counter()
    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        novelty=True,
    )
    model.fit(X_train)
    elapsed = time.perf_counter() - start
    return model, elapsed


def predict_anomalies(
    model: Any,
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Predict binary anomaly labels (1=anomaly, 0=normal) and continuous anomaly scores.

    Higher anomaly_scores indicate more anomalous observations (negated sklearn
    decision_function where negative values correspond to outliers).
    """
    if X.size == 0:
        raise ValueError("Cannot run prediction on an empty feature array.")
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected a 2D feature array, got shape {X_arr.shape}.")
    if not np.isfinite(X_arr).all():
        raise ValueError("Feature array contains NaN or infinite values.")

    start = time.perf_counter()
    raw_preds = model.predict(X_arr)
    # Scikit-learn returns -1 for outliers and +1 for inliers
    y_pred = (raw_preds == -1).astype(int)
    # Negate decision_function so larger score => higher anomaly likelihood
    anomaly_scores = -np.asarray(model.decision_function(X_arr), dtype=np.float64)
    elapsed = time.perf_counter() - start
    return y_pred, anomaly_scores, elapsed


def train_all_models(
    X_train: np.ndarray,
    contamination: float = 0.04,
    random_state: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Train all three baseline anomaly detection algorithms under identical conditions."""
    if_model, if_time = train_isolation_forest(
        X_train,
        n_estimators=100,
        max_samples="auto",
        contamination=contamination,
        random_state=random_state,
    )
    svm_model, svm_time = train_one_class_svm(
        X_train,
        kernel="rbf",
        nu=contamination,
        gamma="scale",
    )
    lof_model, lof_time = train_lof(
        X_train,
        n_neighbors=20,
        contamination=contamination,
    )

    return {
        "Isolation Forest": {
            "model": if_model,
            "train_time_sec": if_time,
            "params": {
                "n_estimators": 100,
                "max_samples": "auto",
                "contamination": contamination,
                "random_state": random_state,
            },
        },
        "One-Class SVM": {
            "model": svm_model,
            "train_time_sec": svm_time,
            "params": {
                "kernel": "rbf",
                "nu": contamination,
                "gamma": "scale",
            },
        },
        "Local Outlier Factor": {
            "model": lof_model,
            "train_time_sec": lof_time,
            "params": {
                "n_neighbors": 20,
                "contamination": contamination,
                "novelty": True,
            },
        },
    }


def optimize_one_class_svm(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "Machine failure",
    val_ratio: float = 0.20,
    nu_grid: Iterable[float] = (0.02, 0.03, 0.04, 0.05, 0.06),
    gamma_grid: Iterable[Union[str, float]] = ("scale", 0.05, 0.1, 0.2, 0.5),
    X_train_full_scaled: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Tune One-Class SVM hyperparameters using an internal chronological validation split.

    This avoids any data leakage from the held-out test set:
    1. Splits train_df chronologically into inner-train (1 - val_ratio) and validation (val_ratio).
    2. Fits an inner StandardScaler on inner-train only.
    3. Evaluates (nu, gamma) pairs on validation F1-score (breaking ties by PR-AUC).
    4. Retrains the winning configuration on the full scaled training set.
    """
    if not (0.05 <= val_ratio <= 0.40):
        raise ValueError(f"val_ratio should be between 0.05 and 0.40, got {val_ratio}")

    nu_list = list(nu_grid)
    gamma_list = list(gamma_grid)
    if not nu_list or not gamma_list:
        raise ValueError("nu_grid and gamma_grid must both be non-empty.")

    split_idx = int(len(train_df) * (1.0 - val_ratio))
    if split_idx <= 0 or split_idx >= len(train_df):
        raise ValueError(
            f"train_df of length {len(train_df)} is too small for val_ratio={val_ratio}."
        )
    inner_train_df = train_df.iloc[:split_idx]
    val_df = train_df.iloc[split_idx:]

    feature_list = list(feature_cols)
    X_inner, X_val, _, _ = fit_and_apply_imputation_and_scaling(
        inner_train_df, val_df, feature_cols=feature_list
    )
    y_val = val_df[target_col].astype(int).to_numpy()
    has_both_classes = len(np.unique(y_val)) == 2

    records: List[Dict[str, Any]] = []
    for nu in nu_list:
        for gamma in gamma_list:
            model, tr_time = train_one_class_svm(X_inner, kernel="rbf", nu=nu, gamma=gamma)
            y_pred, scores, inf_time = predict_anomalies(model, X_val)
            records.append(
                {
                    "nu": float(nu),
                    "gamma": gamma,
                    "val_precision": float(precision_score(y_val, y_pred, zero_division=0)),
                    "val_recall": float(recall_score(y_val, y_pred, zero_division=0)),
                    "val_f1": float(f1_score(y_val, y_pred, zero_division=0)),
                    "val_roc_auc": float(roc_auc_score(y_val, scores)) if has_both_classes else float("nan"),
                    "val_pr_auc": float(average_precision_score(y_val, scores)) if has_both_classes else float("nan"),
                    "train_time_sec": float(tr_time),
                    "inference_time_sec": float(inf_time),
                }
            )

    grid_df = pd.DataFrame(records).sort_values(
        by=["val_f1", "val_pr_auc", "val_roc_auc"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    best_row = grid_df.iloc[0]
    best_nu = float(best_row["nu"])
    best_gamma = best_row["gamma"]

    if X_train_full_scaled is None:
        X_train_full_scaled, _, _, _ = fit_and_apply_imputation_and_scaling(
            train_df, train_df.iloc[:1], feature_cols=feature_list
        )

    best_model, full_train_time = train_one_class_svm(
        X_train_full_scaled, kernel="rbf", nu=best_nu, gamma=best_gamma
    )

    return {
        "best_model": best_model,
        "best_params": {"kernel": "rbf", "nu": best_nu, "gamma": best_gamma},
        "best_train_time_sec": float(full_train_time),
        "best_val_metrics": best_row.to_dict(),
        "grid_results": grid_df,
        "inner_train_size": int(len(inner_train_df)),
        "val_size": int(len(val_df)),
        "val_anomalies": int(y_val.sum()),
    }


def save_model(model: Any, filepath: Union[str, Path]) -> Path:
    """Persist a trained model or scaler using Joblib."""
    out = Path(filepath)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    return out


def load_model(filepath: Union[str, Path]) -> Any:
    """Load a persisted Joblib model or scaler."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Saved model file not found: {path}")
    return joblib.load(path)

"""Data loading, cleaning, feature selection, chronological splitting, and scaling.

All preprocessing steps strictly prevent data leakage:
- Chronological train/test split is performed before imputation and scaling.
- Imputation statistics (medians) and StandardScaler parameters (mean, std)
  are fitted on the training partition only.
- Ground-truth anomaly labels are preserved solely for downstream evaluation
  and are never passed as training targets to unsupervised models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SENSOR_FEATURES: List[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

TARGET_COL: str = "Machine failure"
INDEX_COL: str = "UDI"
FAILURE_MODE_COLS: List[str] = ["TWF", "HDF", "PWF", "OSF", "RNF"]
NON_FEATURE_COLS: List[str] = [
    "UDI",
    "Product ID",
    "Type",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


def load_raw_data(
    filepath: Union[str, Path],
    required_features: Sequence[str] = SENSOR_FEATURES,
) -> pd.DataFrame:
    """Load a CSV sensor dataset and validate that required sensor columns exist."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Loaded dataset is empty: {path}")

    missing_cols = [col for col in required_features if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required sensor columns: {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )
    return df


def _coerce_finite_numeric(series: pd.Series) -> pd.Series:
    """Coerce a sensor series to float64 and convert +/-inf values to NaN."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan)


def parse_binary_labels(
    series: pd.Series,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Parse a candidate binary ground-truth label series into {0, 1} integers.

    Handles integers, floats (0.0/1.0), booleans, and whitespace-padded numeric
    strings (" 0", " 1"). Returns ``(y_true, None)`` when every row is a valid
    binary label, or ``(None, reason)`` explaining why evaluation was skipped.
    """
    if len(series) == 0:
        return None, "Ground-truth column is empty."

    if series.isna().any():
        n_missing = int(series.isna().sum())
        return None, f"Ground-truth column contains {n_missing} missing value(s)."

    if pd.api.types.is_bool_dtype(series):
        return series.astype(int).to_numpy(), None

    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        cleaned = series.astype(str).str.strip()
        bool_map = {"true": 1, "false": 0}
        lowered = cleaned.str.lower()
        if lowered.isin(bool_map).all():
            return lowered.map(bool_map).astype(int).to_numpy(), None
        numeric = pd.to_numeric(cleaned, errors="coerce")
    else:
        numeric = pd.to_numeric(series, errors="coerce")

    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    if numeric.isna().any():
        n_bad = int(numeric.isna().sum())
        return None, f"Ground-truth column contains {n_bad} non-numeric value(s)."

    if not numeric.isin([0, 1]).all():
        bad_vals = sorted({str(v) for v in numeric[~numeric.isin([0, 1])].unique()[:5]})
        return (
            None,
            f"Ground-truth column contains non-binary value(s): {', '.join(bad_vals)}. Expected only 0 or 1.",
        )

    return numeric.astype(int).to_numpy(), None


def inspect_data_quality(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = SENSOR_FEATURES,
    target_col: str = TARGET_COL,
) -> Dict[str, Any]:
    """Return a structured summary of shape, missing values, duplicates, and labels."""
    numeric_features = pd.DataFrame(
        {col: _coerce_finite_numeric(df[col]) for col in feature_cols if col in df.columns}
    )
    summary: Dict[str, Any] = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "missing_by_col": {col: int(df[col].isna().sum()) for col in df.columns},
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "feature_stats": numeric_features.describe().round(4).to_dict() if not numeric_features.empty else {},
    }
    if target_col in df.columns:
        counts = df[target_col].value_counts(dropna=False).to_dict()
        safe_counts: Dict[Union[int, str], int] = {}
        for k, v in counts.items():
            if pd.isna(k):
                key: Union[int, str] = "missing"
            elif isinstance(k, (bool, np.bool_)):
                key = int(k)
            elif isinstance(k, (int, np.integer)):
                key = int(k)
            elif isinstance(k, (float, np.floating)) and np.isfinite(k) and float(k).is_integer():
                key = int(k)
            else:
                key = str(k)
            safe_counts[key] = safe_counts.get(key, 0) + int(v)
        summary["label_counts"] = safe_counts
        y_parsed, _ = parse_binary_labels(df[target_col])
        if y_parsed is not None:
            summary["anomaly_rate"] = float(np.mean(y_parsed == 1))
        else:
            coerced_target = pd.to_numeric(df[target_col], errors="coerce")
            summary["anomaly_rate"] = float((coerced_target == 1).mean())
    else:
        summary["label_counts"] = None
        summary["anomaly_rate"] = None
    return summary


def clean_dataset(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = SENSOR_FEATURES,
    index_col: str = INDEX_COL,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Remove exact duplicate rows, sort chronologically, and coerce sensor features.

    Note: Missing values are NOT imputed here so that imputation statistics
    can be fitted exclusively on the training partition after splitting.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    if index_col in cleaned.columns:
        cleaned = cleaned.sort_values(by=index_col, kind="mergesort").reset_index(drop=True)

    for col in feature_cols:
        cleaned[col] = _coerce_finite_numeric(cleaned[col])

    missing_sensor_values = int(cleaned[list(feature_cols)].isna().sum().sum())
    report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "duplicates_removed": int(duplicates_removed),
        "missing_sensor_values": missing_sensor_values,
    }
    return cleaned, report


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.75,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a sequential dataset chronologically without shuffling."""
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be strictly between 0 and 1, got {train_ratio}")
    if len(df) < 2:
        raise ValueError(f"Dataset must have at least 2 rows to split, got {len(df)}")

    split_idx = int(len(df) * train_ratio)
    if split_idx <= 0 or split_idx >= len(df):
        raise ValueError(
            f"Invalid split index {split_idx} for dataset of length {len(df)}"
        )

    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
    return train_df, test_df


def fit_and_apply_imputation_and_scaling(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str] = SENSOR_FEATURES,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, Dict[str, float]]:
    """Fit median imputation and StandardScaler on train_df only, then transform both."""
    feature_list = list(feature_cols)
    X_train_df = train_df[feature_list].copy()
    X_test_df = test_df[feature_list].copy()

    train_medians: Dict[str, float] = {}
    for col in feature_list:
        X_train_df[col] = _coerce_finite_numeric(X_train_df[col])
        X_test_df[col] = _coerce_finite_numeric(X_test_df[col])
        med = float(X_train_df[col].median())
        if np.isnan(med):
            raise ValueError(f"Column '{col}' contains only NaN/non-finite values in training split.")
        train_medians[col] = med
        X_train_df[col] = X_train_df[col].fillna(med)
        X_test_df[col] = X_test_df[col].fillna(med)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df.to_numpy(dtype=np.float64))
    X_test_scaled = scaler.transform(X_test_df.to_numpy(dtype=np.float64))
    return X_train_scaled, X_test_scaled, scaler, train_medians


def transform_new_data(
    df: pd.DataFrame,
    scaler: StandardScaler,
    feature_cols: Sequence[str] = SENSOR_FEATURES,
    fallback_medians: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, int]:
    """Validate, impute missing sensor values, and scale new data with a fitted scaler.

    Returns
    -------
    X_scaled : np.ndarray
        Standardized feature matrix ready for model inference.
    n_imputed : int
        Total number of missing sensor cells imputed before scaling.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    feature_list = list(feature_cols)
    missing_cols = [col for col in feature_list if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required sensor columns for inference: {missing_cols}")

    work_df = df[feature_list].copy()
    for col in feature_list:
        work_df[col] = _coerce_finite_numeric(work_df[col])

    n_imputed = int(work_df.isna().sum().sum())
    if n_imputed > 0:
        for idx, col in enumerate(feature_list):
            if work_df[col].isna().any():
                if fallback_medians is not None and col in fallback_medians:
                    fill_val = float(fallback_medians[col])
                else:
                    col_med = work_df[col].median()
                    if pd.notna(col_med):
                        fill_val = float(col_med)
                    elif hasattr(scaler, "mean_") and len(scaler.mean_) > idx:
                        fill_val = float(scaler.mean_[idx])
                    else:
                        fill_val = 0.0
                work_df[col] = work_df[col].fillna(fill_val)

    X_scaled = scaler.transform(work_df.to_numpy(dtype=np.float64))
    return X_scaled, n_imputed


def preprocess_pipeline(
    raw_path: Union[str, Path],
    processed_path: Union[str, Path],
    scaler_path: Union[str, Path],
    train_ratio: float = 0.75,
    feature_cols: Sequence[str] = SENSOR_FEATURES,
    target_col: str = TARGET_COL,
) -> Dict[str, Any]:
    """Execute the full leak-free Phase 3 preprocessing pipeline and save artifacts."""
    feature_list = list(feature_cols)
    raw_df = load_raw_data(raw_path, required_features=feature_list)
    quality_summary = inspect_data_quality(raw_df, feature_cols=feature_list, target_col=target_col)
    cleaned_df, cleaning_report = clean_dataset(raw_df, feature_cols=feature_list)

    train_df, test_df = chronological_split(cleaned_df, train_ratio=train_ratio)
    X_train, X_test, scaler, train_medians = fit_and_apply_imputation_and_scaling(
        train_df, test_df, feature_cols=feature_list
    )

    y_train = (
        train_df[target_col].astype(int).to_numpy()
        if target_col in train_df.columns
        else None
    )
    y_test = (
        test_df[target_col].astype(int).to_numpy()
        if target_col in test_df.columns
        else None
    )

    # Assemble processed dataset preserving split membership and evaluation labels
    train_scaled_df = pd.DataFrame(X_train, columns=feature_list)
    test_scaled_df = pd.DataFrame(X_test, columns=feature_list)

    if INDEX_COL in train_df.columns:
        train_scaled_df.insert(0, INDEX_COL, train_df[INDEX_COL].to_numpy())
        test_scaled_df.insert(0, INDEX_COL, test_df[INDEX_COL].to_numpy())

    train_scaled_df["split"] = "train"
    test_scaled_df["split"] = "test"

    if target_col in train_df.columns:
        train_scaled_df[target_col] = y_train
        test_scaled_df[target_col] = y_test

    for mode_col in FAILURE_MODE_COLS:
        if mode_col in train_df.columns:
            train_scaled_df[mode_col] = train_df[mode_col].astype(int).to_numpy()
            test_scaled_df[mode_col] = test_df[mode_col].astype(int).to_numpy()

    processed_df = pd.concat([train_scaled_df, test_scaled_df], ignore_index=True)

    processed_out = Path(processed_path)
    processed_out.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(processed_out, index=False)

    scaler_out = Path(scaler_path)
    scaler_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_out)

    return {
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "train_df": train_df,
        "test_df": test_df,
        "processed_df": processed_df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "train_medians": train_medians,
        "quality_summary": quality_summary,
        "cleaning_report": cleaning_report,
    }

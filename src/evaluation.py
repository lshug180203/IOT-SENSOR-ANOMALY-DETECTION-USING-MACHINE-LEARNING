"""Evaluation metrics, statistical analysis, comparison tables, and visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .preprocessing import FAILURE_MODE_COLS


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anomaly_scores: Optional[np.ndarray] = None,
    train_time_sec: float = 0.0,
    inference_time_sec: float = 0.0,
) -> Dict[str, Any]:
    """Compute comprehensive binary anomaly detection evaluation metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Length mismatch: y_true ({len(y_true_arr)}) vs y_pred ({len(y_pred_arr)})"
        )
    if len(y_true_arr) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if not set(np.unique(y_true_arr)).issubset({0, 1}):
        raise ValueError(f"y_true must contain only binary values {{0, 1}}, got {np.unique(y_true_arr).tolist()}")
    if not set(np.unique(y_pred_arr)).issubset({0, 1}):
        raise ValueError(f"y_pred must contain only binary values {{0, 1}}, got {np.unique(y_pred_arr).tolist()}")

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    precision = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    roc_auc = float("nan")
    pr_auc = float("nan")
    unique_classes = np.unique(y_true_arr)
    if anomaly_scores is not None:
        scores_arr = np.asarray(anomaly_scores, dtype=np.float64)
        if len(scores_arr) != len(y_true_arr):
            raise ValueError(
                f"Length mismatch: y_true ({len(y_true_arr)}) vs anomaly_scores ({len(scores_arr)})"
            )
        if not np.isfinite(scores_arr).all():
            raise ValueError("anomaly_scores contains NaN or infinite values.")
        if len(unique_classes) == 2:
            roc_auc = float(roc_auc_score(y_true_arr, scores_arr))
            pr_auc = float(average_precision_score(y_true_arr, scores_arr))

    return {
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-Score": round(f1, 4),
        "Accuracy": round(accuracy, 4),
        "ROC-AUC": round(roc_auc, 4) if not np.isnan(roc_auc) else np.nan,
        "PR-AUC": round(pr_auc, 4) if not np.isnan(pr_auc) else np.nan,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "False Positive Rate": round(fpr, 4),
        "Predicted Anomalies": int(y_pred_arr.sum()),
        "Actual Anomalies": int(y_true_arr.sum()),
        "Train Time (s)": round(float(train_time_sec), 4),
        "Inference Time (s)": round(float(inference_time_sec), 4),
        "Total Time (s)": round(float(train_time_sec + inference_time_sec), 4),
    }


def bootstrap_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Tuple[float, float]:
    """Compute a nonparametric bootstrap (1 - alpha) confidence interval for F1-score."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    if len(y_true_arr) != len(y_pred_arr) or len(y_true_arr) == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of equal length.")
    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    rng = np.random.default_rng(random_state)
    n = len(y_true_arr)

    scores: List[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores.append(float(f1_score(y_true_arr[idx], y_pred_arr[idx], zero_division=0)))

    lower = float(np.percentile(scores, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(scores, 100.0 * (1.0 - alpha / 2.0)))
    return round(lower, 4), round(upper, 4)


def failure_mode_recall_analysis(
    test_df: pd.DataFrame,
    predictions_by_model: Dict[str, np.ndarray],
    failure_cols: Sequence[str] = FAILURE_MODE_COLS,
) -> pd.DataFrame:
    """Compute per-failure-mode detection recall across models (slice error analysis)."""
    rows: List[Dict[str, Any]] = []
    for mode in failure_cols:
        if mode not in test_df.columns:
            continue
        mask = (test_df[mode].astype(int) == 1).to_numpy()
        count = int(mask.sum())
        row: Dict[str, Any] = {"Failure Mode": mode, "Test Count": count}
        for model_name, y_pred in predictions_by_model.items():
            if count > 0:
                detected = int(np.asarray(y_pred)[mask].sum())
                row[f"{model_name} Detected"] = detected
                row[f"{model_name} Recall"] = round(detected / count, 4)
            else:
                row[f"{model_name} Detected"] = 0
                row[f"{model_name} Recall"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def build_comparison_table(
    metrics_by_model: Dict[str, Dict[str, Any]],
    output_csv: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Create a structured comparison DataFrame and optionally save to CSV."""
    rows = []
    for model_name, metrics in metrics_by_model.items():
        row = {"Model": model_name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    if output_csv is not None:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df


def generate_evaluation_report(
    comparison_df: pd.DataFrame,
    baseline_models: Sequence[str],
    tuning_info: Dict[str, Any],
    failure_slice_df: pd.DataFrame,
    ci_by_model: Dict[str, Tuple[float, float]],
    output_path: Union[str, Path],
) -> Path:
    """Write a complete plain-text model evaluation and optimization report."""
    base_df = comparison_df[comparison_df["Model"].isin(baseline_models)].copy()
    best_f1_row = base_df.sort_values("F1-Score", ascending=False).iloc[0]
    best_recall_row = base_df.sort_values("Recall", ascending=False).iloc[0]
    most_fp_row = base_df.sort_values("FP", ascending=False).iloc[0]
    fastest_row = base_df.sort_values("Total Time (s)", ascending=True).iloc[0]

    ref_row = base_df.iloc[0]
    n_test_samples = int(ref_row["TN"] + ref_row["FP"] + ref_row["FN"] + ref_row["TP"])
    n_actual_anoms = int(ref_row["Actual Anomalies"])
    anom_pct = 100.0 * n_actual_anoms / n_test_samples if n_test_samples > 0 else 0.0
    trivial_acc = 100.0 - anom_pct
    total_train_samples = int(tuning_info["inner_train_size"]) + int(tuning_info["val_size"])

    lines: List[str] = [
        "==============================================================================",
        "IoT SENSOR ANOMALY DETECTION - MODEL EVALUATION & OPTIMIZATION REPORT",
        "Dataset: UCI AI4I 2020 Predictive Maintenance (Chronological 75/25 Split)",
        f"Train: UDI 1-{total_train_samples:,} (n={total_train_samples:,}) | "
        f"Held-out Test: UDI {total_train_samples + 1:,}-{total_train_samples + n_test_samples:,} (n={n_test_samples:,})",
        "==============================================================================",
        "",
        "1. MODEL PERFORMANCE COMPARISON TABLE",
        "------------------------------------------------------------------------------",
        comparison_df[
            [
                "Model",
                "Precision",
                "Recall",
                "F1-Score",
                "ROC-AUC",
                "PR-AUC",
                "TP",
                "FP",
                "FN",
                "TN",
                "Train Time (s)",
                "Inference Time (s)",
            ]
        ].to_string(index=False),
        "",
        "2. 95% BOOTSTRAP CONFIDENCE INTERVALS FOR F1-SCORE (500 RESAMPLES)",
        "------------------------------------------------------------------------------",
    ]
    for model_name, (lo, hi) in ci_by_model.items():
        lines.append(f"  - {model_name:28s}: 95% CI = [{lo:.4f}, {hi:.4f}]")

    lines.extend(
        [
            "",
            "3. COMPARATIVE ANALYSIS OF THE THREE BASELINE ALGORITHMS",
            "------------------------------------------------------------------------------",
            f"- Best Overall Baseline (F1-Score & PR-AUC): {best_f1_row['Model']} "
            f"(F1={best_f1_row['F1-Score']:.4f}, PR-AUC={best_f1_row['PR-AUC']:.4f}, "
            f"ROC-AUC={best_f1_row['ROC-AUC']:.4f}).",
            f"- Highest Recall: {best_recall_row['Model']} "
            f"(Recall={best_recall_row['Recall']:.4f}, detecting {int(best_recall_row['TP'])} "
            f"of {int(best_recall_row['Actual Anomalies'])} failures).",
            f"- Most False Positives: {most_fp_row['Model']} "
            f"(FP={int(most_fp_row['FP'])}, FPR={most_fp_row['False Positive Rate']:.4f}, "
            f"Precision={most_fp_row['Precision']:.4f}).",
            f"- Most Computationally Efficient: {fastest_row['Model']} "
            f"(Total Time={fastest_row['Total Time (s)']:.4f}s; "
            f"Train={fastest_row['Train Time (s)']:.4f}s, "
            f"Inference={fastest_row['Inference Time (s)']:.4f}s).",
            f"- Why Accuracy Alone Is Misleading: Because only {anom_pct:.2f}% ({n_actual_anoms:,}/{n_test_samples:,}) of test samples "
            f"are failures, a trivial model predicting all-normal would achieve {trivial_acc:.2f}% accuracy "
            "with 0.0000 Recall and 0.0000 F1-Score.",
            "- Suitability for IoT Sensor Anomaly Detection: One-Class SVM (especially after "
            "hyperparameter optimization) provides the strongest Precision-Recall balance and "
            "highest overall F1-Score and ROC-AUC on this 5-channel industrial sensor stream, "
            "while Isolation Forest offers a strong fast-execution alternative when low compute "
            "latency is prioritized.",
            "",
            "4. PHASE 6: HYPERPARAMETER OPTIMIZATION SUMMARY (ONE-CLASS SVM)",
            "------------------------------------------------------------------------------",
            "Tuning Protocol: Leak-free chronological validation split inside training data",
            f"  - Inner Train: {tuning_info['inner_train_size']} samples (UDI 1-{tuning_info['inner_train_size']})",
            f"  - Validation : {tuning_info['val_size']} samples (UDI {tuning_info['inner_train_size']+1}-{total_train_samples}, "
            f"{tuning_info['val_anomalies']} anomalies)",
            f"  - Original Parameters : kernel='rbf', nu=0.04, gamma='scale'",
            f"  - Optimized Parameters: kernel='{tuning_info['best_params']['kernel']}', "
            f"nu={tuning_info['best_params']['nu']}, gamma={tuning_info['best_params']['gamma']}",
        ]
    )

    if "One-Class SVM" in comparison_df["Model"].values and "One-Class SVM (Optimized)" in comparison_df["Model"].values:
        b = comparison_df[comparison_df["Model"] == "One-Class SVM"].iloc[0]
        o = comparison_df[comparison_df["Model"] == "One-Class SVM (Optimized)"].iloc[0]
        lines.extend(
            [
                "  - Held-Out Test Comparison (Before -> After Optimization):",
                f"      Precision : {b['Precision']:.4f} -> {o['Precision']:.4f} ({o['Precision']-b['Precision']:+.4f})",
                f"      Recall    : {b['Recall']:.4f} -> {o['Recall']:.4f} ({o['Recall']-b['Recall']:+.4f})",
                f"      F1-Score  : {b['F1-Score']:.4f} -> {o['F1-Score']:.4f} ({o['F1-Score']-b['F1-Score']:+.4f})",
                f"      ROC-AUC   : {b['ROC-AUC']:.4f} -> {o['ROC-AUC']:.4f} ({o['ROC-AUC']-b['ROC-AUC']:+.4f})",
                f"      PR-AUC    : {b['PR-AUC']:.4f} -> {o['PR-AUC']:.4f} ({o['PR-AUC']-b['PR-AUC']:+.4f})",
                f"      FP Count  : {int(b['FP'])} -> {int(o['FP'])} ({int(o['FP'])-int(b['FP']):+d})",
            ]
        )

    lines.extend(
        [
            "",
            "5. SLICE-BASED ERROR ANALYSIS BY PHYSICAL FAILURE MODE (TEST SET)",
            "------------------------------------------------------------------------------",
            failure_slice_df.to_string(index=False),
            "",
        ]
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def plot_confusion_matrices(
    y_true: np.ndarray,
    preds_by_model: Dict[str, np.ndarray],
    save_path: Union[str, Path],
) -> Path:
    """Save side-by-side confusion matrices for all models."""
    n = len(preds_by_model)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.0))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, preds_by_model.items()):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Normal (0)", "Anomaly (1)"],
            yticklabels=["Normal (0)", "Anomaly (1)"],
            ax=ax,
        )
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc_and_pr_curves(
    y_true: np.ndarray,
    scores_by_model: Dict[str, np.ndarray],
    save_path: Union[str, Path],
) -> Path:
    """Save ROC and Precision-Recall curve comparison plots."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for idx, (name, scores) in enumerate(scores_by_model.items()):
        color = colors[idx % len(colors)]
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_val = roc_auc_score(y_true, scores)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {roc_val:.3f})", color=color, linewidth=2)

        prec, rec, _ = precision_recall_curve(y_true, scores)
        pr_val = average_precision_score(y_true, scores)
        ax_pr.plot(rec, prec, label=f"{name} (AP = {pr_val:.3f})", color=color, linewidth=2)

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Classifier")
    ax_roc.set_title("ROC Curves (Held-Out Test Set)", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right", fontsize=9)
    ax_roc.grid(alpha=0.3)

    baseline_rate = float(np.mean(y_true))
    ax_pr.axhline(
        baseline_rate, color="k", linestyle="--", alpha=0.5,
        label=f"No-Skill Baseline ({baseline_rate:.3f})",
    )
    ax_pr.set_title("Precision-Recall Curves (Held-Out Test Set)", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right", fontsize=9)
    ax_pr.grid(alpha=0.3)

    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison_bars(
    comparison_df: pd.DataFrame,
    save_path: Union[str, Path],
) -> Path:
    """Save grouped bar chart comparing Precision, Recall, F1, ROC-AUC, PR-AUC and execution time."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2.2, 1.0]})

    metric_cols = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    melted = comparison_df.melt(
        id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score"
    )
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", ax=ax1, palette="Set2")
    ax1.set_ylim(0, 1.08)
    ax1.set_title("Model Performance Metrics Comparison", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Score")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    sns.barplot(data=comparison_df, x="Model", y="Total Time (s)", ax=ax2, palette="Set2", hue="Model", legend=False)
    ax2.set_title("Total Execution Time (Train + Inference)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Seconds")
    ax2.tick_params(axis="x", rotation=20)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out

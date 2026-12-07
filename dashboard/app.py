"""Interactive Streamlit + Plotly dashboard for IoT Sensor Anomaly Detection.

Dataset-driven industrial monitoring demonstration using pre-trained
Scikit-learn models (Isolation Forest, One-Class SVM, Local Outlier Factor,
and Optimized One-Class SVM) and a train-fitted StandardScaler.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection import load_model, predict_anomalies
from src.evaluation import compute_metrics
from src.preprocessing import (
    SENSOR_FEATURES,
    TARGET_COL,
    inspect_data_quality,
    parse_binary_labels,
    transform_new_data,
)

MODELS_DIR = PROJECT_ROOT / "models"
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_FILES: Dict[str, Path] = {
    "One-Class SVM (Optimized)": MODELS_DIR / "one_class_svm_optimized.pkl",
    "One-Class SVM": MODELS_DIR / "one_class_svm.pkl",
    "Isolation Forest": MODELS_DIR / "isolation_forest.pkl",
    "Local Outlier Factor": MODELS_DIR / "lof.pkl",
}

st.set_page_config(
    page_title="IoT sensor anomaly detection dashboard",
    page_icon=":material/sensors:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(max_entries=1)
def load_artifacts() -> Tuple[Optional[object], Dict[str, object]]:
    """Load the saved StandardScaler and all available pre-trained ML models."""
    scaler_path = MODELS_DIR / "scaler.pkl"
    if not scaler_path.exists():
        return None, {}
    scaler = load_model(scaler_path)
    models: Dict[str, object] = {}
    for name, path in MODEL_FILES.items():
        if path.exists():
            models[name] = load_model(path)
    return scaler, models


@st.cache_data(max_entries=4)
def load_default_dataset(subset: str) -> Optional[pd.DataFrame]:
    """Load the bundled UCI AI4I 2020 dataset (held-out test split or full dataset)."""
    raw_path = DATASET_DIR / "raw_data.csv"
    if not raw_path.exists():
        return None
    df = pd.read_csv(raw_path)
    if subset == "Held-out test split (UDI 7,501-10,000)":
        split_idx = int(len(df) * 0.75)
        return df.iloc[split_idx:].reset_index(drop=True)
    return df


@st.cache_data(max_entries=2)
def load_comparison_table() -> Optional[pd.DataFrame]:
    """Load pre-computed model comparison metrics from Phase 5 & Phase 6."""
    path = RESULTS_DIR / "model_comparison.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data(max_entries=1)
def get_training_medians() -> Dict[str, float]:
    """Compute fallback medians strictly from the training portion of raw_data.csv."""
    raw_path = DATASET_DIR / "raw_data.csv"
    if not raw_path.exists():
        return {}
    raw = pd.read_csv(raw_path)
    if not all(col in raw.columns for col in SENSOR_FEATURES):
        return {}
    train_part = raw.iloc[: int(len(raw) * 0.75)]
    return {col: float(pd.to_numeric(train_part[col], errors="coerce").median()) for col in SENSOR_FEATURES}


def _coerce_sensor_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with sensor columns coerced to finite float64 (non-numeric/inf -> NaN)."""
    out = df.copy()
    for col in SENSOR_FEATURES:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out


def run_inference(
    df: pd.DataFrame,
    model_name: str,
    scaler: object,
    models: Dict[str, object],
    train_medians: Dict[str, float],
) -> Tuple[pd.DataFrame, Optional[Dict[str, object]], Optional[np.ndarray], Optional[str], int, float]:
    """Scale features, run selected model inference, and compute evaluation metrics if labels exist."""
    X_scaled, n_imputed = transform_new_data(
        df,
        scaler=scaler,
        feature_cols=SENSOR_FEATURES,
        fallback_medians=train_medians or None,
    )
    y_pred, scores, inf_time = predict_anomalies(models[model_name], X_scaled)

    result_df = _coerce_sensor_columns(df)
    result_df["Predicted Anomaly"] = y_pred
    result_df["Status"] = np.where(y_pred == 1, "Anomaly", "Normal")
    result_df["Anomaly Score"] = np.round(scores, 4)

    metrics = None
    y_true: Optional[np.ndarray] = None
    label_warning: Optional[str] = None
    if TARGET_COL in df.columns:
        y_true, label_warning = parse_binary_labels(df[TARGET_COL])
        if y_true is not None:
            result_df[TARGET_COL] = y_true
            metrics = compute_metrics(
                y_true=y_true,
                y_pred=y_pred,
                anomaly_scores=scores,
                train_time_sec=0.0,
                inference_time_sec=inf_time,
            )
    return result_df, metrics, y_true, label_warning, n_imputed, inf_time


# ---------------------------------------------------------------------------
# Load Artifacts & Guard Missing Model Files
# ---------------------------------------------------------------------------
scaler, models = load_artifacts()
if scaler is None or not models:
    st.title("IoT sensor anomaly detection monitoring dashboard", anchor=False)
    st.error(
        "Required trained model artifacts (`models/scaler.pkl` and trained `.pkl` models) were not found. "
        "Run `notebooks/02_data_preprocessing.ipynb` and `notebooks/03_model_training.ipynb` first to generate them.",
        title="Missing trained artifacts",
        icon=":material/error:",
    )
    st.stop()

train_medians = get_training_medians()
comparison_df = load_comparison_table()

with st.sidebar:
    st.header("Monitoring controls", anchor=False)
    st.caption("Dataset-driven ML demonstration (offline CSV analysis, not live hardware).")

    data_source = st.segmented_control(
        "Dataset source",
        options=["Built-in dataset", "Upload CSV"],
        default="Built-in dataset",
        key="data_source",
    )
    if data_source is None:
        data_source = "Built-in dataset"

    uploaded_file = None
    builtin_subset = "Held-out test split (UDI 7,501-10,000)"
    if data_source == "Built-in dataset":
        builtin_subset = st.selectbox(
            "Built-in dataset partition",
            options=[
                "Held-out test split (UDI 7,501-10,000)",
                "Full UCI AI4I 2020 dataset (10,000 rows)",
            ],
            key="builtin_subset",
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload IoT sensor CSV file",
            type=["csv"],
            help=(
                "CSV must contain the 5 sensor columns: Air temperature [K], "
                "Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]. "
                "Optional ground-truth column: Machine failure (0 or 1)."
            ),
            key="csv_uploader",
        )

    available_model_names = list(models.keys())
    selected_model = st.selectbox(
        "Trained anomaly detection model",
        options=available_model_names,
        index=0,
        key="selected_model",
    )

    selected_sensor = st.selectbox(
        "Primary sensor channel for plots",
        options=SENSOR_FEATURES,
        index=3,
        key="selected_sensor",
    )

    section = st.radio(
        "Dashboard section",
        options=[
            "1. Project overview",
            "2. Dataset overview",
            "3. Sensor data visualization",
            "4. Anomaly detection results",
            "5. Model performance comparison",
            "6. Confusion matrix",
            "7. Anomaly statistics",
        ],
        key="active_section",
    )

# ---------------------------------------------------------------------------
# Load active dataset with strict validation
# ---------------------------------------------------------------------------
active_df: Optional[pd.DataFrame] = None
dataset_label = builtin_subset

if data_source == "Upload CSV":
    if uploaded_file is None:
        st.info(
            "Upload a CSV file in the sidebar to run anomaly detection on custom sensor data, "
            "or switch to Built-in dataset to explore the UCI AI4I 2020 benchmark.",
            title="Waiting for CSV upload",
            icon=":material/upload_file:",
        )
        st.stop()
    try:
        active_df = pd.read_csv(uploaded_file)
        dataset_label = f"Uploaded file: {uploaded_file.name}"
    except Exception as exc:
        st.error(
            f"Could not read the uploaded CSV file: {exc}",
            title="Invalid CSV file",
            icon=":material/error:",
        )
        st.stop()
else:
    active_df = load_default_dataset(builtin_subset)
    if active_df is None:
        st.error(
            "Bundled dataset file (`dataset/raw_data.csv`) was not found. "
            "Switch to Upload CSV in the sidebar or restore `dataset/raw_data.csv`.",
            title="Built-in dataset unavailable",
            icon=":material/error:",
        )
        st.stop()

missing_required = [col for col in SENSOR_FEATURES if col not in active_df.columns]
if active_df.empty or missing_required:
    st.error(
        f"Dataset is empty or missing required sensor columns: {missing_required}. "
        f"Required columns are: {SENSOR_FEATURES}",
        title="Schema validation error",
        icon=":material/error:",
    )
    st.stop()

result_df, eval_metrics, y_true_parsed, label_warning, n_imputed, inf_time = run_inference(
    active_df, selected_model, scaler, models, train_medians
)
numeric_sensor_df = result_df[SENSOR_FEATURES]

x_axis_col = "UDI" if "UDI" in result_df.columns else None
if x_axis_col is None:
    result_df = result_df.copy()
    result_df["Sample Index"] = np.arange(1, len(result_df) + 1)
    x_axis_col = "Sample Index"

n_total = len(result_df)
n_detected = int(result_df["Predicted Anomaly"].sum())
detected_rate = 100.0 * n_detected / n_total

# ---------------------------------------------------------------------------
# Top Header & KPI Strip
# ---------------------------------------------------------------------------
st.title("IoT sensor anomaly detection monitoring dashboard", anchor=False)
st.caption(
    f"Active dataset: {dataset_label} ({n_total:,} readings) | "
    f"Selected model: {selected_model} | Inference latency: {inf_time * 1000:.1f} ms"
)

if n_imputed > 0:
    st.warning(
        f"Imputed {n_imputed} missing or non-numeric/non-finite sensor values using training-split medians prior to scaling.",
        title="Missing or invalid sensor readings handled",
        icon=":material/healing:",
    )

if label_warning is not None:
    st.warning(
        f"Ground-truth evaluation skipped for '{TARGET_COL}': {label_warning} "
        "Running in unsupervised inference mode.",
        title="Ground-truth labels skipped",
        icon=":material/warning:",
    )

with st.container(horizontal=True):
    st.metric("Total sensor readings", f"{n_total:,}", border=True)
    st.metric("Detected anomalies", f"{n_detected:,}", border=True)
    st.metric("Detected anomaly rate", f"{detected_rate:.2f}%", border=True)
    if eval_metrics is not None:
        st.metric("F1-score (ground truth)", f"{eval_metrics['F1-Score']:.4f}", border=True)
    else:
        st.metric("Ground-truth labels", "Not provided", border=True)

# ---------------------------------------------------------------------------
# Section 1: Project Overview
# ---------------------------------------------------------------------------
if section == "1. Project overview":
    with st.container(border=True):
        st.subheader("1. Project overview", anchor=False)
        st.markdown(
            """
            **Project title:** IoT Sensor Anomaly Detection Using Machine Learning Algorithms  
            **Scope:** Intermediate-level machine learning system for detecting abnormal industrial
            machine sensor readings using unsupervised anomaly detection algorithms.

            **Important operational note:** This dashboard is a **dataset-driven offline demonstration**
            operating on historical or uploaded CSV sensor logs; it is **not** a live ESP32/MQTT hardware telemetry system.

            **End-to-end machine learning pipeline:**
            1. **Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset (10,000 sequential records, 5 physical sensor channels, 3.39% ground-truth failure rate).
            2. **Leak-free preprocessing:** Chronological 75% / 25% split (`UDI 1–7,500` train, `UDI 7,501–10,000` test) with `StandardScaler` fitted strictly on training data.
            3. **Three unsupervised algorithms:** Isolation Forest, One-Class SVM, and Local Outlier Factor (`novelty=True`), trained without failure labels.
            4. **Hyperparameter optimization:** Leak-free internal chronological validation split (`UDI 6,001–7,500`) tuning One-Class SVM to `nu=0.06, gamma=0.1`.
            """
        )

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("**Monitored sensor channels (5 features)**")
            sensor_meta = pd.DataFrame(
                [
                    {"Sensor": "Air temperature [K]", "Physical Quantity": "Ambient thermal sensor", "Unit": "Kelvin (K)"},
                    {"Sensor": "Process temperature [K]", "Physical Quantity": "Machine thermal sensor", "Unit": "Kelvin (K)"},
                    {"Sensor": "Rotational speed [rpm]", "Physical Quantity": "Spindle tachometer", "Unit": "rpm"},
                    {"Sensor": "Torque [Nm]", "Physical Quantity": "Shaft torque transducer", "Unit": "Newton-meter (Nm)"},
                    {"Sensor": "Tool wear [min]", "Physical Quantity": "Cumulative cutting wear", "Unit": "Minutes (min)"},
                ]
            )
            st.dataframe(
                sensor_meta,
                hide_index=True,
                width="stretch",
                alt="Description of the five monitored industrial sensor channels and their measurement units",
            )
    with col_right:
        with st.container(border=True):
            st.markdown("**Loaded model artifacts**")
            artifact_rows = [
                {"Artifact": name, "File": path.name, "Status": "Loaded" if name in models else "Missing"}
                for name, path in MODEL_FILES.items()
            ]
            artifact_rows.append({"Artifact": "Feature Scaler", "File": "scaler.pkl", "Status": "Loaded"})
            st.dataframe(
                pd.DataFrame(artifact_rows),
                hide_index=True,
                width="stretch",
                alt="Status of serialized Scikit-learn models and StandardScaler loaded from disk",
            )

# ---------------------------------------------------------------------------
# Section 2: Dataset Overview
# ---------------------------------------------------------------------------
elif section == "2. Dataset overview":
    quality = inspect_data_quality(active_df)

    with st.container(border=True):
        st.subheader("2. Dataset overview", anchor=False)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{quality['n_rows']:,}", border=True)
        c2.metric("Columns", f"{quality['n_cols']}", border=True)
        c3.metric("Missing cells", f"{quality['total_missing']:,}", border=True)
        c4.metric("Duplicate rows", f"{quality['duplicate_rows']:,}", border=True)

    with st.container(border=True):
        st.markdown("**Descriptive statistics of sensor features**")
        stats_df = numeric_sensor_df.describe().T.round(3).reset_index().rename(columns={"index": "Sensor Feature"})
        st.dataframe(
            stats_df,
            hide_index=True,
            width="stretch",
            alt="Descriptive statistics including count, mean, standard deviation, quartiles, and range for all five sensors",
        )

    with st.container(border=True):
        st.markdown("**Sample sensor readings (first 200 rows)**")
        st.dataframe(
            active_df.head(200),
            hide_index=True,
            width="stretch",
            alt="Preview table of the first 200 raw sensor readings in the active dataset",
        )

# ---------------------------------------------------------------------------
# Section 3: Sensor Data Visualization
# ---------------------------------------------------------------------------
elif section == "3. Sensor data visualization":
    st.subheader("3. Sensor data visualization", anchor=False)

    with st.container(border=True):
        st.markdown(f"**Sequential trend: {selected_sensor}**")
        fig_ts = px.line(
            result_df,
            x=x_axis_col,
            y=selected_sensor,
            title=f"{selected_sensor} across sequential samples",
        )
        fig_ts.update_traces(line=dict(color="#2b6cb0", width=1.4))
        fig_ts.update_layout(height=380, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(
            fig_ts,
            width="stretch",
            alt=f"Sequential trend of {selected_sensor} across {n_total} sensor readings",
        )

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown(f"**Distribution histogram: {selected_sensor}**")
            fig_hist = px.histogram(
                result_df,
                x=selected_sensor,
                nbins=40,
                marginal="box",
                color_discrete_sequence=["#3182ce"],
            )
            fig_hist.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(
                fig_hist,
                width="stretch",
                alt=f"Distribution histogram and marginal boxplot of {selected_sensor}",
            )

    with col2:
        with st.container(border=True):
            st.markdown("**Inter-sensor correlation matrix**")
            corr_df = numeric_sensor_df.corr().round(2)
            fig_corr = px.imshow(
                corr_df,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
            )
            fig_corr.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(
                fig_corr,
                width="stretch",
                alt="Correlation heatmap showing strong positive thermal coupling and strong negative speed-torque correlation",
            )

# ---------------------------------------------------------------------------
# Section 4: Anomaly Detection Results
# ---------------------------------------------------------------------------
elif section == "4. Anomaly detection results":
    st.subheader(f"4. Anomaly detection results — {selected_model}", anchor=False)

    if eval_metrics is not None:
        with st.container(horizontal=True):
            st.metric("Precision", f"{eval_metrics['Precision']:.4f}", border=True)
            st.metric("Recall", f"{eval_metrics['Recall']:.4f}", border=True)
            st.metric("F1-score", f"{eval_metrics['F1-Score']:.4f}", border=True)
            roc_txt = f"{eval_metrics['ROC-AUC']:.4f}" if pd.notna(eval_metrics["ROC-AUC"]) else "N/A"
            pr_txt = f"{eval_metrics['PR-AUC']:.4f}" if pd.notna(eval_metrics["PR-AUC"]) else "N/A"
            st.metric("ROC-AUC", roc_txt, border=True)
            st.metric("PR-AUC", pr_txt, border=True)
    else:
        if label_warning is None:
            st.info(
                "No binary ground-truth 'Machine failure' column found in this CSV. "
                "Showing unsupervised anomaly detections and anomaly scores only.",
                title="Unlabeled inference mode",
                icon=":material/info:",
            )

    with st.container(border=True):
        st.markdown(f"**Detected anomalies highlighted on {selected_sensor}**")
        normal_df = result_df[result_df["Predicted Anomaly"] == 0]
        anom_df = result_df[result_df["Predicted Anomaly"] == 1]

        fig_det = go.Figure()
        fig_det.add_trace(
            go.Scatter(
                x=result_df[x_axis_col],
                y=result_df[selected_sensor],
                mode="lines",
                name="Sensor trace",
                line=dict(color="#718096", width=1.1),
                opacity=0.8,
            )
        )
        fig_det.add_trace(
            go.Scatter(
                x=anom_df[x_axis_col],
                y=anom_df[selected_sensor],
                mode="markers",
                name=f"Detected anomaly ({len(anom_df)})",
                marker=dict(color="#e53e3e", size=8, symbol="diamond"),
            )
        )
        if y_true_parsed is not None:
            gt_anom = result_df[y_true_parsed == 1]
            fig_det.add_trace(
                go.Scatter(
                    x=gt_anom[x_axis_col],
                    y=gt_anom[selected_sensor],
                    mode="markers",
                    name=f"Ground-truth failure ({len(gt_anom)})",
                    marker=dict(color="#1a202c", size=9, symbol="x-thin", line=dict(width=1.5, color="#1a202c")),
                )
            )
        fig_det.update_layout(
            xaxis_title=x_axis_col,
            yaxis_title=selected_sensor,
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(
            fig_det,
            width="stretch",
            alt=f"{selected_model} highlighted {len(anom_df)} anomalies along the {selected_sensor} sequence",
        )

    with st.container(border=True):
        st.markdown("**Continuous anomaly score timeline (higher = more anomalous)**")
        fig_score = go.Figure()
        fig_score.add_trace(
            go.Scatter(
                x=result_df[x_axis_col],
                y=result_df["Anomaly Score"],
                mode="lines",
                name="Anomaly score",
                line=dict(color="#3182ce", width=1.2),
            )
        )
        fig_score.add_hline(y=0.0, line_dash="dash", line_color="#e53e3e", annotation_text="Decision boundary (0.0)")
        fig_score.update_layout(
            xaxis_title=x_axis_col,
            yaxis_title="Anomaly score (-decision_function)",
            height=300,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(
            fig_score,
            width="stretch",
            alt=f"Continuous anomaly score trajectory for {selected_model} with zero threshold line",
        )

    with st.container(border=True):
        st.markdown(f"**Flagged anomalous readings ({len(anom_df):,} rows, sorted by highest anomaly score)**")
        display_cols = [x_axis_col] + SENSOR_FEATURES + ["Anomaly Score", "Status"]
        if TARGET_COL in result_df.columns:
            display_cols.append(TARGET_COL)
        flagged = anom_df[display_cols].sort_values("Anomaly Score", ascending=False)
        st.dataframe(
            flagged,
            hide_index=True,
            width="stretch",
            alt="Table of sensor readings flagged as anomalous sorted by descending anomaly score",
        )
        st.download_button(
            "Download detected anomalies (CSV)",
            data=flagged.to_csv(index=False).encode("utf-8"),
            file_name=f"detected_anomalies_{selected_model.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            icon=":material/download:",
        )

# ---------------------------------------------------------------------------
# Section 5: Model Performance Comparison
# ---------------------------------------------------------------------------
elif section == "5. Model performance comparison":
    st.subheader("5. Model performance comparison", anchor=False)

    if data_source == "Upload CSV" and y_true_parsed is not None:
        with st.container(border=True):
            st.markdown(f"**Live multi-model evaluation on {dataset_label} (n = {n_total:,})**")
            X_live, _ = transform_new_data(
                active_df,
                scaler=scaler,
                feature_cols=SENSOR_FEATURES,
                fallback_medians=train_medians or None,
            )
            live_rows = []
            for m_name, m_obj in models.items():
                yp_m, sc_m, it_m = predict_anomalies(m_obj, X_live)
                m_metrics = compute_metrics(
                    y_true=y_true_parsed,
                    y_pred=yp_m,
                    anomaly_scores=sc_m,
                    train_time_sec=0.0,
                    inference_time_sec=it_m,
                )
                row = {"Model": m_name}
                row.update(m_metrics)
                live_rows.append(row)
            live_comp_df = pd.DataFrame(live_rows)
            live_cols = [
                "Model", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC",
                "TP", "FP", "FN", "TN", "Inference Time (s)",
            ]
            st.dataframe(
                live_comp_df[live_cols],
                hide_index=True,
                width="stretch",
                alt=f"Live comparison of all loaded anomaly detection models evaluated on {dataset_label}",
            )

    if comparison_df is None:
        st.warning(
            "Pre-computed model comparison file (results/model_comparison.csv) was not found. "
            "Run notebooks/04_model_evaluation.ipynb first.",
            title="Comparison table unavailable",
            icon=":material/warning:",
        )
    else:
        with st.container(border=True):
            st.markdown("**Held-out chronological test set benchmark (UDI 7,501–10,000, n = 2,500, 55 failures)**")
            show_cols = [
                "Model", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC",
                "TP", "FP", "FN", "TN", "Train Time (s)", "Inference Time (s)",
            ]
            st.dataframe(
                comparison_df[show_cols],
                hide_index=True,
                width="stretch",
                alt="Benchmark comparison table of Precision, Recall, F1-Score, ROC-AUC, PR-AUC, confusion counts, and timings",
            )

        col1, col2 = st.columns([2, 1])
        with col1:
            with st.container(border=True):
                st.markdown("**Evaluation metrics by algorithm**")
                melted = comparison_df.melt(
                    id_vars="Model",
                    value_vars=["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_bar = px.bar(
                    melted,
                    x="Metric",
                    y="Score",
                    color="Model",
                    barmode="group",
                    range_y=[0, 1.05],
                    text_auto=".3f",
                )
                fig_bar.update_layout(height=400, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(
                    fig_bar,
                    width="stretch",
                    alt="Grouped bar chart comparing Precision, Recall, F1-Score, ROC-AUC, and PR-AUC across all models",
                )
        with col2:
            with st.container(border=True):
                st.markdown("**Execution time (seconds)**")
                fig_time = px.bar(
                    comparison_df,
                    x="Model",
                    y="Total Time (s)",
                    color="Model",
                    text_auto=".3f",
                )
                fig_time.update_layout(height=400, showlegend=False, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(
                    fig_time,
                    width="stretch",
                    alt="Total training plus inference execution time in seconds for each model",
                )

# ---------------------------------------------------------------------------
# Section 6: Confusion Matrix
# ---------------------------------------------------------------------------
elif section == "6. Confusion matrix":
    st.subheader(f"6. Confusion matrix — {selected_model}", anchor=False)

    if eval_metrics is None or y_true_parsed is None:
        st.info(
            "A confusion matrix requires a valid binary ground-truth 'Machine failure' column (0 or 1) in the active dataset.",
            title="Ground-truth labels required",
            icon=":material/info:",
        )
    else:
        cm = confusion_matrix(
            y_true_parsed,
            result_df["Predicted Anomaly"].to_numpy(),
            labels=[0, 1],
        )
        col1, col2 = st.columns([1.3, 1])
        with col1:
            with st.container(border=True):
                fig_cm = px.imshow(
                    cm,
                    x=["Predicted Normal (0)", "Predicted Anomaly (1)"],
                    y=["Actual Normal (0)", "Actual Anomaly (1)"],
                    text_auto=True,
                    color_continuous_scale="Blues",
                    aspect="equal",
                )
                fig_cm.update_layout(
                    title=f"Confusion matrix on {dataset_label}",
                    height=400,
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(
                    fig_cm,
                    width="stretch",
                    alt=f"Confusion matrix for {selected_model}: TN={eval_metrics['TN']}, FP={eval_metrics['FP']}, FN={eval_metrics['FN']}, TP={eval_metrics['TP']}",
                )
        with col2:
            with st.container(border=True):
                st.markdown("**Classification breakdown**")
                breakdown = pd.DataFrame(
                    [
                        {"Outcome": "True Negatives (TN)", "Count": eval_metrics["TN"], "Meaning": "Normal readings correctly cleared"},
                        {"Outcome": "False Positives (FP)", "Count": eval_metrics["FP"], "Meaning": "False alarms raised on normal operation"},
                        {"Outcome": "False Negatives (FN)", "Count": eval_metrics["FN"], "Meaning": "True machine failures missed"},
                        {"Outcome": "True Positives (TP)", "Count": eval_metrics["TP"], "Meaning": "True machine failures detected"},
                    ]
                )
                st.dataframe(
                    breakdown,
                    hide_index=True,
                    width="stretch",
                    alt="Confusion matrix outcome counts and operational interpretations",
                )
                st.metric("False positive rate", f"{eval_metrics['False Positive Rate']:.2%}", border=True)
                st.metric("Precision / Recall", f"{eval_metrics['Precision']:.3f} / {eval_metrics['Recall']:.3f}", border=True)

# ---------------------------------------------------------------------------
# Section 7: Anomaly Statistics
# ---------------------------------------------------------------------------
elif section == "7. Anomaly statistics":
    st.subheader(f"7. Anomaly statistics — {selected_model}", anchor=False)

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("**Normal vs. detected anomaly proportion**")
            status_counts = result_df["Status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]
            fig_pie = px.pie(
                status_counts,
                names="Status",
                values="Count",
                hole=0.45,
                color="Status",
                color_discrete_map={"Normal": "#3182ce", "Anomaly": "#e53e3e"},
            )
            fig_pie.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(
                fig_pie,
                width="stretch",
                alt=f"Donut chart showing {n_detected} detected anomalies ({detected_rate:.2f}%) versus {n_total - n_detected} normal readings",
            )

    with col2:
        with st.container(border=True):
            st.markdown(f"**{selected_sensor}: Normal vs. detected anomaly boxplot**")
            fig_box = px.box(
                result_df,
                x="Status",
                y=selected_sensor,
                color="Status",
                color_discrete_map={"Normal": "#3182ce", "Anomaly": "#e53e3e"},
            )
            fig_box.update_layout(height=360, showlegend=False, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(
                fig_box,
                width="stretch",
                alt=f"Boxplot comparing {selected_sensor} distributions between Normal and Detected Anomaly groups",
            )

    with st.container(border=True):
        st.markdown("**Sensor mean and standard deviation: Normal vs. Detected Anomaly**")
        grouped = (
            result_df.groupby("Status")[SENSOR_FEATURES]
            .agg(["mean", "std"])
            .round(3)
        )
        grouped.columns = [f"{col} ({stat})" for col, stat in grouped.columns]
        st.dataframe(
            grouped.reset_index(),
            hide_index=True,
            width="stretch",
            alt="Comparison of sensor means and standard deviations for Normal versus Detected Anomaly readings",
        )

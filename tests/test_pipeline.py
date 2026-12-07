"""Phase 8 automated test suite for the IoT Sensor Anomaly Detection system.

Covers:
1. Dataset loading & schema validation (happy path + edge/error cases)
2. Leak-free preprocessing, missing-value imputation, deduplication, scaling
3. Unsupervised training & prediction for Isolation Forest, One-Class SVM, LOF (novelty=True)
4. Evaluation metrics, edge cases, bootstrap CI, and failure-mode slice analysis
5. Joblib model/scaler persistence and artifact reproducibility
6. Streamlit dashboard headless execution across all 7 sections and all models
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection import (
    load_model,
    optimize_one_class_svm,
    predict_anomalies,
    save_model,
    train_isolation_forest,
    train_lof,
    train_one_class_svm,
)
from src.evaluation import (
    bootstrap_f1_ci,
    build_comparison_table,
    compute_metrics,
    failure_mode_recall_analysis,
    generate_evaluation_report,
)
from src.preprocessing import (
    SENSOR_FEATURES,
    TARGET_COL,
    chronological_split,
    clean_dataset,
    fit_and_apply_imputation_and_scaling,
    inspect_data_quality,
    load_raw_data,
    parse_binary_labels,
    transform_new_data,
)


# ---------------------------------------------------------------------------
# 1. Dataset Loading & Validation Tests
# ---------------------------------------------------------------------------
def test_load_raw_data_valid():
    df = load_raw_data(PROJECT_ROOT / "dataset" / "raw_data.csv")
    assert df.shape == (10000, 14)
    for col in SENSOR_FEATURES + [TARGET_COL]:
        assert col in df.columns


def test_load_raw_data_missing_file():
    with pytest.raises(FileNotFoundError):
        load_raw_data(PROJECT_ROOT / "dataset" / "does_not_exist.csv")


def test_load_raw_data_empty_and_missing_columns(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("UDI,Torque [Nm]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_raw_data(empty_csv)

    bad_csv = tmp_path / "bad_cols.csv"
    pd.DataFrame({"UDI": [1, 2], "Torque [Nm]": [40.0, 41.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Missing required sensor columns"):
        load_raw_data(bad_csv)


# ---------------------------------------------------------------------------
# 2. Preprocessing & Zero Data Leakage Tests
# ---------------------------------------------------------------------------
def test_clean_dataset_deduplicates_and_sorts():
    df = load_raw_data(PROJECT_ROOT / "dataset" / "raw_data.csv").head(20)
    noisy = pd.concat([df.iloc[::-1], df.iloc[:3]], ignore_index=True)
    cleaned, report = clean_dataset(noisy)
    assert len(cleaned) == 20
    assert report["duplicates_removed"] == 3
    assert cleaned["UDI"].is_monotonic_increasing


def test_chronological_split_strict_order_and_bounds():
    df = load_raw_data(PROJECT_ROOT / "dataset" / "raw_data.csv").head(100)
    train_df, test_df = chronological_split(df, train_ratio=0.75)
    assert len(train_df) == 75
    assert len(test_df) == 25
    assert train_df["UDI"].max() < test_df["UDI"].min()

    with pytest.raises(ValueError):
        chronological_split(df, train_ratio=1.0)
    with pytest.raises(ValueError):
        chronological_split(df, train_ratio=0.0)


def test_no_data_leakage_in_imputation_and_scaling():
    df = load_raw_data(PROJECT_ROOT / "dataset" / "raw_data.csv").head(200).copy()
    train_df, test_df = chronological_split(df, train_ratio=0.75)

    # Inject NaNs in test set and huge extreme shift in test set to verify train-only fit
    test_df.loc[0, "Torque [Nm]"] = np.nan
    test_df.loc[1, "Torque [Nm]"] = 9999.0

    X_train, X_test, scaler, medians = fit_and_apply_imputation_and_scaling(train_df, test_df)

    # Train mean/std must be 0/1; scaler mean must match train_df ONLY (unaffected by 9999.0 in test)
    np.testing.assert_allclose(X_train.mean(axis=0), np.zeros(5), atol=1e-6)
    np.testing.assert_allclose(X_train.std(axis=0), np.ones(5), atol=1e-6)
    expected_train_torque_mean = train_df["Torque [Nm]"].mean()
    assert abs(scaler.mean_[3] - expected_train_torque_mean) < 1e-6
    assert np.isfinite(X_test).all()
    assert medians["Torque [Nm]"] == pytest.approx(float(train_df["Torque [Nm]"].median()))


def test_transform_new_data_handles_missing_values_and_unlabeled_csv():
    scaler = load_model(PROJECT_ROOT / "models" / "scaler.pkl")
    df = load_raw_data(PROJECT_ROOT / "dataset" / "raw_data.csv")[SENSOR_FEATURES].head(10).copy()
    df.loc[2, "Air temperature [K]"] = np.nan
    df.loc[5, "Tool wear [min]"] = np.nan

    X_scaled, n_imputed = transform_new_data(df, scaler=scaler)
    assert X_scaled.shape == (10, 5)
    assert n_imputed == 2
    assert np.isfinite(X_scaled).all()

    with pytest.raises(ValueError):
        transform_new_data(pd.DataFrame(), scaler=scaler)


# ---------------------------------------------------------------------------
# 3. Model Training, Prediction & Persistence Tests
# ---------------------------------------------------------------------------
def test_three_models_train_predict_and_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 1.0, size=(300, 5))
    X_test = np.vstack([rng.normal(0.0, 1.0, size=(50, 5)), np.full((5, 5), 8.0)])

    if_model, t_if = train_isolation_forest(X_train, n_estimators=50, contamination=0.05, random_state=42)
    svm_model, t_svm = train_one_class_svm(X_train, kernel="rbf", nu=0.05, gamma="scale")
    lof_model, t_lof = train_lof(X_train, n_neighbors=15, contamination=0.05)

    assert t_if > 0 and t_svm > 0 and t_lof > 0
    assert lof_model.novelty is True

    for name, model in [("if", if_model), ("svm", svm_model), ("lof", lof_model)]:
        y_pred, scores, inf_t = predict_anomalies(model, X_test)
        assert y_pred.shape == (55,)
        assert set(np.unique(y_pred)).issubset({0, 1})
        assert np.isfinite(scores).all()
        assert inf_t >= 0.0
        # The 5 extreme outliers at +8 sigma must be detected by every model
        assert y_pred[-5:].sum() == 5

        # Joblib save/load round-trip produces identical predictions
        p = save_model(model, tmp_path / f"{name}.pkl")
        reloaded = load_model(p)
        y_pred2, scores2, _ = predict_anomalies(reloaded, X_test)
        np.testing.assert_array_equal(y_pred, y_pred2)
        np.testing.assert_allclose(scores, scores2, atol=1e-12)

    with pytest.raises(ValueError):
        predict_anomalies(if_model, np.empty((0, 5)))


# ---------------------------------------------------------------------------
# 4. Evaluation Metrics & Edge Case Tests
# ---------------------------------------------------------------------------
def test_compute_metrics_and_edge_cases():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.9, 0.6])

    m = compute_metrics(y_true, y_pred, scores, train_time_sec=0.1, inference_time_sec=0.02)
    assert m["TN"] == 3 and m["FP"] == 1 and m["FN"] == 1 and m["TP"] == 1
    assert m["Precision"] == 0.5
    assert m["Recall"] == 0.5
    assert m["F1-Score"] == 0.5
    assert 0.0 <= m["ROC-AUC"] <= 1.0
    assert 0.0 <= m["PR-AUC"] <= 1.0

    # All-zero predictions -> safe zero_division handling
    m_zero = compute_metrics(y_true, np.zeros_like(y_true), scores)
    assert m_zero["Precision"] == 0.0 and m_zero["Recall"] == 0.0 and m_zero["F1-Score"] == 0.0

    # Single-class ground truth -> ROC-AUC and PR-AUC return NaN without crashing
    m_single = compute_metrics(np.zeros(5, dtype=int), np.zeros(5, dtype=int), np.linspace(0, 1, 5))
    assert np.isnan(m_single["ROC-AUC"]) and np.isnan(m_single["PR-AUC"])

    lo, hi = bootstrap_f1_ci(y_true, y_pred, n_bootstrap=100, random_state=42)
    assert 0.0 <= lo <= hi <= 1.0

    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.array([0]))
    with pytest.raises(ValueError):
        compute_metrics(np.array([]), np.array([]))


def test_failure_mode_slice_analysis():
    proc_df = pd.read_csv(PROJECT_ROOT / "dataset" / "processed_data.csv")
    test_proc = proc_df[proc_df["split"] == "test"].reset_index(drop=True)
    X_test = test_proc[SENSOR_FEATURES].to_numpy(dtype=np.float64)
    svm_opt = load_model(PROJECT_ROOT / "models" / "one_class_svm_optimized.pkl")
    y_pred, _, _ = predict_anomalies(svm_opt, X_test)

    slice_df = failure_mode_recall_analysis(test_proc, {"One-Class SVM (Optimized)": y_pred})
    assert list(slice_df["Failure Mode"]) == ["TWF", "HDF", "PWF", "OSF", "RNF"]
    pwf_recall = float(slice_df.loc[slice_df["Failure Mode"] == "PWF", "One-Class SVM (Optimized) Recall"].iloc[0])
    assert pwf_recall > 0.75


# ---------------------------------------------------------------------------
# 5. Saved Project Deliverables & Reproducibility Check
# ---------------------------------------------------------------------------
def test_saved_project_artifacts_and_reproducibility():
    required_files = [
        PROJECT_ROOT / "dataset" / "raw_data.csv",
        PROJECT_ROOT / "dataset" / "processed_data.csv",
        PROJECT_ROOT / "models" / "scaler.pkl",
        PROJECT_ROOT / "models" / "isolation_forest.pkl",
        PROJECT_ROOT / "models" / "one_class_svm.pkl",
        PROJECT_ROOT / "models" / "lof.pkl",
        PROJECT_ROOT / "models" / "one_class_svm_optimized.pkl",
        PROJECT_ROOT / "results" / "model_comparison.csv",
        PROJECT_ROOT / "results" / "evaluation_report.txt",
        PROJECT_ROOT / "notebooks" / "01_data_exploration.ipynb",
        PROJECT_ROOT / "notebooks" / "02_data_preprocessing.ipynb",
        PROJECT_ROOT / "notebooks" / "03_model_training.ipynb",
        PROJECT_ROOT / "notebooks" / "04_model_evaluation.ipynb",
        PROJECT_ROOT / "dashboard" / "app.py",
    ]
    for f in required_files:
        assert f.exists() and f.stat().st_size > 0, f"Missing or empty artifact: {f}"

    figures = list((PROJECT_ROOT / "results" / "figures").glob("*.png"))
    assert len(figures) >= 12, f"Expected >= 12 PNG figures, found {len(figures)}"

    # Verify saved models reproduce exact F1 scores in model_comparison.csv
    comp_df = pd.read_csv(PROJECT_ROOT / "results" / "model_comparison.csv").set_index("Model")
    proc_df = pd.read_csv(PROJECT_ROOT / "dataset" / "processed_data.csv")
    test_proc = proc_df[proc_df["split"] == "test"]
    X_test = test_proc[SENSOR_FEATURES].to_numpy(dtype=np.float64)
    y_test = test_proc[TARGET_COL].astype(int).to_numpy()

    mapping = {
        "Isolation Forest": "isolation_forest.pkl",
        "One-Class SVM": "one_class_svm.pkl",
        "Local Outlier Factor": "lof.pkl",
        "One-Class SVM (Optimized)": "one_class_svm_optimized.pkl",
    }
    for name, fname in mapping.items():
        m = load_model(PROJECT_ROOT / "models" / fname)
        y_pred, scores, _ = predict_anomalies(m, X_test)
        metrics = compute_metrics(y_test, y_pred, scores)
        assert metrics["F1-Score"] == pytest.approx(float(comp_df.loc[name, "F1-Score"]), abs=1e-4)
        assert metrics["TP"] == int(comp_df.loc[name, "TP"])
        assert metrics["FP"] == int(comp_df.loc[name, "FP"])


# ---------------------------------------------------------------------------
# 6. Streamlit Dashboard Headless Verification (AppTest)
# ---------------------------------------------------------------------------
def test_streamlit_dashboard_all_sections_and_models():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Dashboard raised exception on initial load: {at.exception}"

    sections = [
        "1. Project overview",
        "2. Dataset overview",
        "3. Sensor data visualization",
        "4. Anomaly detection results",
        "5. Model performance comparison",
        "6. Confusion matrix",
        "7. Anomaly statistics",
    ]
    for sec in sections:
        at.radio(key="active_section").set_value(sec).run()
        assert not at.exception, f"Dashboard raised exception in section '{sec}': {at.exception}"

    # Verify model switching in Anomaly Detection Results section
    at.radio(key="active_section").set_value("4. Anomaly detection results").run()
    for model_name in [
        "One-Class SVM (Optimized)",
        "One-Class SVM",
        "Isolation Forest",
        "Local Outlier Factor",
    ]:
        at.selectbox(key="selected_model").set_value(model_name).run()
        assert not at.exception, f"Dashboard raised exception for model '{model_name}': {at.exception}"


# ---------------------------------------------------------------------------
# 7. Edge-Case & Regression Tests (NaN/Inf, Corrupted Labels, CSV Uploads)
# ---------------------------------------------------------------------------
def test_inspect_data_quality_and_parse_binary_labels_edge_cases():
    df = pd.DataFrame({c: [300.0, 301.0, 302.0] for c in SENSOR_FEATURES})
    df[TARGET_COL] = [0.0, np.nan, 1.0]
    summary = inspect_data_quality(df)
    assert summary["label_counts"][0] == 1
    assert summary["label_counts"][1] == 1
    assert summary["label_counts"]["missing"] == 1

    # Valid label representations
    y_int, err = parse_binary_labels(pd.Series([0, 1, 0]))
    assert err is None and np.array_equal(y_int, np.array([0, 1, 0]))

    y_str, err = parse_binary_labels(pd.Series([" 0", " 1 ", "0"]))
    assert err is None and np.array_equal(y_str, np.array([0, 1, 0]))

    y_bool, err = parse_binary_labels(pd.Series([False, True, False]))
    assert err is None and np.array_equal(y_bool, np.array([0, 1, 0]))

    # Invalid label representations return clear reasons
    y_nan, err_nan = parse_binary_labels(pd.Series([0, np.nan, 1]))
    assert y_nan is None and "missing" in err_nan

    y_bad, err_bad = parse_binary_labels(pd.Series([0, 2, 1]))
    assert y_bad is None and "non-binary" in err_bad


def test_transform_and_scaling_handle_inf_and_non_numeric_strings():
    scaler = load_model(PROJECT_ROOT / "models" / "scaler.pkl")
    df = load_raw_data(PROJECT_ROOT / "dataset" / "raw_data.csv")[SENSOR_FEATURES].head(10).copy()
    df["Torque [Nm]"] = df["Torque [Nm]"].astype(object)
    df.loc[1, "Air temperature [K]"] = np.inf
    df.loc[2, "Process temperature [K]"] = -np.inf
    df.loc[3, "Torque [Nm]"] = "ERR_SENSOR"

    X_scaled, n_imputed = transform_new_data(df, scaler=scaler)
    assert X_scaled.shape == (10, 5)
    assert n_imputed == 3
    assert np.isfinite(X_scaled).all()


def test_optimize_one_class_svm_handles_nans_and_single_class_val():
    raw = load_raw_data(PROJECT_ROOT / "dataset" / "raw_data.csv").head(200).copy()
    raw[SENSOR_FEATURES[2]] = raw[SENSOR_FEATURES[2]].astype(float)
    raw.loc[5, SENSOR_FEATURES[0]] = np.nan
    raw.loc[180, SENSOR_FEATURES[2]] = np.inf
    res = optimize_one_class_svm(raw, SENSOR_FEATURES, nu_grid=[0.04], gamma_grid=["scale"])
    assert res["best_params"] == {"kernel": "rbf", "nu": 0.04, "gamma": "scale"}
    assert res["best_model"] is not None

    # Single-class validation split should not crash or fail
    single_cls = raw.copy()
    single_cls[TARGET_COL] = 0
    res_single = optimize_one_class_svm(single_cls, SENSOR_FEATURES, nu_grid=[0.04], gamma_grid=["scale"])
    assert np.isnan(res_single["best_val_metrics"]["val_roc_auc"])
    assert np.isnan(res_single["best_val_metrics"]["val_pr_auc"])


def test_compute_metrics_and_dynamic_report_validation(tmp_path):
    with pytest.raises(ValueError, match="binary"):
        compute_metrics(np.array([0, 2]), np.array([0, 1]))
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_metrics(np.array([0, 1]), np.array([0, 1]), anomaly_scores=np.array([0.5]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_metrics(np.array([0, 1]), np.array([0, 1]), anomaly_scores=np.array([0.5, np.nan]))
    with pytest.raises(ValueError):
        bootstrap_f1_ci(np.array([]), np.array([]))

    m1 = compute_metrics(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 1]), np.array([0.1, 0.2, 0.3, 0.9]), 0.1, 0.01)
    comp = build_comparison_table({"Isolation Forest": m1})
    report_path = generate_evaluation_report(
        comparison_df=comp,
        baseline_models=["Isolation Forest"],
        tuning_info={"inner_train_size": 80, "val_size": 20, "val_anomalies": 2, "best_params": {"kernel": "rbf", "nu": 0.05, "gamma": 0.1}},
        failure_slice_df=pd.DataFrame([{"Failure Mode": "PWF", "Test Count": 1}]),
        ci_by_model={"Isolation Forest": (0.5, 1.0)},
        output_path=tmp_path / "report.txt",
    )
    txt = report_path.read_text(encoding="utf-8")
    assert "25.00% (1/4)" in txt
    assert "75.00% accuracy" in txt
    assert "UDI 81-100" in txt


def test_streamlit_dashboard_csv_uploads_and_edge_cases():
    from streamlit.testing.v1 import AppTest

    app_path = str(PROJECT_ROOT / "dashboard" / "app.py")
    base = load_raw_data(PROJECT_ROOT / "dataset" / "raw_data.csv").head(30).copy()
    all_sections = [
        "1. Project overview",
        "2. Dataset overview",
        "3. Sensor data visualization",
        "4. Anomaly detection results",
        "5. Model performance comparison",
        "6. Confusion matrix",
        "7. Anomaly statistics",
    ]

    # 1. Valid unlabeled CSV with injected NaN, +/-inf, and non-numeric string in sensor columns
    df_dirty = base[SENSOR_FEATURES].copy()
    df_dirty["Torque [Nm]"] = df_dirty["Torque [Nm]"].astype(object)
    df_dirty.loc[1, "Air temperature [K]"] = np.nan
    df_dirty.loc[2, "Process temperature [K]"] = np.inf
    df_dirty.loc[3, "Torque [Nm]"] = "ERR_SENSOR"

    at = AppTest.from_file(app_path, default_timeout=30).run()
    at.segmented_control(key="data_source").set_value("Upload CSV").run()
    at.file_uploader(key="csv_uploader").upload("dirty_unlabeled.csv", df_dirty.to_csv(index=False).encode("utf-8")).run()
    assert not at.exception
    assert len(at.warning) >= 1, "Expected imputation warning banner"
    for sec in all_sections:
        at.radio(key="active_section").set_value(sec).run()
        assert not at.exception, f"Dirty CSV failed in {sec}: {at.exception}"

    # 2. CSV with NaN in Machine failure -> must not crash Section 2 and must warn why labels were skipped
    df_nan_lbl = base[SENSOR_FEATURES + [TARGET_COL]].copy()
    df_nan_lbl.loc[0, TARGET_COL] = np.nan
    at2 = AppTest.from_file(app_path, default_timeout=30).run()
    at2.segmented_control(key="data_source").set_value("Upload CSV").run()
    at2.file_uploader(key="csv_uploader").upload("nan_lbl.csv", df_nan_lbl.to_csv(index=False).encode("utf-8")).run()
    assert not at2.exception
    assert any("skipped" in w.value.lower() for w in at2.warning)
    at2.radio(key="active_section").set_value("2. Dataset overview").run()
    assert not at2.exception

    # 3. CSV with trimmed string labels (" 0"/" 1") and single-class labels -> live comparison & N/A AUC
    df_one_cls = base[SENSOR_FEATURES + [TARGET_COL]].copy()
    df_one_cls[TARGET_COL] = " 0"
    at3 = AppTest.from_file(app_path, default_timeout=30).run()
    at3.segmented_control(key="data_source").set_value("Upload CSV").run()
    at3.file_uploader(key="csv_uploader").upload("one_cls.csv", df_one_cls.to_csv(index=False).encode("utf-8")).run()
    at3.radio(key="active_section").set_value("4. Anomaly detection results").run()
    assert not at3.exception
    assert any(m.label == "ROC-AUC" and m.value == "N/A" for m in at3.metric)
    at3.radio(key="active_section").set_value("5. Model performance comparison").run()
    assert not at3.exception

    # 4. CSV with missing required columns -> friendly st.error
    at4 = AppTest.from_file(app_path, default_timeout=30).run()
    at4.segmented_control(key="data_source").set_value("Upload CSV").run()
    at4.file_uploader(key="csv_uploader").upload("bad_cols.csv", b"UDI,Torque [Nm]\n1,40.0\n").run()
    assert not at4.exception
    assert len(at4.error) >= 1

    # 5. Deselecting segmented_control keeps UI consistent (does not show uploader + built-in metrics together)
    at5 = AppTest.from_file(app_path, default_timeout=30).run()
    at5.segmented_control(key="data_source").set_value(None).run()
    assert not at5.exception
    assert len(at5.file_uploader) == 0
    assert len(at5.metric) >= 4

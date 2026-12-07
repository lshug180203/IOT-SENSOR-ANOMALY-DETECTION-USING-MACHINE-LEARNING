# IoT Sensor Anomaly Detection Using Machine Learning Algorithms

An intermediate-level undergraduate Machine Learning project for Electronics and Automation Engineering demonstrating unsupervised anomaly detection on multivariate industrial IoT sensor data, comparative evaluation of three Scikit-learn algorithms, leak-free hyperparameter optimization, and an interactive Streamlit + Plotly monitoring dashboard.

> **Scope Note:** This is a dataset-driven offline Machine Learning demonstration operating on CSV sensor records—not a live ESP32/MQTT hardware telemetry system.

---

## Dataset Summary

- **Dataset:** [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI ID 601, Matzka 2020)
- **Samples:** `10,000` sequential industrial sensor readings (`0` missing values, `0` duplicates)
- **Model Input Features (5):**
  1. `Air temperature [K]`
  2. `Process temperature [K]`
  3. `Rotational speed [rpm]`
  4. `Torque [Nm]`
  5. `Tool wear [min]`
- **Ground-Truth Label (Evaluation Only):** `Machine failure` (`9,661` Normal [`96.61%`], `339` Anomalies [`3.39%`])
- **Chronological Split:** `UDI 1–7,500` Train (`7,500` rows, unlabeled during fitting) | `UDI 7,501–10,000` Held-Out Test (`2,500` rows, `55` failures [`2.20%`])

---

## Key Experimental Results (Held-Out Test Set: `UDI 7,501–10,000`)

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP | FP | FN | TN | Total Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Isolation Forest** | 0.2889 | 0.2364 | 0.2600 | 0.9083 | 0.1988 | 13 | 32 | 42 | 2413 | 0.2033 |
| **One-Class SVM** | 0.2500 | 0.4909 | 0.3313 | 0.8858 | **0.3496** | 27 | 81 | 28 | 2364 | 0.1864 |
| **Local Outlier Factor** | 0.0556 | **0.5091** | 0.1002 | 0.7572 | 0.0952 | 28 | 476 | 27 | 1969 | **0.1335** |
| **One-Class SVM (Optimized)** | **0.3214** | 0.4909 | **0.3885** | **0.9369** | 0.3391 | 27 | 57 | 28 | 2388 | 0.2466 |

- **Best Overall Model:** `One-Class SVM (Optimized)` (`kernel='rbf', nu=0.06, gamma=0.1`, tuned strictly on internal validation window `UDI 6,001–7,500`), improving test F1-Score by `+0.0572` (`+17.3%` relative) and cutting false positives from `81` to `57` (`-29.6%`).
- **Highest Recall:** `Local Outlier Factor` (`0.5091`), though with the most false positives (`476`) due to ambient temperature covariate shift.
- **Fastest Inference & Lowest False Alarms:** `Isolation Forest` (`0.0305 s` inference, `32` FP, `FPR = 1.31%`).

---

## Setup & Usage

### 1. Install Dependencies (in a virtual environment)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebooks (in order)
Execute `notebooks/01_data_exploration.ipynb` → `02_data_preprocessing.ipynb` → `03_model_training.ipynb` → `04_model_evaluation.ipynb` in VS Code or Jupyter Lab.

### 3. Launch the Interactive Streamlit Dashboard
```powershell
streamlit run dashboard/app.py
```

### 4. Run the Automated Test Suite (Phase 8)
```powershell
pytest -v tests/test_pipeline.py
```

---

## Technical Report

The complete 16-section English academic report with IEEE references is available in [`docs/project_report.md`](docs/project_report.md).

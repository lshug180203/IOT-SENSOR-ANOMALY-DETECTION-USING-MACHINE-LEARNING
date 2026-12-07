# IoT Sensor Anomaly Detection Using Machine Learning Algorithms

**Technical Project Report**  
**Program:** Undergraduate Electronics and Automation Engineering  
**Methodology:** Unsupervised Anomaly Detection with Scikit-learn & Interactive Plotly/Streamlit Monitoring  

---

## 1. Abstract

Industrial Internet of Things (IoT) systems rely on continuous multi-sensor monitoring to detect mechanical degradation, thermal faults, and power anomalies before catastrophic equipment failure occurs. Because real-world industrial failures are rare and often unlabeled during operation, supervised classification is frequently impractical. This project designs, implements, evaluates, and deploys an intermediate-level unsupervised Machine Learning system for detecting anomalous patterns in multivariate IoT sensor readings. Using the publicly available UCI AI4I 2020 Predictive Maintenance dataset (`10,000` sequential samples across five physical sensor channels with a `3.39%` ground-truth failure prevalence), a leak-free chronological preprocessing pipeline (`75%` training: `UDI 1–7,500`; `25%` held-out test: `UDI 7,501–10,000`) is constructed with `StandardScaler` fitted strictly on the training partition. Three Scikit-learn unsupervised anomaly detection algorithms—Isolation Forest, One-Class Support Vector Machine (OC-SVM), and Local Outlier Factor (LOF with `novelty=True`)—are trained without failure labels and evaluated using Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC, PR-AUC, and execution time. Among baseline models, One-Class SVM achieves the strongest overall balance (`F1 = 0.3313`, `PR-AUC = 0.3496`, `ROC-AUC = 0.8858`), Isolation Forest provides the lowest false-positive count (`32` FP, `FPR = 1.31%`) and fastest inference (`0.0305 s`), and LOF attains the highest Recall (`0.5091`) at the cost of elevated false alarms (`476` FP) under thermal drift. Leak-free hyperparameter optimization of One-Class SVM on an internal chronological validation split (`UDI 6,001–7,500`) selects `nu = 0.06, gamma = 0.1`, improving held-out test Precision from `0.2500` to `0.3214` (`+28.6%` relative), F1-Score from `0.3313` to `0.3885` (`+17.3%` relative), and ROC-AUC from `0.8858` to `0.9369`, while detecting `81.25%` of Power Failures (`PWF`) and `50.00%` of Overstrain Failures (`OSF`). All trained artifacts are integrated into an interactive Streamlit and Plotly monitoring dashboard and validated via an automated `pytest` test suite.

---

## 2. Introduction

Modern industrial automation environments deploy arrays of temperature, rotational speed, torque, vibration, and wear sensors across CNC machinery, pumps, motors, and HVAC equipment. Early detection of abnormal sensor behavior—such as sudden mechanical overloads, abnormal thermal dissipation, excessive tool wear, or sensor faults—reduces unplanned downtime, prevents hardware damage, and lowers maintenance costs [1].

Traditional condition monitoring relies on static single-sensor threshold alarms (e.g., triggering an alert whenever temperature or torque crosses a fixed upper limit). However, many real industrial faults are *multivariate* and *contextual*: a moderate torque reading may be completely normal at low rotational speed, yet indicate severe power failure or overstrain when combined with elevated spindle speed or high tool wear. Machine Learning anomaly detection algorithms address this limitation by learning the joint normal operating manifold directly from multi-sensor data without requiring manually engineered alarm rules for every failure mode [1], [2].

This project develops a complete, modular, and reproducible intermediate-level Machine Learning pipeline tailored for undergraduate Electronics and Automation Engineering study. Rather than introducing heavy deep-learning frameworks or live embedded hardware, the project focuses rigorously on data exploration, leak-free chronological preprocessing, comparative evaluation of three classical Scikit-learn anomaly detection algorithms, validation-driven hyperparameter tuning, and interactive visual inspection via Streamlit and Plotly.

---

## 3. Problem Statement

Given a sequential multivariate stream of industrial IoT sensor measurements $\mathbf{x}_t \in \mathbb{R}^d$ (where $d = 5$ physical channels: ambient air temperature, process temperature, rotational speed, torque, and tool wear), the objective is to construct an unsupervised anomaly detection function $f: \mathbb{R}^d \rightarrow \{0, 1\}$ and continuous anomaly scoring function $s: \mathbb{R}^d \rightarrow \mathbb{R}$ that distinguishes between:

- **Normal sensor readings ($y = 0$):** Operation within expected coupled thermo-mechanical regimes.
- **Anomalous sensor readings ($y = 1$):** Faulty operating states corresponding to machine failures or abnormal sensor deviations.

Key engineering challenges addressed in this work include:
1. **Severe class imbalance:** Anomalies represent only `3.39%` of the dataset (`2.20%` in the chronological test partition), making raw accuracy misleading.
2. **Temporal covariate shift:** Ambient and process temperatures drift gradually across sequential operation, penalizing models sensitive to local density shifts and rendering random train-test splitting invalid due to temporal leakage.
3. **Unsupervised training constraint:** Ground-truth failure labels must be strictly withheld during model training and used solely for unbiased post-hoc evaluation and validation-based hyperparameter selection.

---

## 4. Project Objectives

The specific objectives of this project are to:
1. Identify, evaluate, and acquire a credible, documented public IoT/industrial sensor dataset with numerical sensor channels and ground-truth anomaly labels.
2. Perform comprehensive Exploratory Data Analysis (EDA) covering data quality, distributions, correlations, class imbalance, sequential drift, and outliers, saving visual artifacts to `results/figures/`.
3. Build a leak-free preprocessing pipeline (`src/preprocessing.py`) featuring duplicate removal, median missing-value imputation, feature selection, chronological splitting, and train-only `StandardScaler` normalization.
4. Implement, train, time, and persist three unsupervised Scikit-learn models (`Isolation Forest`, `One-Class SVM`, and `Local Outlier Factor` with `novelty=True`).
5. Evaluate and compare all models rigorously using Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC, PR-AUC, 95% bootstrap confidence intervals, per-failure-mode slice recall, and execution time.
6. Perform basic, leak-free hyperparameter optimization on the best-performing baseline model and quantify before-and-after gains.
7. Develop an interactive industrial monitoring dashboard using Streamlit and Plotly (`dashboard/app.py`) supporting CSV uploads, algorithm switching, highlighted anomaly visualization, evaluation metrics, confusion matrix display, and anomaly statistics.
8. Verify the entire pipeline, saved artifacts, edge cases, and dashboard end-to-end via automated unit and integration tests (`tests/test_pipeline.py`).

---

## 5. Theoretical Background

### 5.1 Unsupervised Anomaly Detection in Industrial IoT
Chandola et al. [1] categorize anomalies into point anomalies (individual extreme readings), contextual anomalies (readings abnormal only in a specific operating context), and collective anomalies (abnormal sequences). In industrial automation, unsupervised methods assume that normal operating states constitute the vast majority of training samples and occupy compact or dense regions of feature space, whereas faults lie in sparse or isolated regions.

### 5.2 Isolation Forest
Introduced by Liu et al. [3], Isolation Forest is a tree-ensemble method grounded in the principle that anomalies are both *few* and *different* from normal observations. Rather than modeling dense normal regions explicitly, the algorithm builds $T$ random binary isolation trees (`iTrees`) on subsamples of size $\psi$ by recursively picking a feature $q$ uniformly at random and a split threshold $p$ between the feature's minimum and maximum. Anomalies require fewer random partitions to become isolated, yielding shorter average path lengths $E[h(\mathbf{x})]$. The normalized anomaly score is defined as:

$$s(\mathbf{x}, \psi) = 2^{-\frac{E[h(\mathbf{x})]}{c(\psi)}}$$

where $c(\psi) = 2 H(\psi - 1) - \frac{2(\psi - 1)}{\psi}$ is the average unsuccessful search path length in a Binary Search Tree and $H(i)$ is the $i$-th harmonic number. Isolation Forest runs in $O(T \psi \log \psi)$ training time and $O(T \log \psi)$ inference time per sample, making it highly scalable for large IoT streams.

### 5.3 One-Class Support Vector Machine (OC-SVM)
Proposed by Schölkopf et al. [4], One-Class SVM projects input vectors $\mathbf{x}_i \in \mathbb{R}^d$ into a high-dimensional Reproducing Kernel Hilbert Space via a nonlinear mapping $\Phi(\mathbf{x}_i)$ induced by a Radial Basis Function (RBF) kernel $K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2)$. It finds the maximum-margin hyperplane $\langle \mathbf{w}, \Phi(\mathbf{x}) \rangle - \rho = 0$ separating the bulk of normal data from the origin by solving:

$$\min_{\mathbf{w}, \boldsymbol{\xi}, \rho} \frac{1}{2}\|\mathbf{w}\|^2 + \frac{1}{\nu n}\sum_{i=1}^{n} \xi_i - \rho \quad \text{subject to} \quad \langle \mathbf{w}, \Phi(\mathbf{x}_i) \rangle \ge \rho - \xi_i, \; \xi_i \ge 0$$

The hyperparameter $\nu \in (0, 1]$ acts as an upper bound on the fraction of training margin violations (outliers) and a lower bound on the fraction of support vectors. The bandwidth parameter $\gamma$ governs boundary smoothness: smaller $\gamma$ produces smoother global envelopes that tolerate mild covariate drift, while larger $\gamma$ fits tighter local boundaries.

### 5.4 Local Outlier Factor (LOF)
Introduced by Breunig et al. [5], Local Outlier Factor evaluates how isolated an observation is relative to its local $k$-nearest neighborhood. Using the $k$-distance and reachability distance $\text{reach-dist}_k(\mathbf{x}, \mathbf{o}) = \max(k\text{-distance}(\mathbf{o}), d(\mathbf{x}, \mathbf{o}))$, LOF computes each point's Local Reachability Density (LRD):

$$\text{LRD}_k(\mathbf{x}) = \left( \frac{1}{|N_k(\mathbf{x})|} \sum_{\mathbf{o} \in N_k(\mathbf{x})} \text{reach-dist}_k(\mathbf{x}, \mathbf{o}) \right)^{-1}$$

and defines the Local Outlier Factor as the average ratio of neighbors' LRD to the point's own LRD:

$$\text{LOF}_k(\mathbf{x}) = \frac{1}{|N_k(\mathbf{x})|} \sum_{\mathbf{o} \in N_k(\mathbf{x})} \frac{\text{LRD}_k(\mathbf{o})}{\text{LRD}_k(\mathbf{x})}$$

Points in regions of similar density to their neighbors have $\text{LOF} \approx 1$, while sparse outliers yield $\text{LOF} \gg 1$. In Scikit-learn [6], setting `novelty=True` enables out-of-sample anomaly detection on unseen test observations against the training neighborhood graph without re-fitting on test data.

---

## 6. Dataset Description

### 6.1 Phase 1 Candidate Dataset Evaluation
Before writing implementation code, three well-known public IoT/industrial sensor anomaly detection benchmarks were evaluated directly from their official repositories:

| Candidate Dataset | Repository & Reference | Samples | Sensor Channels | Anomaly Rate | Strengths | Limitations | Decision |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| **UCI AI4I 2020 Predictive Maintenance** | UCI ML Repository (ID 601) [2] | 10,000 | 5 multivariate continuous sensors | **3.39%** (339/10,000) | Single clean CSV, realistic rare-event imbalance, 5 physical failure sub-modes, sequential drift, direct IEEE citation | Synthetic industrial process model; sequential index (`UDI`) rather than wall-clock timestamps | **Selected Primary** |
| **SKAB (Skoltech Anomaly Benchmark)** | GitHub `waico/SKAB` / Kaggle [7] | 1,075–1,148 per run (~4,515 for `valve1/0..3`) | 8 physical water-testbed sensors | **31.3%–35.2%** per fault run | Real physical water-pump IoT hardware with 1-Hz timestamps | Individual fault runs have >30% anomaly ratio (violating rare-anomaly assumptions); `anomaly-free.csv` recorded 1 month earlier with baseline shift | Secondary reference only |
| **NAB (`ambient_temperature_system_failure`)** | Numenta Anomaly Benchmark [8] | 7,267 | 1 univariate temperature channel | Window-based (~10%) | Real hourly office ambient temperature stream | **Univariate only** (cannot compute inter-sensor correlation matrix or multivariate anomaly patterns) | Rejected (univariate) |

### 6.2 Selected Primary Dataset: UCI AI4I 2020
- **Source:** UCI Machine Learning Repository, Dataset ID 601 (`https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv`), published by Stephan Matzka at IEEE AI4I 2020 [2]. Saved locally at `dataset/raw_data.csv` (`522,048` bytes; SHA-256 `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`).
- **Dimensions:** `10,000` rows × `14` columns (`0` missing values, `0` exact duplicate rows).
- **Feature Descriptions:**
  - `UDI` (`int64`): Sequential unique identifier (`1` to `10,000`) representing process order.
  - `Product ID` (`str`) & `Type` (`str`: `L` = 6,000, `M` = 2,997, `H` = 1,003): Product variant metadata (excluded from unsupervised sensor inputs).
  - `Air temperature [K]` (`float64`): Ambient air temperature (`mean = 300.005 K`, `std = 2.000 K`, range `295.3–304.5 K`).
  - `Process temperature [K]` (`float64`): Machine process temperature (`mean = 310.006 K`, `std = 1.484 K`, range `305.7–313.8 K`).
  - `Rotational speed [rpm]` (`int64`): Spindle speed (`mean = 1538.776 rpm`, `std = 179.284 rpm`, range `1168–2886 rpm`).
  - `Torque [Nm]` (`float64`): Shaft torque (`mean = 39.987 Nm`, `std = 9.969 Nm`, range `3.8–76.6 Nm`).
  - `Tool wear [min]` (`int64`): Cumulative cutting wear (`mean = 107.951 min`, `std = 63.654 min`, range `0–253 min`).
  - `Machine failure` (`int64`): Binary ground-truth anomaly label (`0` = Normal: `9,661` [`96.61%`]; `1` = Anomaly: `339` [`3.39%`]).
  - Failure sub-modes (`TWF`: 46, `HDF`: 115, `PWF`: 95, `OSF`: 98, `RNF`: 19): Diagnostic flags preserved strictly for post-hoc slice error analysis and never used as model inputs.
- **Documented Limitations:** (1) Data is generated from a physically inspired industrial simulation rather than a physical factory floor; (2) ordering uses a sequential integer index (`UDI`) without wall-clock timestamps; (3) `18` rows carry `RNF = 1` with `Machine failure = 0`, and `9` rows carry `Machine failure = 1` with no sub-mode flag, which is a known documented property of the raw UCI file.

---

## 7. Exploratory Data Analysis

Exploratory Data Analysis was executed in `notebooks/01_data_exploration.ipynb`, generating five figures saved under `results/figures/` (`01_feature_distributions.png` through `05_outlier_boxplots.png`). Key empirical findings include:

1. **Data Completeness:** Zero missing values and zero duplicate records exist across all 14 columns (`10,000` observations).
2. **Severe Scale Disparity:** Sensor standard deviations span more than two orders of magnitude (`1.484 K` for `Process temperature [K]` vs. `179.284 rpm` for `Rotational speed [rpm]`), necessitating standardization prior to distance- and kernel-based modeling.
3. **Strong Physical Couplings (Correlation Matrix):**
   - `Air temperature [K]` and `Process temperature [K]` exhibit a strong positive linear correlation (`r = +0.88`), reflecting thermal coupling (~10 K offset).
   - `Rotational speed [rpm]` and `Torque [Nm]` exhibit a strong negative linear correlation (`r = -0.88`), reflecting inverse speed–torque operation around nominal mechanical power.
   - Single-sensor linear correlations with `Machine failure` remain modest (`|r| <= 0.19`), confirming that machine faults are primarily **multivariate nonlinear anomalies**.
4. **Non-Stationary Thermal Drift Across UDI:** Grouping the sequence into five 2,000-sample quintiles shows `Air temperature [K]` drifting from `297.70 K` (`Q1`) up to `302.70 K` (`Q3`, where failures surge to `154` due to `HDF`) and cooling back down to `298.40 K` (`Q5`, `39` failures). This temporal structure proves that random train-test splitting would introduce severe temporal leakage.
5. **Limits of Univariate Outlier Rules:** Classical `1.5 × IQR` univariate fences flag `418` outliers in `Rotational speed [rpm]` (`70` true failures) and `69` outliers in `Torque [Nm]` (`42` true failures), but produce **zero** univariate outliers in `Air temperature [K]`, `Process temperature [K]`, and `Tool wear [min]`. Multivariate ML detectors are therefore essential.

---

## 8. Data Preprocessing

Implemented modularly in `src/preprocessing.py` and executed in `notebooks/02_data_preprocessing.ipynb`, the Phase 3 preprocessing workflow strictly prevents data leakage:

1. **Deduplication & Ordering:** `clean_dataset()` removes exact duplicate rows (0 removed on raw UCI data, verified via unit tests on duplicated inputs), sorts chronologically by `UDI`, and coerces sensor columns to numeric types.
2. **Feature Selection:** Only the **five continuous numerical sensor channels** (`SENSOR_FEATURES`) are selected as model inputs. Identifiers (`UDI`, `Product ID`, `Type`) and failure flags (`Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded from the feature matrix.
3. **Chronological Train-Test Split (`75% / 25%`):**
   - **Training set:** `UDI 1–7,500` (`n = 7,500`; contains `284` unlabeled failures = `3.79%`, withheld from model fitting).
   - **Held-out test set:** `UDI 7,501–10,000` (`n = 2,500`; contains `55` true failures = `2.20%`, reserved strictly for evaluation).
4. **Train-Only Imputation & Standardization:** Median imputation values and Scikit-learn's `StandardScaler` (`mean` and `std`) are fitted **exclusively on `X_train`** and subsequently applied to `X_test`. Post-scaling verification confirms exact `mean = 0.000000` and `std = 1.000000` on `X_train`, while `X_test` honestly preserves the real ambient thermal shift (`Air temperature` z-mean = `-0.880`, `Process temperature` z-mean = `-0.594`; visualized in `results/figures/06_scaling_and_split.png`).
5. **Persistence:** The standardized dataset (with `UDI`, `split`, `Machine failure`, and sub-mode columns retained solely for evaluation) is saved to `dataset/processed_data.csv`, and the fitted scaler is serialized to `models/scaler.pkl` via `joblib`.

---

## 9. Machine Learning Methodology

All three required unsupervised algorithms were implemented in `src/anomaly_detection.py` and trained in `notebooks/03_model_training.ipynb` under identical conditions (`X_train` shape `7,500 × 5`, zero target labels passed to `fit()`):

1. **Isolation Forest (`models/isolation_forest.pkl`):** `n_estimators=100`, `max_samples="auto"`, `contamination=0.04`, `random_state=42`.
2. **One-Class SVM (`models/one_class_svm.pkl`):** `kernel="rbf"`, `nu=0.04`, `gamma="scale"`.
3. **Local Outlier Factor (`models/lof.pkl`):** `n_neighbors=20`, `contamination=0.04`, **`novelty=True`** (enabling prediction on unseen test samples without refitting).

To unify evaluation across all three estimators, Scikit-learn's raw predictions (`-1` = outlier, `+1` = inlier) are mapped to binary labels (`1` = anomaly, `0` = normal), and continuous anomaly scores are computed as $-\text{decision\_function}(\mathbf{X})$ so that higher values consistently represent greater anomaly likelihood for ROC-AUC and PR-AUC calculation.

### Phase 6 Leak-Free Hyperparameter Optimization
Based on Phase 5 baseline results, **One-Class SVM** (highest baseline F1-Score and PR-AUC) was selected for optimization. To avoid any leakage from the held-out test set (`UDI 7,501–10,000`), hyperparameter tuning was conducted exclusively inside the training window via an internal chronological validation split:
- **Inner Training Split:** `UDI 1–6,000` (`n = 6,000`, `255` failures) with its own independently fitted `StandardScaler`.
- **Internal Validation Split:** `UDI 6,001–7,500` (`n = 1,500`, `29` failures).
- **Grid Searched:** `nu` $\in \{0.02, 0.03, 0.04, 0.05, 0.06\}$ × `gamma` $\in \{\text{"scale"}, 0.05, 0.1, 0.2, 0.5\}$ (`25` configurations), ranked by validation F1-Score (tie-broken by PR-AUC and ROC-AUC).
- **Winning Configuration:** `kernel="rbf"`, `nu=0.06`, `gamma=0.1` (validation F1 improved from `0.3158` to `0.3774`; validation ROC-AUC improved from `0.746` to `0.913`), subsequently retrained on the full `7,500`-sample training set and saved to `models/one_class_svm_optimized.pkl`.

---

## 10. Experimental Results

All models were evaluated on the unseen chronological test partition (`UDI 7,501–10,000`, `n = 2,500`, `55` true anomalies, `2,445` normal readings) in `notebooks/04_model_evaluation.ipynb`. Complete results are archived in `results/model_comparison.csv` and `results/evaluation_report.txt`.

### 10.1 Held-Out Test Performance Summary

| Model | Precision | Recall | F1-Score | 95% Bootstrap F1 CI | Accuracy | ROC-AUC | PR-AUC | TP | FP | FN | TN | FPR | Train Time (s) | Inference Time (s) | Total Time (s) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Isolation Forest** | 0.2889 | 0.2364 | 0.2600 | [0.1355, 0.3763] | 0.9704 | 0.9083 | 0.1988 | 13 | 32 | 42 | 2413 | 1.31% | 0.1728 | **0.0305** | 0.2033 |
| **One-Class SVM** | 0.2500 | 0.4909 | 0.3313 | [0.2313, 0.4165] | 0.9564 | 0.8858 | **0.3496** | 27 | 81 | 28 | 2364 | 3.31% | 0.0910 | 0.0954 | 0.1864 |
| **Local Outlier Factor** | 0.0556 | **0.5091** | 0.1002 | [0.0647, 0.1334] | 0.7988 | 0.7572 | 0.0952 | 28 | 476 | 27 | 1969 | 19.47% | **0.0794** | 0.0541 | **0.1335** |
| **One-Class SVM (Optimized)** | **0.3214** | 0.4909 | **0.3885** | **[0.2824, 0.4895]** | 0.9660 | **0.9369** | 0.3391 | 27 | 57 | 28 | 2388 | 2.33% | 0.1348 | 0.1118 | 0.2466 |

### 10.2 Phase 6 Before-vs-After Optimization Impact (One-Class SVM)
- **Original Parameters:** `kernel='rbf', nu=0.04, gamma='scale'`
- **Optimized Parameters:** `kernel='rbf', nu=0.06, gamma=0.1`
- **Performance Changes on Held-Out Test Set:**
  - **Precision:** `0.2500` → `0.3214` (`+0.0714` / `+28.6%` relative), reducing false positives from `81` to `57` (`-24` false alarms, a `29.6%` drop).
  - **Recall:** Maintained at `0.4909` (`27 / 55` failures detected).
  - **F1-Score:** `0.3313` → `0.3885` (`+0.0572` / `+17.3%` relative).
  - **ROC-AUC:** `0.8858` → `0.9369` (`+0.0511`), highest among all models.
  - **PR-AUC:** `0.3496` → `0.3391` (`-0.0105`), a minor trade-off in extreme-tail ordering for a substantially sharper decision boundary at the operating threshold.

### 10.3 Slice-Based Error Analysis by Physical Failure Mode (Test Set)

| Failure Mode | Test Count | Isolation Forest Recall | One-Class SVM Recall | LOF Recall | One-Class SVM (Optimized) Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **PWF (Power Failure)** | 16 | 37.50% (6/16) | 75.00% (12/16) | 62.50% (10/16) | **81.25% (13/16)** |
| **OSF (Overstrain Failure)** | 28 | 21.43% (6/28) | 46.43% (13/28) | **57.14% (16/28)** | 50.00% (14/28) |
| **TWF (Tool Wear Failure)** | 13 | 15.38% (2/13) | **46.15% (6/13)** | 30.77% (4/13) | 30.77% (4/13) |
| **HDF (Heat Dissipation)** | 0 | N/A | N/A | N/A | N/A |
| **RNF (Random Failure)** | 1 | 0.00% (0/1) | 0.00% (0/1) | 100.00% (1/1) | 0.00% (0/1) |

*(Note: Individual failure modes sum to 58 across 55 unique failed samples because several rows experience simultaneous multi-mode failures; `HDF` has 0 occurrences in `UDI 7,501–10,000` due to cooler ambient air temperatures in that period.)*

---

## 11. Model Comparison

Evaluating all three baseline algorithms alongside the optimized model yields clear engineering trade-offs (illustrated in `results/figures/09_confusion_matrices.png`, `10_roc_pr_curves.png`, `11_model_comparison.png`, and `12_optimization_heatmap_and_comparison.png`):

1. **Best Overall Algorithm:** **One-Class SVM** (`F1 = 0.3313` baseline, `0.3885` optimized; `ROC-AUC = 0.9369` optimized) delivers the best Precision–Recall trade-off because its smooth RBF decision envelope captures the coupled speed–torque and wear failure perimeter without overreacting to mild ambient temperature shifts.
2. **Highest Recall:** **Local Outlier Factor (`novelty=True`)** achieves the highest Recall (`0.5091`, catching `28/55` failures), narrowly ahead of One-Class SVM (`0.4909`, `27/55`).
3. **Most False Positives:** **Local Outlier Factor** generates `476` false positives (`FPR = 19.47%`, `Precision = 0.0556`), making it prone to operator alarm fatigue under non-stationary ambient conditions. Its local $k$-NN density estimator interprets cooler test-period temperatures (`z = -0.88`) as sparse outlier regions.
4. **Computational Efficiency:** On this 7,500-sample, 5-feature dataset, all three algorithms complete training and testing in under `0.25 s`. **LOF** has the shortest total wall-clock time (`0.1335 s`), while **Isolation Forest** achieves the **lowest inference latency** (`0.0305 s` for 2,500 samples, ~`12.2 µs/sample`) and superior asymptotic scaling $O(n \log n)$ for much larger datasets.
5. **Why Accuracy Is Unsuitable:** Because only `2.20%` of test observations are anomalous, a trivial predictor outputting all zeros would attain `97.80%` accuracy—higher than every ML model—while failing to detect a single machine fault (`Recall = 0.0`).
6. **Most Suitable Model for Industrial IoT Sensor Anomaly Detection:** **One-Class SVM (Optimized)** is recommended as the primary model for medium-sized industrial datasets (`n <= 20,000`) where maximizing F1-Score and catching power/overstrain faults (`81.25%` PWF recall) with low false-alarm rates (`2.33%` FPR) is essential. For high-throughput or large-scale deployments (`n > 100,000`), **Isolation Forest** provides the best scalability and lowest false-positive rate (`1.31%` FPR).

---

## 12. Dashboard Implementation

An interactive industrial monitoring dashboard was built with **Streamlit** and **Plotly** in `dashboard/app.py`. It operates as an offline, dataset-driven demonstration utilizing the serialized `models/scaler.pkl` and trained models via `@st.cache_resource` and `@st.cache_data`.

Implemented sections and features:
1. **Project Overview:** Summarizes project scope, pipeline architecture, monitored sensor specifications, and loaded `.pkl` artifact status.
2. **Dataset Overview:** Displays data quality metrics (row/column counts, missing cells, duplicate rows), descriptive sensor statistics, and an interactive preview table.
3. **Sensor Data Visualization:** Interactive Plotly sequential trend lines, distribution histograms with marginal boxplots, and an inter-sensor correlation heatmap.
4. **Anomaly Detection Results:** Supports switching among all four saved models (`One-Class SVM (Optimized)`, `One-Class SVM`, `Isolation Forest`, `Local Outlier Factor`) and uploading custom CSV files (with automatic schema validation and train-median missing-value imputation). Highlights flagged anomalies directly on the sensor stream, plots the continuous anomaly score trajectory with its zero decision boundary, displays Precision/Recall/F1/ROC-AUC/PR-AUC whenever `Machine failure` labels exist (and gracefully enters unlabeled inference mode otherwise), and provides CSV download of flagged anomalies.
5. **Model Performance Comparison:** Displays `results/model_comparison.csv` alongside interactive grouped metric bars and execution-time charts.
6. **Confusion Matrix:** Interactive Plotly confusion-matrix heatmap paired with TN/FP/FN/TP operational interpretations and FPR metrics.
7. **Anomaly Statistics:** Donut chart of normal vs. detected anomaly proportions, normal-vs-anomaly sensor boxplots, and grouped mean/standard deviation tables.

---

## 13. Limitations

1. **Simulated Benchmark Data:** Although UCI AI4I 2020 faithfully models realistic industrial thermo-mechanical fault mechanics, it is a synthetic benchmark rather than raw telemetry from physical factory sensors.
2. **Point-Wise Feature Representation:** The current models evaluate each sample $\mathbf{x}_t$ independently without lagged rolling windows or first-difference derivatives, limiting detection of gradual drift or stuck-at-constant sensor faults.
3. **Unavoidable Unsupervised Recall Ceiling:** Because training uses no failure labels, subtle faults that remain inside the normal feature convex hull—such as gradual `TWF` near the `200 min` boundary or sensor-independent `RNF` events—cannot be separated completely from normal wear cycles.
4. **Covariate Shift Sensitivity:** Non-stationary ambient temperature drift degrades local-density methods (especially LOF) unless periodic recalibration or rolling baseline normalization is applied.
5. **Offline Batch Scope:** By design, the dashboard analyzes static/uploaded CSV files and does not stream real-time MQTT/embedded sensor packets.

---

## 14. Future Improvements

1. **Temporal Window & Domain Feature Engineering:** Adding sliding-window statistics (rolling mean, rolling standard deviation to catch stuck-at faults, and first-order differences $\Delta x_t$ to catch sudden spikes) plus physical features such as thermal differential (`Process temperature - Air temperature`) and mechanical power (`Torque × ω`) could significantly improve `HDF` and `PWF` recall.
2. **Adaptive Threshold Calibration & Periodic Retraining:** Periodically updating the `StandardScaler` and One-Class SVM boundary on recent verified normal operation would mitigate seasonal ambient temperature drift.
3. **Semi-Supervised / Hybrid Escalation:** Combining unsupervised anomaly scores with a small set of operator-verified fault labels could further reduce false alarms while preserving detection of novel fault modes.
4. **Validation on Physical Multi-Sensor Testbeds:** Extending evaluation to physical hardware benchmarks such as SKAB [7] or real PLC/SCADA plant logs.

---

## 15. Conclusion

This project successfully designed, implemented, evaluated, and verified an end-to-end intermediate-level Machine Learning system for IoT sensor anomaly detection. Using the UCI AI4I 2020 industrial sensor benchmark under a strict leak-free chronological split, we demonstrated why multivariate unsupervised learning outperforms univariate threshold rules and why accuracy is an inadequate metric for imbalanced fault detection. Among the three required Scikit-learn algorithms, **One-Class SVM** delivered the best baseline F1-Score (`0.3313`) and PR-AUC (`0.3496`), **Isolation Forest** provided the lowest false-positive rate (`1.31%`) and fastest inference (`0.0305 s`), and **Local Outlier Factor (`novelty=True`)** attained the highest Recall (`0.5091`) but suffered severe false-alarm inflation under thermal drift. Leak-free validation-based tuning elevated One-Class SVM to `F1 = 0.3885`, `Precision = 0.3214`, and `ROC-AUC = 0.9369`, capturing `81.25%` of power failures and `50.00%` of overstrain failures. Packaged with four executed Jupyter notebooks, modular Python code, an interactive Streamlit/Plotly dashboard, and an automated `pytest` suite, the resulting system is fully reproducible and ready for academic demonstration.

---

## 16. References

[1] V. Chandola, A. Banerjee, and V. Kumar, "Anomaly detection: A survey," *ACM Computing Surveys (CSUR)*, vol. 41, no. 3, pp. 1–58, Jul. 2009, doi: 10.1145/1541880.1541882.

[2] S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," in *Proc. 2020 Third International Conference on Artificial Intelligence for Industries (AI4I)*, Irvine, CA, USA, Sep. 2020, pp. 69–74, doi: 10.1109/AI4I49448.2020.00023. Dataset available: UCI Machine Learning Repository, ID 601, https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset.

[3] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," in *Proc. 2008 Eighth IEEE International Conference on Data Mining (ICDM)*, Pisa, Italy, Dec. 2008, pp. 413–422, doi: 10.1109/ICDM.2008.17.

[4] B. Schölkopf, J. C. Platt, J. Shawe-Taylor, A. J. Smola, and R. C. Williamson, "Estimating the Support of a High-Dimensional Distribution," *Neural Computation*, vol. 13, no. 7, pp. 1443–1471, Jul. 2001, doi: 10.1162/089976601750264965.

[5] M. M. Breunig, H.-P. Kriegel, R. T. Ng, and J. Sander, "LOF: Identifying Density-Based Local Outliers," in *Proc. 2000 ACM SIGMOD International Conference on Management of Data*, Dallas, TX, USA, May 2000, pp. 93–104, doi: 10.1145/342009.335388.

[6] F. Pedregosa *et al.*, "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, Oct. 2011. [Online]. Available: https://scikit-learn.org/

[7] I. D. Katser and V. O. Kozitsin, "Skoltech Anomaly Benchmark (SKAB)," Kaggle / GitHub, 2020, doi: 10.34740/KAGGLE/DSV/1693952. [Online]. Available: https://github.com/waico/SKAB

[8] S. Ahmad, A. Lavin, S. Purdy, and Z. Agha, "Unsupervised real-time anomaly detection for streaming data," *Neurocomputing*, vol. 262, pp. 134–147, Nov. 2017, doi: 10.1016/j.neucom.2017.04.070.

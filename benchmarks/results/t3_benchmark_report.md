# T3 Benchmark & Baseline Evaluation Report

- **Protocol Version:** `1.0`
- **Captured UTC:** `2026-12-31T17:27:15.686628+00:00`
- **Environment:** `Windows-11-10.0.26300-SP0` | Python `3.13.1` | CPUs: `24` | RAM: `15.71 GB`
- **LLM Mode / Model:** `ollama` (`qwen2.5:3b`)
- **Sandbox Execution Mode:** `option_a_inprocess_p4_validated`
- **Seeds:** `[42, 43]` (80% dev / 20% untouched final test, 3-fold CV)

## 1. Conventional Comparator Feasibility (`T3.2`)

- **FLAML Decision:** `SELECTED` (clf_smoke=True, reg_smoke=True, smoke_time=6.097s, versions={'flaml': '2.8.0', 'lightgbm': '4.7.0', 'xgboost': '2.1.4', 'scikit-learn': '1.10.0', 'pandas': '2.3.3'})
- **Notes:** FLAML runs locally on CPU (n_jobs=1) with dev-only Categorical encoding and zero cloud/GPU dependencies.

## 2. Classification Task Summary (Raw Mean +/- Std across Seeds)

| Dataset | Metric (Dir) | Dummy | Fixed sklearn (RF) | FLAML | Agentic AutoML |
|---|---|---|---|---|---|
| `breast_cancer` | `roc_auc` (max) | 0.5000 +/- 0.0000 | 0.9821 +/- 0.0165 | 0.9833 +/- 0.0175 | 0.9881 +/- 0.0112 |
| `wine` | `f1_macro` (max) | 0.1867 +/- 0.0000 | 0.9859 +/- 0.0200 | 1.0000 +/- 0.0000 | 0.9714 +/- 0.0006 |
| `credit_g` | `f1` (max) | 0.0000 +/- 0.0000 | 0.5218 +/- 0.0309 | 0.5620 +/- 0.0695 | 0.5896 +/- 0.0042 |
| `colic` | `f1` (max) | 0.7769 +/- 0.0000 | 0.8963 +/- 0.0231 | 0.9019 +/- 0.0152 | 0.9019 +/- 0.0152 |

## 3. Regression Task Summary (Raw Mean +/- Std across Seeds)

| Dataset | Metric (Dir) | Dummy | Fixed sklearn (RF) | FLAML | Agentic AutoML |
|---|---|---|---|---|---|
| `diabetes` | `rmse` (min) | 76.1179 +/- 4.0948 | 57.2264 +/- 2.8946 | 53.1339 +/- 1.7323 | 53.6581 +/- 0.2762 |
| `auto_mpg` | `rmse` (min) | 7.5593 +/- 0.2997 | 2.2850 +/- 0.1391 | 2.3728 +/- 0.1018 | 3.0719 +/- 0.2926 |
| `abalone` | `rmse` (min) | 3.1976 +/- 0.1315 | 2.1388 +/- 0.1469 | 2.1047 +/- 0.1520 | 2.1163 +/- 0.1348 |
| `concrete` | `rmse` (min) | 16.5125 +/- 0.6491 | 5.7071 +/- 0.0013 | 4.5477 +/- 0.8535 | 10.1499 +/- 0.4998 |

## 4. Wins / Losses / Ties (Agentic AutoML vs Comparators)

| Comparison | Wins | Losses | Ties | Incomplete |
|---|---|---|---|---|
| `vs_dummy` | 8 | 0 | 0 | 0 |
| `vs_fixed_sklearn` | 5 | 3 | 0 | 0 |
| `vs_flaml` | 2 | 5 | 1 | 0 |

## 5. Supplementary Mean Ranks (1 = Best; Supplementary Only)

| Task Family | Dummy | Fixed sklearn | FLAML | Agentic AutoML |
|---|---|---|---|---|
| `classification` | 4.0 | 2.75 | 1.75 | 1.5 |
| `regression` | 4.0 | 2.25 | 1.25 | 2.5 |

## 6. Completion, Failures & Runtime Context (All Individual Runs)

| Comparator | Dataset | Seed | Status | Primary Score | Duration (s) | CPU (s) | Peak RSS (MB) | Notes / Error |
|---|---|---|---|---|---|---|---|---|
| `dummy` | `breast_cancer` | 42 | `completed` | 0.5000 | 0.0067 | 0.0 | 347.19 | DummyClassifier(most_frequent) |
| `fixed_sklearn` | `breast_cancer` | 42 | `completed` | 0.9937 | 0.0998 | 0.0938 | 347.22 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `breast_cancer` | 42 | `completed` | 0.9957 | 15.0534 | 39.8281 | 343.88 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `breast_cancer` | 43 | `completed` | 0.5000 | 0.0064 | 0.0 | 352.09 | DummyClassifier(most_frequent) |
| `fixed_sklearn` | `breast_cancer` | 43 | `completed` | 0.9704 | 0.0937 | 0.0938 | 352.1 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `breast_cancer` | 43 | `completed` | 0.9709 | 15.0033 | 53.1562 | 356.54 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `wine` | 42 | `completed` | 0.1867 | 0.0074 | 0.0 | 348.75 | DummyClassifier(most_frequent) |
| `fixed_sklearn` | `wine` | 42 | `completed` | 1.0000 | 0.0772 | 0.0781 | 348.75 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `wine` | 42 | `completed` | 1.0000 | 15.0152 | 26.6562 | 355.16 | best_estimator=extra_tree, eval_method=cv(3) |
| `dummy` | `wine` | 43 | `completed` | 0.1867 | 0.0071 | 0.0 | 355.51 | DummyClassifier(most_frequent) |
| `fixed_sklearn` | `wine` | 43 | `completed` | 0.9718 | 0.0748 | 0.0781 | 355.51 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `wine` | 43 | `completed` | 1.0000 | 15.0119 | 58.9375 | 355.53 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `credit_g` | 42 | `completed` | 0.0000 | 0.0066 | 0.0156 | 356.77 | DummyClassifier(most_frequent) |
| `fixed_sklearn` | `credit_g` | 42 | `completed` | 0.5000 | 0.1195 | 0.125 | 357.04 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `credit_g` | 42 | `completed` | 0.6111 | 15.1024 | 34.6719 | 357.22 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `credit_g` | 43 | `completed` | 0.0000 | 0.0067 | 0.0 | 356.39 | DummyClassifier(most_frequent) |
| `fixed_sklearn` | `credit_g` | 43 | `completed` | 0.5437 | 0.1358 | 0.1406 | 356.39 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `credit_g` | 43 | `completed` | 0.5128 | 15.0376 | 26.4062 | 356.57 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `colic` | 42 | `completed` | 0.7769 | 0.0072 | 0.0 | 358.96 | DummyClassifier(most_frequent) |
| `fixed_sklearn` | `colic` | 42 | `completed` | 0.9126 | 0.1068 | 0.1094 | 358.96 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `colic` | 42 | `completed` | 0.9126 | 15.0189 | 69.4219 | 356.44 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `colic` | 43 | `completed` | 0.7769 | 0.007 | 0.0156 | 357.65 | DummyClassifier(most_frequent) |
| `fixed_sklearn` | `colic` | 43 | `completed` | 0.8800 | 0.0946 | 0.0938 | 357.66 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `colic` | 43 | `completed` | 0.8911 | 15.0268 | 103.8594 | 356.48 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `diabetes` | 42 | `completed` | 73.2225 | 0.0023 | 0.0 | 356.92 | DummyRegressor(mean) |
| `fixed_sklearn` | `diabetes` | 42 | `completed` | 55.1797 | 0.1106 | 0.1094 | 357.05 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `diabetes` | 42 | `completed` | 51.9090 | 15.0501 | 30.9219 | 356.34 | best_estimator=extra_tree, eval_method=cv(3) |
| `dummy` | `diabetes` | 43 | `completed` | 79.0134 | 0.0023 | 0.0 | 358.41 | DummyRegressor(mean) |
| `fixed_sklearn` | `diabetes` | 43 | `completed` | 59.2732 | 0.1227 | 0.125 | 358.42 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `diabetes` | 43 | `completed` | 54.3588 | 15.0065 | 36.4531 | 358.45 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `auto_mpg` | 42 | `completed` | 7.3473 | 0.0021 | 0.0 | 358.45 | DummyRegressor(mean) |
| `fixed_sklearn` | `auto_mpg` | 42 | `completed` | 2.1867 | 0.0798 | 0.0781 | 358.45 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `auto_mpg` | 42 | `completed` | 2.4448 | 14.9868 | 26.6875 | 358.84 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `auto_mpg` | 43 | `completed` | 7.7712 | 0.0019 | 0.0 | 358.84 | DummyRegressor(mean) |
| `fixed_sklearn` | `auto_mpg` | 43 | `completed` | 2.3834 | 0.0752 | 0.0781 | 358.88 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `auto_mpg` | 43 | `completed` | 2.3008 | 15.0513 | 19.9375 | 359.05 | best_estimator=extra_tree, eval_method=cv(3) |
| `dummy` | `abalone` | 42 | `completed` | 3.2906 | 0.0023 | 0.0156 | 359.37 | DummyRegressor(mean) |
| `fixed_sklearn` | `abalone` | 42 | `completed` | 2.2426 | 0.7555 | 0.75 | 383.3 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `abalone` | 42 | `completed` | 2.2121 | 15.1366 | 24.8594 | 367.07 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `abalone` | 43 | `completed` | 3.1046 | 0.0021 | 0.0 | 367.15 | DummyRegressor(mean) |
| `fixed_sklearn` | `abalone` | 43 | `completed` | 2.0349 | 0.7682 | 0.75 | 391.52 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `abalone` | 43 | `completed` | 1.9972 | 15.2895 | 26.2656 | 367.36 | best_estimator=rf, eval_method=cv(3) |
| `dummy` | `concrete` | 42 | `completed` | 16.0536 | 0.0023 | 0.0 | 367.18 | DummyRegressor(mean) |
| `fixed_sklearn` | `concrete` | 42 | `completed` | 5.7061 | 0.1869 | 0.1719 | 372.04 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `concrete` | 42 | `completed` | 3.9441 | 15.0501 | 25.2344 | 359.53 | best_estimator=lgbm, eval_method=cv(3) |
| `dummy` | `concrete` | 43 | `completed` | 16.9715 | 0.0021 | 0.0 | 353.01 | DummyRegressor(mean) |
| `fixed_sklearn` | `concrete` | 43 | `completed` | 5.7080 | 0.1626 | 0.1562 | 357.04 | Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100) |
| `flaml` | `concrete` | 43 | `completed` | 5.1512 | 14.9962 | 19.4219 | 318.72 | best_estimator=lgbm, eval_method=cv(3) |
| `agentic_automl` | `breast_cancer` | 42 | `completed` | 0.9960 | 18.4161 | 1.125 | 352.09 | llm=live_ollama |
| `agentic_automl` | `breast_cancer` | 43 | `completed` | 0.9802 | 18.5408 | 1.1719 | 356.75 | llm=live_ollama |
| `agentic_automl` | `wine` | 42 | `completed` | 0.9710 | 12.6775 | 1.7188 | 355.51 | llm=live_ollama |
| `agentic_automl` | `wine` | 43 | `completed` | 0.9718 | 11.8436 | 1.0312 | 355.7 | llm=live_ollama |
| `agentic_automl` | `credit_g` | 42 | `completed` | 0.5926 | 15.9722 | 2.0781 | 356.39 | llm=live_ollama |
| `agentic_automl` | `credit_g` | 43 | `completed` | 0.5867 | 15.5561 | 9.1719 | 358.96 | llm=live_ollama |
| `agentic_automl` | `colic` | 42 | `completed` | 0.9126 | 7.3759 | 1.7188 | 357.4 | llm=live_ollama |
| `agentic_automl` | `colic` | 43 | `completed` | 0.8911 | 7.2935 | 2.0781 | 357.07 | llm=live_ollama |
| `agentic_automl` | `diabetes` | 42 | `completed` | 53.8534 | 14.3585 | 0.7969 | 358.4 | llm=live_ollama |
| `agentic_automl` | `diabetes` | 43 | `completed` | 53.4628 | 13.9962 | 0.7188 | 358.45 | llm=live_ollama |
| `agentic_automl` | `auto_mpg` | 42 | `completed` | 2.8650 | 13.1543 | 0.7656 | 358.84 | llm=live_ollama |
| `agentic_automl` | `auto_mpg` | 43 | `completed` | 3.2787 | 9.3991 | 0.75 | 359.05 | llm=live_ollama |
| `agentic_automl` | `abalone` | 42 | `completed` | 2.2116 | 23.2765 | 1.125 | 367.15 | llm=live_ollama |
| `agentic_automl` | `abalone` | 43 | `completed` | 2.0209 | 14.7685 | 0.9688 | 367.17 | llm=live_ollama |
| `agentic_automl` | `concrete` | 42 | `completed` | 9.7965 | 13.663 | 0.7969 | 353.01 | llm=live_ollama |
| `agentic_automl` | `concrete` | 43 | `completed` | 10.5033 | 12.7925 | 0.6719 | 268.06 | llm=live_ollama |

## 7. Measured Findings, Protocol Deviations & Limitations

### Protocol Deviations
- Sandbox execution uses Option A in-process P4+P3+M1 worker adapter (P4 ArtifactValidator & PolicyEnforcer remain active; Docker container launch omitted during benchmark sweep to avoid per-trial container overhead).
- Column names normalized to ASCII alphanumeric/underscore identifiers and string binary labels mapped to 0/1 identically across all comparators.
- FLAML uses estimator_list=['lgbm', 'rf', 'xgboost', 'extra_tree'] to avoid upstream flaml==2.8.0 / scikit-learn==1.10.0 LogisticRegression(n_jobs=...) incompatibility.

### Documented Dataset Exclusions
- **boston_housing:** Deprecated in scikit-learn due to ethical/racial-segregation concerns.
- **titanic (OpenML 40945):** Contains post-hoc target-leakage columns ('boat', 'body', 'home.dest') requiring domain-specific feature dropping outside generic AutoML scope.
- **adult / covertype (>20k rows):** Excluded from initial CPU-first MVP suite so 4 comparators x multiple seeds complete within bounded local student-hardware budgets.

### Limitations & Scope Boundary
- Measurements reflect local CPU-first execution on the listed hardware and 8-dataset suite; results do not claim universal superiority or bit-for-bit reproducibility across OS/hardware.
- Agentic AutoML includes LLM planning latency inside its total wall-clock budget, whereas conventional baselines (Dummy, Fixed sklearn, FLAML) spend 100% of runtime in local ML fitting.
- Final-test evaluation ran once per selected model under M1/M3 authorization with zero final-test leakage into planning, HPO, or model selection.

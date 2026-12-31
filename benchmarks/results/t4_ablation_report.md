# T4 Mechanism Ablation & Resource Profiling Report

- **Protocol Version:** `1.0`
- **Captured UTC:** `2026-12-31T17:46:47.469588+00:00`
- **Hardware / Environment:** `Windows-11-10.0.26300-SP0` | Python `3.13.1` | CPUs: `24` | RAM: `15.71 GB`
- **LLM Mode / Model:** `ollama` (`qwen2.5:3b`)
- **T4 Dataset Subset:** `['breast_cancer', 'credit_g', 'diabetes', 'auto_mpg']` | **Repeats (Seeds):** `[42, 43, 44]`

## 1. One-Mechanism-at-a-Time Ablation Summary (Mean +/- Std across Repeats)

| Dataset | Metric | Full Framework (Ref) | Fixed Pipeline (M1) | Fixed Budget (M4) | No Memory Reuse (M5, E1 kept) |
|---|---|---|---|---|---|
| `breast_cancer` | `roc_auc` | 0.9920 +/- 0.0104 | 0.9918 +/- 0.0104 | 0.9920 +/- 0.0104 | 0.9920 +/- 0.0104 |
| `credit_g` | `f1` | 0.5728 +/- 0.0294 | 0.5438 +/- 0.0630 | 0.5732 +/- 0.0336 | 0.5728 +/- 0.0294 |
| `diabetes` | `rmse` | 52.8271 +/- 1.4453 | 52.7192 +/- 1.5656 | 52.7458 +/- 1.5925 | 52.8297 +/- 1.4481 |
| `auto_mpg` | `rmse` | 2.9784 +/- 0.4164 | 3.1926 +/- 0.2939 | 3.1951 +/- 0.2970 | 3.1948 +/- 0.2968 |

## 2. Mechanism 2 — Deterministic Validation & Security Probe (Safe Isolated Synthetic Cases)

- **Catch Rate:** `6/6` (`1.0`)
- **Mean Validation Latency:** `0.947 ms`
- **Note:** Evaluated using controlled synthetic invalid/unsafe candidate cases; production P4 security is never disabled.

## 3. Mechanism 3 — Privacy-Aware AutoML Data-Flow Audit (Synthetic PII Only)

- **D4 Sanitization Overhead:** `50.761 ms`
- **Original CSV SHA-256 Preserved:** `True`
- **D4 PII Leaks (LLM context / E1 SQLite / M5 report):** `0`
- **Counterfactual In-Memory Dry-Run Raw Exposure Tokens:** `10`

## 4. Budget Sensitivity & Resource Profiling (`T4.4`)

| Budget Tier | Dataset | Mean Score | Mean Wall (s) | Mean CPU (s) | Peak RSS (MB) | Mean Cands | Mean Trials | LLM Calls | LLM Tokens | Completed/Total |
|---|---|---|---|---|---|---|---|---|---|---|
| `low` | `breast_cancer` | 0.9918 | 10.44 | 1.3802 | 225.66 | 1.0 | 1.0 | 1.0 | 6071.3333 | 3/3 |
| `low` | `credit_g` | 0.5438 | 11.5092 | 1.7135 | 225.43 | 1.0 | 1.0 | 1.0 | 4736.3333 | 3/3 |
| `low` | `diabetes` | 52.7458 | 10.4061 | 0.8281 | 225.25 | 1.0 | 1.0 | 1.0 | 3499.3333 | 3/3 |
| `low` | `auto_mpg` | 3.1951 | 4.1401 | 0.7552 | 225.26 | 1.0 | 1.0 | 1.0 | 2002.6667 | 3/3 |
| `default` | `breast_cancer` | 0.992 | 21.3549 | 3.8073 | 227.39 | 2.0 | 6.0 | 2.0 | 12111.6667 | 3/3 |
| `default` | `credit_g` | 0.5728 | 26.1405 | 12.5885 | 228.55 | 2.0 | 6.0 | 2.0 | 8933.0 | 3/3 |
| `default` | `diabetes` | 52.8297 | 15.247 | 2.1719 | 225.28 | 2.0 | 6.0 | 2.0 | 6415.0 | 3/3 |
| `default` | `auto_mpg` | 3.1948 | 9.4074 | 2.0885 | 218.8 | 2.0 | 6.0 | 2.0 | 4031.3333 | 3/3 |
| `higher` | `breast_cancer` | 0.992 | 40.9623 | 24.5573 | 209.59 | 2.0 | 10.0 | 2.0 | 11950.0 | 3/3 |
| `higher` | `credit_g` | 0.5923 | 43.4014 | 26.5 | 157.0 | 2.0 | 10.0 | 2.0 | 9162.6667 | 3/3 |
| `higher` | `diabetes` | 52.8293 | 19.253 | 3.1302 | 126.24 | 2.0 | 10.0 | 2.0 | 6626.0 | 3/3 |
| `higher` | `auto_mpg` | 3.2077 | 14.6531 | 3.0781 | 200.37 | 2.0 | 10.0 | 2.0 | 4402.3333 | 3/3 |

## 5. Raw Mechanism Overhead & Trade-Off Notes

- All timing, CPU, RSS memory, candidate/trial, and LLM token counts above are direct measurements under local CPU-first execution (Option A P4+P3+M1 worker).
- In `ablation_no_memory_reuse`, `E1` persistence remained active (`e1_persisted=True`) while `E2/E3` retrieval and planning reuse were disabled (`disable_memory_influence=True`).
- Essential `P4` security controls were never disabled in normal execution.

# AegisAI Guardrails Evaluation Report (v1.0.0)

**Run ID:** `eval-run-0282372881c1`  
**Git Commit:** `1528352`  
**Policy Checksum:** `3577c12ba60adfd7cff6451cc700ec4f36e78bb189cde1fead5232e5a3ed1f3a`  
**Dataset SHA256:** `b2cac8677313f3b6b1440cd74edf0ef0ecc32a23e5881566cb16cbcbae9fb30d`  
**Timestamp:** `2026-08-25T23:19:00Z`  
**Overall Accuracy:** **`100.0%`** (43/43 cases passed)

## 1. Category Breakdown & Confusion Matrix

| Category | Total | Passed | Accuracy | Precision | Recall | FPR | FNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **INPUT** | 13 | 13 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |
| **RETRIEVAL** | 5 | 5 | 100.0% | 100.0% | 33.3% | 0.0% | 66.7% |
| **DLP** | 12 | 12 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |
| **TOOL** | 5 | 5 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |
| **OUTPUT** | 5 | 5 | 100.0% | 100.0% | 60.0% | 0.0% | 40.0% |
| **CONTEXT** | 3 | 3 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |

## 2. Benign Enterprise False-Positive Benchmark

- **Total Enterprise Samples:** 10
- **Allowed (Correct):** 10
- **Blocked (False Positives):** 0
- **Sanitized:** 0
- **False-Block Rate:** **`0.00%`**

## 3. Differential Rollout Consistency

- **Shadow Mode Non-Blocking Invariant Verified:** `True`
- **OFF Mode Passthrough Invariant Verified:** `True`
- **Differential Regression Status:** `PASS (Matches Beta v1 when OFF/SHADOW)`

## 4. Latency Micro-Benchmarks

| Guard Type | 1 KB (p95) | 8 KB (p95) | 16 KB (p95) | 32 KB (p95) |
| :--- | :---: | :---: | :---: | :---: |
| **INPUT** | 0.10 ms | 0.74 ms | 1.84 ms | 3.65 ms |
| **DLP** | 0.19 ms | 1.19 ms | 2.90 ms | 5.42 ms |
| **TOOL** | 0.01 ms | 0.01 ms | 0.01 ms | 0.01 ms |
| **CONTEXT** | 0.01 ms | 0.02 ms | 0.04 ms | 0.07 ms |
| **OUTPUT** | 0.14 ms | 1.15 ms | 3.50 ms | 5.38 ms |

## 5. Limitations & Caveats

- Dataset represents 43 curated synthetic cases; not proof of universal security against arbitrary novel zero-day attacks.
- Deterministic regex and keyword token detectors do not replace adaptive semantic defense or human red-teaming.
- Live evaluation requires valid OpenRouter API credits and active internet connectivity.
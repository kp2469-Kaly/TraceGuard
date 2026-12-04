---
marp: true
theme: default
paginate: true
title: "TraceGuard: Context-Aware Self-Supervised Anomaly Detection for Autonomous AI Agent Workflows"
style: |
  section { font-size: 24px; }
  table { font-size: 19px; }
---

# TraceGuard
## Context-Aware Self-Supervised Anomaly Detection for Autonomous AI Agent Workflows

Kalyana Balaji Rajgopal Pabbisetty · Sathish Reddy Pidugu · Group 4

CS 572: Unsupervised Machine Learning · Northern Arizona University

**Website:** https://kp2469-kaly.github.io/TraceGuard/

**Code:** https://github.com/kp2469-Kaly/TraceGuard

**H1:** Self-supervised embeddings of partial traces flag eventual failure
better than classical anomaly detectors.

**H2:** Scoring a trace against *its own benchmark* (context-aware) beats
scoring against all benchmarks pooled (global).

Labels are used **only for evaluation**: never for fitting, model selection,
or thresholds.

---

## Why unsupervised, why partial traces?

- LLM agents produce long, multi-call traces, and reviewing them by hand is
  expensive.
- Failure labels (benchmark scores) are delayed or missing in deployment.
- A useful monitor should work **without labels** and **before the run
  ends**.
- Anomaly detection: learn what "normal" traces look like, then flag traces
  that do not fit.

---

## Data: `Exgentic/agent-llm-traces-v2`

- **10,056 sessions**, 241,473 LLM-call spans, from 115 runs
- 6 benchmarks · 5 models · 5 harnesses · 42% failures
- Spans are chat calls only: **no tool-execution spans**, so we use tool-call
  *requests*
- 29.5% of spans have zero duration, so **timing is not used**
- Median trace length 14 calls (p95 = 79, max = 300)

---

## Leakage-aware splits

- The same task is run under many model/harness configurations, so we
  recover the task from its benchmark marker and **split by task group**
  (70/15/15 within each benchmark).
- **7,575 sessions retained** · 1,275 task groups · **0 groups cross
  partitions**
- Train / Val / Test = **5,300 / 1,138 / 1,137** sessions (test: 39.9%
  failures)
- 2,481 τ² sessions have no task marker and are excluded. Their failure
  rate is 3-6 points higher, a possible selection bias.

---

## Features

**Per call (6):** log input/output tokens + missingness flags,
call-error flag, log tool-call requests

**Per prefix (16):** call count; token level, variability, growth;
output/input ratio; missing shares; error count/rate; tool-request
count/rate

Outcome fields (`success`, `status`, `score`) are never inputs.

---

## Methods

| Family | Method | Score |
|---|---|---|
| Classical (aggregate features) | PCA (7 comp.) | reconstruction error |
| | GMM (8 comp., BIC) | negative log-likelihood |
| | Isolation Forest (300 trees) | negated `score_samples` |
| | K-Means (k = 2, silhouette) | distance to nearest centroid |
| Self-supervised | **SSL-Global** | Mahalanobis distance to *all* training embeddings |
| | **SSL-Context (TraceGuard)** | Mahalanobis distance to *own benchmark's* embeddings |
| Reference | Prefix length | number of calls observed |

**Encoder:** 2-layer Transformer (width 64), trained to reconstruct masked
calls (15%). The trace embedding is the mean over calls; distances use
Ledoit-Wolf covariance.

---

## Evaluation protocol

- Score each held-out trace after **25 / 50 / 75 / 100%** of its calls, and
  after the **first 5 / 10 calls** (n = 1,046 / 815).
- **Primary metric: average precision** (no-skill = failure prevalence ≈
  0.40). AUROC is secondary.
- Fit on train. Scale scores and set the threshold (95th percentile) on
  **unlabelled** validation data. Test only for evaluation.
- 95% CIs from **1,000 task-group bootstrap** resamples, with paired
  differences against SSL-Context.

---

## Result: SSL-Context comes last

| Method | AP 100% | AUROC 100% | AP first 5 | AP first 10 |
|---|---:|---:|---:|---:|
| Isolation Forest | **0.473** | **0.580** | 0.436 | 0.423 |
| K-Means | 0.440 | **0.580** | 0.442 | 0.474 |
| SSL-Global | 0.448 | 0.577 | **0.468** | **0.475** |
| PCA | 0.445 | 0.573 | 0.419 | 0.392 |
| GMM | 0.446 | 0.533 | 0.414 | 0.401 |
| **SSL-Context** | 0.402 | 0.490 | 0.372 | 0.366 |
| *Prefix length* | 0.396 | 0.455 | 0.384 | 0.371 |
| *No-skill AP* | 0.399 | 0.5 | 0.384 | 0.371 |

SSL-Global − SSL-Context: **+0.047** AP [0.025, 0.071] at 100%, and
**+0.096** [0.072, 0.124] after 5 calls.

---

## Pooled comparison with 95% CIs

![w:1100](../results/figures/model_comparison.png)

SSL-Context's CI overlaps the no-skill line. It is statistically
indistinguishable from simply counting calls.

---

## Early detection: SSL-Global scores highest in the first calls

![w:1100](../results/figures/early_detection.png)

- After 5 and 10 calls, SSL-Global has the highest observed AP (0.468 / 0.475)
  and AUROC (0.626 / 0.648).
- The margin is small: K-Means reaches AP 0.474 at 10 calls. Not tested for
  significance.

---

## Per benchmark: the signal is uneven

AUROC at 100% of the trace:

| Benchmark (fail %) | IF | K-Means | SSL-Global | SSL-Context | Length |
|---|---:|---:|---:|---:|---:|
| SWE-bench (8.8%) | 0.744 | 0.591 | 0.774 | **0.803** | 0.450 |
| τ² Telecom (27.9%) | 0.635 | **0.691** | 0.654 | 0.570 | 0.364 |
| τ² Retail (31.2%) | 0.601 | **0.686** | 0.598 | 0.488 | 0.404 |
| BrowseCompPlus (49.7%) | 0.568 | **0.593** | 0.532 | 0.495 | 0.587 |
| τ² Airline (42.0%) | 0.390 | 0.464 | 0.386 | 0.386 | **0.534** |
| AppWorld (79.1%) | 0.410 | 0.416 | 0.414 | 0.351 | **0.665** |

- SWE-bench (rare failures) is where anomaly scores work best: SSL-Context
  reaches 0.803 and GMM 0.815.
- On AppWorld and τ² Airline, failures are **longer, not stranger**, so
  anomaly scores rank them the wrong way.

---

## Ablations and error analysis

![w:950](../results/figures/ablations.png)

- Removing *any* feature group slightly **raises** SSL-Context's AP, so no
  single group causes its weakness.
- SSL-Global relies on token and tool features (each worth about 0.03 AUROC
  when removed).
- Signal depends on the agent: Isolation Forest AUROC is **0.83** on
  DeepSeek-V3.2 runs but **0.52** on Gemini runs.
- Top false positives look like infrastructure noise (high error and
  missing-token rates).

---

## Why did context-aware scoring hurt?

1. **Small references.** 321-1,371 training traces per benchmark vs 5,300
   overall gives noisier covariance (τ² Airline shrinkage ≈ 16× the global
   value).
2. **Removes useful between-benchmark variation** that global scores keep.
3. **Failure ≠ atypical** on some benchmarks: long-but-normal failing runs
   look fine under any distance-to-normal score.

---

## Conclusions

- **H2 rejected:** SSL-Context was the weakest method at every checkpoint,
  no better than trace length.
- **H1 partly unsupported:** SSL-Global ≈ classical baselines on full traces,
  but it has the **highest observed early-detection scores** (5-10 calls).
- All pooled results have AUROC below 0.65. Some benchmarks and models do
  better (SWE-bench up to 0.82, DeepSeek-V3.2 up to 0.83).
  These detectors are not ready to deploy.
- The contribution is a **leakage-controlled negative result** with
  bootstrap confidence intervals.

---

## Limitations and next steps

**Limitations:** retrospective percentage checkpoints · 24.7% of sessions
excluded (τ² only) · no tool-execution or timing data · missing tool counts
treated as zero · single split/seed ·
encoder stopped at the 40-epoch cap · associations, not causes

**Next:** shrink context references toward the global one (hierarchical) ·
richer label-safe span content (tool names, finish reasons) · multiple seeds
and a pre-registered epoch budget · better τ² task extraction · prospective
evaluation

---

## Reproducibility

```bash
python -m pip install -r requirements.txt
python run.py          # full pipeline, about 10 min on CPU
python -m pytest -q    # 13 tests pass
```

- Dataset revision `ccd4c607` · seed 42 · code fingerprint
  `531ffdbdef9efc81`
- Outputs: `results/summary.json`, `metrics.csv`, `predictions.csv`,
  `error_analysis.json`, `figures/`
- Paper: `paper/final_report.pdf`
- **Website:** https://kp2469-kaly.github.io/TraceGuard/
- **Code:** https://github.com/kp2469-Kaly/TraceGuard

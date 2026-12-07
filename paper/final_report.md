---
title: "TraceGuard: Context-Aware Self-Supervised Anomaly Detection for Autonomous AI Agent Workflows"
author:
  - Kalyana Balaji Rajgopal Pabbisetty
  - Sathish Reddy Pidugu
date: "Group 4 · CS 572: Unsupervised Machine Learning · Northern Arizona University · Fall 2026"
---

::: {custom-style="Abstract"}
**Abstract.** Autonomous agents built on large language models (LLMs) produce
long, multi-step execution traces, and failure labels for those traces often
arrive late or not at all. We study whether failing agent runs can be flagged
from partial traces without labels. We propose TraceGuard, which trains a
small Transformer encoder to reconstruct masked LLM calls and scores a trace
by its Mahalanobis distance to the training embeddings of its own benchmark
(SSL-Context). We compare it with the same encoder scored against all
benchmarks pooled (SSL-Global) and with four classical detectors: PCA, a
Gaussian mixture model, Isolation Forest and K-Means. Using 10,056 traces from
the public `Exgentic/agent-llm-traces-v2` dataset, task-grouped splits and no
use of labels except for evaluation, we test on 1,137 held-out sessions (39.9%
failures). SSL-Context performed worst among the anomaly methods at every
checkpoint (full-trace average precision 0.402, AUROC 0.490), no better than
counting calls. SSL-Global was competitive with the best classical method on
full traces (AP 0.448 vs 0.473 for Isolation Forest) and had the highest
observed scores early in a run (AP 0.468 after five calls, 0.475 after ten).
Self-supervised embeddings therefore carry an early-warning signal, but
scoring each trace against its own benchmark hurts rather than helps.
:::

**Keywords:** anomaly detection, self-supervised learning, LLM agents,
execution traces, early failure detection.

# 1. Introduction

Tool-using LLM agents solve tasks such as fixing software bugs, answering
research questions and serving customers by calling a model many times and
acting on its output. A single run can contain hundreds of model calls, and
reviewing runs by hand is expensive. Success labels, such as a benchmark score
or a customer outcome, are often delayed or missing. A practical monitor
should therefore work without labels and, ideally, raise a flag before a run
ends. Unsupervised anomaly detection fits this setting: learn what normal
traces look like and flag traces that do not fit.

Two design choices shape such a monitor. The first is the **representation**.
Summary statistics such as call counts and mean token use ignore the order of
events, while a sequence model trained by self-supervision may capture
patterns those statistics miss. The second is the **reference distribution**.
Traces from different tasks differ greatly: a 60-call software-engineering run
can be normal while a 60-call customer-service run is not. Scoring each trace
against traces from its own benchmark (context-aware scoring) was expected to
remove this variation.

We hypothesised that combining both ideas would rank failing runs highest
(H1: self-supervised beats classical; H2: context-aware beats global). This
paper makes four contributions:

1. **TraceGuard**, a context-aware anomaly score built on a masked-call
   Transformer encoder of partial agent traces.
2. A leakage-controlled evaluation with task-grouped splits, no labels used
   for fitting, model selection or thresholds, and early-detection
   checkpoints.
3. A comparison with four classical detectors and a length-only reference,
   with task-group bootstrap confidence intervals, feature ablations and
   error analysis.
4. A negative result with an explanation: per-benchmark scoring hurts, while
   the global self-supervised score gives the strongest early warning.

# 2. Related Work

**Classical anomaly detection.** Chandola et al. [1] survey density-,
distance- and reconstruction-based detectors. We use one of each:
PCA reconstruction error, Gaussian mixture likelihood, distance to the
nearest K-Means centroid, and Isolation Forest [2], which isolates outliers
with random splits. PCA on event-count vectors was an early, effective method
for detecting problems in system console logs [3].

**Deep and self-supervised sequence anomaly detection.** DeepLog [4] models
system logs with an LSTM and flags unlikely next events. LogBERT [5] adapts
masked-token pre-training from BERT [6] to log sequences, built on the
Transformer [7]. Deep SVDD [8] learns a compact embedding of normal data and
scores distance from its centre. For embedding-space scoring, Mahalanobis
distance to class-conditional Gaussians is a strong out-of-distribution
detector [9]; we use a Ledoit-Wolf shrinkage covariance [10] to keep it stable
in small samples. TraceGuard follows this line, but operates on LLM-call
telemetry rather than log templates, and adds a per-context reference
distribution.

**LLM agents and their failures.** Agents are evaluated on benchmarks such as
SWE-bench [11], τ-bench and τ²-bench [12, 13], AppWorld [14] and
BrowseComp-Plus [15]. Cemri et al. [16] built a taxonomy of why multi-agent LLM
systems fail from annotated traces, which requires labels and human review.
To our knowledge, unsupervised early failure detection from agent execution
telemetry has received little study.

# 3. Methodology

## 3.1 Problem setting

A trace is a sequence of LLM calls $x_1, \dots, x_T$. At a checkpoint $t$ the
monitor sees only the prefix $x_{1:t}$ and outputs an anomaly score. Higher
scores should indicate failure. No outcome label is available to the
detector.

## 3.2 Features

All features come from explicit allowlists; outcome fields (`success`,
`status`, `score`) are never inputs. Each call has six **sequence features**:
log input tokens, an input-missing flag, log output tokens, an output-missing
flag, a call-error flag and log tool-call requests. Each prefix also has
sixteen **aggregate features**: log call count; mean, maximum and standard
deviation of log input and output tokens; input-token growth; log
output/input ratio; missing-token shares; log error count and error rate; and
log total tool requests, requests per call and the share of calls with tool
requests. Timing is not used, because 29.5% of spans have zero duration.

## 3.3 Classical baselines

The baselines use the aggregate features and are fitted on training prefixes.
Their configurations are chosen without labels (Table 1).

| Method | Anomaly score | Configuration (label-free selection) |
|---|---|---|
| PCA | reconstruction error | 7 components (94.5% variance) |
| GMM | negative log-likelihood | 8 components (lowest BIC) |
| Isolation Forest | negated path-length score | 300 trees, 256 samples |
| K-Means | distance to nearest centroid | k = 2 (best silhouette, 0.437) |

: **Table 1.** Classical baselines.

## 3.4 Self-supervised sequence encoder (TraceGuard)

A two-layer Transformer encoder (width 64, four heads, dropout 0.1) reads the
per-call sequence features. Following masked modelling [6], 15% of calls in
random training prefixes are masked and the encoder learns to reconstruct
them. Token-change features are excluded because they would reveal a masked
neighbour's value. Training uses AdamW (learning rate $10^{-3}$, weight decay
0.01), batch size 64, up to 40 epochs and early stopping on a fixed masked set
of unlabelled validation traces; the best validation loss was 0.260. A
trace's embedding $z$ is the mean of its call embeddings. We score it in two
ways:

- **SSL-Global:** $s(z) = (z-\mu)^\top \Sigma^{-1} (z-\mu)$, with mean $\mu$
  and Ledoit-Wolf covariance $\Sigma$ of all training embeddings.
- **SSL-Context (TraceGuard):** the same distance, but $\mu_b$ and $\Sigma_b$
  are estimated from the training embeddings of the trace's own benchmark
  $b$ (321 to 1,371 traces per benchmark).

Log distances are standardised using unlabelled validation scores, so all
benchmarks share one scale and one threshold.

# 4. Dataset and Experimental Setup

## 4.1 Dataset

We use the train split of `Exgentic/agent-llm-traces-v2` (pinned revision
`ccd4c607`). It contains 10,056 sessions and 241,473 spans from 115 runs,
covering six benchmark subsets (AppWorld, BrowseCompPlus, SWE-bench, τ²
Airline, Retail and Telecom), five models (DeepSeek-V3.2, Kimi-K2.5,
claude-opus-4-5, gemini-3-pro-preview, gpt-5.2) and five agent harnesses.
There are 5,829 successes and 4,227 failures. Each span is one LLM call; the
dataset has no tool-execution spans, so tool use is measured as tool-call
requests in model outputs. The median trace has 14 calls (mean 24.0, maximum
300). In 11.2% of spans the input-token count is missing, and 95.7% of
error spans have a missing count, so missingness is kept as explicit flags.

## 4.2 Leakage-aware splits

The same task is run under many model and harness configurations, so a random
split by session would place one task in both training and test data. We
recover each task from benchmark markers in the first input messages and
assign whole task groups to train, validation and test (70/15/15, seed 42)
within each benchmark (Table 2). 2,481 τ² sessions without a task marker are
excluded.

| Benchmark | Retained | Tasks | Train/Val/Test | Fail. |
|---|---:|---:|---|---:|
| AppWorld | 1,500 | 408 | 1,050/225/225 | 75.2% |
| BrowseCompPlus | 1,948 | 188 | 1,363/293/292 | 56.7% |
| SWE-bench | 1,959 | 160 | 1,371/294/294 | 8.0% |
| τ² Airline | 459 | 148 | 321/69/69 | 46.0% |
| τ² Retail | 852 | 311 | 596/128/128 | 33.3% |
| τ² Telecom | 857 | 60 | 599/129/129 | 36.6% |
| **Total** | **7,575** | **1,275** | **5,300/1,138/1,137** | 42.2% |

: **Table 2.** Retained sessions and task-grouped splits.

## 4.3 Protocol and metrics

Models are fitted on training data only. Unlabelled validation data is used
for early stopping, score standardisation and thresholds; its labels are never
read. Each test trace is scored after 25%, 50%, 75% and 100% of its calls, and
after exactly 5 and 10 calls for sessions longer than that (n = 1,046 and
815). Baselines and embedding references are refitted at each checkpoint;
the encoder is trained once. Failure is the positive class. Average precision
(AP) is the primary metric, since its no-skill value equals the failure rate
(0.399 on the test set); AUROC is also reported. 95% confidence intervals come
from 1,000 bootstrap resamples of test task groups, and paired differences use
the same resamples. A label-free **prefix length** score (number of calls
seen) shows how much signal comes from length alone. Ablations retrain the
encoder without the token, error or tool feature group. The full pipeline runs
in about eight minutes on a laptop CPU with Python 3.12, PyTorch and
scikit-learn.

# 5. Results

## 5.1 Main comparison

Table 3 reports pooled AP at every checkpoint. Isolation Forest is best on
full traces, while SSL-Global has the highest observed AP after 5 and 10
calls. SSL-Context is the weakest anomaly method at every checkpoint and is
close to the prefix-length reference. AUROC tells the same story (Table 4,
Fig. 1).

| Method | 25% | 50% | 75% | 100% | 5 calls | 10 calls |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 0.414 | 0.441 | 0.432 | 0.445 | 0.419 | 0.392 |
| GMM | 0.401 | 0.410 | 0.426 | 0.446 | 0.414 | 0.401 |
| Isolation Forest | **0.439** | **0.466** | **0.474** | **0.473** | 0.436 | 0.423 |
| K-Means | **0.439** | 0.460 | 0.446 | 0.440 | 0.442 | 0.474 |
| SSL-Global | 0.433 | 0.453 | 0.453 | 0.448 | **0.468** | **0.475** |
| SSL-Context | 0.389 | 0.399 | 0.397 | 0.402 | 0.372 | 0.366 |
| Prefix length | 0.398 | 0.396 | 0.396 | 0.396 | 0.384 | 0.371 |

: **Table 3.** Pooled average precision on the test set (no-skill 0.399; 0.384 at 5 calls; 0.371 at 10 calls).

| Method | 25% | 50% | 75% | 100% | 5 calls | 10 calls |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 0.535 | 0.539 | 0.528 | 0.573 | 0.560 | 0.543 |
| GMM | 0.509 | 0.479 | 0.504 | 0.533 | 0.550 | 0.511 |
| Isolation Forest | 0.563 | 0.570 | 0.587 | **0.580** | 0.569 | 0.559 |
| K-Means | **0.575** | **0.596** | **0.597** | **0.580** | 0.565 | 0.610 |
| SSL-Global | 0.569 | 0.594 | 0.580 | 0.577 | **0.626** | **0.648** |
| SSL-Context | 0.486 | 0.491 | 0.485 | 0.490 | 0.474 | 0.482 |
| Prefix length | 0.457 | 0.454 | 0.455 | 0.455 | 0.500 | 0.500 |

: **Table 4.** Pooled AUROC on the test set (no-skill 0.5).

![**Figure 1.** Pooled AP and AUROC on full traces with 95% task-group bootstrap intervals. The dashed line is random guessing. Isolation Forest scores highest; SSL-Context sits on the random line.](../results/figures/model_comparison.png){width=6.6in}

Paired against SSL-Context, SSL-Global gains +0.047 AP [0.025, 0.071] on full
traces, +0.096 [0.072, 0.124] after five calls and +0.109 [0.077, 0.144] after
ten. Isolation Forest gains +0.070 [0.040, 0.100] on full traces. The
difference between SSL-Context and prefix length is not significant
(−0.004 [−0.063, 0.063]). At a threshold set to the 95th percentile of
unlabelled validation scores, each method flags 4–7% of test sessions, so
recall is low (2.9–7.3%).

![**Figure 2.** Pooled AP and AUROC after 25%, 50%, 75% and 100% of each trace. Shaded bands are 95% intervals. Most methods stay slightly above random throughout; SSL-Context and prefix length do not.](../results/figures/early_detection.png){width=6.6in}

## 5.2 Per-benchmark results

Within benchmarks the picture is uneven (Fig. 3). On SWE-bench, where only
8.8% of runs fail, the anomaly scores work well: SSL-Context reaches AUROC
0.803 and AP 0.345 against a no-skill AP of 0.088, close to the best method
(GMM, AUROC 0.815). On AppWorld and τ² Airline every anomaly method has AUROC
below 0.5, while prefix length scores 0.665 and 0.534: failing runs there are
longer, not stranger. K-Means is strongest on BrowseCompPlus and τ² Retail and
Telecom. Averaged over benchmarks, SSL-Context's AUROC is 0.516 against 0.560
for SSL-Global, so its pooled deficit is partly a within-benchmark deficit.

![**Figure 3.** Average precision of each method (rows) on each benchmark (columns) for full traces. "prev." is the test failure rate, which equals the random-guess score.](../results/figures/benchmark_average_precision.png){width=5.6in}

## 5.3 Ablations and error analysis

Removing any feature group slightly raises SSL-Context's full-trace AP
(0.402 to 0.414–0.419), so no single group explains its weakness (Fig. 4). For
SSL-Global, removing token or tool features lowers AUROC from 0.577 to 0.551
and 0.550, while removing error features leaves it unchanged (0.580). These
differences are within bootstrap noise and are descriptive only.

![**Figure 4.** Full-trace AP when the encoder is retrained without token, error or tool features. Left: SSL-Context. Right: SSL-Global.](../results/figures/ablations.png){width=6.6in}

The signal depends strongly on the agent model and harness. Isolation Forest
reaches AUROC 0.828 and SSL-Global 0.792 on DeepSeek-V3.2 runs, but only 0.524
and 0.460 on gemini-3-pro-preview runs. The highest-scoring false positives
were successful runs with high call-error rates and missing token counts,
which look like infrastructure noise rather than agent failure. The
lowest-scoring missed failures were short `smolagents_code` runs, whose zero
tool requests are a harness artefact and look normal in this feature space.

# 6. Discussion

**H1 (self-supervised beats classical) is only partly supported.** On full
traces SSL-Global is in the same range as the classical detectors, and
Isolation Forest is nominally best. The encoder's advantage appears early:
after 5 and 10 calls SSL-Global has the highest observed AP and AUROC. Its
margin over K-Means at 10 calls is small (0.475 vs 0.474), so it is not
evidence of superiority over every baseline, but it suggests that an
order-aware representation extracts more from the first few calls than
aggregate statistics do.

**H2 (context-aware beats global) is rejected.** Per-benchmark scoring was
worse at every checkpoint, pooled and on average within benchmarks. Three
explanations fit the evidence. First, the per-benchmark references are small
(321–1,371 traces against 5,300 globally); the fitted Ledoit-Wolf shrinkage
for τ² Airline is about 16 times the global value, indicating a much less
reliable covariance estimate. Second, per-benchmark standardisation removes
differences between benchmarks, and those differences correlate with failure
rate when results are pooled. Third, on AppWorld and τ² Airline failing runs
are longer but not otherwise atypical, so any distance to "normal" ranks them
poorly, and conditioning on the benchmark cannot change that.

**Practical implications.** The best pooled AUROC is 0.65, which is too weak
for automatic intervention. However, distance-based scores on token, error and
tool telemetry do carry a failure signal, and in settings where failures are
rare, such as SWE-bench, they could help prioritise which runs a human should
review first.

# 7. Conclusion

TraceGuard tested whether a context-aware, self-supervised trace score would
flag failing LLM-agent runs better than classical anomaly detectors. Under
task-grouped splits and with labels used only for evaluation, it did not:
SSL-Context was the weakest method and no better than counting calls. The same
encoder scored against all benchmarks (SSL-Global) matched the classical
baselines on full traces and gave the strongest early warning after 5–10
calls. Future work includes shrinking context references toward the global
reference instead of fitting them independently, adding richer label-safe
span content such as tool names and finish reasons, training with multiple
seeds, and evaluating prospectively on live agent runs. Code, results and
figures are available at <https://github.com/kp2469-Kaly/TraceGuard>.

# References

::: {custom-style="Bibliography"}
[1] V. Chandola, A. Banerjee, and V. Kumar, "Anomaly detection: A survey," *ACM Computing Surveys*, vol. 41, no. 3, art. 15, 2009.

[2] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," in *Proc. IEEE Int. Conf. on Data Mining (ICDM)*, 2008, pp. 413–422.

[3] W. Xu, L. Huang, A. Fox, D. Patterson, and M. I. Jordan, "Detecting large-scale system problems by mining console logs," in *Proc. ACM Symp. on Operating Systems Principles (SOSP)*, 2009, pp. 117–132.

[4] M. Du, F. Li, G. Zheng, and V. Srikumar, "DeepLog: Anomaly detection and diagnosis from system logs through deep learning," in *Proc. ACM Conf. on Computer and Communications Security (CCS)*, 2017, pp. 1285–1298.

[5] H. Guo, S. Yuan, and X. Wu, "LogBERT: Log anomaly detection via BERT," in *Proc. Int. Joint Conf. on Neural Networks (IJCNN)*, 2021.

[6] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional Transformers for language understanding," in *Proc. NAACL-HLT*, 2019, pp. 4171–4186.

[7] A. Vaswani et al., "Attention is all you need," in *Advances in Neural Information Processing Systems 30*, 2017.

[8] L. Ruff et al., "Deep one-class classification," in *Proc. Int. Conf. on Machine Learning (ICML)*, 2018, pp. 4393–4402.

[9] K. Lee, K. Lee, H. Lee, and J. Shin, "A simple unified framework for detecting out-of-distribution samples and adversarial attacks," in *Advances in Neural Information Processing Systems 31*, 2018.

[10] O. Ledoit and M. Wolf, "A well-conditioned estimator for large-dimensional covariance matrices," *Journal of Multivariate Analysis*, vol. 88, no. 2, pp. 365–411, 2004.

[11] C. E. Jimenez et al., "SWE-bench: Can language models resolve real-world GitHub issues?" in *Proc. Int. Conf. on Learning Representations (ICLR)*, 2024.

[12] S. Yao, N. Shinn, P. Razavi, and K. Narasimhan, "τ-bench: A benchmark for tool-agent-user interaction in real-world domains," arXiv:2406.12045, 2024.

[13] V. Barres, H. Dong, S. Ray, X. Si, and K. Narasimhan, "τ²-Bench: Evaluating conversational agents in a dual-control environment," arXiv:2506.07982, 2025.

[14] H. Trivedi et al., "AppWorld: A controllable world of apps and people for benchmarking interactive coding agents," in *Proc. Annual Meeting of the Association for Computational Linguistics (ACL)*, 2024.

[15] Z. Chen et al., "BrowseComp-Plus: A more fair and transparent evaluation benchmark of deep-research agent," arXiv preprint, 2025.

[16] M. Cemri et al., "Why do multi-agent LLM systems fail?" arXiv:2503.13657, 2025.

[17] Exgentic, "agent-llm-traces-v2" dataset, Hugging Face. <https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2>
:::

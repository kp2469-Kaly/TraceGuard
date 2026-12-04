# TraceGuard: Context-Aware Self-Supervised Anomaly Detection for Autonomous AI Agent Workflows

**Kalyana Balaji Rajgopal Pabbisetty** · **Sathish Reddy Pidugu** · Group 4  
Northern Arizona University · CS 572: Unsupervised Machine Learning · Fall 2026

> **Run provenance.** All numbers come from a full run of `run.py` (CPU, seed
> 42, `quick_mode = false`, 1,000 bootstrap resamples). It was first run on
> 2026-12-02 and re-run on 2026-12-03 with identical results; the files in
> `results/` come from the 2026-12-03 run. Dataset revision `ccd4c607cb708b4bb9e043bdc63a9013df35a9bc`;
> code fingerprint `531ffdbdef9efc81`; extraction fingerprint
> `d27d06fde9a2d00c`. Outputs are in `results/` (`summary.json`, `metrics.csv`,
> `predictions.csv`, `sessions.csv`, `error_analysis.json`, `figures/`).

## Abstract

We ask two questions about AI-agent execution traces. First, do
self-supervised representations of partial traces flag behaviour linked to
eventual task failure better than classical unsupervised anomaly detectors?
Second, is it better to score each trace against its own benchmark
(context-aware) or against all benchmarks pooled (global)? We use 10,056
traces from `Exgentic/agent-llm-traces-v2`. Each trace is turned into a
sequence of per-call features: token use, call errors and tool-call requests.
A small Transformer is trained to reconstruct masked calls, and traces are
scored by their Mahalanobis distance in its embedding space. This is compared
with PCA, a Gaussian mixture, Isolation Forest and K-Means. Outcome labels are
never used for fitting, model selection or thresholds; they are used only to
evaluate. Splits are grouped by task, so no task appears in more than one
partition.

On 1,137 held-out sessions (39.9% failures), the proposed context-aware
encoder score (**SSL-Context**) did not beat the others. It ranked last
among the six anomaly methods at every checkpoint, with full-trace average
precision (AP) 0.402 [95% CI 0.349, 0.464] and AUROC 0.490, close to the
no-skill AP of 0.399. The global encoder score (**SSL-Global**) was
competitive with the best classical baseline: AP 0.448 vs Isolation Forest
0.473 at the full trace. SSL-Global had the highest observed scores early on,
with AP 0.468 after five calls and 0.475 after ten (AUROC 0.626 and 0.648),
although K-Means was close at ten calls (AP 0.474).
SSL-Global beat SSL-Context by +0.047 AP [0.025, 0.071] at the full trace and
by +0.096 [0.072, 0.124] after five calls. All pooled results have AUROC
below 0.65, although some benchmarks and model subgroups show stronger
performance (for example, AUROC 0.80 on SWE-bench). Neither hypothesis is supported.
Self-supervised embeddings do carry some early-warning signal, and scoring per
benchmark hurts rather than helps.

## 1. Introduction

Tool-using LLM agents produce long, multi-step traces. Reviewing them by hand
is expensive. Failure labels such as benchmark scores often arrive late or not
at all, so a useful monitor should work without labels and, ideally, before a
run ends. Anomaly detection fits this: model what normal traces look like, and
flag traces that do not fit.

Two design questions follow:

- **Representation.** Hand-made summary statistics (counts, means, ratios)
  ignore the order of events. A sequence model trained by self-supervision
  (masked-span reconstruction) might capture patterns those statistics miss.
- **Reference distribution.** Traces from different benchmarks differ a lot:
  a 60-call SWE-bench run can be normal while a 60-call τ² run is not.
  Scoring against the trace's own benchmark was expected to remove this
  variation.

The hypothesis was that SSL-Context, which combines both ideas, would rank
failures highest.

**Contributions.**

1. **TraceGuard**, a context-aware anomaly score built on a self-supervised
   (masked-call) Transformer encoder of partial agent traces.
2. A leakage-controlled evaluation: task-grouped splits, no labels used for
   fitting, selection or thresholds, and early-detection checkpoints.
3. A comparison against four classical detectors and a length-only reference,
   with task-group bootstrap intervals, ablations and error analysis.
4. A negative result with an explanation: per-benchmark scoring hurts, while
   the global self-supervised score has the highest observed early-detection
   scores.

## 2. Data

### 2.1 Source

`Exgentic/agent-llm-traces-v2` (train split, pinned revision above) contains
10,056 sessions and 241,473 spans from 115 runs. They cover six benchmark
subsets (AppWorld, BrowseCompPlus, SWE-bench, τ² Airline/Retail/Telecom), five
models (DeepSeek-V3.2, Kimi-K2.5, claude-opus-4-5, gemini-3-pro-preview,
gpt-5.2) and five harnesses. There are 5,829 successes and 4,227 failures.
Each span is one LLM chat call. **The dataset has no tool-execution spans**,
so tool use is measured as tool-call *requests* found in model outputs.
Trace length has median 14 calls, mean 24.0, 95th percentile 79 and maximum
300.

The audit found several properties that shaped the feature set:

- 29.5% of spans have zero duration, and 4,276 sessions have zero duration
  on every span. **Timing features are therefore not used.**
- 11.2% of spans have no input-token count, and 8.9% record a call error.
  95.7% of error spans have no input-token count, so missingness itself is
  informative. It is kept as explicit indicator features.
- The `smolagents_code` harness writes code instead of making tool calls, so
  it has zero tool-call requests by construction.

### 2.2 Task identity and leakage-aware splits

The same benchmark task is run under many model/harness configurations. A
random split by session would put the same task in both train and test.
Tasks are therefore recovered from explicit benchmark markers in the first
input messages, normalised, and qualified by benchmark. Whole task groups are
then assigned to train/validation/test (70/15/15, seed 42) within each
benchmark.

| Benchmark | Sessions | Retained | Task groups | Train / Val / Test | Failure rate (retained) | Failure rate (excluded) |
|---|---:|---:|---:|---|---:|---:|
| AppWorld | 1,500 | 1,500 | 408 | 1,050 / 225 / 225 | 75.2% | n/a |
| BrowseCompPlus | 1,948 | 1,948 | 188 | 1,363 / 293 / 292 | 56.7% | n/a |
| SWE-bench | 1,959 | 1,959 | 160 | 1,371 / 294 / 294 | 8.0% | n/a |
| τ² Airline | 957 | 459 | 148 | 321 / 69 / 69 | 46.0% | 48.8% |
| τ² Retail | 1,848 | 852 | 311 | 596 / 128 / 128 | 33.3% | 39.1% |
| τ² Telecom | 1,844 | 857 | 60 | 599 / 129 / 129 | 36.6% | 40.2% |
| **Total** | **10,056** | **7,575** | **1,275** | **5,300 / 1,138 / 1,137** | | |

All 2,481 excluded sessions are τ² runs with no task marker. They come
entirely from the `openai_solo` and `tool_calling` harnesses. Their failure
rates are 2.8-5.7 points higher than the retained τ² sessions, which is a
possible source of selection bias. No task group crosses partitions. Failure
prevalence is 42.9% in train, 41.1% in validation and 39.9% in test.

## 3. Method

### 3.1 Features

All features come from explicit allowlists in `src/traceguard/data.py`.
Outcome fields (`success`, `status`, `score`) are never inputs.

- **Per-call (sequence) features, 6:** log input tokens, input-missing flag,
  log output tokens, output-missing flag, call-error flag, log tool-call
  requests.
- **Aggregate prefix features, 16:** log call count; mean, max and standard
  deviation of log input and output tokens; input growth; log output/input
  ratio; missing-token shares; log error count and error rate; log total tool
  requests, requests per call, and share of calls with tool requests.

Token-change features are not given to the encoder, because they would reveal
the value of a masked neighbouring call.

### 3.2 Baselines (aggregate features, fitted on training prefixes)

| Method | Score | Configuration selected without labels (full-trace checkpoint) |
|---|---|---|
| PCA | reconstruction error | 7 components (94.5% variance; target ≥ 90%) |
| Gaussian mixture | negative log-likelihood | 8 components (lowest BIC of 1/2/4/6/8) |
| Isolation Forest | negated `score_samples` [1] | 300 trees, 256 samples per tree |
| K-Means | distance to nearest centroid | k = 2 (best silhouette, 0.437) |

### 3.3 Self-supervised sequence encoder

A 2-layer Transformer encoder [4] (width 64, 4 heads, dropout 0.1) is trained to
reconstruct randomly masked calls (15% mask rate) in random prefixes of
training traces. The masked-modelling objective follows [2]. Training uses
AdamW (lr 1e-3, weight decay 0.01), batch size 64, at most 40 epochs, and
patience 5. Early stopping uses a fixed masked set of unlabelled validation
traces. The main encoder's best validation loss was 0.260, at epoch 40 (the
epoch cap). A trace's embedding is the mean of its observed calls'
embeddings.

- **SSL-Global:** Mahalanobis distance from the embedding to all training
  embeddings, with a Ledoit-Wolf covariance [3].
- **SSL-Context (TraceGuard):** the same encoder, but the distance is taken
  to the training embeddings of the trace's own benchmark (321-1,371 training
  traces per benchmark).

Log distances are standardised using unlabelled validation scores, so that
benchmarks share one scale and one threshold.

### 3.4 Evaluation protocol

- **Data roles.** Models are fitted on training data only. Unlabelled
  validation data is used for early stopping, score standardisation and
  thresholds; its outcome labels are never used. Test data is used only for
  the final evaluation.
- **Checkpoints.** Each test trace is scored after the first 25/50/75/100% of
  its calls. It is also scored after exactly 5 and exactly 10 calls, using
  only sessions longer than that (n = 1,046 and 815). The baseline models and
  the embedding reference distributions are refit at each checkpoint. The
  Transformer encoder is trained once and shared across checkpoints.
- **Metrics.** Failure is the positive class. AP is the primary metric
  (no-skill AP equals failure prevalence); AUROC is also reported. At a
  threshold set to the 95th percentile of unlabelled validation scores, we
  report precision, recall, F1 and false-positive rate.
- **Uncertainty.** 95% CIs come from 1,000 cluster bootstrap resamples of
  test *task groups*. Paired differences against SSL-Context use the same
  resamples.
- **Reference.** A label-free "prefix length" score (number of calls
  observed) shows how much signal comes from length alone.
- **Ablations** retrain the encoder without the token, error or tool feature
  group (all direct, derived and missingness features of that group).

## 4. Results

### 4.1 Main comparison (all benchmarks pooled)

**Average precision** (no-skill = 0.399 for percentage checkpoints, 0.384 at
5 calls, 0.371 at 10 calls):

| Method | 25% | 50% | 75% | 100% | First 5 calls | First 10 calls |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 0.414 | 0.441 | 0.432 | 0.445 | 0.419 | 0.392 |
| GMM | 0.401 | 0.410 | 0.426 | 0.446 | 0.414 | 0.401 |
| Isolation Forest | **0.439** | 0.466 | **0.474** | **0.473** | 0.436 | 0.423 |
| K-Means | **0.439** | 0.460 | 0.446 | 0.440 | 0.442 | 0.474 |
| SSL-Global | 0.433 | 0.453 | 0.453 | 0.448 | **0.468** | **0.475** |
| **SSL-Context** | 0.389 | 0.399 | 0.397 | 0.402 | 0.372 | 0.366 |
| *Prefix length* | 0.398 | 0.396 | 0.396 | 0.396 | 0.384 | 0.371 |

**AUROC** (no-skill = 0.5):

| Method | 25% | 50% | 75% | 100% | First 5 calls | First 10 calls |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 0.535 | 0.539 | 0.528 | 0.573 | 0.560 | 0.543 |
| GMM | 0.509 | 0.479 | 0.504 | 0.533 | 0.550 | 0.511 |
| Isolation Forest | 0.563 | 0.570 | 0.587 | **0.580** | 0.569 | 0.559 |
| K-Means | **0.575** | **0.596** | **0.597** | **0.580** | 0.565 | 0.610 |
| SSL-Global | 0.569 | 0.594 | 0.580 | 0.577 | **0.626** | **0.648** |
| **SSL-Context** | 0.486 | 0.491 | 0.485 | 0.490 | 0.474 | 0.482 |
| *Prefix length* | 0.457 | 0.454 | 0.455 | 0.455 | 0.500 | 0.500 |

![Pooled AP and AUROC at 100% of the trace, with 95% task-group bootstrap CIs](../results/figures/model_comparison.png)

**Paired AP difference vs SSL-Context** (method minus SSL-Context, mean
[95% CI]):

| Method | 100% | First 5 calls | First 10 calls |
|---|---|---|---|
| Isolation Forest | +0.070 [0.040, 0.100] | +0.063 [0.036, 0.091] | +0.057 [0.029, 0.087] |
| SSL-Global | +0.047 [0.025, 0.071] | +0.096 [0.072, 0.124] | +0.109 [0.077, 0.144] |
| K-Means | +0.037 [−0.006, 0.087] | +0.069 [0.042, 0.102] | +0.108 [0.071, 0.150] |
| PCA | +0.044 [0.008, 0.080] | +0.046 [0.023, 0.072] | +0.028 [−0.006, 0.064] |
| GMM | +0.043 [0.017, 0.073] | +0.042 [0.021, 0.063] | +0.036 [0.010, 0.066] |
| Prefix length | −0.004 [−0.063, 0.063] | +0.008 [−0.022, 0.036] | +0.001 [−0.034, 0.036] |

Every anomaly method beats SSL-Context on almost every checkpoint, and most
of these intervals exclude zero. SSL-Context is statistically
indistinguishable from the length-only reference. At the
95th-percentile threshold every method flags only 4-7% of test sessions,
so recall is low (2.9-7.3% at the full trace). SSL-Context has the highest
false-positive rate (6.9%).

![Early detection: pooled AP and AUROC by observed share of trace](../results/figures/early_detection.png)

### 4.2 Per-benchmark results (full trace)

| Benchmark | n | Failure rate | PCA | GMM | IF | K-Means | SSL-Global | SSL-Context | Prefix length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AppWorld | 225 | 79.1% | 0.396 | 0.368 | 0.410 | 0.416 | 0.414 | 0.351 | **0.665** |
| BrowseCompPlus | 292 | 49.7% | 0.551 | 0.490 | 0.568 | **0.593** | 0.532 | 0.495 | 0.587 |
| SWE-bench | 294 | 8.8% | 0.729 | **0.815** | 0.744 | 0.591 | 0.774 | 0.803 | 0.450 |
| τ² Airline | 69 | 42.0% | 0.423 | 0.371 | 0.390 | 0.464 | 0.386 | 0.386 | **0.534** |
| τ² Retail | 128 | 31.2% | 0.641 | 0.342 | 0.601 | **0.686** | 0.598 | 0.488 | 0.404 |
| τ² Telecom | 129 | 27.9% | 0.551 | 0.440 | 0.635 | **0.691** | 0.654 | 0.570 | 0.364 |
| *Mean* | | | 0.549 | 0.471 | 0.558 | **0.573** | 0.560 | 0.516 | 0.501 |

*Table: AUROC within each benchmark.*

![Per-benchmark average precision](../results/figures/benchmark_average_precision.png)

Results within benchmarks are mixed:

- **SWE-bench** (8.8% failures) is the only benchmark where the anomaly
  scores work well. SSL-Context (AUROC 0.803, AP 0.345 vs 0.088 no-skill)
  is close to the best method there (GMM, 0.815).
- On **AppWorld** and **τ² Airline**, every anomaly method scores below
  0.5, while trace length alone scores above 0.5. On these benchmarks failing
  runs tend to be *longer*, not *stranger*, and the anomaly scores rank them
  the wrong way.
- K-Means is strongest on BrowseCompPlus and τ² Retail/Telecom.
- SSL-Context vs SSL-Global within a benchmark: SSL-Global has higher AP on
  AppWorld (+0.027 [0.009, 0.044]). The remaining per-benchmark differences
  have CIs that include zero (SWE-bench favours SSL-Context, −0.051
  [−0.127, 0.022]; τ² Retail favours SSL-Global, +0.062 [−0.008, 0.134]).

So SSL-Context's pooled deficit is partly a within-benchmark deficit (mean
per-benchmark AUROC 0.516 vs 0.560). The pooled gap is larger, which
suggests that pooling adds to the deficit. One likely reason: standardising
context scores per benchmark removes between-benchmark differences in how
atypical traces are, and global scores keep those differences (see §5).

### 4.3 Feature ablations

| Encoder trained without | SSL-Context AP (100%) | SSL-Global AP (100%) | SSL-Global AUROC (100%) |
|---|---:|---:|---:|
| (all features) | 0.402 | 0.448 | 0.577 |
| token features | 0.414 | 0.458 | 0.551 |
| error features | 0.417 | **0.469** | 0.580 |
| tool features | **0.419** | 0.440 | 0.550 |

![Feature-group ablations for SSL-Context and SSL-Global](../results/figures/ablations.png)

Removing any feature group slightly *raises* SSL-Context's AP (by about
+0.01-0.02), so no single group explains its weakness. For SSL-Global,
removing token or tool features lowers AUROC by about 0.03. Removing error
features leaves AUROC unchanged and raises AP slightly. Token volume and
tool-request patterns therefore carry most of SSL-Global's ranking signal,
and the explicit error flags add little beyond them. All of these
differences are within the bootstrap noise of the main results, so they are
descriptive only.

### 4.4 Error analysis (full trace)

AUROC by subgroup, pooled over benchmarks:

| Subgroup | n | Failure rate | Isolation Forest | SSL-Global | SSL-Context |
|---|---:|---:|---:|---:|---:|
| DeepSeek-V3.2 | 261 | 52.9% | 0.828 | 0.792 | 0.584 |
| gemini-3-pro-preview | 180 | 30.0% | 0.524 | 0.460 | 0.401 |
| `tool_calling` harness | 210 | 42.9% | 0.700 | 0.612 | 0.573 |
| `claude_code` harness | 300 | 39.3% | 0.537 | 0.487 | 0.398 |
| 1-9 calls | 273 | 46.5% | 0.631 | 0.586 | 0.443 |
| 50+ calls | 199 | 39.7% | 0.703 | 0.672 | 0.623 |

Signal depends heavily on the agent model and harness. Failing DeepSeek runs
are easy to spot; Gemini runs are not. SSL-Context does worst on short
traces (1-19 calls), where a per-benchmark mean embedding is least
informative. The highest-scoring false positives, for both SSL methods, were
successful 12-call τ² Telecom runs from the `claude_code` harness and a
SWE-bench run. Their most unusual features were high call-error rates and
missing-token shares. These look like infrastructure noise, not agent
failure. The lowest-scoring missed failures were short runs (9-12 calls).
For SSL-Global they were all `smolagents_code` τ² Retail runs, whose zero
tool requests are a harness artefact. Such runs look normal in this feature
space.

## 5. Discussion

**H1 (self-supervised beats classical): partly unsupported.** At the full
trace, SSL-Global is in the same range as PCA, GMM, Isolation Forest and
K-Means (CIs overlap heavily), and Isolation Forest is nominally best. The
encoder's advantage is in *early* detection. After 5 and 10 calls, SSL-Global
has the highest observed AP and AUROC, and its paired gain over SSL-Context
is the largest of any method. Its margin over the best classical baseline is
small (AP 0.475 vs 0.474 for K-Means at 10 calls), and we did not test it
for significance, so this is not evidence of superiority over every baseline. This is the main point in favour of the sequence
representation: it uses order-aware information from the first few calls
that aggregate statistics miss.

**H2 (context-aware beats global): rejected.** Scoring per benchmark made
things worse at every checkpoint, both pooled and on average within
benchmarks. Three likely reasons:

1. *Covariance estimation.* Per-benchmark references have 321-1,371
   training traces, against 5,300 for the global reference. The fitted
   Ledoit-Wolf shrinkage for τ² Airline (0.008) is roughly 16× the global
   value (0.0005). This means the estimator judged its sample covariance
   much less reliable.
2. *Benchmark-level signal removed.* Per-benchmark standardisation removes
   differences between benchmarks. Global scores keep them, and they
   correlate with failure rate when results are pooled.
3. *Failure ≠ atypical.* On AppWorld and τ² Airline, failing runs are
   longer than successful ones but not otherwise atypical, so any distance
   to "normal" ranks them poorly. Conditioning on the benchmark does not
   fix that.

**Practical use.** None of these detectors is accurate enough to deploy
(best pooled AUROC 0.65). Distance-based anomaly scores on token, error and tool
telemetry capture a weak failure signal that depends on the benchmark. For
SWE-bench-like settings with rare failures, they may help prioritise
reviews.

## 6. Limitations

1. **Retrospective percentage checkpoints.** A trace's final length is
   unknown during a live run, and a 50% prefix of a long trace contains more
   calls than one of a short trace. The fixed 5- and 10-call checkpoints
   avoid this, but use only sessions longer than that.
2. **Selection bias from task extraction.** 24.7% of sessions (all τ², two
   harnesses) are excluded. Their failure rates differ from the retained
   sessions'.
3. **Task grouping by normalised text** cannot catch differently worded
   duplicates.
4. **Proxy features.** There are no tool-execution spans and no usable
   timing. Tool-call requests depend on the harness (`smolagents_code` makes
   none). When a call has no output message (24,555 spans), its tool-request
   count is treated as zero, so missing and genuine zero counts are not
   distinguished. Unlike the token features, the tool features have no
   missingness flag.
5. **Threshold ≠ false-positive rate.** The 95th-percentile threshold is set
   on unlabelled validation data that contains failures, so it does not
   guarantee a 5% false-positive rate.
6. **Single split and seed.** The bootstrap captures test-sampling noise but
   not variation from retraining. The main encoder stopped at the 40-epoch
   cap. Its best epoch was the last, so early stopping never triggered and a
   longer budget might change the result. That budget should be fixed
   without looking at test labels.
7. **Associations, not causes.** A high anomaly score marks unusual
   telemetry, not the reason a run failed.

## 7. Conclusion and future work

TraceGuard tested whether a context-aware, self-supervised trace score would
flag failing agent runs better than classical anomaly detectors. Under
task-grouped splits with no label use, it did not. SSL-Context was the
weakest method and no better than counting calls. The same encoder scored
globally (SSL-Global) matched the classical baselines on full traces and had
the highest observed early-detection scores after 5-10 calls, although its
margin over K-Means at 10 calls was very small.

Next steps: (i) hierarchical or shrinkage-to-global context references
instead of independent per-benchmark covariances; (ii) richer span content
(tool names, finish reasons, error types) if label-safe; (iii) multiple seeds
and a pre-registered epoch budget; (iv) better τ² task extraction to remove
the selection bias; (v) a prospective evaluation in which failure labels are
truly unavailable during development.

## 8. Reproducibility

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py          # full pipeline (about 10 min on CPU)
python -m pytest -q    # 13 tests
```

`results/summary.json` records the provenance (dataset revision, code and
extraction fingerprints, seed, library versions), the audit, selected
configurations, encoder training curves and the headline results.
`results/predictions.csv` contains every test score, threshold and label, so
every metric can be recomputed.
Data: [Exgentic/agent-llm-traces-v2](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2).

Code: <https://github.com/kp2469-Kaly/TraceGuard>. Website:
<https://kp2469-kaly.github.io/TraceGuard/>.

## References

1. F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," *Proc. 2008
   IEEE International Conference on Data Mining*, pp. 413-422, 2008.
   doi: [10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17).
2. J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of
   Deep Bidirectional Transformers for Language Understanding," *Proc.
   NAACL-HLT*, pp. 4171-4186, 2019.
   doi: [10.18653/v1/N19-1423](https://doi.org/10.18653/v1/N19-1423).
3. O. Ledoit and M. Wolf, "A well-conditioned estimator for large-dimensional
   covariance matrices," *Journal of Multivariate Analysis*, vol. 88, no. 2,
   pp. 365-411, 2004.
   doi: [10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4).
4. A. Vaswani et al., "Attention Is All You Need," *Advances in Neural
   Information Processing Systems 30*, 2017.

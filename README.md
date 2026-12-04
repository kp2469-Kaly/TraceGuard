# TraceGuard

Context-Aware Self-Supervised Anomaly Detection for Autonomous AI Agent Workflows.

**Authors:** Kalyana Balaji Rajgopal Pabbisetty, Sathish Reddy Pidugu (Group 4, CS 572: Unsupervised Machine Learning, Northern Arizona University)

TraceGuard asks two questions:

1. Do self-supervised representations of partial traces flag eventual task failure better than classical anomaly detectors?
2. Is it better to score a trace against its own benchmark (context-aware) or against all benchmarks pooled (global)?

Success/failure labels are never used for fitting, model selection or thresholds. They are used only for evaluation, with failure as the positive class.

**Paper:** [`paper/final_report.pdf`](paper/final_report.pdf) · **Slides:** [`slides/final_presentation.pdf`](slides/final_presentation.pdf)

## Main result

On 1,137 held-out sessions (39.9% failures), at the full trace:

| Method | Average precision | AUROC |
|---|---:|---:|
| Isolation Forest | **0.473** | **0.580** |
| SSL-Global | 0.448 | 0.577 |
| GMM | 0.446 | 0.533 |
| PCA | 0.445 | 0.573 |
| K-Means | 0.440 | 0.580 |
| SSL-Context (TraceGuard) | 0.402 | 0.490 |
| Prefix length (reference) | 0.396 | 0.455 |

The context-aware score did not beat the others. The global self-supervised score had the highest observed early-detection scores (AP 0.468 after 5 calls, 0.475 after 10), though K-Means was close at 10 calls (0.474). All pooled results have AUROC below 0.65; some benchmarks and models do better. See the paper for confidence intervals, per-benchmark results, ablations and error analysis.

## Repository layout

```
run.py                     full pipeline: data, features, models, evaluation, figures
src/traceguard/
  data.py                  dataset loading, task extraction, splits, feature allowlists
  model.py                 baselines, Mahalanobis scorers, metrics, bootstrap
  sequence_model.py        masked-call Transformer encoder
tests/test_pipeline.py     13 unit tests
results/                   metrics, predictions, error analysis, figures (from the last full run)
models/sequence_encoder.pt trained encoder weights and config
notebooks/dataset_audit.ipynb  initial exploration of the raw dataset
paper/                     paper (Markdown and PDF)
slides/                    presentation (Markdown and PDF)
```

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python -m pytest -q    # tests, about 20 s
python run.py          # full pipeline, about 10 min on CPU
```

Other options:

- `python run.py --prepare-only` builds the data cache and the dataset audit only.
- `python run.py --quick` is a smoke test (2 encoder epochs, 50 bootstrap resamples). It overwrites `results/`, so do not report its numbers.

## Data

- Source: [Exgentic/agent-llm-traces-v2](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2), train split, pinned to revision `ccd4c607cb708b4bb9e043bdc63a9013df35a9bc`.
- The first run downloads it through the `datasets` library (internet needed) and writes a processed cache to `data/processed/traces.json.gz`. Later runs reuse the cache. It is rebuilt automatically if the revision or extraction code changes.
- `data/` is not committed. It is recreated on the first run.

## Reproducibility

- **Seed:** `SEED = 42` in `run.py` (splits, models, encoder training, bootstrap).
- **Configuration:** encoder settings are in `src/traceguard/sequence_model.py`. Feature allowlists are in `src/traceguard/data.py`. Every run records the dataset revision, code fingerprint, library versions and selected model settings in `results/summary.json`.
- **Figures:** `plot_results()` in `run.py` writes every figure in `results/figures/` from `results/metrics.csv` and `results/predictions.csv`.
- **Check:** two full runs (2026-12-02 and 2026-12-03) produced identical metrics.

## Outputs

| File | Contents |
|---|---|
| `results/summary.json` | provenance, dataset audit, settings, model configurations, encoder training curves, headline results |
| `results/metrics.csv` | every metric for every experiment, checkpoint, method and benchmark, with 95% bootstrap intervals |
| `results/predictions.csv` | every test score, threshold and label (enough to recompute every metric) |
| `results/sessions.csv` | session metadata, split and hashed task group |
| `results/error_analysis.json` | subgroup metrics and example false positives and negatives |
| `results/figures/*.png` | figures used in the paper and slides |

## Limitations

- Percentage checkpoints are retrospective, because a trace's final length is unknown during a live run. The fixed 5- and 10-call checkpoints avoid this.
- 2,481 τ² sessions have no task marker and are excluded, which may bias the τ² results.
- The dataset has no tool-execution spans or usable timing, so tool use is measured as tool-call requests.
- Calls with no output message have their tool-request count set to zero, so missing and genuine zero counts are not distinguished.
- Results come from one split and seed.

## License

[MIT](LICENSE)

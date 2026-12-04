import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from traceguard.data import (
    AGGREGATE_FEATURES, CALL_CHECKPOINTS, DATASET_NAME, DATASET_REVISION, FEATURE_GROUPS, FRACTION_CHECKPOINTS,
    SPAN_FEATURES, SPLIT_RATIOS, aggregate_features, assign_splits, failure_label, feature_columns, load_traces,
    prefix_length, span_matrix, task_identity,
)
from traceguard.model import BASELINES, context_scores, evaluate, fit_baseline, fit_embedding_scorer, grouped_bootstrap
from traceguard.sequence_model import embed, train_encoder

SEED = 42
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "traces.json.gz"
CHECKPOINTS = (*FRACTION_CHECKPOINTS, *CALL_CHECKPOINTS)
METHODS = (*BASELINES, "ssl_global", "ssl_context")
REFERENCE = "prefix_length"
ABLATIONS = tuple(FEATURE_GROUPS)
THRESHOLD_PERCENTILE = 95
LENGTH_BINS = ((1, 9, "1-9"), (10, 19, "10-19"), (20, 49, "20-49"), (50, 10**6, "50+"))


def prepare_sessions(raw_sessions):
    sessions = []
    for raw in raw_sessions:
        task_key, reason = task_identity(raw)
        matrix = span_matrix(raw["spans"])
        sessions.append({
            "session_id": raw["session_id"], "benchmark": raw["benchmark"], "model": raw["model"], "harness": raw["harness"],
            "status": raw["outcome"]["status"], "label": failure_label(raw["outcome"]), "task_key": task_key,
            "exclusion_reason": reason, "n_spans": len(matrix), "matrix": matrix,
        })
    if len({session["session_id"] for session in sessions}) != len(sessions):
        raise ValueError("Duplicate session_id values.")
    split = assign_splits([session for session in sessions if session["task_key"]], SEED)
    for session in sessions:
        session["split"] = split.get(session["session_id"], "excluded")
    return sessions


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {"min": float(values.min()), "median": float(np.median(values)), "mean": float(values.mean()), "max": float(values.max()),
            **{f"p{q}": float(np.percentile(values, q)) for q in (90, 95, 99)}}


def non_decreasing_share(values):
    pairs = [(a, b) for a, b in zip(values, values[1:]) if a is not None and b is not None]
    return [b >= a for a, b in pairs]


def dataset_audit(meta, raw_sessions, sessions):
    n_spans = [session["n_spans"] for session in sessions]
    spans = [raw["spans"] for raw in raw_sessions]
    flat = {name: [value for span in spans for value in span[name]] for name in ("start", "end", "input_tokens", "error_type", "status_code", "tool_requests")}
    durations = [[(end - start) if start is not None and end is not None else None for start, end in zip(span["start"], span["end"])] for span in spans]
    unordered = [span for span in spans if None not in span["start"] and span["start"] != sorted(span["start"])]
    stored_agreement, time_agreement = [], []
    for span in unordered:
        order = sorted(range(len(span["start"])), key=lambda index: (span["start"][index], index))
        stored_agreement += non_decreasing_share(span["input_tokens"])
        time_agreement += non_decreasing_share([span["input_tokens"][index] for index in order])
    errors = [session["matrix"][:, 4] for session in sessions]
    input_missing = [session["matrix"][:, 1] for session in sessions]
    error_flags, missing_flags = np.concatenate(errors), np.concatenate(input_missing)
    retained = [session for session in sessions if session["task_key"]]
    excluded = [session for session in sessions if not session["task_key"]]
    by_benchmark = {}
    for benchmark in sorted({session["benchmark"] for session in sessions}):
        members = [session for session in sessions if session["benchmark"] == benchmark]
        kept = [session for session in members if session["task_key"]]
        dropped = [session for session in members if not session["task_key"]]
        by_benchmark[benchmark] = {
            "n_sessions": len(members), "n_retained": len(kept), "n_excluded": len(dropped),
            "exclusion_reasons": dict(Counter(session["exclusion_reason"] for session in dropped)),
            "failure_prevalence_retained": float(np.mean([session["label"] for session in kept])) if kept else None,
            "failure_prevalence_excluded": float(np.mean([session["label"] for session in dropped])) if dropped else None,
            "excluded_by_harness": dict(Counter(session["harness"] for session in dropped)),
            "n_task_groups": len({session["task_key"] for session in kept}),
            "split_counts": dict(Counter(session["split"] for session in members)),
        }
    splits = {}
    for name in SPLIT_RATIOS:
        members = [session for session in sessions if session["split"] == name]
        splits[name] = {"n_sessions": len(members), "n_task_groups": len({session["task_key"] for session in members}),
                        "n_spans": int(sum(session["n_spans"] for session in members)),
                        "failure_prevalence": float(np.mean([session["label"] for session in members]))}
    task_partitions = {}
    for session in retained:
        task_partitions.setdefault(session["task_key"], set()).add(session["split"])
    return {
        "dataset": meta["dataset"], "revision": meta["revision"], "source_columns": meta["columns"], "n_rows": meta["n_rows"],
        "n_sessions": len(sessions), "n_spans": int(sum(n_spans)), "n_unique_session_ids": len({session["session_id"] for session in sessions}),
        "n_unique_run_ids": len({raw["run_id"] for raw in raw_sessions}),
        "benchmarks": dict(Counter(session["benchmark"] for session in sessions)),
        "models": dict(Counter(session["model"] for session in sessions)),
        "harnesses": dict(Counter(session["harness"] for session in sessions)),
        "success_counts": {"success": sum(1 - session["label"] for session in sessions), "failure": sum(session["label"] for session in sessions)},
        "status_by_outcome": {status: dict(Counter("failure" if session["label"] else "success" for session in sessions if str(session["status"]) == status)) for status in sorted({str(session["status"]) for session in sessions})},
        "missing_metadata": {field: sum(raw[field] is None for raw in raw_sessions) for field in ("run_id", "benchmark", "benchmark_subset", "harness", "model", "config_path")},
        "trace_length": distribution(n_spans),
        "sessions_longer_than": {str(length): int(sum(n > length for n in n_spans)) for length in (64, 128, 256)},
        "span_key_presence": meta["span_key_presence"], "attribute_presence": meta["attribute_presence"],
        "resource_attribute_presence": meta["resource_attribute_presence"], "event_names": meta["event_names"],
        "timestamps": {
            "start_parseable": float(np.mean([value is not None for value in flat["start"]])),
            "end_parseable": float(np.mean([value is not None for value in flat["end"]])),
            "zero_duration_spans": float(np.mean([value == 0 for duration in durations for value in duration if value is not None])),
            "sessions_all_zero_duration": int(sum(all(value == 0 for value in duration if value is not None) for duration in durations)),
            "negative_duration_spans": int(sum(value < 0 for duration in durations for value in duration if value is not None)),
            "sessions_stored_order_not_chronological": len(unordered),
            "input_tokens_non_decreasing_in_unordered_sessions": {"stored_order": float(np.mean(stored_agreement)) if stored_agreement else None, "start_time_order": float(np.mean(time_agreement)) if time_agreement else None},
        },
        "spans": {
            "input_tokens_missing": float(missing_flags.mean()), "call_error": float(error_flags.mean()),
            "input_missing_given_error": float(missing_flags[error_flags == 1].mean()) if error_flags.any() else None,
            "error_given_input_missing": float(error_flags[missing_flags == 1].mean()) if missing_flags.any() else None,
            "zero_input_tokens": int(sum(value == 0 for value in flat["input_tokens"])),
            "error_types": dict(Counter(value for value in flat["error_type"] if value)),
            "status_codes": dict(Counter(str(value) for value in flat["status_code"])),
            "output_messages_missing": float(np.mean([value is None for value in flat["tool_requests"]])),
            "mean_tool_requests_by_harness": {harness: float(np.mean([value or 0 for raw in raw_sessions if raw["harness"] == harness for value in raw["spans"]["tool_requests"]])) for harness in sorted({raw["harness"] for raw in raw_sessions})},
        },
        "task_identity": {
            "n_retained": len(retained), "n_excluded": len(excluded), "n_task_groups": len(task_partitions),
            "exclusion_reasons": dict(Counter(session["exclusion_reason"] for session in excluded)),
            "task_groups_crossing_partitions": sum(len(parts) > 1 for parts in task_partitions.values()),
            "by_benchmark": by_benchmark,
        },
        "splits": splits,
    }


def build_checkpoint_data(sessions, checkpoint):
    data = {}
    for split in SPLIT_RATIOS:
        members, prefixes = [], []
        for session in sessions:
            length = prefix_length(session["n_spans"], checkpoint) if session["split"] == split else None
            if length is not None:
                members.append(session)
                prefixes.append(length)
        data[split] = {
            "sessions": members,
            "raw": [session["matrix"][:length] for session, length in zip(members, prefixes)],
            "normalized": [session["normalized"][:length] for session, length in zip(members, prefixes)],
            "contexts": [session["benchmark"] for session in members],
        }
        data[split]["aggregates"] = np.stack([aggregate_features(prefix) for prefix in data[split]["raw"]])
    return data


def ssl_scores(data, encoder, columns):
    embeddings = {split: embed(encoder, [prefix[:, columns] for prefix in data[split]["normalized"]]) for split in SPLIT_RATIOS}
    global_scorer, shrinkage = fit_embedding_scorer(embeddings["train"], embeddings["validation"])
    scores = {"ssl_global": {split: global_scorer(embeddings[split]) for split in ("validation", "test")}, "ssl_context": {}}
    for split in ("validation", "test"):
        scores["ssl_context"][split], context_info = context_scores(
            embeddings["train"], data["train"]["contexts"], embeddings["validation"], data["validation"]["contexts"], embeddings[split], data[split]["contexts"])
    return scores, {"ssl_global_shrinkage": shrinkage, "ssl_context": context_info}


def baseline_scores(data):
    scores, info = {}, {}
    for name in BASELINES:
        scorer, info[name] = fit_baseline(name, data["train"]["aggregates"], SEED)
        scores[name] = {split: scorer(data[split]["aggregates"]) for split in ("validation", "test")}
    scores[REFERENCE] = {split: np.log([len(prefix) for prefix in data[split]["raw"]]) for split in ("validation", "test")}
    return scores, info


def evaluate_scores(experiment, checkpoint, data, scores, reference_scores, n_resamples):
    test = data["test"]["sessions"]
    labels = np.asarray([session["label"] for session in test])
    groups = np.asarray([session["task_key"] for session in test])
    benchmarks = np.asarray([session["benchmark"] for session in test])
    thresholds = {method: float(np.percentile(values["validation"], THRESHOLD_PERCENTILE)) for method, values in scores.items()}
    metrics, predictions = [], []
    for scope in ["all", *sorted(set(benchmarks))] if experiment == "main" else ["all"]:
        rows = np.ones(len(labels), bool) if scope == "all" else benchmarks == scope
        intervals = grouped_bootstrap(labels[rows], groups[rows], {method: values["test"][rows] for method, values in scores.items()}, reference_scores[rows], n_resamples, SEED)
        for method, values in scores.items():
            metrics.append({"experiment": experiment, "checkpoint": checkpoint, "method": method, "scope": scope,
                            **evaluate(labels[rows], values["test"][rows], thresholds[method]), **intervals[method]})
    for method, values in scores.items():
        for session, score in zip(test, values["test"]):
            predictions.append({"experiment": experiment, "checkpoint": checkpoint, "method": method, "session_id": session["session_id"],
                                "benchmark": session["benchmark"], "label": session["label"], "score": float(score),
                                "threshold": thresholds[method], "flagged": int(score >= thresholds[method])})
    return metrics, predictions


def error_analysis(sessions_by_id, predictions, checkpoint_data, aggregate_mean, aggregate_scale):
    subgroups, cases = [], {}
    factors = {"model": lambda s: s["model"], "harness": lambda s: s["harness"], "status": lambda s: str(s["status"]),
               "trace_length": lambda s: next(label for low, high, label in LENGTH_BINS if low <= s["n_spans"] <= high)}
    for checkpoint in ("50%", "100%"):
        for method in (*METHODS, REFERENCE):
            rows = [row for row in predictions if row["experiment"] == "main" and row["checkpoint"] == checkpoint and row["method"] == method]
            for factor, level_of in factors.items():
                levels = {}
                for row in rows:
                    levels.setdefault(level_of(sessions_by_id[row["session_id"]]), []).append(row)
                for level, members in sorted(levels.items()):
                    result = evaluate([row["label"] for row in members], [row["score"] for row in members], members[0]["threshold"])
                    subgroups.append({"checkpoint": checkpoint, "method": method, "factor": factor, "level": level, **result})
    test = checkpoint_data["sessions"]
    z_scores = (checkpoint_data["aggregates"] - aggregate_mean) / aggregate_scale
    position = {session["session_id"]: index for index, session in enumerate(test)}
    for method in METHODS:
        rows = [row for row in predictions if row["experiment"] == "main" and row["checkpoint"] == "100%" and row["method"] == method]
        false_positives = sorted((row for row in rows if row["flagged"] and not row["label"]), key=lambda row: -row["score"])[:3]
        false_negatives = sorted((row for row in rows if not row["flagged"] and row["label"]), key=lambda row: row["score"])[:3]
        cases[method] = {"false_positive_count": sum(1 for row in rows if row["flagged"] and not row["label"]),
                         "false_negative_count": sum(1 for row in rows if not row["flagged"] and row["label"]), "examples": []}
        for kind, selected in (("false_positive", false_positives), ("false_negative", false_negatives)):
            for row in selected:
                session = sessions_by_id[row["session_id"]]
                z = z_scores[position[row["session_id"]]]
                top = np.argsort(-np.abs(z))[:3]
                cases[method]["examples"].append({
                    "type": kind, "session_id": row["session_id"], "benchmark": session["benchmark"], "model": session["model"],
                    "harness": session["harness"], "status": session["status"], "n_spans": session["n_spans"],
                    "score": row["score"], "threshold": row["threshold"],
                    "most_unusual_aggregate_features": {AGGREGATE_FEATURES[index]: round(float(z[index]), 2) for index in top},
                })
    return {"subgroups": subgroups, "cases": cases}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})


def plot_results(figures, metrics, predictions, prevalence):
    figures.mkdir(parents=True, exist_ok=True)
    lookup = {(row["experiment"], row["checkpoint"], row["method"], row["scope"]): row for row in metrics}
    names = (*METHODS, REFERENCE)
    colors = dict(zip(names, plt.cm.tab10.colors))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, metric, baseline in ((axes[0], "average_precision", prevalence), (axes[1], "auroc", 0.5)):
        for index, method in enumerate(names):
            row = lookup[("main", "100%", method, "all")]
            low, high = row[f"{metric}_ci"]
            axis.bar(index, row[metric], color=colors[method], yerr=[[row[metric] - low], [high - row[metric]]], capsize=3)
        axis.axhline(baseline, color="black", linestyle="--", linewidth=0.8, label="no-skill")
        axis.set_xticks(range(len(names)), names, rotation=30, ha="right")
        axis.set_title(f"{metric.replace('_', ' ').title()} at 100% of trace (95% CI)")
        axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "model_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = [int(FRACTION_CHECKPOINTS[name] * 100) for name in FRACTION_CHECKPOINTS]
    for axis, metric in zip(axes, ("average_precision", "auroc")):
        for method in names:
            rows = [lookup[("main", checkpoint, method, "all")] for checkpoint in FRACTION_CHECKPOINTS]
            axis.plot(x, [row[metric] for row in rows], marker="o", color=colors[method], label=method, linestyle=":" if method == REFERENCE else "-")
            axis.fill_between(x, [row[f"{metric}_ci"][0] for row in rows], [row[f"{metric}_ci"][1] for row in rows], color=colors[method], alpha=0.08)
        axis.axhline(prevalence if metric == "average_precision" else 0.5, color="black", linestyle="--", linewidth=0.8)
        axis.set_xticks(x)
        axis.set_xlabel("Observed share of trace (%)")
        axis.set_title(f"Early detection: {metric.replace('_', ' ')}")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "early_detection.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method in names:
        rows = [row for row in predictions if row["experiment"] == "main" and row["checkpoint"] == "100%" and row["method"] == method]
        labels, scores = [row["label"] for row in rows], [row["score"] for row in rows]
        precision, recall, _ = precision_recall_curve(labels, scores)
        false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
        axes[0].plot(recall, precision, color=colors[method], label=method)
        axes[1].plot(false_positive_rate, true_positive_rate, color=colors[method], label=method)
    axes[0].axhline(prevalence, color="black", linestyle="--", linewidth=0.8)
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall at 100% of trace")
    axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC at 100% of trace")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "pr_roc_curves.png", dpi=150)
    plt.close(fig)

    benchmarks = sorted({row["scope"] for row in metrics if row["scope"] != "all"})
    values = np.array([[lookup[("main", "100%", method, benchmark)]["average_precision"] or np.nan for benchmark in benchmarks] for method in names])
    prevalences = [lookup[("main", "100%", METHODS[0], benchmark)]["failure_prevalence"] for benchmark in benchmarks]
    fig, axis = plt.subplots(figsize=(10, 4.5))
    image = axis.imshow(values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            axis.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color="white" if values[i, j] < 0.6 else "black", fontsize=8)
    axis.set_xticks(range(len(benchmarks)), [f"{name}\n(prev. {prevalence:.2f})" for name, prevalence in zip(benchmarks, prevalences)], fontsize=8)
    axis.set_yticks(range(len(names)), names)
    axis.set_title("Average precision by benchmark at 100% of trace")
    fig.colorbar(image)
    fig.tight_layout()
    fig.savefig(figures / "benchmark_average_precision.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, method in zip(axes, ("ssl_context", "ssl_global")):
        for experiment in ("main", *[f"without_{group}" for group in ABLATIONS]):
            axis.plot(x, [lookup[(experiment, checkpoint, method, "all")]["average_precision"] for checkpoint in FRACTION_CHECKPOINTS], "o-", label="all features" if experiment == "main" else experiment)
        axis.axhline(prevalence, color="black", linestyle="--", linewidth=0.8)
        axis.set_xticks(x)
        axis.set(xlabel="Observed share of trace (%)", ylabel="Average precision", title=f"Feature ablations: {method}")
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "ablations.png", dpi=150)
    plt.close(fig)


def code_fingerprint():
    files = [PROJECT_ROOT / "run.py", *sorted((PROJECT_ROOT / "src" / "traceguard").glob("*.py"))]
    return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()[:16]


def main(cache_path=CACHE_PATH, results_dir=PROJECT_ROOT / "results", models_dir=PROJECT_ROOT / "models", prepare_only=False, quick=False):
    started = time.time()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    torch.manual_seed(SEED)
    meta, raw_sessions = load_traces(cache_path)
    sessions = prepare_sessions(raw_sessions)
    audit = dataset_audit(meta, raw_sessions, sessions)
    print(json.dumps({"sessions": audit["n_sessions"], "spans": audit["n_spans"], "retained": audit["task_identity"]["n_retained"], "splits": {name: value["n_sessions"] for name, value in audit["splits"].items()}}))
    if prepare_only:
        return audit

    train_spans = np.concatenate([session["matrix"] for session in sessions if session["split"] == "train"])
    span_mean, span_scale = train_spans.mean(axis=0), train_spans.std(axis=0)
    span_scale[span_scale < 1e-8] = 1.0
    for session in sessions:
        session["normalized"] = ((session["matrix"] - span_mean) / span_scale).astype(np.float32)
    checkpoint_data = {checkpoint: build_checkpoint_data(sessions, checkpoint) for checkpoint in CHECKPOINTS}
    for checkpoint, data in checkpoint_data.items():
        if any(not np.isfinite(data[split]["aggregates"]).all() for split in SPLIT_RATIOS):
            raise ValueError(f"Non-finite aggregate features at {checkpoint}.")

    encoders, encoder_info = {}, {}
    for experiment, removed in (("main", None), *[(f"without_{group}", group) for group in ABLATIONS]):
        columns = feature_columns(SPAN_FEATURES, removed)
        train_sequences = [session["normalized"][:, columns] for session in sessions if session["split"] == "train"]
        validation_sequences = [prefix[:, columns] for checkpoint in FRACTION_CHECKPOINTS for prefix in checkpoint_data[checkpoint]["validation"]["normalized"]]
        encoders[experiment], encoder_info[experiment] = train_encoder(train_sequences, validation_sequences, SEED, max_epochs=2 if quick else None)
        encoder_info[experiment]["span_features"] = [SPAN_FEATURES[index] for index in columns]
        print(f"encoder {experiment}: best epoch {encoder_info[experiment]['best_epoch']}, validation loss {encoder_info[experiment]['best_validation_loss']:.4f}")

    n_resamples = 50 if quick else 1000
    metrics, predictions, fitted = [], [], {}
    for checkpoint in CHECKPOINTS:
        data = checkpoint_data[checkpoint]
        scores, baseline_info = baseline_scores(data)
        main_ssl, ssl_info = ssl_scores(data, encoders["main"], feature_columns(SPAN_FEATURES))
        scores.update(main_ssl)
        fitted[checkpoint] = {"baselines": baseline_info, "ssl": ssl_info, "n_eligible": {split: len(data[split]["sessions"]) for split in SPLIT_RATIOS}}
        new_metrics, new_predictions = evaluate_scores("main", checkpoint, data, {method: scores[method] for method in (*METHODS, REFERENCE)}, scores["ssl_context"]["test"], n_resamples)
        metrics += new_metrics
        predictions += new_predictions
        if checkpoint in FRACTION_CHECKPOINTS:
            for group in ABLATIONS:
                ablated, _ = ssl_scores(data, encoders[f"without_{group}"], feature_columns(SPAN_FEATURES, group))
                new_metrics, new_predictions = evaluate_scores(f"without_{group}", checkpoint, data, ablated, scores["ssl_context"]["test"], n_resamples)
                metrics += new_metrics
                predictions += new_predictions
        print(checkpoint, {row["method"]: round(row["average_precision"], 3) for row in metrics if row["experiment"] == "main" and row["checkpoint"] == checkpoint and row["scope"] == "all"})

    sessions_by_id = {session["session_id"]: session for session in sessions}
    full = checkpoint_data["100%"]
    aggregate_mean, aggregate_scale = full["train"]["aggregates"].mean(axis=0), full["train"]["aggregates"].std(axis=0) + 1e-12
    analysis = error_analysis(sessions_by_id, predictions, full["test"], aggregate_mean, aggregate_scale)
    prevalence = next(row["failure_prevalence"] for row in metrics if row["experiment"] == "main" and row["checkpoint"] == "100%" and row["scope"] == "all")
    headline = {checkpoint: {row["method"]: {key: row[key] for key in ("n", "failure_prevalence", "average_precision", "average_precision_ci", "auroc", "auroc_ci", "precision", "recall", "f1", "false_positive_rate", "ap_minus_reference_ci")}
                             for row in metrics if row["experiment"] == "main" and row["checkpoint"] == checkpoint and row["scope"] == "all"} for checkpoint in CHECKPOINTS}
    summary = {
        "provenance": {
            "dataset": DATASET_NAME, "revision": DATASET_REVISION, "extraction_fingerprint": meta["extraction_fingerprint"],
            "code_fingerprint": code_fingerprint(), "seed": SEED, "quick_mode": quick, "python": platform.python_version(),
            "platform": platform.platform(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "torch": torch.__version__,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)), "runtime_seconds": round(time.time() - started, 1),
        },
        "dataset_audit": audit,
        "settings": {
            "span_features": SPAN_FEATURES, "aggregate_features": AGGREGATE_FEATURES, "feature_groups": FEATURE_GROUPS,
            "checkpoints": CHECKPOINTS, "methods": METHODS, "reference_method": REFERENCE,
            "threshold": f"{THRESHOLD_PERCENTILE}th percentile of unlabeled validation scores for the same method and checkpoint",
            "bootstrap": f"{n_resamples} task-group cluster resamples of the test partition; ap_minus_reference compares with ssl_context",
            "outcome_fields_used_for_fitting": False,
        },
        "encoders": encoder_info,
        "fitted_models": fitted,
        "results": headline,
        "artifacts": {"metrics": "metrics.csv", "predictions": "predictions.csv", "sessions": "sessions.csv", "error_analysis": "error_analysis.json", "figures": "figures/", "encoder": "../models/sequence_encoder.pt"},
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results_dir / "metrics.csv", metrics)
    write_csv(results_dir / "predictions.csv", predictions)
    write_csv(results_dir / "sessions.csv", [{"session_id": session["session_id"], "benchmark": session["benchmark"], "model": session["model"], "harness": session["harness"],
                                               "status": session["status"], "label": session["label"], "n_spans": session["n_spans"], "split": session["split"],
                                               "task_group": hashlib.sha1(session["task_key"].encode()).hexdigest()[:12] if session["task_key"] else "",
                                               "exclusion_reason": session["exclusion_reason"] or ""} for session in sessions])
    (results_dir / "error_analysis.json").write_text(json.dumps(analysis, indent=1, allow_nan=False))
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False))
    torch.save({"state_dict": encoders["main"].state_dict(), "config": encoder_info["main"]["config"], "span_features": SPAN_FEATURES,
                "span_mean": span_mean.tolist(), "span_scale": span_scale.tolist(), "code_fingerprint": summary["provenance"]["code_fingerprint"]}, models_dir / "sequence_encoder.pt")
    plot_results(results_dir / "figures", metrics, predictions, prevalence)
    print(f"Finished in {time.time() - started:.0f}s; results in {results_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the TraceGuard experiments.")
    parser.add_argument("--prepare-only", action="store_true", help="build the processed cache and dataset audit only")
    parser.add_argument("--quick", action="store_true", help="smoke test with 2 encoder epochs and 50 bootstrap resamples")
    arguments = parser.parse_args()
    main(prepare_only=arguments.prepare_only, quick=arguments.quick)

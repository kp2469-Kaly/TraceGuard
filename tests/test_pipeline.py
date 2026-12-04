import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import run
from traceguard.data import (
    AGGREGATE_FEATURES, FEATURE_GROUPS, SPAN_FEATURES, aggregate_features, assign_splits, extract_session,
    extraction_fingerprint, feature_columns, prefix_length, span_matrix, task_identity,
)
from traceguard.model import BASELINES, context_scores, evaluate, fit_baseline, fit_embedding_scorer
from traceguard.sequence_model import MaskedSpanEncoder, embed, masked_error, pad, random_mask, train_encoder


def message(text):
    return json.dumps([{"role": "user", "parts": [{"type": "text", "content": text}]}])


def raw_span(index, input_tokens=100.0, output_tokens=10.0, error=None, tools=1):
    parts = [{"type": "text", "content": "ok"}] + [{"type": "tool_call", "name": f"tool{k}"} for k in range(tools)]
    return {
        "start_time": f"2026-01-01T00:00:{index:02d}Z", "end_time": f"2026-01-01T00:00:{index:02d}.5Z", "status": {"code": "STATUS_CODE_UNSET"},
        "attributes": {
            "gen_ai.operation.name": "chat", "gen_ai.usage.input_tokens": input_tokens, "gen_ai.usage.output_tokens": output_tokens,
            "error.type": error, "gen_ai.input.messages": message("Context\nTask from supervisor:\nBook a table." if index == 0 else "next"),
            "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts": parts}]),
            "gen_ai.tool.definitions": json.dumps([{"name": f"definition{k}"} for k in range(20)]),
        },
    }


def raw_row(spans, success=True):
    return {"session_id": "s", "run_id": "r", "benchmark": "appworld", "harness": "h", "models": ["m"], "success": success,
            "status": "success" if success else "error", "score": 1.0 if success else 0.0, "steps": 9, "total_tokens": 5, "spans": spans}


def synthetic_session(index, rng):
    benchmark = ("appworld", "swebench", "tau2_retail")[index % 3]
    failed = bool(rng.random() < 0.4)
    n_spans = int(rng.integers(2, 25) + (12 if failed else 0))
    tokens = np.cumsum(rng.integers(500, 3000, n_spans)).astype(float).tolist()
    errors = [("chat_error" if rng.random() < (0.3 if failed else 0.05) else None) for _ in range(n_spans)]
    spans = {
        "start": [1.7e9 + step for step in range(n_spans)], "end": [1.7e9 + step for step in range(n_spans)],
        "input_tokens": [None if error else value for value, error in zip(tokens, errors)],
        "output_tokens": [None if error else float(rng.integers(10, 400)) for error in errors],
        "error_type": errors, "status_code": [None] * n_spans, "operation": ["chat"] * n_spans, "finish_reasons": [None] * n_spans,
        "tool_requests": [None if error else int(rng.integers(0, 3)) for error in errors], "kind": [None] * n_spans, "events": [None] * n_spans,
    }
    return {"session_id": f"s{index}", "run_id": f"r{index % 7}", "benchmark": benchmark, "benchmark_subset": None, "harness": f"h{index % 2}",
            "model": f"m{index % 4}", "config_path": None, "marker_task_text": None if index % 50 == 0 else f"Task {index // 12}",
            "task_marker_seen": False, "first_messages": [], "resource_attributes": None,
            "outcome": {"success": not failed, "status": "unknown", "score": None}, "final_statistics": {}, "spans": spans}


def write_synthetic_cache(path, n_sessions=600):
    rng = np.random.default_rng(0)
    meta = {"dataset": "synthetic", "revision": "synthetic", "extraction_fingerprint": extraction_fingerprint(), "columns": [], "n_rows": n_sessions,
            "span_key_presence": {}, "attribute_presence": {}, "resource_attribute_presence": {}, "event_names": {}}
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"meta": meta, "sessions": [synthetic_session(index, rng) for index in range(n_sessions)]}, handle)


def test_extraction_counts_tool_requests_and_keeps_missing_tokens_distinct():
    session = extract_session(raw_row([raw_span(0, tools=2), raw_span(1, input_tokens=None, output_tokens=0.0, error="RateLimitError", tools=0)]))
    spans = session["spans"]
    assert spans["tool_requests"] == [2, 0]
    assert spans["input_tokens"] == [100.0, None] and spans["output_tokens"] == [10.0, 0.0]
    assert spans["error_type"] == [None, "RateLimitError"]
    assert session["marker_task_text"] == "Book a table."
    matrix = span_matrix(spans)
    assert matrix[1, 1] == 1 and matrix[1, 0] == 0 and matrix[1, 3] == 0 and matrix[1, 2] == 0
    assert matrix[:, 4].tolist() == [0, 1]


def test_task_identity_is_benchmark_qualified_and_unresolved_sessions_are_excluded():
    session = extract_session(raw_row([raw_span(0)]))
    assert task_identity(session) == ("appworld||book a table.", None)
    unresolved = extract_session({**raw_row([raw_span(1)]), "benchmark": "tau2_retail"})
    assert task_identity(unresolved) == (None, "no_task_marker")
    tau = extract_session({**raw_row([{"attributes": {"gen_ai.input.messages": message("First Observation: sender='user' message='Hi, my order is late.'")}}]), "benchmark": "tau2_retail"})
    assert task_identity(tau)[0] == "tau2_retail||hi, my order is late."


def test_outcomes_and_final_statistics_never_change_features():
    spans = [raw_span(index, input_tokens=100.0 * (index + 1)) for index in range(5)]
    first = extract_session(raw_row(spans, success=True))
    second = extract_session({**raw_row(spans, success=False), "steps": 999, "total_tokens": 10**9, "execution_time": 5.0})
    assert first["spans"] == second["spans"]
    assert np.array_equal(span_matrix(first["spans"]), span_matrix(second["spans"]))
    assert not {"success", "status", "score"} & set(SPAN_FEATURES + AGGREGATE_FEATURES)


def test_prefix_features_do_not_depend_on_future_spans():
    base = [raw_span(index, input_tokens=100.0 * (index + 1), tools=index % 3) for index in range(8)]
    changed = base[:3] + [raw_span(index, input_tokens=9e6, error="chat_error", tools=9) for index in range(3, 12)]
    first, second = span_matrix(extract_session(raw_row(base))["spans"]), span_matrix(extract_session(raw_row(changed))["spans"])
    assert np.array_equal(first[:3], second[:3])
    assert np.array_equal(aggregate_features(first[:3]), aggregate_features(second[:3]))


def test_prefix_lengths_and_finite_features_for_short_traces():
    assert [prefix_length(1, checkpoint) for checkpoint in ("25%", "50%", "75%", "100%")] == [1, 1, 1, 1]
    assert [prefix_length(10, checkpoint) for checkpoint in ("25%", "50%", "75%", "100%")] == [3, 5, 8, 10]
    assert prefix_length(5, "first_5_calls") is None and prefix_length(6, "first_5_calls") == 5
    single_missing = span_matrix(extract_session(raw_row([raw_span(0, input_tokens=None, output_tokens=None, tools=0)]))["spans"])
    assert np.isfinite(single_missing).all() and np.isfinite(aggregate_features(single_missing)).all()


def test_ablation_groups_remove_all_related_features():
    for group, words in {"token": ("token", "input", "output"), "error": ("error",), "tool": ("tool",)}.items():
        for names in (SPAN_FEATURES, AGGREGATE_FEATURES):
            kept = [names[index] for index in feature_columns(names, group)]
            assert kept and not any(word in name for name in kept for word in words)
    assert set(FEATURE_GROUPS["token"]) <= set(SPAN_FEATURES + AGGREGATE_FEATURES)


def test_task_groups_never_cross_partitions():
    records = [{"session_id": f"s{i}", "benchmark": f"b{i % 2}", "task_key": f"b{i % 2}||t{i // 6}"} for i in range(300)]
    split = assign_splits(records, seed=3)
    assert split == assign_splits(records, seed=3)
    partitions = {}
    for record in records:
        partitions.setdefault(record["task_key"], set()).add(split[record["session_id"]])
    assert all(len(values) == 1 for values in partitions.values())
    assert set(split.values()) == {"train", "validation", "test"}


def test_masking_ignores_padding_and_hides_masked_values():
    sequences = [np.ones((3, 4), np.float32), np.ones((1, 4), np.float32) * 2]
    x, padding = pad(sequences)
    assert padding.tolist() == [[False, False, False], [False, True, True]]
    masked = random_mask(padding, 0.5, torch.Generator().manual_seed(0))
    assert not (masked & padding).any() and masked.any(dim=1).all()
    torch.manual_seed(0)
    model = MaskedSpanEncoder(4, width=16).eval()
    fixed = torch.zeros_like(masked)
    fixed[0, 1] = True
    changed = x.clone()
    changed[0, 1] = 99.0
    changed[1, 2] = 55.0
    with torch.no_grad():
        assert torch.allclose(model(x, padding, fixed)[0][~padding], model(changed, padding, fixed)[0][~padding], atol=1e-5)
        loss, count = masked_error(model, x, padding, fixed)
        padded_loss, _ = masked_error(model, torch.where(padding.unsqueeze(-1), torch.full_like(x, 7.0), x), padding, fixed)
    assert count == 1 and torch.isclose(loss, padded_loss)


def test_encoder_training_and_embeddings_are_finite_and_padding_invariant():
    rng = np.random.default_rng(0)
    sequences = [rng.normal(size=(int(length), 6)).astype(np.float32) for length in rng.integers(1, 12, 40)]
    model, info = train_encoder(sequences[:30], sequences[30:], seed=1, max_epochs=2)
    embeddings = embed(model, sequences)
    assert embeddings.shape == (40, 64) and np.isfinite(embeddings).all() and info["best_epoch"] >= 1
    assert np.allclose(embed(model, [sequences[0]]), embeddings[:1], atol=1e-5)


def test_anomaly_scores_point_in_the_same_direction():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(400, 5))
    probe = np.vstack([np.zeros(5), np.full(5, 8.0)])
    for name in BASELINES:
        scorer, _ = fit_baseline(name, train)
        scores = scorer(probe)
        assert np.isfinite(scores).all() and scores[1] > scores[0], name
    scorer, _ = fit_embedding_scorer(train, rng.normal(size=(100, 5)))
    assert scorer(probe)[1] > scorer(probe)[0]


def test_context_scoring_uses_context_specific_distributions():
    rng = np.random.default_rng(0)
    train = np.vstack([rng.normal(0, 1, (200, 3)), rng.normal(6, 1, (200, 3))])
    validation = np.vstack([rng.normal(0, 1, (60, 3)), rng.normal(6, 1, (60, 3))])
    contexts = ["a"] * 200 + ["b"] * 200
    probe = np.array([[6.0, 6.0, 6.0], [6.0, 6.0, 6.0]])
    scores, info = context_scores(train, contexts, validation, ["a"] * 60 + ["b"] * 60, probe, ["a", "b"])
    assert scores[0] > scores[1] and "ledoit_wolf_shrinkage" in info["a"]


def test_metrics_are_correct_and_undefined_values_stay_undefined():
    result = evaluate([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], threshold=0.35)
    assert result["auroc"] == 0.75 and result["average_precision"] == pytest.approx(0.8333333)
    assert result["precision"] == pytest.approx(2 / 3) and result["recall"] == 1.0 and result["false_positive_rate"] == 0.5
    single = evaluate([1, 1], [0.2, 0.3], threshold=1.0)
    assert single["auroc"] is None and single["average_precision"] is None and single["precision"] is None


def test_pipeline_runs_end_to_end_on_synthetic_traces(tmp_path):
    cache = tmp_path / "traces.json.gz"
    write_synthetic_cache(cache)
    summary = run.main(cache, tmp_path / "results", tmp_path / "models", quick=True)
    assert summary["dataset_audit"]["task_identity"]["task_groups_crossing_partitions"] == 0
    with (tmp_path / "results" / "metrics.csv").open() as handle:
        metrics = list(csv.DictReader(handle))
    main_rows = {(row["checkpoint"], row["method"]) for row in metrics if row["experiment"] == "main" and row["scope"] == "all"}
    assert {(checkpoint, method) for checkpoint in ("25%", "50%", "75%", "100%") for method in run.METHODS} <= main_rows
    with (tmp_path / "results" / "predictions.csv").open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["experiment"] == "main" and row["checkpoint"] == "100%" and row["method"] == "ssl_context"]
    recomputed = evaluate([int(row["label"]) for row in rows], [float(row["score"]) for row in rows], float(rows[0]["threshold"]))
    reported = next(row for row in metrics if row["experiment"] == "main" and row["checkpoint"] == "100%" and row["method"] == "ssl_context" and row["scope"] == "all")
    assert recomputed["average_precision"] == pytest.approx(float(reported["average_precision"]))
    assert (tmp_path / "models" / "sequence_encoder.pt").exists() and len(list((tmp_path / "results" / "figures").glob("*.png"))) == 5

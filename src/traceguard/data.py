import ast
import gzip
import hashlib
import inspect
import json
import math
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DATASET_NAME = "Exgentic/agent-llm-traces-v2"
DATASET_REVISION = "ccd4c607cb708b4bb9e043bdc63a9013df35a9bc"
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
TASK_MARKERS = {"appworld": "Task from supervisor:", "browsecompplus": "Question:", "swebench": "## Issue to resolve:"}
TAU2_BENCHMARKS = ("tau2_airline", "tau2_retail", "tau2_telecom")
TAU2_OBSERVATION = re.compile(r"First Observation:\s*sender=['\"]user['\"]\s+message\s*=\s*(['\"])", re.DOTALL)
SPAN_COLUMNS = ("start", "end", "input_tokens", "output_tokens", "error_type", "status_code", "operation", "finish_reasons", "tool_requests", "kind", "events")


def parse_json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None
    return value


def collect_text(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for item in value for text in collect_text(item)]
    if isinstance(value, dict):
        return [text for key in ("content", "text", "parts") if key in value for text in collect_text(value[key])]
    return []


def message_list(raw_messages):
    messages = parse_json(raw_messages)
    if isinstance(messages, dict):
        messages = messages.get("messages", [messages])
    return [message for message in messages if isinstance(message, dict)] if isinstance(messages, list) else []


def task_from_content(benchmark, content):
    if benchmark in TASK_MARKERS:
        marker = TASK_MARKERS[benchmark]
        if marker not in content:
            return None
        task = content.split(marker, 1)[1]
        if benchmark == "browsecompplus":
            task = task.split("\nNote:", 1)[0]
        if benchmark == "swebench":
            task = task.split("\n\n## Hard Boundaries:", 1)[0]
        return task.strip() or None
    match = TAU2_OBSERVATION.search(content) if benchmark in TAU2_BENCHMARKS else None
    if match is None:
        return None
    quote, start, escaped = match.group(1), match.end(), False
    for index in range(start, len(content)):
        if escaped:
            escaped = False
        elif content[index] == "\\":
            escaped = True
        elif content[index] == quote:
            try:
                return ast.literal_eval((quote + content[start:index] + quote).replace("\n", "\\n")).strip() or None
            except (SyntaxError, ValueError):
                return None
    return None


def input_contents(raw_input):
    messages = parse_json(raw_input)
    if messages is None and isinstance(raw_input, str):
        return [raw_input]
    return [content for message in message_list(messages) for content in collect_text(message.get("parts")) + collect_text(message.get("content"))]


def marker_task_text(benchmark, spans):
    marker = TASK_MARKERS.get(benchmark, "First Observation:")
    marker_seen = False
    for span in spans:
        for content in input_contents((span.get("attributes") or {}).get("gen_ai.input.messages")):
            marker_seen = marker_seen or marker in content
            task = task_from_content(benchmark, content)
            if task:
                return task, True
    return None, marker_seen


def parse_time(value):
    if isinstance(value, datetime):
        stamp = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value / 1e9 if value > 1e14 else value / 1e3 if value > 1e11 else value)
    elif isinstance(value, str):
        text = re.sub(r"(\.\d{6})\d+", r"\1", value.strip().replace("Z", "+00:00"))
        try:
            stamp = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.timestamp()


def to_number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def clean_text(value):
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in {"", "none", "null", "nan", "[]"} else text[:200]


def count_tool_requests(raw_output):
    if raw_output is None:
        return None
    messages = message_list(raw_output)
    return sum(1 for message in messages for part in message.get("parts") or [] if isinstance(part, dict) and part.get("type") == "tool_call")


def extract_session(row):
    spans = [span for span in row.get("spans") or [] if isinstance(span, dict)]
    first = spans[0] if spans else {}
    first_messages = message_list((first.get("attributes") or {}).get("gen_ai.input.messages"))[:4]
    resource = first.get("resource_attributes")
    columns = {name: [] for name in SPAN_COLUMNS}
    for span in spans:
        attributes = span.get("attributes") or {}
        status = span.get("status")
        columns["start"].append(parse_time(span.get("start_time")))
        columns["end"].append(parse_time(span.get("end_time")))
        columns["input_tokens"].append(to_number(attributes.get("gen_ai.usage.input_tokens")))
        columns["output_tokens"].append(to_number(attributes.get("gen_ai.usage.output_tokens")))
        columns["error_type"].append(clean_text(attributes.get("error.type")))
        columns["status_code"].append(clean_text(status.get("code") if isinstance(status, dict) else status))
        columns["operation"].append(clean_text(attributes.get("gen_ai.operation.name")))
        columns["finish_reasons"].append(clean_text(attributes.get("gen_ai.response.finish_reasons")))
        columns["tool_requests"].append(count_tool_requests(attributes.get("gen_ai.output.messages")))
        columns["kind"].append(clean_text(span.get("kind")))
        columns["events"].append(clean_text(",".join(str(event.get("name")) for event in span.get("events") or [] if isinstance(event, dict))))
    models = row.get("models")
    task_text, marker_seen = marker_task_text(row.get("benchmark"), spans)
    return {
        "session_id": row.get("session_id"),
        "run_id": row.get("run_id"),
        "benchmark": row.get("benchmark"),
        "benchmark_subset": row.get("benchmark_subset"),
        "harness": row.get("harness"),
        "model": models[0] if models is not None and len(models) else None,
        "config_path": row.get("config_path"),
        "marker_task_text": task_text,
        "task_marker_seen": marker_seen,
        "first_messages": [[str(message.get("role")), "\n".join(collect_text(message.get("parts")) + collect_text(message.get("content")))[:2000]] for message in first_messages],
        "resource_attributes": {str(key): str(value)[:200] for key, value in list(resource.items())[:40] if value is not None} if isinstance(resource, dict) else None,
        "outcome": {"success": row.get("success"), "status": row.get("status"), "score": to_number(row.get("score"))},
        "final_statistics": {name: to_number(row.get(name)) for name in ("steps", "action_count", "execution_time", "total_tokens", "max_tokens", "agent_cost")},
        "spans": columns,
    }


def extraction_fingerprint():
    functions = (parse_json, collect_text, message_list, task_from_content, input_contents, marker_task_text, parse_time, to_number, clean_text, count_tool_requests, extract_session)
    source = DATASET_NAME + DATASET_REVISION + "".join(inspect.getsource(function) for function in functions)
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def build_cache(path):
    from datasets import load_dataset

    dataset = load_dataset(DATASET_NAME, split="train", revision=DATASET_REVISION)
    sessions, span_keys, attribute_keys, resource_keys, event_names = [], Counter(), Counter(), Counter(), Counter()
    for row in dataset:
        sessions.append(extract_session(row))
        for span in row.get("spans") or []:
            span_keys.update(key for key, value in span.items() if value is not None)
            attribute_keys.update(key for key, value in (span.get("attributes") or {}).items() if value is not None)
            resource = span.get("resource_attributes")
            if isinstance(resource, dict):
                resource_keys.update(key for key, value in resource.items() if value is not None)
            event_names.update(str(event.get("name")) for event in span.get("events") or [] if isinstance(event, dict))
    meta = {
        "dataset": DATASET_NAME,
        "revision": DATASET_REVISION,
        "extraction_fingerprint": extraction_fingerprint(),
        "columns": dataset.column_names,
        "n_rows": len(dataset),
        "span_key_presence": dict(span_keys),
        "attribute_presence": dict(attribute_keys),
        "resource_attribute_presence": dict(resource_keys),
        "event_names": dict(event_names),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"meta": meta, "sessions": sessions}, handle)
    return meta, sessions


def load_traces(path, allow_build=True):
    path = Path(path)
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            cache = json.load(handle)
        if cache["meta"].get("extraction_fingerprint") == extraction_fingerprint():
            return cache["meta"], cache["sessions"]
        if not allow_build:
            raise RuntimeError(f"{path} was built by a different extraction implementation; rebuild it with `python run.py --prepare-only`.")
    elif not allow_build:
        raise FileNotFoundError(path)
    return build_cache(path)


SPAN_FEATURES = ("log_input_tokens", "input_tokens_missing", "log_output_tokens", "output_tokens_missing", "call_error", "log_tool_requests")
AGGREGATE_FEATURES = (
    "log_calls", "mean_log_input", "max_log_input", "std_log_input", "input_growth",
    "mean_log_output", "max_log_output", "std_log_output", "log_output_input_ratio",
    "frac_input_missing", "frac_output_missing", "log_errors", "error_rate",
    "log_total_tool_requests", "tool_requests_per_call", "frac_calls_with_tools",
)
FEATURE_GROUPS = {
    "token": ("log_input_tokens", "input_tokens_missing", "log_output_tokens", "output_tokens_missing",
              "mean_log_input", "max_log_input", "std_log_input", "input_growth", "mean_log_output",
              "max_log_output", "std_log_output", "log_output_input_ratio", "frac_input_missing", "frac_output_missing"),
    "error": ("call_error", "log_errors", "error_rate"),
    "tool": ("log_tool_requests", "log_total_tool_requests", "tool_requests_per_call", "frac_calls_with_tools"),
}
FRACTION_CHECKPOINTS = {"25%": 0.25, "50%": 0.50, "75%": 0.75, "100%": 1.00}
CALL_CHECKPOINTS = {"first_5_calls": 5, "first_10_calls": 10}


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower() or None


def task_identity(session):
    text = session["marker_task_text"]
    if text and normalize_text(text):
        return f"{normalize_text(session['benchmark'])}||{normalize_text(text)}", None
    if not session["spans"]["start"]:
        return None, "no_spans"
    return None, "task_marker_parse_failure" if session["task_marker_seen"] else "no_task_marker"


def failure_label(outcome):
    success = outcome["success"]
    if isinstance(success, str) and success.lower() in {"true", "false"}:
        success = success.lower() == "true"
    if not isinstance(success, bool):
        raise ValueError(f"Invalid success outcome: {success!r}")
    return int(not success)


def is_call_error(error_type, status_code):
    return error_type is not None or (status_code is not None and ("ERROR" in status_code.upper() or status_code == "2"))


def span_matrix(spans):
    rows = []
    for index in range(len(spans["start"])):
        input_tokens, output_tokens = spans["input_tokens"][index], spans["output_tokens"][index]
        rows.append([
            math.log1p(max(input_tokens, 0.0)) if input_tokens is not None else 0.0,
            float(input_tokens is None),
            math.log1p(max(output_tokens, 0.0)) if output_tokens is not None else 0.0,
            float(output_tokens is None),
            float(is_call_error(spans["error_type"][index], spans["status_code"][index])),
            math.log1p(spans["tool_requests"][index] or 0),
        ])
    return np.asarray(rows, dtype=float).reshape(-1, len(SPAN_FEATURES))


def prefix_length(n_spans, checkpoint):
    if checkpoint in FRACTION_CHECKPOINTS:
        return max(1, math.ceil(FRACTION_CHECKPOINTS[checkpoint] * n_spans))
    calls = CALL_CHECKPOINTS[checkpoint]
    return calls if n_spans > calls else None


def aggregate_features(matrix):
    n_calls = len(matrix)
    observed_input = matrix[matrix[:, 1] == 0, 0]
    observed_output = matrix[matrix[:, 3] == 0, 2]
    tool_requests = np.expm1(matrix[:, 5])

    def summary(values):
        return (values.mean(), values.max(), values.std()) if len(values) else (0.0, 0.0, 0.0)

    total_input, total_output = np.expm1(observed_input).sum(), np.expm1(observed_output).sum()
    values = [
        math.log1p(n_calls), *summary(observed_input),
        observed_input[-1] - observed_input[0] if len(observed_input) > 1 else 0.0,
        *summary(observed_output),
        math.log1p(total_output) - math.log1p(total_input) if len(observed_input) and len(observed_output) else 0.0,
        matrix[:, 1].mean(), matrix[:, 3].mean(), math.log1p(matrix[:, 4].sum()), matrix[:, 4].mean(),
        math.log1p(tool_requests.sum()), tool_requests.mean(), (tool_requests > 0).mean(),
    ]
    return np.asarray(values, dtype=float)


def feature_columns(names, removed_group=None):
    removed = set(FEATURE_GROUPS[removed_group]) if removed_group else set()
    return [index for index, name in enumerate(names) if name not in removed]


def assign_splits(records, seed=42):
    groups = {}
    for record in records:
        groups.setdefault(record["benchmark"], {}).setdefault(record["task_key"], []).append(record["session_id"])
    rng = random.Random(seed)
    split = {}
    for benchmark in sorted(groups):
        items = list(groups[benchmark].items())
        rng.shuffle(items)
        items.sort(key=lambda item: len(item[1]), reverse=True)
        total = sum(len(session_ids) for _, session_ids in items)
        filled = dict.fromkeys(SPLIT_RATIOS, 0)
        for _, session_ids in items:
            name = max(SPLIT_RATIOS, key=lambda split_name: 1 - filled[split_name] / (SPLIT_RATIOS[split_name] * total))
            filled[name] += len(session_ids)
            split.update(dict.fromkeys(session_ids, name))
    return split

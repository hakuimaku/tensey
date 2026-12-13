"""Rebuild benchmark summaries using only manifest and JSONL results."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .journal import JOURNAL_NAME
from .runner import CAPACITY_CASES, theoretical_capacity


def read_rows(path: Path, *, repair_tail=False, unique_keys=True, tolerate_partial_tail=False):
    if not path.exists():
        return []
    rows = []
    with path.open("rb+" if repair_tail else "rb") as stream:
        while line := stream.readline():
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if line.endswith(b"\n") or not (repair_tail or tolerate_partial_tail):
                    raise ValueError(f"Invalid result record {len(rows) + 1} in {path}") from None
                if repair_tail:
                    stream.truncate(stream.tell() - len(line))
                break
            if not isinstance(row, dict) or not isinstance(row.get("key"), str):
                raise ValueError(f"Invalid result record {len(rows) + 1} in {path}")
            if not line.endswith(b"\n") and repair_tail:
                stream.write(b"\n")
            rows.append(row)
    if unique_keys and len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Result file contains duplicate trial keys")
    return rows


def distribution(values):
    ordered = sorted(value for value in values if value is not None)
    count = len(ordered)
    result = dict.fromkeys(("mean", "median", "p50", "p95", "p99", "min", "max"))
    if count:
        result.update(mean=statistics.fmean(ordered), median=statistics.median(ordered), min=ordered[0], max=ordered[-1])
        for pct in (50, 95, 99):
            result[f"p{pct}"] = ordered[math.ceil(count * pct / 100) - 1]
    return {"count": count, **result}


def fraction(values):
    observed = [value for value in values if value is not None]
    hits = sum(observed)
    return {"hits": hits, "count": len(observed), "rate": hits / len(observed) if observed else None}


def retry_outcomes(rows):
    for row in rows:
        attempts = []
        for request in row["requests"]:
            if not request["is_retry"] and attempts:
                yield attempts
                attempts = []
            if request["json_request"]:
                attempts.append(request)
        if attempts:
            yield attempts


def group_metrics(rows):
    requests = [request for row in rows for request in row["requests"]]
    initial = [req for req in requests if req["json_request"] and not req["is_retry"]]
    completions = [req for req in requests if req["finish_reason"] is not None]
    attempts = list(retry_outcomes(rows))
    retried = [attempt for attempt in attempts if len(attempt) > 1]
    probes = [turn for row in rows for turn in row.get("turns", [])]
    failures = [row.get("server_failure") or {} for row in rows]
    resources = [sample for row in rows for sample in row.get("resource_samples", []) if sample["memory"]]
    rss_peak = [(sample["memory"].get("rss_kib") or {}).get("VmHWM") for sample in resources]
    return {
        "sample_count": len(rows), "success_count": sum(row["task_success"] is True for row in rows),
        "failure_count": sum(row["task_success"] is False for row in rows),
        "success": fraction(row["task_success"] for row in rows),
        "required_facts_present": fraction(row.get("required_facts_present") for row in rows),
        "structured_correct": fraction(row.get("structured_correct") for row in rows),
        "tool_arguments_correct": fraction(row.get("tool_arguments_correct") for row in rows),
        "review_pending": sum(row.get("review_status") == "pending" for row in rows),
        "reviewed": fraction(row["task_success"] for row in rows if row.get("review_status") == "reviewed"),
        "timeout": fraction(row["timeout"] for row in rows),
        "guard": fraction(row["resource_guard"] for row in rows),
        "deterministic": sum(row["deterministic_route"] for row in rows),
        "inference_calls": len(requests),
        "initial_json_valid": fraction(req["json_parse_success"] for req in initial),
        "initial_json_observations": len(initial),
        "initial_truncated": fraction(req["finish_reason"] == "length" for req in initial if req["finish_reason"] is not None),
        "retry_rate": fraction(len(attempt) > 1 for attempt in attempts),
        "retry_count": sum(row["json_retry_count"] for row in rows),
        "retry_recovery": fraction(
            attempt[-1]["schema_validation_success"] is True for attempt in retried
        ),
        "final_schema_valid": fraction(attempt[-1]["schema_validation_success"] for attempt in attempts),
        "truncated": fraction(req["finish_reason"] == "length" for req in completions),
        "recall": fraction(turn["recall_correct"] for turn in probes),
        "recall_retained": fraction(turn["recall_correct"] for turn in probes if turn["fact_present_in_context"]),
        "recall_outcomes": dict(Counter(turn["recall_outcome"] for turn in probes if "recall_outcome" in turn)),
        "completed_turns": distribution(row.get("completed_turns") for row in rows),
        "retention": distribution(turn["retained_turns"] for turn in probes),
        "output_cap_utilization": distribution(req["completion_tokens"] / req["effective_output_budget"]
                                              for req in completions if req["completion_tokens"] is not None),
        "output_tokens": distribution(req["completion_tokens"] for req in requests),
        "input_tokens": distribution(req["prompt_tokens"] for req in requests),
        "cache_tokens": distribution(req.get("prompt_cache_tokens") for req in requests if req.get("cache_requested")),
        "prefill": distribution(req["prefill_tokens_per_second"] for req in requests),
        "decode": distribution(req["decode_tokens_per_second"] for req in requests),
        "latency_ms": distribution(row["latency_ms"] for row in rows),
        "success_latency_ms": distribution(row["latency_ms"] for row in rows if row["task_success"] is True),
        "failure_latency_ms": distribution(row["latency_ms"] for row in rows if row["task_success"] is False),
        "retry_latency_ms": distribution(req["request_latency_ms"] for req in requests if req["is_retry"]),
        "ttft_ms": distribution(req["ttft_ms"] for req in requests),
        "peak_mib": distribution(row["memory"]["memory.peak"] / 1024**2 for row in rows
                                 if row["memory"] and row["memory"]["memory.peak"] is not None),
        "rss_high_water_mib": distribution(value / 1024 for value in rss_peak if value is not None),
        "oom_affected_trials": sum(failure.get("kind") == "cgroup_oom_kill" for failure in failures),
        "oom_kills": sum(failure.get("oom_kill_delta", 0) for failure in failures),
        "available_ram_mib": distribution(row.get(f"available_ram_{boundary}_mib")
                                          for row in rows for boundary in ("before", "after")),
        "sampled_cpu_peak_c": distribution(row.get("cpu_peak_sample_c") for row in rows),
        "startup_ms": distribution(row["startup_ms"] for row in rows),
    }


def apply_reviews(directory, rows):
    pending = {row["key"]: row for row in rows if row.get("review_status") == "pending"}
    for decision in read_rows(directory / "reviews.jsonl"):
        key = decision["key"]
        row = pending.get(key)
        checks = decision.get("checks")
        if (row is None or not isinstance(checks, dict) or checks.keys() != row["rubric"].keys()
                or any(type(value) is not bool for value in checks.values())):
            raise ValueError(f"Review must name a pending trial and score every rubric criterion: {key}")
        row.update(review_status="reviewed", task_success=all(checks.values()),
                   quality_score=sum(checks.values()) / len(checks))


def paired_results(rows, phase):
    field, baseline = {"agent": ("agent_max_tokens", 448), "chat": ("chat_max_tokens", 640),
                       "conversation": ("chat_max_tokens", 640), "context": ("ctx_size", 4096)}.get(phase, (None, None))
    if field is None:
        return []
    by_case = defaultdict(dict)
    for row in rows:
        key = tuple(row.get(name) for name in ("model", "level", "case_id", "track", "target_input_tokens", "repetition"))
        by_case[key][row[field]] = row
    changes = defaultdict(list)
    for variants in by_case.values():
        control = variants.get(baseline)
        if control is None:
            continue
        for value, trial in variants.items():
            if value != baseline:
                changes[value].append(trial["latency_ms"] - control["latency_ms"])
    return [{"field": field, "baseline": baseline, "value": value, "paired_latency_delta_ms": distribution(delta)}
            for value, delta in sorted(changes.items())]


def generate_report(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    rows = read_rows(directory / "raw_results.jsonl", tolerate_partial_tail=True)
    apply_reviews(directory, rows)
    keys = ("model", "level", "ctx_size", "agent_max_tokens", "chat_max_tokens", "kind", "track", "target_input_tokens")
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row.get(field) for field in keys)
        grouped[(*key, row["language"])].append(row)
        grouped[(*key, "all")].append(row)
    groups = [{**dict(zip((*keys, "language"), key)), **group_metrics(entries)}
              for key, entries in sorted(grouped.items())]
    capacity = [
        {"context": ctx, "chat_budget": budget, "case": case,
         "estimated_turns": theoretical_capacity(ctx, budget, *lengths)}
        for ctx, budget in sorted({(row["ctx_size"], row["chat_max_tokens"]) for row in rows})
        for case, lengths in CAPACITY_CASES.items()
    ]
    summary = {
        "run_id": manifest["run_id"], "phase": manifest["phase"], "planned": len(manifest["workload"]),
        "dataset": manifest.get("dataset", "v4"),
        "recorded": len(rows), "percentiles": "nearest rank, 1-indexed ceil(p*N)", "overall": group_metrics(rows),
        "groups": groups, "paired_comparisons": paired_results(rows, manifest["phase"]),
        "theoretical_capacity": capacity,
    }
    if (directory / JOURNAL_NAME).exists():
        events = read_rows(directory / JOURNAL_NAME, unique_keys=False, tolerate_partial_tail=True)
        finalized = {row["key"] for row in rows}
        summary["journal"] = {
            "case_keys_without_result": sorted({event["key"] for event in events
                                                if event["event"] == "case_started"} - finalized),
            "request_statuses": dict(Counter(event["request"]["status"] for event in events
                                              if event["event"] == "request_ended")),
            "recall_probes": sum(event["event"] == "recall_probe_completed" for event in events),
        }
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics = {
        "Success": ("success", "rate"), "Facts": ("required_facts_present", "rate"),
        "JSON valid": ("initial_json_valid", "rate"), "JSON trunc.": ("initial_truncated", "rate"),
        "Retry": ("retry_rate", "rate"), "Trunc.": ("truncated", "rate"),
        "Recall": ("recall", "rate"), "Recall retained": ("recall_retained", "rate"),
        "Output P95": ("output_tokens", "p95"), "TTFT P50 ms": ("ttft_ms", "p50"),
        "Latency P50 ms": ("latency_ms", "p50"), "Latency P95 ms": ("latency_ms", "p95"),
        "Prefill t/s": ("prefill", "p50"), "Decode t/s": ("decode", "p50"),
        "Retained turns": ("retention", "p50"), "Peak MiB": ("peak_mib", "max"),
        "Structured": ("structured_correct", "rate"), "Tool arguments": ("tool_arguments_correct", "rate"),
        "Input P95": ("input_tokens", "p95"), "Cache P50": ("cache_tokens", "p50"),
    }
    prefix = (*keys, "language", "sample_count")
    fields = [*prefix, *metrics]
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for group in groups:
            writer.writerow([*(group[key] for key in prefix), *(group[key][stat] for key, stat in metrics.values())])
    refined = summary["dataset"] != "v4"
    label = summary["dataset"] if refined else "P1"
    lines = [f'# Tensey {label} {manifest["phase"]}', "",
             f'{len(rows)} of {len(manifest["workload"])} planned tasks recorded.', "",
             "Rates include the numerator and denominator. Percentiles use nearest rank. Peak RAM is the lifetime peak of the server scope.",
             ("Success covers automatic assertions and completed rubric reviews. Pending reviews are excluded."
              if refined else "Success reflects the dataset assertions. Technical quality still requires manual review."), ""]
    if manifest["phase"] == "profile":
        profile = next(iter(manifest["profiles"].values()))
        peak = summary["overall"]["sampled_cpu_peak_c"]["max"]
        temperature = f"{peak:.1f} °C" if peak is not None else "unavailable"
        lines.extend((f'{profile["threads"]} threads. Highest sampled CPU temperature was {temperature}.', ""))
    if "journal" in summary:
        partial = len(summary["journal"]["case_keys_without_result"])
        interrupted = sum(bool(row.get("interrupted")) for row in rows)
        lines.extend((f'{interrupted} interrupted cases have result rows and {partial} started cases have journal events only.',
                      f'[Request, recall and lifecycle journal]({JOURNAL_NAME}).', ""))
    tables = {
        "Agent": ("agent", ("Success", "JSON valid", "JSON trunc.", "Retry", "Output P95", "Latency P50 ms", "Latency P95 ms")),
        "Chat": ("chat", ("Success", "Facts", "Trunc.", "Output P95", "TTFT P50 ms", "Latency P95 ms")),
        "Conversation": ("conversation", ("Recall", "Recall retained", "Retained turns", "TTFT P50 ms", "Peak MiB")),
    }
    if refined:
        tables["Agent"] = ("agent", ("Success", "Tool arguments", "Structured", "JSON valid", "Retry", "Output P95"))
        tables["Chat"] = ("chat", ("Success", "Structured", "Input P95", "Output P95", "TTFT P50 ms", "Latency P95 ms"))
        tables["Conversation"] = ("conversation", ("Recall retained", "Retained turns", "Cache P50", "TTFT P50 ms", "Peak MiB"))
    if manifest["phase"] in ("context", "scaling"):
        tables["Context scaling"] = ("chat", ("Prefill t/s", "Decode t/s", "TTFT P50 ms", "Latency P95 ms", "Peak MiB"))
    for heading, (kind, columns) in tables.items():
        subset = [group for group in groups if group["kind"] == kind]
        lines.extend((f"## {heading}", ""))
        if not subset:
            lines.extend(("No cases recorded.", ""))
            continue
        headers = ("Profile", "Context", "Agent", "Chat", "Mode", "Input target", "Language", "N", *columns)
        lines.extend(("| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)))
        for group in subset:
            cells = [f'{group["model"]}/{group["level"]}', group["ctx_size"], group["agent_max_tokens"],
                     group["chat_max_tokens"], group["track"], group["target_input_tokens"] or "—",
                     group["language"], group["sample_count"]]
            for column in columns:
                metric, statistic = metrics[column]
                value = group[metric][statistic]
                if value is None:
                    cells.append("—")
                elif statistic == "rate":
                    cells.append(f'{value:.1%} ({group[metric]["hits"]}/{group[metric]["count"]})')
                else:
                    cells.append(f'{value:.1f} (n={group[metric]["count"]})')
            lines.append("| " + " | ".join(map(str, cells)) + " |")
        lines.append("")
    if refined:
        overall = summary["overall"]
        lines.extend(("## Recall and memory diagnostics", "",
                      f'{overall["oom_affected_trials"]} trials had a recorded cgroup OOM kill. '
                      f'{overall["guard"]["hits"]} trials stopped at a hardware guard.', ""))
        for outcome, count in sorted(overall["recall_outcomes"].items()):
            lines.append(f"- {outcome.replace('_', ' ').capitalize()} ({count})")
        lines.extend(("", "## Rubric review", "",
                      f'{overall["review_pending"]} responses pending. {overall["reviewed"]["count"]} responses reviewed. '
                      "The prompts, responses and criteria are in [raw_results.jsonl](raw_results.jsonl).", ""))
        for row in rows:
            if row.get("review_status") == "pending":
                lines.append(f'- `{row["key"]}`')
        lines.append("")
    if capacity:
        lines.extend(("## Theoretical capacity", "", "Synthetic estimates with assumed message overheads.",
                      "", "| Context | Chat budget | Case | Estimated turns |", "|---:|---:|---|---:|"))
        for item in capacity:
            lines.append(f'| {item["context"]} | {item["chat_budget"]} | {item["case"]} | {item["estimated_turns"]} |')
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary

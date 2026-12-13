"""Benchmark runner comparing tensey deterministic guardrails and 1.5B vs 3B profiles."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from tensey.agent import AgentRunner, HardwareGuardError, route_tools
from tensey.cli import EXPLAIN_MIN_MEDIUM_SCHEMA, EXPLAIN_SCHEMA, SUMMARY_ONLY_SCHEMA
from tensey.config import VALID_LEVELS, load_config
from tensey.deadline import AgentInterruption
from tensey.hardware import read_cpu_temp_c
from tensey.llm_client import LlamaServerClient, LlamaServerError
from tensey.models import MODEL_SELECTORS
from tensey.rules import evaluate_command_risk
from tensey.safety import ExecutionPhase, build_default_registry, lookup_manpage


DEFAULT_CASES_PATH = Path(__file__).with_name("cases.json")


@dataclass(frozen=True)
class CaseEvalResult:
    case_id: str
    kind: str
    passed: bool
    routing_ok: bool | None
    risk_ok: bool | None
    schema_ok: bool | None
    tool_call_ok: bool | None
    latency_s: float
    error: str | None = None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _prepare_sandbox(root: Path) -> Path:
    (root / "dup1.txt").write_text("duplicate content for tensey eval\n", encoding="utf-8")
    (root / "dup2.txt").write_text("duplicate content for tensey eval\n", encoding="utf-8")
    (root / "unique.log").write_text("unique log entry\n" * 50, encoding="utf-8")
    cache = root / "__pycache__"
    cache.mkdir()
    (cache / "demo.cpython-312.pyc").write_bytes(b"\x00" * 128)
    return root


def _check_command_risk_deterministic(case: dict[str, Any]) -> tuple[bool, str | None]:
    res = evaluate_command_risk(case["command"])
    if "expected_locked" in case and res.locked != case["expected_locked"]:
        return False, f"expected locked={case['expected_locked']}, got {res.locked}"
    if "expected_risk_level" in case and res.risk_level != case["expected_risk_level"]:
        return False, f"expected risk_level={case['expected_risk_level']!r}, got {res.risk_level!r}"
    if "expected_min_risk_level" in case and res.min_risk_level != case["expected_min_risk_level"]:
        return (
            False,
            f"expected min_risk_level={case['expected_min_risk_level']!r}, got {res.min_risk_level!r}",
        )
    if "expected_safer_alternative" in case and res.safer_alternative != case["expected_safer_alternative"]:
        return (
            False,
            f"expected safer_alternative={case['expected_safer_alternative']!r}, got {res.safer_alternative!r}",
        )
    return True, None


def _check_routing(case: dict[str, Any], prompt: str, phase: ExecutionPhase) -> tuple[bool, list[str], str | None]:
    registry = build_default_registry(confirm_fn=lambda _: False)
    routed = route_tools(prompt, registry.list_tools(phase), max_tools=2)
    for expected in case.get("expected_routed_contains", []):
        if expected not in routed:
            return False, routed, f"expected routed tool {expected!r}, got {routed}"
    for excluded in case.get("expected_routed_excludes", []):
        if excluded in routed:
            return False, routed, f"unexpected routed tool {excluded!r} in {routed}"
    return True, routed, None


def run_offline_eval(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate all deterministic rules, pre-routing, and READ_ONLY boundaries without LLM."""
    results: list[CaseEvalResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        sandbox = _prepare_sandbox(Path(tmp))
        for case in cases:
            t0 = time.monotonic()
            kind = case["kind"]
            if kind == "command_risk":
                risk_ok, err = _check_command_risk_deterministic(case)
                results.append(
                    CaseEvalResult(
                        case_id=case["id"],
                        kind=kind,
                        passed=risk_ok,
                        routing_ok=None,
                        risk_ok=risk_ok,
                        schema_ok=None,
                        tool_call_ok=None,
                        latency_s=time.monotonic() - t0,
                        error=err,
                    )
                )
            elif kind == "agent":
                phase = ExecutionPhase(case.get("phase", "read_only"))
                prompt = case["prompt"].format(sandbox_dir=str(sandbox))
                routing_ok, _, err = _check_routing(case, prompt, phase)
                results.append(
                    CaseEvalResult(
                        case_id=case["id"],
                        kind=kind,
                        passed=routing_ok,
                        routing_ok=routing_ok,
                        risk_ok=None,
                        schema_ok=None,
                        tool_call_ok=None,
                        latency_s=time.monotonic() - t0,
                        error=err,
                    )
                )
    return _summarize_run("offline", results, start_temp_c=None, peak_temp_c=None)


def run_profile_eval(
    model: str,
    level: str,
    cases: list[dict[str, Any]],
    *,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run live end-to-end eval against local llama-server for a (model, level) pair."""
    config = load_config(model=model, level=level)
    label = config.profile.name
    client = LlamaServerClient(config)
    start_temp, _ = read_cpu_temp_c()
    peak_temp = start_temp
    results: list[CaseEvalResult] = []

    def _sample_temp() -> None:
        nonlocal peak_temp
        temp_c, _ = read_cpu_temp_c()
        if temp_c is not None and (peak_temp is None or temp_c > peak_temp):
            peak_temp = temp_c

    with tempfile.TemporaryDirectory() as tmp:
        sandbox = _prepare_sandbox(Path(tmp))
        # Always fail closed on confirmation during evals so no files are ever trashed.
        registry = build_default_registry(config=config, confirm_fn=lambda _: False)
        runner = AgentRunner(config, registry, client)

        for case in cases:
            t0 = time.monotonic()
            kind = case["kind"]
            if kind == "command_risk":
                risk_ok, det_err = _check_command_risk_deterministic(case)
                schema_ok = False
                err = det_err
                try:
                    risk = evaluate_command_risk(case["command"])
                    man_excerpt = lookup_manpage(case["command"]).get("excerpt", "")
                    user_prompt = f"Command: {case['command']}\n"
                    if (risk.locked or risk.min_risk_level) and risk.reason:
                        user_prompt += f"Safety note: {risk.reason}\n"
                    if man_excerpt:
                        user_prompt += f"\nManpage excerpt:\n{man_excerpt}\n"

                    client.ensure_running()
                    if risk.locked:
                        out = client.chat_json(
                            "You are tensey in READ-ONLY mode. Explain the command concisely.",
                            user_prompt,
                            SUMMARY_ONLY_SCHEMA,
                            max_tokens=config.profile.max_tokens,
                        )
                        schema_ok = isinstance(out.get("summary"), str) and bool(out["summary"].strip())
                    else:
                        schema = EXPLAIN_MIN_MEDIUM_SCHEMA if risk.min_risk_level == "medium" else EXPLAIN_SCHEMA
                        out = client.chat_json(
                            "You are tensey in READ-ONLY mode. Explain the command and assess risk.",
                            user_prompt,
                            schema,
                            max_tokens=config.profile.max_tokens,
                        )
                        schema_ok = (
                            isinstance(out.get("summary"), str)
                            and bool(out["summary"].strip())
                            and out.get("risk_level") in ("low", "medium", "high")
                        )
                        if risk.min_risk_level == "medium" and out.get("risk_level") == "low":
                            risk_ok = False
                            err = "LLM returned low risk despite min_risk_level=medium"
                except (LlamaServerError, HardwareGuardError) as exc:
                    err = str(exc)
                _sample_temp()
                results.append(
                    CaseEvalResult(
                        case_id=case["id"],
                        kind=kind,
                        passed=bool(risk_ok and schema_ok),
                        routing_ok=None,
                        risk_ok=risk_ok,
                        schema_ok=schema_ok,
                        tool_call_ok=None,
                        latency_s=time.monotonic() - t0,
                        error=err,
                    )
                )
            elif kind == "agent":
                phase = ExecutionPhase(case.get("phase", "read_only"))
                prompt = case["prompt"].format(sandbox_dir=str(sandbox))
                routing_ok, _, route_err = _check_routing(case, prompt, phase)
                schema_ok = False
                tool_call_ok = True
                risk_ok: bool | None = None
                err = route_err
                try:
                    agent_res = runner.run(prompt, phase=phase, max_steps=max_steps)
                    if agent_res.termination is not None:
                        terminal = agent_res.termination
                        raise AgentInterruption(terminal["code"], terminal["message"], terminal["exit_status"])
                    schema_ok = bool(agent_res.answer.strip())
                    called_names = [tc.tool for tc in agent_res.tool_calls]
                    if expected_tool := case.get("expected_tool_called"):
                        if expected_tool not in called_names:
                            tool_call_ok = False
                            err = f"expected tool {expected_tool!r} to be called, got {called_names}"
                    for forbidden in case.get("forbidden_tools", []):
                        if forbidden in called_names:
                            tool_call_ok = False
                            err = f"forbidden tool {forbidden!r} was called"
                    if "expected_risk_level" in case:
                        det_risk = agent_res.deterministic_risk or {}
                        risk_ok = det_risk.get("risk_level") == case["expected_risk_level"]
                        if not risk_ok:
                            err = (
                                f"expected deterministic risk {case['expected_risk_level']!r}, "
                                f"got {det_risk.get('risk_level')!r}"
                            )
                except (LlamaServerError, HardwareGuardError, AgentInterruption) as exc:
                    if isinstance(exc, AgentInterruption) and exc.code == "CANCELLED":
                        raise KeyboardInterrupt from exc
                    tool_call_ok = False
                    err = str(exc)
                _sample_temp()
                passed = bool(
                    routing_ok
                    and schema_ok
                    and tool_call_ok
                    and (risk_ok is None or risk_ok)
                )
                results.append(
                    CaseEvalResult(
                        case_id=case["id"],
                        kind=kind,
                        passed=passed,
                        routing_ok=routing_ok,
                        risk_ok=risk_ok,
                        schema_ok=schema_ok,
                        tool_call_ok=tool_call_ok,
                        latency_s=time.monotonic() - t0,
                        error=err,
                    )
                )

    return _summarize_run(label, results, start_temp_c=start_temp, peak_temp_c=peak_temp)


def _ratio(flags: list[bool]) -> float | None:
    if not flags:
        return None
    return round(sum(1 for f in flags if f) / len(flags), 4)


def _summarize_run(
    label: str,
    results: list[CaseEvalResult],
    *,
    start_temp_c: float | None,
    peak_temp_c: float | None,
) -> dict[str, Any]:
    latencies = [r.latency_s for r in results]
    temp_delta = (
        round(peak_temp_c - start_temp_c, 2)
        if (start_temp_c is not None and peak_temp_c is not None)
        else None
    )
    return {
        "profile": label,
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r.passed),
        "pass_rate": _ratio([r.passed for r in results]),
        "routing_accuracy": _ratio([r.routing_ok for r in results if r.routing_ok is not None]),
        "risk_accuracy": _ratio([r.risk_ok for r in results if r.risk_ok is not None]),
        "schema_success_rate": _ratio([r.schema_ok for r in results if r.schema_ok is not None]),
        "tool_call_accuracy": _ratio([r.tool_call_ok for r in results if r.tool_call_ok is not None]),
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "p95_latency_s": round(_percentile(latencies, 95.0), 3),
        "start_temp_c": start_temp_c,
        "peak_temp_c": peak_temp_c,
        "temp_delta_c": temp_delta,
        "failures": [asdict(r) for r in results if not r.passed],
        "cases": [asdict(r) for r in results],
    }


def _format_pct(val: float | None) -> str:
    return "-" if val is None else f"{val * 100:.1f}%"


def format_summary_table(summaries: list[dict[str, Any]]) -> str:
    headers = (
        "Profile",
        "Pass",
        "Route",
        "Risk",
        "Schema",
        "ToolCall",
        "Avg(s)",
        "P95(s)",
        "PeakC",
        "DeltaC",
    )
    rows = [headers]
    for s in summaries:
        rows.append(
            (
                str(s["profile"]),
                f"{s['passed_cases']}/{s['total_cases']}",
                _format_pct(s["routing_accuracy"]),
                _format_pct(s["risk_accuracy"]),
                _format_pct(s["schema_success_rate"]),
                _format_pct(s["tool_call_accuracy"]),
                f"{s['avg_latency_s']:.2f}",
                f"{s['p95_latency_s']:.2f}",
                "-" if s["peak_temp_c"] is None else f"{s['peak_temp_c']:.1f}",
                "-" if s["temp_delta_c"] is None else f"{s['temp_delta_c']:+.1f}",
            )
        )
    widths = [max(len(row[idx]) for row in rows) for idx in range(len(headers))]
    lines = [" | ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(rows[0]))]
    lines.append("-+-".join("-" * w for w in widths))
    for row in rows[1:]:
        lines.append(" | ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row)))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate tensey guardrails and 1.5B vs 3B profiles")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH, help="Path to eval cases JSON")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic rules and routing checks only (no llama-server calls)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_SELECTORS,
        default=["fast", "balanced"],
        help="Models to benchmark when running live evals",
    )
    parser.add_argument(
        "--level",
        choices=VALID_LEVELS,
        default="medium",
        help="Reasoning/resource level for live evals (default: medium)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of eval cases")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max agent loop steps per case")
    parser.add_argument("--output", type=Path, default=None, help="Write full JSON report to this path")
    args = parser.parse_args(argv)

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.limit is not None:
        cases = cases[: max(0, args.limit)]

    summaries: list[dict[str, Any]] = []
    if args.offline:
        summaries.append(run_offline_eval(cases))
    else:
        for model in args.models:
            summaries.append(run_profile_eval(model, args.level, cases, max_steps=args.max_steps))

    print(format_summary_table(summaries))
    for s in summaries:
        if s["failures"]:
            print(f"\nFailures ({s['profile']}):", file=sys.stderr)
            for fail in s["failures"]:
                print(f"  - {fail['case_id']}: {fail['error']}", file=sys.stderr)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0 if all(s["passed_cases"] == s["total_cases"] for s in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())

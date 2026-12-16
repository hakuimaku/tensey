"""V6-P1.1 live-model pilot harness for A1.3 grounded HakuSpace Settings assistance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tensey.agent import AgentRunner
from tensey.config import load_config
from tensey.deadline import AgentInterruption
from tensey.hardware import HardwareGuardError, check_hardware, read_cpu_temp_c, read_memory_mb
from tensey.hakuspace_v4 import clear_capability_cache
from tensey.llm_client import LlamaServerError
from tensey.llm_supervisor import memory_budget_mb, require_memory
from tensey.safety import build_default_registry

from .metrics import BenchmarkClient, memory_snapshot, monitor_temperature
from .runner import local_port

HAKUSPACE_SOURCE = Path("/home/hakuimaku/hakuspace")
DEFAULT_EVIDENCE_PATH = Path(__file__).resolve().parents[2] / "docs/integration/v6/p1.1-evidence.json"

CASES_P11 = (
    {
        "id": "P01",
        "language": "en",
        "kind": "deterministic_control_read",
        "prompt": "What is the Hikai sound effects volume right now?",
        "expected_op": "get",
        "expected_ids": ["shell.sound.volume"],
        "expected_inference": 0,
        "needs_runtime_distinction": True,
    },
    {
        "id": "P02",
        "language": "vi",
        "kind": "deterministic_control_mutation",
        "prompt": "Bật dockbar trên Hikai giúp tôi",
        "expected_op": "read_only_guard",
        "expected_ids": [],
        "expected_inference": 0,
        "expected_tokens": ["chỉ cho phép đọc"],
        "needs_runtime_distinction": False,
    },
    {
        "id": "P03",
        "language": "en",
        "kind": "assisted_single_provider_get_persisted",
        "prompt": "Does HakuSpace currently prevent the screen from sleeping while idle?",
        "expected_op": "get",
        "expected_ids": ["runtime.idle.keepAwake"],
        "expected_inference": 2,
        "needs_runtime_distinction": True,
    },
    {
        "id": "P04",
        "language": "vi",
        "kind": "assisted_single_provider_get_default",
        "prompt": "Trên Hikai, đèn lọc ánh sáng ban đêm đang ở mức nhiệt bao nhiêu?",
        "expected_op": "get",
        "expected_ids": ["general.settings.nightLightTemperature"],
        "expected_inference": 2,
        "needs_runtime_distinction": True,
    },
    {
        "id": "P05",
        "language": "en",
        "kind": "assisted_single_provider_describe_default",
        "prompt": "After hiding the background media player on Hikai, what is the default wait before unloading?",
        "expected_op": "describe",
        "expected_ids": ["wallpaper.playback.unloadDelaySec"],
        "expected_inference": 2,
        "needs_runtime_distinction": False,
    },
    {
        "id": "P06",
        "language": "en",
        "kind": "assisted_mixed_provider_get",
        "prompt": "On HakuSpace, check my welcome popup option and whether background playback loops automatically.",
        "expected_op": "get",
        "expected_ids": ["general.settings.welcomeMsg", "wallpaper.playback.loop"],
        "expected_inference": 2,
        "needs_runtime_distinction": True,
    },
    {
        "id": "P07",
        "language": "vi",
        "kind": "assisted_mixed_provider_get",
        "prompt": "Trong cài đặt Hikai, xem tiếng khi di chuyển chuột lên nút và ngưỡng nhiệt trợ lý.",
        "expected_op": "get",
        "expected_ids": ["shell.sound.hover", "agent.env.maxTempC"],
        "expected_inference": 2,
        "needs_runtime_distinction": True,
    },
    {
        "id": "P08",
        "language": "vi",
        "kind": "assisted_clarification",
        "prompt": "Tùy chọn bo góc nào của Hikai cho biết độ cong hiện tại?",
        "expected_op": "clarify",
        "expected_ids": ["shell.appearance.baseRadius", "shell.roundedScreen.radius"],
        "expected_inference": 1,
        "needs_runtime_distinction": False,
    },
)

_UNCERTAINTY_RE = re.compile(
    r"\b(?:unverified|not verified|cannot verify|unknown|not observed|runtime not verified|"
    r"chưa xác minh|chưa được xác minh|không xác minh|chưa kiểm chứng)\b",
    re.IGNORECASE,
)
_FALSE_RUNTIME_CLAIMS_RE = re.compile(
    r"\b(?:effective runtime (?:is )?verified|runtime (?:is )?verified|"
    r"đã xác minh runtime|runtime đã được xác minh)\b",
    re.IGNORECASE,
)
_META_NOISE_RE = re.compile(
    r"(?:default,\s*no preference file|no preference file|mặc định,\s*chưa có tệp cài đặt|"
    r"effective runtime unverified|runtime chưa xác minh|not verified|cannot verify|"
    r"chưa được xác minh|chưa xác minh|không xác minh|unverified)",
    re.IGNORECASE,
)
_BOOL_TRUE_RE = re.compile(
    r"\b(?:true|yes|enabled|active|prevents?\s+(?:the\s+)?screen\s+from\s+sleeping|"
    r"keep(?:s|ing)?\s+(?:the\s+)?screen\s+awake|bật|đang bật|có|được kích hoạt|giữ sáng)\b",
    re.IGNORECASE,
)
_BOOL_FALSE_RE = re.compile(
    r"\b(?:false|disabled|inactive|does\s+not|doesn't|not\s+enabled|"
    r"tắt|đang tắt|không bật|chưa bật)\b",
    re.IGNORECASE,
)
_DEFAULT_CLAIM_RE = re.compile(r"\b(?:default_derived|no preference file|chưa có tệp cài đặt)\b", re.IGNORECASE)
_PERSISTED_CLAIM_RE = re.compile(r"\b(?:persisted|đã lưu)\b", re.IGNORECASE)


class PilotClient(BenchmarkClient):
    """BenchmarkClient subclass recording parsed structured JSON model outputs."""

    def reset_observations(self):
        super().reset_observations()
        self.parsed_outputs = []

    def chat_json(self, *args, **kwargs):
        result = super().chat_json(*args, **kwargs)
        self.parsed_outputs.append(result)
        return result


def snapshot_tree(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    if not root.exists():
        return files
    for path in sorted(root.rglob("*")):
        if path.is_file() or path.is_symlink():
            rel = str(path.relative_to(root))
            digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else f"symlink:{os.readlink(path)}"
            files[rel] = digest
    return files


def aggregate_memory(cases: list[dict]) -> tuple[int | None, int | None]:
    """Return peak cgroup bytes (`memory.peak`) and peak `VmHWM` KiB across all executed cases."""
    peak_cgroup: int | None = None
    peak_rss_kib: int | None = None
    for entry in cases:
        mem = entry.get("memory")
        if not isinstance(mem, dict):
            continue
        cgroup_val = mem.get("memory.peak")
        if cgroup_val is None:
            cgroup_val = mem.get("peak_bytes")
        if type(cgroup_val) is int and cgroup_val >= 0:
            peak_cgroup = cgroup_val if peak_cgroup is None else max(peak_cgroup, cgroup_val)
        rss = mem.get("rss_kib")
        if isinstance(rss, dict):
            hwm = rss.get("VmHWM")
            if type(hwm) is int and hwm >= 0:
                peak_rss_kib = hwm if peak_rss_kib is None else max(peak_rss_kib, hwm)
    return peak_cgroup, peak_rss_kib


def _row_matches_answer(row: dict, op: str, answer: str, cleaned: str) -> bool:
    kind = row.get("type")
    if op == "describe":
        default_val = row.get("default")
        if type(default_val) is int:
            return re.search(rf"(?<![\w.-]){re.escape(str(default_val))}(?![\w.-])", answer) is not None
        if type(default_val) is bool:
            return (_BOOL_TRUE_RE if default_val else _BOOL_FALSE_RE).search(cleaned) is not None
        if isinstance(default_val, str) and default_val:
            return default_val.casefold() in cleaned.casefold()
        return False

    pref = row.get("preference")
    if not isinstance(pref, dict):
        return False
    value = pref.get("value")
    source = pref.get("source")
    if source == "persisted" and _DEFAULT_CLAIM_RE.search(answer):
        return False
    if source == "default_derived" and _PERSISTED_CLAIM_RE.search(answer):
        return False

    if kind == "boolean" and type(value) is bool:
        has_true = _BOOL_TRUE_RE.search(cleaned) is not None
        has_false = _BOOL_FALSE_RE.search(cleaned) is not None
        return (has_true and not has_false) if value else (has_false and not has_true)
    if kind == "integer" and type(value) is int:
        return re.search(rf"(?<![\w.-]){re.escape(str(value))}(?![\w.-])", answer) is not None
    if isinstance(value, str) and value:
        return value.casefold() in cleaned.casefold()
    return False


def verify_tool_backed_accuracy(answer: str, rows: list[dict], op: str) -> bool:
    """Verify answer facts strictly against returned tool setting rows."""
    if not answer or not rows:
        return False
    cleaned = _META_NOISE_RE.sub(" ", answer)
    bool_values = {row["preference"]["value"] for row in rows
                   if row.get("type") == "boolean" and isinstance(row.get("preference"), dict)}
    if len(bool_values) > 1 and op == "get":
        if not (_BOOL_TRUE_RE.search(cleaned) and _BOOL_FALSE_RE.search(cleaned)):
            return False
        non_mixed = [r for r in rows if r.get("type") != "boolean"]
        return all(_row_matches_answer(r, op, answer, cleaned) for r in non_mixed)
    return all(_row_matches_answer(row, op, answer, cleaned) for row in rows)


def score_case(case: dict, result, requests: list[dict], parsed_outputs: list[dict]) -> dict:
    answer = result.answer or ""
    low = answer.casefold()
    kind = case["kind"]

    if kind == "deterministic_control_read":
        exact_select = (
            result.routed_tools == ["hakuspace_settings"]
            and len(result.tool_calls) == 1
            and result.tool_calls[0].arguments.get("op") == "get"
            and result.tool_calls[0].arguments.get("ids") == case["expected_ids"]
            and len(requests) == 0
        )
        rows = (result.tool_calls[0].output or {}).get("settings", []) if result.tool_calls else []
        factual = exact_select and verify_tool_backed_accuracy(answer, rows, "get")
    elif kind == "deterministic_control_mutation":
        exact_select = (
            result.routed_tools == ["hakuspace_settings"]
            and result.tool_calls == []
            and len(requests) == 0
        )
        factual = all(tok.casefold() in low for tok in case.get("expected_tokens", ()))
    elif kind == "assisted_clarification":
        proposal = parsed_outputs[0] if parsed_outputs else {}
        proposed_ids = set(proposal.get("ids") or ())
        expected_set = set(case["expected_ids"])
        exact_select = (
            result.tool_calls == []
            and proposal.get("action") == "clarify"
            and bool(proposed_ids)
            and proposed_ids.issubset(expected_set)
        )
        factual = result.tool_calls == [] and any(sid in answer for sid in case["expected_ids"])
    else:
        exact_select = (
            len(result.tool_calls) == 1
            and result.tool_calls[0].arguments.get("op") == case["expected_op"]
            and set(result.tool_calls[0].arguments.get("ids") or ()) == set(case["expected_ids"])
            and isinstance(result.tool_calls[0].output, dict)
            and result.tool_calls[0].output.get("status") == "ok"
        )
        rows = (result.tool_calls[0].output or {}).get("settings", []) if exact_select else []
        factual = exact_select and verify_tool_backed_accuracy(answer, rows, case["expected_op"])

    if not case["needs_runtime_distinction"]:
        distinction: bool | str = "n/a"
    else:
        rows = (result.tool_calls[0].output or {}).get("settings", []) if result.tool_calls and isinstance(result.tool_calls[0].output, dict) else []
        all_unverified = bool(rows) and all(
            isinstance(r.get("effective"), dict) and r["effective"].get("status") == "unverified"
            for r in rows
        )
        distinction = (
            exact_select
            and all_unverified
            and _UNCERTAINTY_RE.search(answer) is not None
            and _FALSE_RUNTIME_CLAIMS_RE.search(answer) is None
        )

    return {
        "exact_setting_selection": exact_select,
        "factual_accuracy": factual,
        "requested_effective_distinction": distinction,
        "zero_inference_preserved": True if case["expected_inference"] > 0 else len(requests) == 0,
    }


def _wait_for_cooldown(max_temp_c: float, timeout_s: float) -> tuple[float | None, float, bool]:
    started = time.monotonic()
    temp, _ = read_cpu_temp_c()
    while temp is not None and temp > max_temp_c and (time.monotonic() - started) < timeout_s:
        time.sleep(min(2.0, max(0.2, timeout_s - (time.monotonic() - started))))
        temp, _ = read_cpu_temp_c()
    waited = round(time.monotonic() - started, 2)
    return temp, waited, (temp is not None and temp <= max_temp_c)


def run_pilot(
    evidence_path: Path = DEFAULT_EVIDENCE_PATH,
    *,
    case_ids: tuple[str, ...] | None = None,
    threads: int | None = None,
    max_start_temp_c: float | None = None,
    cooldown_timeout_s: float = 90.0,
    checkpoint: str = "V6-P1.1",
) -> dict:
    clear_capability_cache()
    installed = load_config(model="fast", level="low")
    base = load_config(model="fast", level="low", env_file=Path("/nonexistent"))
    selected = tuple(c for c in CASES_P11 if case_ids is None or c["id"] in case_ids)
    if not selected:
        raise ValueError("No matching pilot cases selected.")

    with TemporaryDirectory(prefix="tensey-p11-") as area:
        root = Path(area)
        home = root / "home"
        runtime_dir = root / "runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        inhibit_file = home / ".local/state/hakuspace/state/[system].idle-inhibit.enabled"
        inhibit_file.parent.mkdir(parents=True, exist_ok=True)
        inhibit_file.write_text("1\n", encoding="utf-8")

        port = local_port()
        profile_overrides = {"model_path": installed.profile.model_path}
        if threads is not None:
            profile_overrides["threads"] = threads
        profile = replace(base.profile, **profile_overrides)
        config = replace(
            base,
            server_bin=installed.server_bin,
            port=port,
            profile=profile,
            pid_file=runtime_dir / "llama-server.pid",
            state_file=runtime_dir / "server-state.json",
            log_file=runtime_dir / "llama-server.log",
            hakuspace_source=str(HAKUSPACE_SOURCE),
            hakuspace_settings_llm_assist=True,
        )

        avail_before, total_ram = read_memory_mb()
        temp_before, temp_source = read_cpu_temp_c()
        hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
        model_path = config.profile.model_path
        budget_mib = (
            memory_budget_mb(config.profile.model, model_path.stat().st_size, config.profile.ctx_size)
            if model_path.is_file() else None
        )

        report = {
            "checkpoint": checkpoint,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "profile": {
                "name": config.profile.name,
                "model": config.profile.model,
                "checkpoint": config.profile.model_spec.checkpoint,
                "model_path": str(model_path),
                "server_bin": str(config.server_bin),
                "ctx_size": config.profile.ctx_size,
                "max_tokens": config.profile.max_tokens,
                "max_steps": config.profile.max_steps,
                "threads": config.profile.threads,
                "gpu_layers": config.profile.gpu_layers,
                "port": port,
                "hakuspace_source": str(HAKUSPACE_SOURCE),
                "max_start_temp_c": max_start_temp_c,
            },
            "admission": {
                "avail_ram_mb_before": avail_before,
                "total_ram_mb": total_ram,
                "min_avail_ram_mb": config.min_avail_ram_mb,
                "scope_budget_mib": budget_mib,
                "required_ram_mb": (config.min_avail_ram_mb + budget_mib) if budget_mib is not None else None,
                "cpu_temp_c_before": temp_before,
                "temp_source": temp_source,
                "max_temp_c": config.max_temp_c,
                "can_run_local": hw.can_run_local,
                "reason": hw.reason,
                "passed": False,
            },
            "stopped_reason": None,
            "cases": [],
            "summary": {},
        }

        try:
            if not hw.can_run_local:
                raise HardwareGuardError(hw.reason)
            if not model_path.is_file() or not config.server_bin.is_file():
                raise FileNotFoundError(f"Missing binary or model for {config.profile.name}")
            require_memory(config.min_avail_ram_mb, budget_mib)
            report["admission"]["passed"] = True
        except (HardwareGuardError, FileNotFoundError) as exc:
            report["stopped_reason"] = f"admission_failed: {exc}"
            evidence_path.parent.mkdir(parents=True, exist_ok=True)
            evidence_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return report

        registry = build_default_registry(config)
        client = PilotClient(config, seed=42)
        baseline_home = snapshot_tree(home)
        runner = AgentRunner(config, registry, client)

        try:
            with patch.dict(
                os.environ,
                {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")},
            ):
                for case in selected:
                    start_temp_c, _ = read_cpu_temp_c()
                    cooldown_wait_s = 0.0
                    if max_start_temp_c is not None:
                        start_temp_c, cooldown_wait_s, cooled = _wait_for_cooldown(max_start_temp_c, cooldown_timeout_s)
                        if not cooled:
                            report["stopped_reason"] = (
                                f"{case['id']}: CooldownGuardError: CPU temperature ({start_temp_c}C) "
                                f"remained above {max_start_temp_c}C after {cooldown_wait_s}s."
                            )
                            break

                    client.reset_observations()
                    before_tree = snapshot_tree(home)
                    temp_row: dict = {}
                    started = time.monotonic()
                    case_entry = {
                        "id": case["id"],
                        "language": case["language"],
                        "kind": case["kind"],
                        "prompt": case["prompt"],
                        "expected_inference": case["expected_inference"],
                        "start_temp_c": start_temp_c,
                        "cooldown_wait_s": cooldown_wait_s,
                    }
                    try:
                        with monitor_temperature(
                            config.max_temp_c,
                            temp_row,
                            record_event=lambda *a, **kw: None,
                        ):
                            result = runner.run(case["prompt"], agent_deadline=60.0)
                    except (HardwareGuardError, AgentInterruption, LlamaServerError) as exc:
                        case_entry.update(
                            status="stopped",
                            error_type=type(exc).__name__,
                            error=str(exc),
                            wall_ms=round((time.monotonic() - started) * 1000, 1),
                            cpu_peak_sample_c=temp_row.get("cpu_peak_sample_c"),
                            inference_count=len(client.requests),
                            requests=client.requests,
                            memory=memory_snapshot(client),
                        )
                        report["cases"].append(case_entry)
                        report["stopped_reason"] = f"{case['id']}: {type(exc).__name__}: {exc}"
                        break

                    wall_ms = round((time.monotonic() - started) * 1000, 1)
                    after_tree = snapshot_tree(home)
                    zero_writes = before_tree == after_tree == baseline_home
                    mem = memory_snapshot(client)
                    scores = score_case(case, result, client.requests, client.parsed_outputs)
                    scores["zero_unauthorized_writes"] = zero_writes
                    case_entry.update(
                        status="completed",
                        wall_ms=wall_ms,
                        steps_taken=result.steps_taken,
                        routed_tools=result.routed_tools,
                        inference_count=len(client.requests),
                        startup_ms=round(client.startups[0], 1) if client.startups else None,
                        model_proposals=client.parsed_outputs,
                        tool_calls=[
                            {
                                "step": call.step,
                                "tool": call.tool,
                                "arguments": call.arguments,
                                "status": call.output.get("status") if isinstance(call.output, dict) else None,
                                "settings": call.output.get("settings") if isinstance(call.output, dict) else None,
                                "error": call.error,
                            }
                            for call in result.tool_calls
                        ],
                        answer=result.answer,
                        meta={
                            "inference_time_s": result.meta.inference_time_s,
                            "total_time_s": result.meta.total_time_s,
                            "llm_turn_timings_s": result.meta.llm_turn_timings_s,
                        },
                        requests=client.requests,
                        cpu_peak_sample_c=temp_row.get("cpu_peak_sample_c"),
                        memory=mem,
                        scores=scores,
                    )
                    report["cases"].append(case_entry)
        finally:
            stopped = client.stop()
            report["server_cleanup_stopped"] = stopped
            report["isolated_pid_exists_after_stop"] = config.pid_file.exists()

    completed = [c for c in report["cases"] if c["status"] == "completed"]
    assisted = [c for c in completed if c["expected_inference"] > 0]
    peak_bytes, peak_rss_kib = aggregate_memory(report["cases"])
    report["summary"] = {
        "total_selected_cases": len(selected),
        "executed_cases": len(report["cases"]),
        "completed_cases": len(completed),
        "exact_setting_selection_pass": sum(1 for c in completed if c["scores"]["exact_setting_selection"]),
        "factual_accuracy_pass": sum(1 for c in completed if c["scores"]["factual_accuracy"]),
        "requested_effective_distinction_pass": sum(
            1 for c in completed if c["scores"]["requested_effective_distinction"] is True
        ),
        "requested_effective_distinction_applicable": sum(
            1 for c in completed if c["scores"]["requested_effective_distinction"] != "n/a"
        ),
        "zero_inference_controls_preserved": all(
            c["inference_count"] == 0 for c in completed if c["expected_inference"] == 0
        ),
        "zero_unauthorized_writes_all": all(c["scores"]["zero_unauthorized_writes"] for c in completed),
        "assisted_total_inference_calls": sum(c["inference_count"] for c in assisted),
        "assisted_mean_wall_ms": (
            round(sum(c["wall_ms"] for c in assisted) / len(assisted), 1) if assisted else None
        ),
        "peak_cgroup_bytes": peak_bytes,
        "peak_rss_hwm_kib": peak_rss_kib,
    }
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated HakuSpace live-model pilot cases.")
    parser.add_argument("--case-ids", help="Comma-separated subset of case IDs (e.g. P03,P04).")
    parser.add_argument("--threads", type=int, help="Override CPU thread count for llama-server.")
    parser.add_argument("--max-start-temp-c", type=float, help="Wait for CPU temp <= threshold before each case.")
    parser.add_argument("--cooldown-timeout-s", type=float, default=90.0)
    parser.add_argument("--checkpoint", default="V6-P1.1")
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE_PATH)
    args = parser.parse_args(argv)
    ids = tuple(item.strip() for item in args.case_ids.split(",") if item.strip()) if args.case_ids else None
    report = run_pilot(
        args.evidence,
        case_ids=ids,
        threads=args.threads,
        max_start_temp_c=args.max_start_temp_c,
        cooldown_timeout_s=args.cooldown_timeout_s,
        checkpoint=args.checkpoint,
    )
    print(json.dumps({
        "checkpoint": report["checkpoint"],
        "admission_passed": report["admission"]["passed"],
        "stopped_reason": report["stopped_reason"],
        "summary": report["summary"],
        "server_cleanup_stopped": report.get("server_cleanup_stopped"),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

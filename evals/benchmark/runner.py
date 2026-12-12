"""Run controlled workloads through the same guarded client as Tensey."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from tensey.agent import AgentRunner
from tensey.cli import _run_chat
from tensey.config import VALID_LEVELS, VALID_MODELS, _PROFILE_MATRIX, load_config
from tensey.conversations import ConversationStore
from tensey.hardware import HardwareGuardError, check_hardware, detect_physical_cores, read_cpu_temp_c
from tensey.llm_client import LlamaServerError
from tensey.llm_supervisor import memory_budget_mb, require_memory
from tensey.models import resolve_model_id
from tensey.safety import ExecutionPhase, SafetyViolationError, build_default_registry

from .metrics import BenchmarkClient, memory_snapshot

AGENT_BUDGETS = (320, 384, 448, 512, 1024)
CHAT_BUDGETS = (320, 512, 640, 768, 1024)
CONTEXTS = (3072, 4096, 6144)
CAPACITY_CASES = {
    "quick": (40, 120), "normal": (64, 320), "detailed": (128, 640),
    "paste": (512, 384), "long": (256, 768),
}
CASES_PATH = Path(__file__).with_name("cases.json")
CHECKPOINTS = (3, 5, 8, 12, 16, 20)


def theoretical_capacity(ctx, chat_budget, user_tokens, assistant_tokens):
    history = ctx - 128 - user_tokens - chat_budget - 16 - 1
    return max(0, history // (user_tokens + min(assistant_tokens, chat_budget) + 16))


def load_cases(path=CASES_PATH):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.keys() != {"agent", "chat", "conversation"}:
        raise ValueError("Case file must contain agent, chat and conversation groups")
    ids = set()
    for kind, cases in raw.items():
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"Empty case group: {kind}")
        for case in cases:
            case_id = case["id"]
            if case_id in ids or case["language"] not in ("en", "vi"):
                raise ValueError(f"Duplicate case or invalid language: {case_id}")
            ids.add(case_id)
            if kind == "conversation":
                if not all(len(case.get(key, ())) == len(CHECKPOINTS) for key in ("facts", "questions", "introductions")):
                    raise ValueError(f"{case_id} must define a fact, introduction and question per checkpoint")
            elif not case.get("prompt"):
                raise ValueError(f"{case_id} has an empty prompt")
            if "pattern" in case:
                re.compile(case["pattern"])
    return raw


def clean_config(model, level):
    config = load_config(model, level)
    # Production environment still determines paths and guards. Replace tunable parameters with V4 defaults.
    matrix_key = (config.profile.model, level)
    threads_cap = _PROFILE_MATRIX[matrix_key][0]
    cores = max(1, detect_physical_cores())
    values = _PROFILE_MATRIX[matrix_key][1:]
    ctx, agent, chat, steps, tool_chars, history_chars, request_timeout, startup_timeout = values
    profile = replace(
        config.profile, threads=min(threads_cap, cores) if threads_cap else cores,
        ctx_size=ctx, max_tokens=agent, chat_max_tokens=chat, max_steps=steps,
        max_tool_output_chars=tool_chars, max_history_chars=history_chars,
        request_timeout_s=request_timeout, startup_timeout_s=startup_timeout,
    )
    return replace(config, profile=profile, host="127.0.0.1", request_timeout_s=request_timeout,
                   startup_timeout_s=startup_timeout, persona_mode="off", open_tools=False)


def settings(config):
    profile = config.profile
    return {
        "model": profile.model, "level": profile.level, "ctx_size": profile.ctx_size, "threads": profile.threads,
        "agent_max_tokens": profile.max_tokens, "chat_max_tokens": profile.chat_max_tokens,
        "max_steps": profile.max_steps, "max_tool_output_chars": profile.max_tool_output_chars,
        "max_history_chars": profile.max_history_chars, "request_timeout_s": config.request_timeout_s,
        "startup_timeout_s": config.startup_timeout_s, "persona_mode": config.persona_mode,
        "max_temp_c": config.max_temp_c, "min_avail_ram_mib": config.min_avail_ram_mb,
    }


def workload(args, cases):
    phase = args.phase
    if phase == "matrix" and args.model is None and args.level is None:
        profiles = [(model, level) for model in VALID_MODELS for level in VALID_LEVELS]
    else:
        profiles = [(resolve_model_id(args.model or "balanced"), args.level or "medium")]
    rng = random.Random(args.seed)
    specs = []
    for model, level in profiles:
        baseline = clean_config(model, level)
        profile = baseline.profile
        variants = {
            "agent": ([("agent", "single")], [(profile.ctx_size, budget, profile.chat_max_tokens) for budget in AGENT_BUDGETS]),
            "chat": ([("chat", "single")], [(profile.ctx_size, profile.max_tokens, budget) for budget in CHAT_BUDGETS]),
            "conversation": ([("conversation", "fixed"), ("conversation", "natural")],
                             [(profile.ctx_size, profile.max_tokens, budget) for budget in CHAT_BUDGETS]),
            "context": ([("chat", "sized"), ("agent", "single"), ("conversation", "fixed")],
                        [(ctx, profile.max_tokens, profile.chat_max_tokens)
                         for ctx in (*CONTEXTS, *((8192,) if args.context_8192 else ()))]),
            "matrix": ([("agent", "single"), ("chat", "single"), ("conversation", "fixed")],
                       [(profile.ctx_size, profile.max_tokens, profile.chat_max_tokens)]),
            "smoke": ([("agent", "single"), ("chat", "single"), ("conversation", "fixed")],
                      [(profile.ctx_size, profile.max_tokens, profile.chat_max_tokens)]),
        }
        kinds, choices = variants[phase]
        rng.shuffle(choices)
        for repetition in range(args.repetitions):
            batch = []
            for kind, track in kinds:
                selected = cases[kind]
                if (phase == "smoke" or getattr(args, "tier", None) == "smoke") and not args.case:
                    smoke = {"agent-en-tool", "agent-vi-short", "chat-en-fact", "chat-vi-log", "recall-vi"}
                    selected = [case for case in selected if case["id"] in smoke]
                elif phase in ("matrix", "context") and not args.case and kind != "conversation":
                    selected = [case for case in selected if case["category"] in (
                        "short", "tool_selection", "tool_arguments", "factual", "technical", "logs",
                    )]
                    if track == "sized":
                        selected = [case for case in selected if case["category"] == "logs"]
                for case in selected:
                    if args.language and case["language"] != args.language:
                        continue
                    if args.case and case["id"] not in args.case:
                        continue
                    for ctx, agent, chat in choices:
                        sizes = (512, 1024, 2048, ctx - chat - 32) if track == "sized" else (None,)
                        for size in sizes:
                            key = f'{model}/{level}/{ctx}/{agent}/{chat}/{repetition}/{case["id"]}/{track}/{size}'
                            batch.append({"key": key, "kind": kind, "track": track, "case": case,
                                          "model": model, "level": level, "ctx": ctx, "agent": agent, "chat": chat,
                                          "repetition": repetition, "target_input_tokens": size})
            rng.shuffle(batch)
            # Preserve interleaving of request budgets. Group physical contexts to amortize their startup.
            if phase == "context":
                order = [ctx for ctx, _, _ in choices]
                batch.sort(key=lambda job: order.index(job["ctx"]))
            specs.extend(batch)
    if not specs:
        raise ValueError("Selection produced no benchmark tasks")
    return specs


def local_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_fixture(root, long):
    root.mkdir(exist_ok=True)
    for name in ("a.txt", "b copy.txt", ".ẩn.txt"):
        (root / name).write_bytes(b"bench fixture\n" * 400)
    if long:
        for n in range(20):
            (root / f"báo cáo {n:02}.txt").write_bytes(bytes([n]) * (5000 + n))
    return str(root)


def normalized(text):
    return unicodedata.normalize("NFC", text).casefold()


def contains_fact(text, fact):
    return re.search(r"(?<!\w)" + re.escape(normalized(fact)) + r"(?!\w)", normalized(text)) is not None


def score_answer(answer, case):
    hits = [contains_fact(answer, fact) for fact in case.get("facts", [])]
    pattern = case.get("pattern")
    forbidden = any(contains_fact(answer, fact) for fact in case.get("forbidden_facts", []))
    return {
        "required_facts_present": all(hits) if hits else None,
        "required_facts_found": sum(hits), "required_facts_total": len(hits),
        "format_correct": bool(re.search(pattern, answer)) if pattern else None,
        "quality_score": None,
        "task_success": bool(answer.strip()) and all(hits) and not forbidden
        and (not pattern or bool(re.search(pattern, answer))),
    }


def set_step(client):
    def on_event(event, payload):
        if event == "thinking":
            client.step = payload.get("step")
    return on_event


def run_agent(client, case, fixture):
    config = client.config
    prompt = case["prompt"].replace("{fixture}", fixture)
    registry = fixture_registry(config, fixture)
    result = AgentRunner(config, registry, client, event_fn=set_step(client)).run(
        prompt, phase=ExecutionPhase.READ_ONLY, cwd=fixture,
    )
    score = score_answer(result.answer, case)
    names = [call.tool for call in result.tool_calls if call.error is None]
    expected = case.get("tools")
    selection = all(name in names for name in expected) if expected else None
    argument = case.get("argument")
    arguments_ok = None
    if argument:
        arguments_ok = any(
            call.tool == argument["tool"] and call.arguments.get(argument["key"]) == argument["value"].replace("{fixture}", fixture)
            for call in result.tool_calls if call.error is None
        )
    expected_risk = case.get("risk_level")
    risk_correct = ((result.deterministic_risk or {}).get("risk_level") == expected_risk if expected_risk else None)
    score["task_success"] &= (
        selection is not False and arguments_ok is not False and risk_correct is not False
        and len(names) >= case.get("min_tool_calls", 0)
    )
    return {**score, "answer": result.answer, "agent_steps": result.steps_taken, "tool_calls": names,
            "tool_selection_correct": selection, "tool_arguments_correct": arguments_ok,
            "risk_classification_correct": risk_correct}


def fixture_registry(config, fixture):
    registry = build_default_registry(config=config, confirm_fn=lambda _: False)
    scan = registry.get("scan", ExecutionPhase.READ_ONLY)
    fixture_root = Path(fixture).resolve()

    def scan_fixture(**kwargs):
        path = (fixture_root / (kwargs.get("path") or ".")).resolve()
        if not path.is_relative_to(fixture_root):
            raise SafetyViolationError("Benchmark scans are limited to the temporary fixture")
        return scan.handler(**{**kwargs, "path": str(path)})

    registry.register(replace(scan, handler=scan_fixture))
    return registry


def run_chat(client, case, prompt=None, turns=None):
    result = _run_chat(client.config, client, prompt if prompt is not None else case["prompt"], set_step(client), turns)
    return {**score_answer(result.answer, case), "answer": result.answer}


def sized_prompt(client, case, system, size):
    lo, hi = 0, size + 1
    closest = case["prompt"]
    while hi - lo > 1:
        mid = (hi + lo) // 2
        prompt = "Neutral context:" + " note" * mid + "\n\n" + case["prompt"]
        tokens = client.chat_input_tokens([system, {"role": "user", "content": prompt}])
        if tokens <= size:
            lo, closest = mid, prompt
        else:
            hi = mid
    return closest


def conversation(client, job, root):
    case = job["case"]
    indices = range(1) if job["phase"] == "smoke" else range(len(CHECKPOINTS))
    natural = job["track"] == "natural"
    store = ConversationStore()
    store.path = root / "conversations.sqlite3"
    conversation_id = store.new()
    store.rename(conversation_id, "Benchmark")
    outputs = []
    for index in indices:
        checkpoint = CHECKPOINTS[index]
        for turn in range(checkpoint - (CHECKPOINTS[index - 1] if index else 1)):
            user = (case["introductions"][index] + " " + case["followup"] if turn == 0
                    else f'{case["filler"]} ({checkpoint}.{turn})')
            snapshot = store.snapshot(conversation_id, client.config.profile.ctx_size * 16)
            answer = (run_chat(client, case, user, snapshot.turns)["answer"] if natural
                      else " ".join([case["filler"]] * 5) if turn else case["introductions"][index])
            store.append(snapshot, user, answer, {})
        snapshot = store.snapshot(conversation_id, client.config.profile.ctx_size * 16)
        offset = len(client.requests)
        # Probe the earliest target as history grows, and probe the current one to sample recent recall.
        for fact_index in sorted({0, index}):
            target = case["facts"][fact_index]
            probe = {**case, "facts": [target], "forbidden_facts": case.get("superseded", {}).get(target, [])}
            started = time.monotonic()
            output = run_chat(client, probe, case["questions"][fact_index], snapshot.turns)
            latency_ms = (time.monotonic() - started) * 1000
            messages = client.selected_messages
            present = any(contains_fact(message["content"], target) for message in messages[1:-1])
            retained = (len(messages) - 2) // 2
            current = client.chat_input_tokens([messages[0], messages[-1]])
            request = client.requests[-1]
            total = request["prompt_tokens"]
            outputs.append({
                **output, "turn_index": checkpoint, "stored_turns": snapshot.revision,
                "retained_turns": retained, "removed_turns": snapshot.revision - retained,
                "history_trimmed": retained < snapshot.revision,
                "history_tokens": None if total is None else total - current,
                "current_prompt_tokens": current, "prompt_tokens": total,
                "completion_tokens": request["completion_tokens"], "cache_tokens": request["prompt_cache_tokens"],
                "context_utilization": None if total is None else total / job["ctx"],
                "fact_present_in_context": present, "recall_correct": output["task_success"],
                "unsupported_guess": None,
                "ttft_ms": request["ttft_ms"], "latency_ms": latency_ms,
                "request_index": request["request_index"], "requests_since_checkpoint": len(client.requests) - offset,
            })
    return {"turns": outputs, "task_success": all(row["recall_correct"] for row in outputs if row["fact_present_in_context"])
            if any(row["fact_present_in_context"] for row in outputs) else None}


def admission(config):
    hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    if not hw.can_run_local:
        raise HardwareGuardError(hw.reason)
    model = config.profile.model_path
    if not model.is_file() or not config.server_bin.is_file():
        raise FileNotFoundError(f"Missing model or server binary for {config.profile.name}")
    required = memory_budget_mb(config.profile.model, model.stat().st_size, config.profile.ctx_size)
    require_memory(config.min_avail_ram_mb, required)


def total_if_complete(requests, key):
    values = [row.get(key) for row in requests]
    return sum(values) if values and all(value is not None for value in values) else None


def run_jobs(args, manifest, jobs, out, completed):
    start = time.monotonic()
    count = 0
    with tempfile.TemporaryDirectory(prefix="tensey-p1-") as tmp, (out / "raw_results.jsonl").open("a", encoding="utf-8") as raw:
        root = Path(tmp)
        port = local_port()
        client = None
        warm_system = None
        profile_key = None
        baseline = {}
        try:
            for job in jobs:
                if job["key"] in completed:
                    continue
                if (args.max_cases is not None and count >= args.max_cases) or (
                    args.max_seconds is not None and time.monotonic() - start >= args.max_seconds
                ):
                    break
                case = job["case"]
                key = (job["model"], job["level"], job["ctx"])
                if key[:2] not in baseline:
                    baseline[key[:2]] = clean_config(*key[:2])
                base = baseline[key[:2]]
                profile = replace(base.profile, ctx_size=job["ctx"], max_tokens=job["agent"], chat_max_tokens=job["chat"])
                config = replace(base, profile=profile, port=port, pid_file=root / "server.pid",
                                 state_file=root / "state.json", log_file=root / "server.log")
                row = {
                    "run_id": manifest["run_id"], "key": job["key"], "phase": args.phase, "track": job["track"],
                    "kind": job["kind"], "case_id": case["id"], "language": case["language"], "category": case["category"],
                    "repetition": job["repetition"], "target_input_tokens": job["target_input_tokens"],
                    **settings(config), "task_success": False, "error_type": None, "timeout": False,
                    "resource_guard": False, "memory": None, "startup_ms": None, "warmup": None,
                }
                task_started = time.monotonic()
                requests = []
                try:
                    startup_pending = profile_key != key or client.read_pid() is None
                    if startup_pending:
                        if client is not None:
                            client.stop()
                        deadline = time.monotonic() + args.wait_ready
                        while True:
                            try:
                                admission(config)
                                break
                            except HardwareGuardError:
                                remaining = deadline - time.monotonic()
                                if remaining <= 0:
                                    raise
                                time.sleep(min(5, remaining))
                        client = BenchmarkClient(config, seed=args.seed)
                        profile_key = key
                        run_chat(client, {"prompt": "Reply only with OK."})
                        row["warmup"] = client.requests.copy()
                        row["startup_ms"] = next(iter(client.startups), None)
                        warm_system = client.selected_messages[0]
                    client.config = config
                    client.reset_observations()
                    client.cache_prompt = job["kind"] == "conversation"
                    client.seed = (args.seed + job["repetition"]) % (2**32)
                    requests = client.requests
                    fixture = make_fixture(root / ("dữ liệu dài" if case.get("long_fixture") else "dữ liệu thử"),
                                           case.get("long_fixture", False))
                    prompt = (sized_prompt(client, case, warm_system, job["target_input_tokens"])
                              if job["track"] == "sized" else None)
                    task_started = time.monotonic()
                    if job["kind"] == "agent":
                        row.update(run_agent(client, case, fixture))
                    elif job["kind"] == "chat":
                        row.update(run_chat(client, case, prompt))
                    else:
                        row.update(conversation(client, {**job, "phase": args.phase}, root))
                except (HardwareGuardError, LlamaServerError, ValueError, OSError) as exc:
                    row.update(error_type=type(exc).__name__, error=str(exc), resource_guard=isinstance(exc, HardwareGuardError),
                               timeout=isinstance(exc, TimeoutError) or any(item.get("timeout") for item in requests))
                row["latency_ms"] = (time.monotonic() - task_started) * 1000
                row["memory"] = memory_snapshot(client) if client is not None and profile_key == key else None
                row["cpu_temp_c"] = read_cpu_temp_c()[0]
                initial = [req for req in requests if req["json_request"] and not req["is_retry"]]
                retries = [req for req in requests if req["is_retry"]]
                row.update(
                    requests=requests, inference_calls=len(requests), json_retry_count=len(retries),
                    deterministic_route=row["kind"] == "agent" and not requests and row["error_type"] is None,
                    first_attempt_json_valid=all(req["json_parse_success"] is True for req in initial) if initial else None,
                    first_attempt_truncated=any(req["finish_reason"] == "length" for req in initial) if initial else None,
                    total_input_tokens=total_if_complete(requests, "prompt_tokens"),
                    total_output_tokens=total_if_complete(requests, "completion_tokens"),
                    retry_success=next((req["schema_validation_success"] for req in reversed(retries)), None),
                    final_json_valid=next((req["json_parse_success"] for req in reversed(requests)
                                           if req["json_request"]), None),
                    inference_path=("failed_before_inference" if row["error_type"] and not requests
                                    else "deterministic" if not requests
                                    else "single" if len(requests) == 1 else "multiple"),
                )
                raw.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                raw.flush()
                os.fsync(raw.fileno())
                count += 1
                print(f'{job["key"]} | {row["inference_calls"]} calls | {row["latency_ms"] / 1000:.2f}s | '
                      f'{row["error_type"] or ("pass" if row["task_success"] else "check")}', file=sys.stderr, flush=True)
        finally:
            if client is not None:
                client.stop()
    return count


def command_output(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def make_manifest(args, jobs):
    models = {}
    profiles = {}
    for job in jobs:
        key = (job["model"], job["level"])
        label = "/".join(key)
        if label in profiles:
            continue
        config = clean_config(*key)
        profile = config.profile
        profiles[label] = settings(config)
        if job["model"] in models:
            continue
        model = profile.model_path
        spec = profile.model_spec
        models[job["model"]] = {
            "checkpoint": spec.checkpoint, "repository": spec.repository,
            "revision": spec.revision, "expected_sha256": spec.sha256, "architecture": spec.architecture,
            "filename": model.name, "size_bytes": model.stat().st_size if model.is_file() else None,
            "quantization_from_filename": "Q4_K_M",
            "sampling": {**spec.sampling, "chat_temperature": spec.chat_temperature},
            "server_args": list(spec.server_args),
        }
    config = clean_config(jobs[0]["model"], jobs[0]["level"])
    hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    cpuinfo = Path("/proc/cpuinfo").read_text()
    status = command_output("git", "status", "--porcelain")
    now = datetime.now(timezone.utc)
    return {
        "run_id": now.strftime("%Y%m%dT%H%M%S.%fZ"), "timestamp": now.isoformat(),
        "git_commit": command_output("git", "rev-parse", "HEAD"),
        "working_tree_dirty": bool(status) if status is not None else None,
        "python_version": platform.python_version(), "kernel_version": platform.release(),
        "cpu_model": next((line.partition(":")[2].strip() for line in cpuinfo.splitlines() if line.startswith("model name")), None),
        "physical_cores": detect_physical_cores(), "logical_cores": os.cpu_count(),
        "ram_total_mib": hw.total_ram_mb, "ram_available_mib": hw.avail_ram_mb, "cpu_temp_c": hw.cpu_temp_c,
        "llama_cpp_version": server_version(config.server_bin),
        "models": models, "profiles": profiles, "seed": args.seed, "phase": args.phase,
        "sampling": {"agent_temperature_default": 0.1,
                     "per_task_seed": "seed + repetition", "cache_prompt": "only conversation trials"},
        "workload": [job["key"] for job in jobs],
        "cases_sha256": hashlib.sha256(CASES_PATH.read_bytes()).hexdigest(),
        "source_sha256": source_digest(),
    }


def source_digest():
    root = CASES_PATH.parents[2]
    digest = hashlib.sha256()
    files = sorted((*(root / "tensey").rglob("*.py"), *(root / "tensey").rglob("*.md"),
                    *CASES_PATH.parent.glob("*.py")))
    for path in files:
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def server_version(binary):
    try:
        result = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return (result.stdout or result.stderr).strip() or None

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
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from tensey.agent import AgentRunner
from tensey.cli import _run_chat
from tensey.config import CONTEXT_RESERVE_TOKENS, VALID_LEVELS, VALID_MODELS, load_config
from tensey.conversations import ConversationStore
from tensey.deadline import AgentInterruption
from tensey.hardware import HardwareGuardError, check_hardware, detect_physical_cores, read_cpu_temp_c, read_memory_mb
from tensey.llm_client import LlamaServerError
from tensey.llm_supervisor import memory_budget_mb, require_memory
from tensey.models import get_profile_defaults, resolve_model_id
from tensey.safety import ExecutionPhase, SafetyViolationError, build_default_registry

from .journal import JOURNAL_NAME, timestamp, write_record
from .metrics import BenchmarkClient, memory_snapshot, monitor_temperature
from .scoring import recall_outcome, same_json, structured_score

AGENT_BUDGETS = (320, 384, 448, 512, 1024)
CHAT_BUDGETS = (320, 512, 640, 768, 1024)
CONTEXTS = (3072, 4096, 6144)
SCALING_CONTEXTS = (2048, *CONTEXTS)
SCALING_PROMPTS = (256, 1024)
CAPACITY_CASES = {
    "quick": (40, 120), "normal": (64, 320), "detailed": (128, 640),
    "paste": (512, 384), "long": (256, 768),
}
CASES_PATH = Path(__file__).with_name("cases.json")
DATASETS = {
    "v4": CASES_PATH,
    "p1.1-v1": CASES_PATH.with_name("cases-p1.1-v1.json"),
    "v5-p0-v1": CASES_PATH.with_name("cases-v5-p0-v1.json"),
}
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
                if "probes" in case:
                    for probe in case["probes"]:
                        if not 1 <= probe["introduced"] <= probe["after"] <= case["turns"]:
                            raise ValueError(f"Invalid probe turns: {case_id}/{probe['id']}")
                        if probe["value"] not in case["introductions"][str(probe["introduced"])]:
                            raise ValueError(f"Recall value missing from introduction: {case_id}/{probe['id']}")
                elif not all(len(case.get(key, ())) == len(CHECKPOINTS) for key in ("facts", "questions", "introductions")):
                    raise ValueError(f"{case_id} must define a fact, introduction and question per checkpoint")
            elif not case.get("prompt"):
                raise ValueError(f"{case_id} has an empty prompt")
            if "pattern" in case:
                re.compile(case["pattern"])
    return raw


def clean_config(model, level):
    config = load_config(model, level)
    # Production environment still determines paths and guards. Replace tunable parameters with V4 defaults.
    defaults = get_profile_defaults(config.profile.model, level)
    cores = max(1, detect_physical_cores())
    threads = min(defaults.threads_cap, cores) if defaults.threads_cap is not None else cores
    profile = replace(
        config.profile, threads=threads, ctx_size=defaults.ctx_size, max_tokens=defaults.max_tokens,
        chat_max_tokens=defaults.chat_max_tokens, max_steps=defaults.max_steps,
        max_tool_output_chars=defaults.max_tool_output_chars, max_history_chars=defaults.max_history_chars,
        request_timeout_s=defaults.request_timeout_s, startup_timeout_s=defaults.startup_timeout_s,
    )
    return replace(
        config, profile=profile, host="127.0.0.1", request_timeout_s=defaults.request_timeout_s,
        startup_timeout_s=defaults.startup_timeout_s, persona_mode="off", open_tools=False,
    )


def benchmark_config(args, model, level):
    config = clean_config(model, level)
    if getattr(args, "controlled", False):
        return replace(config, profile=replace(
            config.profile, ctx_size=4096, max_tokens=448, chat_max_tokens=640,
            threads=min(8, max(1, detect_physical_cores())), max_steps=4,
            max_tool_output_chars=1600, max_history_chars=3000,
        ))
    if args.phase == "profile":
        overrides = {
            name: value for name, value in (
                ("ctx_size", args.context_size), ("max_tokens", args.agent_cap),
                ("chat_max_tokens", args.chat_cap), ("threads", args.threads),
            ) if value is not None
        }
        profile = replace(config.profile, **overrides)
        if profile.threads > max(1, detect_physical_cores()):
            raise ValueError("Benchmark threads exceed the detected physical core count")
        if max(profile.max_tokens, profile.chat_max_tokens) >= profile.ctx_size - CONTEXT_RESERVE_TOKENS:
            raise ValueError("Benchmark output cap leaves no input space in the selected context")
        return replace(config, profile=profile)
    return config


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
    refined = getattr(args, "dataset", "v4") != "v4"
    if getattr(args, "all_models", False):
        profiles = [(model, args.level or "medium") for model in VALID_MODELS]
    elif phase == "matrix" and args.model is None and args.level is None:
        profiles = [(model, level) for model in VALID_MODELS for level in VALID_LEVELS]
    else:
        profiles = [(resolve_model_id(args.model or "balanced"), args.level or "medium")]
    rng = random.Random(args.seed)
    specs = []
    for model, level in profiles:
        baseline = benchmark_config(args, model, level)
        profile = baseline.profile
        scaling = (*SCALING_CONTEXTS, 8192) if args.context_8192 else SCALING_CONTEXTS
        if getattr(args, "context_size", None):
            scaling = (args.context_size,)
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
            "profile": ([("agent", "single"), ("chat", "single"), ("conversation", "natural")],
                        [(profile.ctx_size, profile.max_tokens, profile.chat_max_tokens)]),
            "smoke": ([("agent", "single"), ("chat", "single"), ("conversation", "fixed")],
                      [(profile.ctx_size, profile.max_tokens, profile.chat_max_tokens)]),
            "stability": ([("conversation", "natural")],
                          [(profile.ctx_size, profile.max_tokens, getattr(args, "chat_cap", None) or profile.chat_max_tokens)]),
            "scaling": ([("chat", "sized"), ("conversation", "fixed")],
                        [(ctx, profile.max_tokens, profile.chat_max_tokens) for ctx in scaling]),
        }
        kinds, choices = variants[phase]
        rng.shuffle(choices)
        for repetition in range(args.repetitions):
            batch = []
            for kind, track in kinds:
                selected = cases[kind]
                if (phase == "smoke" or getattr(args, "tier", None) == "smoke") and not args.case:
                    smoke = {"agent-en-tool", "agent-vi-short", "chat-en-fact", "chat-vi-log", "recall-vi"}
                    selected = [case for case in selected if (case.get("smoke") if refined else case["id"] in smoke)]
                elif phase in ("matrix", "context", "scaling") and not args.case and kind != "conversation":
                    if track == "sized":
                        selected = [case for case in selected if case["category"] == "logs"]
                    elif not refined:
                        selected = [case for case in selected if case["category"] in (
                            "short", "tool_selection", "tool_arguments", "factual", "technical", "logs",
                        )]
                for case in selected:
                    if args.language and case["language"] != args.language:
                        continue
                    if args.case and case["id"] not in args.case:
                        continue
                    for ctx, agent, chat in choices:
                        if track == "sized":
                            sizes = SCALING_PROMPTS if phase == "scaling" else (512, 1024, 2048, ctx - chat - 32)
                        else:
                            sizes = (None,)
                        if phase in ("stability", "scaling") and not 0 < chat < ctx - 1:
                            raise ValueError(f"Incompatible Chat cap {chat} and context {ctx}")
                        for size in sizes:
                            key = f'{model}/{level}/{ctx}/{agent}/{chat}/{repetition}/{case["id"]}/{track}/{size}'
                            if phase == "profile":
                                key += f"/{profile.threads}threads"
                            turns = (getattr(args, "turns", None) or case.get("turns")) if phase == "stability" else None
                            if turns:
                                key += f"/{turns}turns"
                            batch.append({"key": key, "kind": kind, "track": track, "case": case,
                                          "model": model, "level": level, "ctx": ctx, "agent": agent, "chat": chat,
                                          "repetition": repetition, "target_input_tokens": size, "turns": turns})
            rng.shuffle(batch)
            # Preserve interleaving of request budgets. Group physical contexts to amortize their startup.
            if phase in ("context", "scaling"):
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


def make_scan_pair(root):
    for name, sizes in (("alpha", (6144, 8192)), ("beta", (7168, 9216))):
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        duplicate, largest = sizes
        for filename in ("original.bin", "bản sao.bin"):
            (folder / filename).write_bytes(b"x" * duplicate)
        (folder / "largest.bin").write_bytes(b"y" * largest)
        (folder / ".hidden.bin").write_bytes(b"z" * 12000)
    return str(root)


def normalized(text):
    return unicodedata.normalize("NFC", text).casefold()


def contains_fact(text, fact):
    return re.search(r"(?<!\w)" + re.escape(normalized(fact)) + r"(?!\w)", normalized(text)) is not None


def score_answer(answer, case):
    if "expected_json" in case:
        return structured_score(answer, case["expected_json"])
    if "rubric" in case:
        has_answer = bool(answer.strip())
        return {"task_success": None if has_answer else False,
                "review_status": "pending" if has_answer else "empty_answer", "rubric": case["rubric"]}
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
    trace = []
    result = AgentRunner(config, registry, client, event_fn=set_step(client), log_fn=trace.append).run(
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
    if (selection is False or arguments_ok is False or risk_correct is False
            or len(names) < case.get("min_tool_calls", 0)):
        score["task_success"] = False
    if "tool_sequence" in case:
        expected = case["tool_sequence"]
        selection = len(result.tool_calls) == len(expected) and all(
            call.tool == spec["tool"] and call.error is None for call, spec in zip(result.tool_calls, expected)
        )
        arguments_ok = selection and all(tool_arguments_match(call.arguments, spec["arguments"], fixture)
                                         for call, spec in zip(result.tool_calls, expected))
        score.update(
            task_success=bool(score["task_success"] and arguments_ok),
            tool_trace=[{"tool": call.tool, "arguments": call.arguments, "output": call.output, "error": call.error}
                        for call in result.tool_calls],
        )
    return {**score, "answer": result.answer, "agent_steps": result.steps_taken, "tool_calls": names,
            "routed_tools": result.routed_tools, "agent_trace": trace,
            "tool_selection_correct": selection, "tool_arguments_correct": arguments_ok,
            "risk_classification_correct": risk_correct,
            "scan_coverage": [{**asdict(item), "status": item.status, "evidence_call_index": item.evidence_call_index}
                              for item in result.scan_coverage],
            **({"termination": result.termination} if result.termination is not None else {})}


def tool_arguments_match(actual, expected, fixture):
    observed = actual.copy()
    required = expected.copy()
    if "path" in expected and isinstance(actual.get("path"), str):
        observed["path"] = str((Path(fixture) / actual["path"]).resolve())
        required["path"] = expected["path"].replace("{fixture}", fixture)
    return all(key in observed and same_json(observed[key], value) for key, value in required.items())


def fixture_registry(config, fixture):
    registry = build_default_registry(config=config, confirm_fn=lambda _: False)
    scan = registry.get("scan", ExecutionPhase.READ_ONLY)
    fixture_root = Path(fixture).resolve()

    def resolve_fixture_path(path):
        return (fixture_root / path).resolve()

    def scan_fixture(**kwargs):
        path = resolve_fixture_path(kwargs.get("path") or ".")
        if not path.is_relative_to(fixture_root):
            raise SafetyViolationError("Benchmark scans are limited to the temporary fixture")
        return scan.handler(**{**kwargs, "path": str(path)})

    registry.register(replace(scan, handler=scan_fixture, resolve_path=resolve_fixture_path))
    return registry


def run_chat(client, case, prompt=None, turns=None):
    result = chat_reply(client, prompt if prompt is not None else case["prompt"], turns)
    return {**score_answer(result.answer, case), "answer": result.answer}


def chat_reply(client, prompt, turns):
    return _run_chat(client.config, client, prompt, set_step(client), turns)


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


def record_conversation_turn(client, job, trace, turn, prompt, answer):
    result = {"turn": turn, "prompt": prompt, "answer": answer,
              "request_index": client.requests[-1]["request_index"]}
    trace["generated_turns"].append(result)
    if record_event := job.get("record_event"):
        record_event("conversation_turn_completed", turn=result)


def conversation(client, job, root, trace=None):
    case = job["case"]
    store = ConversationStore()
    store.path = root / "conversations.sqlite3"
    conversation_id = store.new()
    store.rename(conversation_id, "Benchmark")
    if "probes" in case:
        return scored_conversation(client, job, store, conversation_id, trace)
    indices = range(1) if job["phase"] == "smoke" else range(len(CHECKPOINTS))
    natural = job["track"] == "natural"
    outputs = trace["turns"] if trace is not None else []
    for index in indices:
        checkpoint = CHECKPOINTS[index]
        for turn in range(checkpoint - (CHECKPOINTS[index - 1] if index else 1)):
            user = (case["introductions"][index] + " " + case["followup"] if turn == 0
                    else f'{case["filler"]} ({checkpoint}.{turn})')
            snapshot = store.snapshot(conversation_id, client.config.profile.ctx_size * 16)
            answer = (run_chat(client, case, user, snapshot.turns)["answer"] if natural
                      else " ".join([case["filler"]] * 5) if turn else case["introductions"][index])
            store.append(snapshot, user, answer, {})
            if trace is not None and natural:
                record_conversation_turn(client, job, trace, snapshot.revision + 1, user, answer)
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
            request = client.requests[-1]
            total = request["prompt_tokens"]
            result = {
                **output, "turn_index": checkpoint, "stored_turns": snapshot.revision,
                "retained_turns": retained, "removed_turns": snapshot.revision - retained,
                "history_trimmed": retained < snapshot.revision,
                "history_tokens": None, "current_prompt_tokens": None, "prompt_tokens": total,
                "completion_tokens": request["completion_tokens"], "cache_tokens": request["prompt_cache_tokens"],
                "context_utilization": None if total is None else total / job["ctx"],
                "fact_present_in_context": present, "recall_correct": output["task_success"],
                "unsupported_guess": None,
                "ttft_ms": request["ttft_ms"], "latency_ms": latency_ms,
                "request_index": request["request_index"], "requests_since_checkpoint": len(client.requests) - offset,
            }
            outputs.append(result)
            if record_event := job.get("record_event"):
                record_event("recall_probe_completed", probe=result)
            current = client.chat_input_tokens([messages[0], messages[-1]])
            result.update(current_prompt_tokens=current, history_tokens=None if total is None else total - current)
    return {"turns": outputs, "task_success": all(row["recall_correct"] for row in outputs if row["fact_present_in_context"])
            if any(row["fact_present_in_context"] for row in outputs) else None}


def scored_conversation(client, job, store, conversation_id, trace=None):
    case = job["case"]
    probes = [probe for probe in case["probes"] if job["phase"] != "smoke" or probe.get("smoke")]
    if job.get("turns"):
        last_probe = next(probe for probe in probes if probe["id"] == "ticket-late")
        probes.extend({**last_probe, "id": f'ticket-turn-{turn}', "after": turn}
                      for turn in (50, 100) if turn <= job["turns"])
    if not probes:
        raise ValueError(f"No recall probes selected for {case['id']}")
    outputs = trace["turns"] if trace is not None else []
    history_bytes = client.config.profile.ctx_size * 16
    fixed_filler = "\n\n".join([case["fixed_replies"]["filler"]] * case["fixed_filler_paragraphs"])
    natural = job["track"] == "natural"
    for turn in range(1, max(probe["after"] for probe in probes) + 1):
        snapshot = store.snapshot(conversation_id, history_bytes)
        user = case["introductions"].get(str(turn), f'{case["filler"]} ({turn})')
        if natural:
            assistant = chat_reply(client, user, snapshot.turns).answer
        else:
            assistant = case["fixed_replies"]["introduction"] if str(turn) in case["introductions"] else fixed_filler
        store.append(snapshot, user, assistant, {})
        if trace is not None and natural:
            record_conversation_turn(client, job, trace, turn, user, assistant)
        snapshot = store.snapshot(conversation_id, history_bytes)
        for probe in probes:
            if probe["after"] == turn:
                outputs.append(run_recall_probe(client, job, snapshot, probe))
        if job.get("turns") and turn % 10 == 0:
            if job.get("checkpoint"):
                job["checkpoint"](turn, outputs)
            print(f'{job["key"]} | checkpoint {turn} turns', file=sys.stderr, flush=True)
    return {
        "turns": outputs,
        "completed_turns": turn,
        "task_success": all(item["recall_outcome"] in ("recalled", "abstained") for item in outputs),
    }


def run_recall_probe(client, job, snapshot, probe):
    started = time.monotonic()
    answer = chat_reply(client, probe["question"], snapshot.turns).answer
    latency_ms = (time.monotonic() - started) * 1000
    messages = client.selected_messages
    stored = snapshot.revision
    retained = (len(messages) - 2) // 2
    # The authoritative source is the user update. Assistant echoes can contain old or fabricated values.
    present = probe["introduced"] > stored - retained
    outcome = recall_outcome(answer, probe["value"], probe.get("previous", ()), present)
    request = client.requests[-1]
    total = request["prompt_tokens"]
    result = {
        "probe_id": probe["id"], "question": probe["question"], "answer": answer,
        "expected": probe["value"] if present else "UNKNOWN", "latest_value": probe["value"],
        "source_turn": probe["introduced"], "turn_index": probe["after"], "stored_turns": stored,
        "retained_turns": retained, "removed_turns": stored - retained, "history_trimmed": retained < stored,
        "history_tokens": None, "current_prompt_tokens": None,
        "prompt_tokens": total, "completion_tokens": request["completion_tokens"],
        "cache_tokens": request["prompt_cache_tokens"],
        "context_utilization": None if total is None else total / job["ctx"],
        "fact_present_in_context": present, "recall_correct": outcome == "recalled" if present else None,
        "recall_outcome": outcome, "unsupported_guess": not present and outcome != "abstained",
        "ttft_ms": request["ttft_ms"], "latency_ms": latency_ms, "request_index": request["request_index"],
    }
    if record_event := job.get("record_event"):
        record_event("recall_probe_completed", probe=result)
    current = client.chat_input_tokens([messages[0], messages[-1]])
    result.update(current_prompt_tokens=current, history_tokens=None if total is None else total - current)
    return result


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


def resource_sample(client, stage, started, request=None):
    elapsed_ms = (time.monotonic() - started) * 1000
    memory = memory_snapshot(client)
    available = read_memory_mb()[0]
    temperature, source = read_cpu_temp_c()
    return {
        "stage": stage, "elapsed_ms": elapsed_ms, "memory": memory,
        "available_ram_mib": available, "cpu_temp_c": temperature, "cpu_temp_source": source,
        "request_index": request["request_index"] if request else None,
        **timestamp(),
    }


def verify_no_oom(memory):
    events = (memory or {}).get("memory.events") or {}
    if events.get("oom", 0) or events.get("oom_kill", 0):
        raise HardwareGuardError(
            f"Benchmark observed cgroup OOM events ({events.get('oom', 0)} OOM, {events.get('oom_kill', 0)} killed)"
        )


def checked_stop(client, record_event=None):
    memory = memory_snapshot(client)
    pid = client.read_pid()
    scope = Path(memory["scope"]) if memory else None
    scope_name = str(scope) if scope else None
    stop_requested = timestamp()
    try:
        client.stop()
    finally:
        if record_event:
            record_event("scope_stop_requested", durable=False, pid=pid, scope=scope_name, **stop_requested)
    deadline = time.monotonic() + 2
    termination_recorded = False
    while True:
        pid_remaining = Path(f"/proc/{pid}").exists() if pid is not None else None
        scope_remaining = scope.exists() if scope else None
        outcome = {"pid": pid, "scope": scope_name,
                   "pid_remaining": pid_remaining, "scope_remaining": scope_remaining}
        if record_event and scope_remaining is False and not termination_recorded:
            record_event("scope_termination_observed", durable=False, pid=pid, scope=scope_name)
            termination_recorded = True
        if not (pid_remaining or scope_remaining):
            if record_event and (pid_remaining is False or scope_remaining is False):
                record_event("cleanup_verified", **outcome)
            return outcome
        if time.monotonic() >= deadline:
            raise HardwareGuardError(f"Benchmark llama-server cleanup incomplete: {outcome}")
        time.sleep(0.1)


def write_conversation_checkpoint(out, job, client, turn, probes, started):
    record = {**resource_sample(client, "conversation_checkpoint", started),
              "key": job["key"], "completed_turns": turn, "inference_calls": len(client.requests),
              "probe_count": len(probes)}
    with (out / "conversation_checkpoints.jsonl").open("a", encoding="utf-8") as file:
        write_record(file, record)


def run_jobs(args, manifest, jobs, out, completed):
    start = time.monotonic()
    count = 0
    with (
        tempfile.TemporaryDirectory(prefix="tensey-p1-") as tmp,
        (out / "raw_results.jsonl").open("a", encoding="utf-8") as raw,
        (out / JOURNAL_NAME).open("a", encoding="utf-8") as journal,
    ):
        root = Path(tmp)
        port = local_port()
        client = None
        warm_system = None
        profile_key = None
        scope_record_event = None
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
                    baseline[key[:2]] = benchmark_config(args, *key[:2])
                base = baseline[key[:2]]
                profile = replace(base.profile, ctx_size=job["ctx"], max_tokens=job["agent"], chat_max_tokens=job["chat"])
                config = replace(base, profile=profile, port=port, pid_file=root / "server.pid",
                                 state_file=root / "state.json", log_file=root / "server.log")
                row = {
                    "run_id": manifest["run_id"], "key": job["key"], "phase": args.phase, "track": job["track"],
                    "dataset": manifest.get("dataset", "v4"),
                    "kind": job["kind"], "case_id": case["id"], "language": case["language"], "category": case["category"],
                    "repetition": job["repetition"], "target_input_tokens": job["target_input_tokens"],
                    **settings(config), "task_success": False, "error_type": None, "timeout": False,
                    "resource_guard": False, "memory": None, "startup_ms": None, "warmup": None,
                }
                task_started = time.monotonic()
                trial_started = task_started
                requests = []
                resource_samples = []
                screen_profile = args.phase == "profile"
                resource_phase = screen_profile or args.phase in ("stability", "scaling")
                stop_on_resource = getattr(args, "stop_on_resource", False)
                stage = "admission"
                row["available_ram_before_mib"] = read_memory_mb()[0]
                previous_pid = None
                interrupted = False

                def record_event(event, *, durable=True, case_key=job["key"], **fields):
                    write_record(journal, {"key": case_key, "event": event, "phase_stage": stage,
                                           **timestamp(), **fields},
                                 durable=durable)

                def observe_request(request):
                    record_event("request_ended", durable=request["status"] == "completed", request=request)
                    if stage == "trial" and (resource_phase or stop_on_resource):
                        sample = resource_sample(client, "request", trial_started, request)
                        if resource_phase:
                            resource_samples.append(sample)
                        if stop_on_resource:
                            verify_no_oom(sample["memory"])

                record_event("case_started")
                try:
                    startup_pending = (getattr(args, "server_mode", "reused") == "fresh"
                                       or profile_key != key or warm_system is None or client.read_pid() is None)
                    if startup_pending:
                        if client is not None:
                            row["previous_server_cleanup"] = checked_stop(client, scope_record_event)
                            client = None
                            profile_key = None
                        warm_system = None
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
                        scope_record_event = record_event
                        client.on_request_end = observe_request
                        profile_key = key
                        stage = "startup_or_warmup"
                        try:
                            if resource_phase:
                                client.ensure_running()
                                resource_samples.append(resource_sample(client, "startup", trial_started))
                            with monitor_temperature(config.max_temp_c, row, record_event) if screen_profile else nullcontext():
                                run_chat(client, {"prompt": "Reply only with OK."})
                            if resource_phase:
                                resource_samples.append(resource_sample(client, "warmup", trial_started))
                            warm_system = client.selected_messages[0]
                        finally:
                            row["warmup"] = client.requests.copy()
                            row["startup_ms"] = next(iter(client.startups), None)
                    else:
                        previous_pid = client.read_pid()
                        scope_record_event = record_event
                    client.config = config
                    client.reset_observations()
                    client.cache_prompt = job["kind"] == "conversation" and not getattr(args, "no_prompt_cache", False)
                    client.on_request_end = observe_request
                    client.seed = (args.seed + job["repetition"]) % (2**32)
                    requests = client.requests
                    stage = "trial"
                    row["memory_before"] = memory_snapshot(client)
                    if stop_on_resource:
                        verify_no_oom(row["memory_before"])
                    if case.get("fixture") == "scan-pair":
                        fixture = make_scan_pair(root / "scan pair")
                    else:
                        fixture = make_fixture(root / ("dữ liệu dài" if case.get("long_fixture") else "dữ liệu thử"),
                                               case.get("long_fixture", False))
                    prompt = (sized_prompt(client, case, warm_system, job["target_input_tokens"])
                              if job["track"] == "sized" else None)
                    task_started = time.monotonic()
                    with monitor_temperature(config.max_temp_c, row, record_event) if screen_profile else nullcontext():
                        if job["kind"] == "agent":
                            row.update(run_agent(client, case, fixture))
                            termination = row.get("termination")
                            if termination is not None:
                                raise AgentInterruption(termination["code"], termination["message"],
                                                        termination["exit_status"])
                        elif job["kind"] == "chat":
                            row.update(run_chat(client, case, prompt))
                            if "rubric" in case:
                                row["review_prompt"] = prompt if prompt is not None else case["prompt"]
                        else:
                            def checkpoint(turn, probes):
                                write_conversation_checkpoint(out, job, client, turn, probes, trial_started)

                            trace = {"generated_turns": [], "turns": []}
                            row.update(trace)
                            conversation_job = {**job, "phase": args.phase, "checkpoint": checkpoint,
                                                "record_event": record_event}
                            row.update(conversation(client, conversation_job, root, trace))
                except (HardwareGuardError, AgentInterruption, LlamaServerError, ValueError, OSError, KeyboardInterrupt) as exc:
                    interrupted = isinstance(exc, KeyboardInterrupt) or getattr(exc, "code", None) == "CANCELLED"
                    row.pop("review_status", None)
                    row.update(task_success=None if interrupted else False, error_type=type(exc).__name__,
                               error="Interrupted by SIGINT" if interrupted else str(exc),
                               resource_guard=(isinstance(exc, HardwareGuardError)
                                               or getattr(exc, "code", None) == "HARDWARE_GUARD"),
                               failure_stage=stage, timeout=(isinstance(exc, TimeoutError)
                               or getattr(exc, "code", None) == "TRANSPORT_TIMEOUT") or any(
                                   item.get("timeout") for item in (*requests, *(row["warmup"] or ()))
                               ))
                    if row["resource_guard"]:
                        record_event("guard_failure_observed", durable=False, stage=stage, error=row["error"])
                row["latency_ms"] = (time.monotonic() - task_started) * 1000
                if client is not None and profile_key == key:
                    failure = client.read_server_failure() if row["error_type"] else None
                    row["server_failure"] = failure
                    row["memory"] = (failure or {}).get("memory") or memory_snapshot(client)
                    row["reused_server"] = previous_pid is not None and (
                        row["memory"] or {}
                    ).get("pid") == previous_pid
                row["available_ram_after_mib"] = read_memory_mb()[0]
                if resource_phase:
                    row["resource_samples"] = resource_samples
                temperature, source = read_cpu_temp_c()
                row["cpu_temp_c"] = temperature
                record_event("temperature_sample", durable=False, phase_stage="case_end",
                             cpu_temp_c=temperature, source=source)
                initial = [req for req in requests if req["json_request"] and not req["is_retry"]]
                retries = [req for req in requests if req["is_retry"]]
                row.update(
                    interrupted=interrupted,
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
                if row.get("track") == "natural" and "completed_turns" not in row and "generated_turns" in row:
                    row["completed_turns"] = len(row["generated_turns"])
                write_record(raw, row)
                count += 1
                print(f'{job["key"]} | {row["inference_calls"]} calls | {row["latency_ms"] / 1000:.2f}s | '
                      f'{row["error_type"] or ("pass" if row["task_success"] else "check")}', file=sys.stderr, flush=True)
                if interrupted:
                    raise KeyboardInterrupt
                if stop_on_resource and row["resource_guard"]:
                    break
        finally:
            if client is not None:
                cleanup = checked_stop(client, scope_record_event)
                with (out / "cleanup.jsonl").open("a", encoding="utf-8") as log:
                    write_record(log, cleanup)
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
        config = benchmark_config(args, *key)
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
            "quantization_from_filename": spec.quantization,
            "sampling": {**spec.sampling, "chat_temperature": spec.chat_temperature},
            "server_args": list(spec.server_args),
            "chat_template": "embedded GGUF Jinja",
            "reasoning_mode": "forced_off_budget_0" if spec.disable_thinking else "native_non_thinking_checkpoint",
        }
    config = benchmark_config(args, jobs[0]["model"], jobs[0]["level"])
    hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    cpuinfo = Path("/proc/cpuinfo").read_text()
    status = command_output("git", "status", "--porcelain")
    now = datetime.now(timezone.utc)
    dataset = getattr(args, "dataset", "v4")
    allocations = []
    for model, level, ctx in sorted({(job["model"], job["level"], job["ctx"]) for job in jobs}):
        allocation = benchmark_config(args, model, level)
        path = allocation.profile.model_path
        budget = memory_budget_mb(model, path.stat().st_size, ctx) if path.is_file() else None
        allocations.append({"model": model, "level": level, "ctx": ctx, "scope_limit_mib": budget,
                            "available_required_above_mib": budget + allocation.min_avail_ram_mb if budget else None})
    return {
        "run_id": now.strftime("%Y%m%dT%H%M%S.%fZ"), "timestamp": now.isoformat(),
        "git_commit": command_output("git", "rev-parse", "HEAD"),
        "working_tree_dirty": bool(status) if status is not None else None,
        "python_version": platform.python_version(), "kernel_version": platform.release(),
        "cpu_model": next((line.partition(":")[2].strip() for line in cpuinfo.splitlines() if line.startswith("model name")), None),
        "physical_cores": detect_physical_cores(), "logical_cores": os.cpu_count(),
        "ram_total_mib": hw.total_ram_mb, "ram_available_mib": hw.avail_ram_mb, "cpu_temp_c": hw.cpu_temp_c,
        "llama_cpp_version": server_version(config.server_bin),
        "models": models, "profiles": profiles, "seed": args.seed, "phase": args.phase, "dataset": dataset,
        "experiment": {
            "controlled": getattr(args, "controlled", False),
            "server_mode": getattr(args, "server_mode", "reused"),
            "prompt_cache": not getattr(args, "no_prompt_cache", False),
            **({"temperature_sample_interval_s": 1, "stop_on_resource": True} if args.phase == "profile" else {}),
        },
        "allocations": allocations,
        "sampling": {"agent_temperature_default": 0.1,
                     "per_task_seed": "seed + repetition", "cache_prompt": "only conversation trials"},
        "workload": [job["key"] for job in jobs],
        "cases_sha256": hashlib.sha256(DATASETS[dataset].read_bytes()).hexdigest(),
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

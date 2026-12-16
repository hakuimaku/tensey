"""Command-line interface for tensey."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Sequence

from tensey.agent import AgentMeta, AgentResult, AgentRunner
from tensey.config import CONTEXT_RESERVE_TOKENS, TenseyConfig, VALID_LEVELS, load_config
from tensey.context_loader import CHAT_PERSONA_FILE, build_persona_block, persona_char_budget
from tensey.conversations import CURRENT, MAX_TITLE_LENGTH, ConversationConflict, ConversationError, ConversationStore
from tensey.deadline import ACTIVE_AGENT, AgentInterruption, Deadline
from tensey.hardware import HardwareGuardError, check_hardware
from tensey.hakuspace_intent import classify_mutation
from tensey.hakuspace_knowledge import HakuSpaceKnowledge, ProviderError, SCRIPT
from tensey.hakuspace_mutation import (
    MutationProtocolError, QualifiedMutationClient, TOKEN, confirm_native_preview, confirm_tty_preview,
    execute_confirmed_mutation, matches, native_frame, native_parent, read_native_frame, terminal_outcome,
)
from tensey.hakuspace_settings import TransportMetrics
from tensey.llm_client import LlamaServerClient, LlamaServerError
from tensey.models import MODEL_SELECTORS
from tensey.protocol import (
    ERR_CONVERSATION_CONFLICT,
    ERR_HARDWARE_GUARD,
    ERR_INTERNAL,
    ERR_INVALID_ARGS,
    ERR_MISSING_MODEL,
    ERR_SAFETY_VIOLATION,
    ERR_SERVER_UNAVAILABLE,
    ERR_SETUP_FAILED,
    emit_jsonl,
    make_error,
    make_ok,
)
from tensey.rules import evaluate_command_risk
from tensey.safety import (
    ExecutionPhase,
    SafetyViolationError,
    build_default_registry,
    lookup_manpage,
)
from tensey.server_runtime import gpu_diagnostics
from tensey.setup import run_doctor, run_setup


EXPLAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "1-2 sentence explanation of what the command does and its effect. Do not copy the command string verbatim.",
        },
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "safer_alternative": {
            "type": ["string", "null"],
            "description": "A safer command or null if the command is already low risk or has no safe equivalent.",
        },
    },
    "required": ["summary", "risk_level", "safer_alternative"],
    "additionalProperties": False,
}

EXPLAIN_MIN_MEDIUM_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "1-2 sentence explanation of what the command does and its effect. Do not copy the command string verbatim.",
        },
        "risk_level": {"type": "string", "enum": ["medium", "high"]},
        "safer_alternative": {
            "type": ["string", "null"],
            "description": "A safer command or null if no safer single-command alternative exists.",
        },
    },
    "required": ["summary", "risk_level", "safer_alternative"],
    "additionalProperties": False,
}

SUMMARY_ONLY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "1-2 sentence explanation of what the command does and why it is dangerous. Do not copy the command string verbatim.",
        },
    },
    "required": ["summary"],
    "additionalProperties": False,
}

SCAN_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "1-2 short sentences (max 40 words) summarizing total files, size, and duplicates. Do not list file paths or timestamps.",
        },
        "highlights": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Up to 3 short key findings from the scan.",
        },
    },
    "required": ["summary", "highlights"],
    "additionalProperties": False,
}


def _collect_man_snippet(command_str: str, max_lines: int = 35, *, knowledge=None) -> str:
    """Best-effort deterministic lookup of the primary unwrapped command's manpage."""
    return str(lookup_manpage(command_str, max_lines=max_lines, knowledge=knowledge).get("excerpt", ""))


def cmd_status(config: TenseyConfig) -> int:
    hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    client = LlamaServerClient(config)
    active = client.read_active_state() or {}
    info = {
        "model": config.profile.model,
        "level": config.profile.level,
        "profile": config.profile.name,
        "ctx_size": config.profile.ctx_size,
        "threads": config.profile.threads,
        "max_tokens": config.profile.max_tokens,
        "chat_max_tokens": config.profile.chat_max_tokens,
        "max_steps": config.profile.max_steps,
        "model_path": str(config.profile.model_path),
        "model_exists": config.profile.model_path.exists(),
        "server_bin": str(config.server_bin),
        "server_bin_exists": config.server_bin.exists(),
        "server_healthy": client.health(),
        "server_pid": active.get("pid"),
        "active_profile": active.get("profile"),
        "gpu": {
            **config.profile.gpu_configuration,
            **gpu_diagnostics(config.server_bin, config.profile.gpu_layers, active),
        },
        "cpu_temp_c": hw.cpu_temp_c,
        "temp_source": hw.temp_source,
        "thermal_guard_active": hw.thermal_guard_active,
        "avail_ram_mb": hw.avail_ram_mb,
        "total_ram_mb": hw.total_ram_mb,
        "can_run_local": hw.can_run_local,
        "reason": hw.reason,
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def cmd_server(config: TenseyConfig, action: str) -> int:
    client = LlamaServerClient(config)
    if action == "status":
        print(json.dumps({"healthy": client.health(), "pid": client.read_pid(), "url": config.base_url}))
        return 0
    if action == "start":
        hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
        if not hw.can_run_local:
            print(f"Blocked by hardware guard: {hw.reason}", file=sys.stderr)
            return 2
        client.ensure_running()
        print(f"llama-server ready at {config.base_url} (profile={config.profile.name})")
        return 0
    if action == "stop":
        stopped = client.stop()
        print("stopped" if stopped else "not running")
        return 0
    return 1


def cmd_explain(config: TenseyConfig, command_str: str) -> int:
    knowledge = HakuSpaceKnowledge(config.hakuspace_source, config.hakuspace_bin)
    basename = command_str.strip()
    if SCRIPT.fullmatch(basename):
        index = knowledge.index
        if basename in index.records or basename in index.unavailable:
            risk = evaluate_command_risk(command_str)
            record = index.records.get(basename)
            summary = record.description if record is not None else "HakuSpace script metadata is unavailable."
            print(json.dumps({"summary": summary, "risk_level": risk.risk_level,
                              "safer_alternative": risk.safer_alternative}, indent=2, ensure_ascii=False))
            return 0
    hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    if not hw.can_run_local:
        print(f"Blocked by hardware guard: {hw.reason}", file=sys.stderr)
        return 2

    risk = evaluate_command_risk(command_str)
    man_snippet = _collect_man_snippet(command_str, knowledge=knowledge)
    cwd = os.getcwd()
    user_prompt = f"CWD: {cwd}\nCommand: {command_str}\n"
    if (risk.locked or risk.min_risk_level) and risk.reason:
        user_prompt += f"Safety note: {risk.reason}\n"
    if man_snippet:
        user_prompt += f"\nManpage excerpt:\n{man_snippet}\n"

    client = LlamaServerClient(config)
    client.ensure_running()

    hw_after = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    if not hw_after.can_run_local:
        print(f"Blocked by hardware guard: {hw_after.reason}", file=sys.stderr)
        return 2

    if risk.locked:
        system_prompt = (
            "You are tensey, a concise Linux shell advisor in READ-ONLY mode. "
            "Explain in 1-2 plain sentences what the command does and its impact. "
            "Never repeat the raw command alone as the summary, and never invent flags."
        )
        llm_out = client.chat_json(
            system_prompt,
            user_prompt,
            SUMMARY_ONLY_SCHEMA,
            max_tokens=config.profile.max_tokens,
        )
        result = {
            "summary": llm_out["summary"],
            "risk_level": risk.risk_level,
            "safer_alternative": risk.safer_alternative,
        }
    else:
        schema = EXPLAIN_MIN_MEDIUM_SCHEMA if risk.min_risk_level == "medium" else EXPLAIN_SCHEMA
        system_prompt = (
            "You are tensey, a concise Linux shell advisor in READ-ONLY mode. "
            "Fill 'summary' with a 1-2 sentence explanation of what the command does (do not just repeat the command). "
            "Set 'safer_alternative' to null if risk_level is 'low' or no safer single-command alternative exists. "
            "Never invent flags."
        )
        result = client.chat_json(system_prompt, user_prompt, schema)
        if risk.min_risk_level == "medium" and result.get("risk_level") == "low":
            result["risk_level"] = "medium"

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _format_bytes(num_bytes: int) -> str:
    """Format byte count using unambiguous binary units (KiB, MiB, GiB)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    value = float(num_bytes)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
    return f"{num_bytes} B"


def _rel_path(root: str, target: str) -> str:
    """Return path relative to root when possible for compact LLM prompts."""
    try:
        return str(Path(target).relative_to(root))
    except ValueError:
        return target


def _build_scan_prompt(report: dict) -> str:
    """Format a compact deterministic scan digest for small-context LLM summarization."""
    root = report["root"]
    compact = {
        "root": root,
        "files_scanned": report["files_scanned"],
        "dirs_scanned": report["dirs_scanned"],
        "total_size": _format_bytes(report["total_bytes"]),
        "duplicate_wasted": _format_bytes(report["duplicate_wasted_bytes"]),
        "top_extensions": dict(list(report["top_extensions"].items())[:5]),
        "largest_files": [
            {"path": _rel_path(root, f["path"]), "size": _format_bytes(f["size_bytes"])}
            for f in report["largest_files"][:3]
        ],
        "duplicate_groups": [
            {
                "size": _format_bytes(g["size_bytes"]),
                "wasted": _format_bytes(g["wasted_bytes"]),
                "files": [_rel_path(root, p) for p in g["files"][:3]],
            }
            for g in report["duplicate_groups"][:3]
        ],
        "cleanup_candidates": [
            {
                "reason": c["reason"],
                "reclaimable": _format_bytes(c["reclaimable_bytes"]),
                "file_count": len(c["paths"]),
                "sample_paths": [_rel_path(root, p) for p in c["paths"][:3]],
            }
            for c in report["cleanup_candidates"][:3]
        ],
    }
    return f"Scan digest (JSON):\n{json.dumps(compact, ensure_ascii=False)}"


def _deterministic_cleanup_suggestions(root: str, candidates: list[dict]) -> list[str]:
    """Build deterministic cleanup suggestions strictly from rule-verified candidates."""
    suggestions: list[str] = []
    for cand in candidates:
        paths = cand["paths"]
        reclaimable = cand["reclaimable_bytes"]
        reason = cand["reason"]
        sample = _rel_path(root, paths[0]) if paths else ""
        size_label = f"{_format_bytes(reclaimable)} ({reclaimable} bytes)"
        if reason == "duplicate_files":
            suggestions.append(
                f"Review {len(paths)} duplicate files ({size_label} reclaimable, e.g. {sample})."
            )
        else:
            suggestions.append(
                f"Remove {len(paths)} {reason} file(s) ({size_label} reclaimable, e.g. {sample})."
            )
    return suggestions


def cmd_scan(
    config: TenseyConfig,
    path: str,
    *,
    top_n: int = 10,
    max_depth: int | None = None,
    duplicates: bool = True,
    exclude_hidden: bool = False,
    min_dup_size: int = 1,
    max_files: int | None = None,
    timeout_s: float | None = None,
    summarize: bool = False,
) -> int:
    registry = build_default_registry()
    report = registry.execute(
        "scan",
        ExecutionPhase.READ_ONLY,
        path=path,
        top_n=top_n,
        max_depth=max_depth,
        duplicates=duplicates,
        exclude_hidden=exclude_hidden,
        min_dup_size_bytes=min_dup_size,
        max_files=max_files,
        timeout_s=timeout_s,
    )

    if summarize:
        hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
        if not hw.can_run_local:
            print(f"Blocked by hardware guard: {hw.reason}", file=sys.stderr)
            return 2

        client = LlamaServerClient(config)
        client.ensure_running()
        hw_after = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
        if not hw_after.can_run_local:
            print(f"Blocked by hardware guard: {hw_after.reason}", file=sys.stderr)
            return 2
        system_prompt = (
            "You are tensey, a concise Linux storage advisor in READ-ONLY mode. "
            "Be brief: keep 'summary' to 1-2 short sentences without listing file paths, "
            "and keep 'highlights' to at most 3 short items. "
            "Never invent paths or numbers."
        )
        llm_out = client.chat_json(
            system_prompt,
            _build_scan_prompt(report),
            SCAN_SUMMARY_SCHEMA,
            max_tokens=220,
        )
        report["llm_summary"] = {
            "summary": llm_out["summary"],
            "highlights": llm_out["highlights"],
            "cleanup_suggestions": _deterministic_cleanup_suggestions(
                report["root"],
                report["cleanup_candidates"],
            ),
        }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _interactive_confirm_trash(paths: list[Path]) -> bool:
    """Display exact normalized paths on stderr and require explicit y/yes confirmation."""
    print("Proposed XDG Trash operation:", file=sys.stderr)
    for target in paths:
        if target.is_symlink():
            try:
                link_dest = os.readlink(target)
                print(f"  - {target} (symlink -> {link_dest}; only symlink will be trashed)", file=sys.stderr)
            except OSError:
                print(f"  - {target} (symlink)", file=sys.stderr)
        else:
            print(f"  - {target}", file=sys.stderr)
    print("Move these path(s) to XDG Trash? [y/N]: ", end="", flush=True, file=sys.stderr)
    try:
        reply = sys.stdin.readline()
    except OSError:
        return False
    return reply.strip().lower() in ("y", "yes")


def cmd_doctor(config: TenseyConfig) -> int:
    print(json.dumps(make_ok("doctor", run_doctor(config)), indent=2, ensure_ascii=False))
    return 0


def cmd_setup(
    config: TenseyConfig,
    *,
    storage_dir: str | None = None,
    server_bin: str | None = None,
    model: str | None = None,
    level: str | None = None,
    download: list[str] | None = None,
    stream: str = "none",
) -> int:
    is_jsonl = stream == "jsonl"
    event_fn = (lambda ev, payload: emit_jsonl(ev, payload)) if is_jsonl else None
    try:
        out = run_setup(
            config,
            storage_dir=Path(storage_dir).expanduser() if storage_dir else None,
            server_bin=Path(server_bin).expanduser() if server_bin else None,
            model=model,
            level=level,
            download_models=download,
            event_fn=event_fn,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        code = ERR_INVALID_ARGS if isinstance(exc, ValueError) else ERR_SETUP_FAILED
        payload = make_error("setup", code, str(exc))
        if is_jsonl:
            emit_jsonl("error", payload)
        else:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 1

    payload = make_ok("setup", out)
    if is_jsonl:
        emit_jsonl("result", payload)
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _classify_ask_error(config: TenseyConfig, exc: Exception) -> str:
    if isinstance(exc, ConversationConflict):
        return ERR_CONVERSATION_CONFLICT
    if isinstance(exc, HardwareGuardError):
        return ERR_HARDWARE_GUARD
    if isinstance(exc, SafetyViolationError):
        return ERR_SAFETY_VIOLATION
    if isinstance(exc, ValueError):
        return ERR_INVALID_ARGS
    if isinstance(exc, LlamaServerError):
        if not config.profile.model_path.exists():
            return ERR_MISSING_MODEL
        return ERR_SERVER_UNAVAILABLE
    if isinstance(exc, FileNotFoundError):
        return ERR_MISSING_MODEL if not config.profile.model_path.exists() else ERR_INVALID_ARGS
    return ERR_INTERNAL


def _conversation_messages(
    client: LlamaServerClient,
    system: dict[str, str],
    user: dict[str, str],
    turns: list[tuple[str, str]],
    budget: int,
) -> list[dict[str, str]]:
    history = []
    for prompt, answer in turns:
        history.extend(({"role": "user", "content": prompt}, {"role": "assistant", "content": answer}))
    messages = [system, *history, user]
    if budget > 0 and client.chat_input_tokens(messages) <= budget:
        return messages

    base = [system, user]
    if budget <= 0 or not history or client.chat_input_tokens(base) > budget:
        raise ValueError("The chat prompt is too long for this profile. Shorten it or choose a larger context.")

    # Keep a suffix of complete turns so every answer retains its corresponding question.
    low, high = 0, len(turns)
    while high - low > 1:
        count = (low + high) // 2
        candidate = [system, *history[-2 * count :], user]
        if client.chat_input_tokens(candidate) <= budget:
            low, base = count, candidate
        else:
            high = count
    return base


class _FirstChatReply:
    """Separate the first line before exposing any streamed reply text."""

    grammar = r'''root ::= "TITLE: " [^ \t\r\n] [^\r\n]{0,63} "\n" [^\x00]+'''

    def __init__(self, prompt: str, save_title: Callable[[str], None], on_delta: Callable[[str], None] | None):
        self._fallback = " ".join(prompt.replace("\0", "").split())[:MAX_TITLE_LENGTH].rstrip() or "New chat"
        self._save_title = save_title
        self._on_delta = on_delta
        self._head = ""
        self._finished_header = False
        self._prefix_length = 0

    def feed(self, text: str, *, final: bool = False) -> None:
        if not self._finished_header:
            self._head += text
            line, newline, rest = self._head.partition("\n")
            prefix = "TITLE:"
            if (not newline and len(self._head) <= 256 and not final
                    and (prefix.startswith(line) or line.startswith(prefix))):
                return
            title = " ".join(line[len(prefix):].split()) if line.startswith(prefix) else ""
            if (newline or final) and title and len(line) <= 256 and "\0" not in title:
                self._prefix_length = len(line) + len(newline)
                text = rest
            else:
                title = self._fallback
                text = self._head
            self._save_title(title[:MAX_TITLE_LENGTH].rstrip())
            self._finished_header = True
            self._head = ""
        if text and self._on_delta is not None:
            self._on_delta(text)

    def answer(self, complete: str) -> str:
        return complete[self._prefix_length:]


def _run_chat(
    config: TenseyConfig,
    client: LlamaServerClient,
    prompt: str,
    event_fn: Callable[[str, dict[str, Any]], None] | None,
    turns: list[tuple[str, str]] | None = None,
    save_title: Callable[[str], None] | None = None,
) -> AgentResult:
    started = time.monotonic()
    profile = config.profile
    system_prompt = (
        "You are Tensey, a local chatbot. Reply in the user's language unless asked otherwise. "
        "Match the level of detail to the question. Answer from your knowledge and the supplied context. "
        "You have no tools or live access to the user's machine, files, clock, or the web. "
        "Never claim to have checked or changed anything. Say when you lack the facts to answer."
    )
    if config.persona_mode != "off":
        persona = build_persona_block(
            persona_file=CHAT_PERSONA_FILE,
            max_persona_chars=persona_char_budget(profile.ctx_size),
        )
        if persona:
            system_prompt += f"\n\n{persona}"
    if save_title is not None:
        system_prompt += (
            "\n\nYour first output line must be TITLE: followed by a short conversation title "
            "(3 to 6 words in the user's language). Begin the answer on the next line. "
            "Use plain text for the title, with no preceding text or markup."
        )

    if event_fn:
        event_fn("start", {"phase": "chat", "profile": profile.name, "routed_tools": []})
    hardware = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    if not hardware.can_run_local:
        raise HardwareGuardError(hardware.reason)
    if event_fn:
        event_fn("server_starting", {"url": config.base_url, "profile": profile.name})
    client.ensure_running()
    if event_fn:
        event_fn("server_ready", {"url": config.base_url})

    system = {"role": "system", "content": system_prompt}
    user = {"role": "user", "content": prompt}
    input_budget = profile.ctx_size - profile.chat_max_tokens - CONTEXT_RESERVE_TOKENS
    messages = _conversation_messages(client, system, user, turns or [], input_budget)
    if event_fn:
        event_fn("thinking", {"step": 1, "max_steps": 1})
    inference_start = time.monotonic()
    on_delta = (lambda text: event_fn("answer_delta", {"text": text})) if event_fn else None
    first_reply = _FirstChatReply(prompt, save_title, on_delta) if save_title is not None else None
    if first_reply is not None:
        answer = client.chat_text(messages, grammar=first_reply.grammar,
                                  on_delta=first_reply.feed if on_delta is not None else None)
    elif on_delta is not None:
        answer = client.chat_text(messages, on_delta=on_delta)
    else:
        answer = client.chat_text(messages)
    if first_reply is not None:
        first_reply.feed(answer if on_delta is None else "", final=True)
        answer = first_reply.answer(answer)
        if not answer.strip():
            raise LlamaServerError("llama-server returned a chat title without an answer.")
    finished = time.monotonic()
    inference_time = finished - inference_start
    return AgentResult(
        prompt=prompt,
        phase="chat",
        routed_tools=[],
        steps_taken=1,
        answer=answer,
        tool_calls=[],
        meta=AgentMeta(
            model=profile.model,
            level=profile.level,
            profile=profile.name,
            inference_time_s=inference_time,
            total_time_s=finished - started,
            llm_turn_timings_s=[inference_time],
        ),
    )


_MUTATION_ANSWERS = {
    "rejected": ("The Hikai change was rejected before publication.", "Thay đổi Hikai bị từ chối trước khi ghi."),
    "cancelled": ("The Hikai change was cancelled before publication.", "Đã hủy thay đổi Hikai trước khi ghi."),
    "authorized_noop": ("Hikai already had the requested value. No write was needed.", "Hikai đã có giá trị yêu cầu. Không cần ghi."),
    "persisted_verified": ("The Hikai setting was saved and verified in the running shell.", "Đã lưu và xác minh cài đặt trong phiên Hikai."),
    "persisted_runtime_unverified": ("The Hikai setting was saved. Its runtime state is unverified.",
                                     "Đã lưu cài đặt Hikai. Trạng thái trong phiên đang chạy chưa được xác minh."),
    "published_superseded": ("The Hikai change was published, then superseded by another revision.",
                             "Cài đặt Hikai đã được ghi, sau đó có revision mới thay thế."),
    "unknown": ("The Hikai change has an unknown outcome.", "Chưa xác định được kết quả thay đổi Hikai."),
}


def mutation_answer(result, vietnamese):
    if result["reason"] in ("qualification_disabled", "trusted_confirmation_required"):
        return ("Phiên này chỉ đọc cài đặt Hikai." if vietnamese else "Hikai Settings are read-only in this session.")
    return _MUTATION_ANSWERS[result["outcome"]][int(vietnamese)]


def _ask_settings_mutation(config, prompt, intent, agent_deadline):
    started = time.monotonic()
    authority = os.environ.get("HAKUSPACE_SETTINGS_QUALIFICATION")
    metrics = TransportMetrics()
    if intent.error or not matches(TOKEN, authority):
        reason = intent.error or "trusted_confirmation_required"
        result = {"setting": intent.setting, "target": intent.target, "outcome": "rejected",
                  "reason": reason, "inference_requests": 0}
    else:
        client = QualifiedMutationClient(authority, channel="qualified_tty", source_root=config.hakuspace_source,
                                         bin_dir=config.hakuspace_bin)
        token = ACTIVE_AGENT.set(Deadline(agent_deadline, time.monotonic))
        try:
            result = execute_confirmed_mutation(client, intent.setting, intent.target, confirm_tty_preview, metrics=metrics)
        finally:
            ACTIVE_AGENT.reset(token)
    result["provider_subprocesses"] = metrics.subprocesses
    result["ipc_subprocesses"] = metrics.ipc_subprocesses
    result["provider_request_bytes"] = metrics.request_bytes
    result["provider_response_bytes"] = metrics.response_bytes
    meta = AgentMeta(config.profile.model, config.profile.level, config.profile.name, 0, time.monotonic() - started, [])
    answer = mutation_answer(result, intent.vietnamese)
    data = AgentResult(prompt, ExecutionPhase.READ_ONLY.value, ["hakuspace_settings"], 0, answer, [], meta).to_dict()
    data["settings_mutation"] = result
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 2 if result["outcome"] == "unknown" else 0


def _native_settings(config, prompt, recover):
    authority = os.environ.get("HAKUSPACE_SETTINGS_QUALIFICATION")
    if not native_parent() or not matches(TOKEN, authority):
        return 2
    options = {"channel": "qualified_native", "source_root": config.hakuspace_source, "bin_dir": config.hakuspace_bin}
    metrics = TransportMetrics()
    if recover:
        request = read_native_frame(time.monotonic() + 1)
        if (type(request) is not dict or request.keys() != {"operation", "client"}
                or any(not matches(TOKEN, value) for value in request.values())):
            return 2
        client = QualifiedMutationClient(authority, client_id=request["client"], **options)
        try:
            status = client.wait_status(request["operation"], verify_runtime=True, metrics=metrics)
            outcome, reason = terminal_outcome(status)
        except (OSError, ProviderError, MutationProtocolError):
            outcome, reason = "unknown", "status_unavailable"
        result = {"outcome": outcome, "reason": reason}
        vietnamese = False
    else:
        intent = classify_mutation(prompt)
        if intent is None:
            native_frame("not_applicable")
            return 0
        vietnamese = intent.vietnamese
        if intent.error:
            result = {"outcome": "rejected", "reason": intent.error, "inference_requests": 0}
        else:
            client = QualifiedMutationClient(authority, **options)
            result = execute_confirmed_mutation(client, intent.setting, intent.target,
                                                lambda preview: confirm_native_preview(client, preview), metrics=metrics)
    result.update(provider_subprocesses=metrics.subprocesses, ipc_subprocesses=metrics.ipc_subprocesses,
                  provider_request_bytes=metrics.request_bytes, provider_response_bytes=metrics.response_bytes)
    native_frame("result", result=result, answer=mutation_answer(result, vietnamese))
    return 0


def cmd_ask(
    config: TenseyConfig,
    prompt: str,
    *,
    max_steps: int | None = None,
    allow_confirm: bool = False,
    quiet: bool = False,
    stream: str = "none",
    cwd: str | None = None,
    chat: bool = False,
    conversation: str | None = None,
    agent_deadline: float | None = None,
) -> int:
    decode_samples: list[tuple[int, float] | None] = []
    client = LlamaServerClient(config, on_decode=decode_samples.append)
    is_jsonl = stream == "jsonl"
    log_fn = None if (quiet or is_jsonl) else (lambda msg: print(msg, file=sys.stderr, flush=True))
    event_fn = (lambda ev, payload: emit_jsonl(ev, payload)) if is_jsonl else None
    try:
        if not is_jsonl and not chat and conversation is None and (intent := classify_mutation(prompt)) is not None:
            if max_steps is not None and max_steps < 1:
                raise ValueError("max_steps must be at least 1")
            return _ask_settings_mutation(config, prompt, intent, agent_deadline)
        store = None
        snapshot = None
        if conversation is not None and not chat:
            raise ValueError("--conversation requires --chat")
        if chat:
            if agent_deadline is not None:
                raise ValueError("--agent-deadline is only supported in Agent mode")
            if allow_confirm or max_steps is not None or cwd is not None:
                raise ValueError("--chat cannot be combined with --allow-confirm, --max-steps, or --cwd")
            if not prompt.strip():
                raise ValueError("Chat prompt must not be empty")
            if conversation is not None:
                store = ConversationStore()
                snapshot = store.snapshot(conversation, max_history_bytes=config.profile.ctx_size * 16)
            save_title = None
            if snapshot is not None and snapshot.needs_title:
                def publish_title(title: str) -> None:
                    saved_title = store.set_first_title(snapshot, title)
                    if event_fn:
                        event_fn("conversation_title", {"conversation_id": snapshot.conversation_id, "title": saved_title})
                save_title = publish_title
            result = _run_chat(config, client, prompt, event_fn, snapshot.turns if snapshot else None, save_title)
        else:
            phase = ExecutionPhase.CONFIRM_REQUIRED if allow_confirm else ExecutionPhase.READ_ONLY
            confirm_fn = _interactive_confirm_trash if allow_confirm else None
            registry = build_default_registry(config=config, confirm_fn=confirm_fn)
            runner = AgentRunner(config, registry, client, log_fn=log_fn, event_fn=event_fn)
            deadline_option = {} if agent_deadline is None else {"agent_deadline": agent_deadline}
            result = runner.run(prompt, phase=phase, max_steps=max_steps, cwd=cwd, **deadline_option)
        data = result.to_dict()
        observed = [sample for sample in decode_samples if sample is not None]
        if observed and len(observed) == len(decode_samples):
            tokens = sum(count for count, _ in observed)
            time_s = sum(elapsed_ms for _, elapsed_ms in observed) / 1000
            data["meta"]["decode"] = {
                "tokens": tokens,
                "time_s": round(time_s, 6),
                "tokens_per_s": round(tokens / time_s, 2) if time_s > 0 else None,
            }
        if store is not None and snapshot is not None:
            data["conversation_revision"] = store.append(snapshot, prompt, result.answer, data["meta"])
            data["conversation_id"] = snapshot.conversation_id
    except AgentInterruption as exc:
        if is_jsonl:
            emit_jsonl("error", make_error("ask", exc.code, str(exc), details=exc.details))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_status
    except HardwareGuardError as exc:
        if is_jsonl:
            emit_jsonl("error", make_error("ask", ERR_HARDWARE_GUARD, str(exc), details=getattr(exc, "details", None)))
        else:
            print(f"Blocked by hardware guard: {exc}", file=sys.stderr)
        return 2
    except (
        LlamaServerError,
        ConversationError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
        SafetyViolationError,
        OSError,
    ) as exc:
        if is_jsonl:
            emit_jsonl("error", make_error("ask", _classify_ask_error(config, exc), str(exc)))
            return 1
        raise
    if is_jsonl:
        emit_jsonl("result", make_ok("ask", data))
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    return result.termination["exit_status"] if result.termination is not None else 0


def cmd_conversation(action: str, selector: str, limit: int | None, title: str | None) -> int:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")
    store = ConversationStore()
    if action == "list":
        data = store.list()
    elif action == "show":
        data = store.show(selector, limit)
    elif action == "new":
        data = {"conversation_id": store.new(), "revision": 0, "turns": []}
    elif action == "use":
        data = store.use(selector, limit)
    elif action == "rename":
        data = store.rename(selector, title or "")
    else:
        data = {"conversation_id": store.delete(selector)}
    print(json.dumps(make_ok("conversation", data), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tensey", description="tensey local Linux agent harness")
    parser.add_argument(
        "--model",
        choices=MODEL_SELECTORS,
        default=None,
        help="Capability profile (default: TENSEY_MODEL or balanced)",
    )
    parser.add_argument(
        "--level",
        choices=VALID_LEVELS,
        default=None,
        help="Reasoning/resource level (low, medium, high; default: TENSEY_LEVEL or medium)",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("status", help="Show hardware, thermal, and server status")
    sub.add_parser("doctor", help="Verify config, llama-server, models, and hardware (v1 JSON)")

    stp = sub.add_parser("setup", help="Initialize config, storage dirs, and optional model downloads")
    stp.add_argument("--storage-dir", default=None, help="Override TENSEY_STORAGE_DIR in ~/.config/tensey/.env")
    stp.add_argument("--server-bin", default=None, help="Override TENSEY_LLAMA_SERVER in ~/.config/tensey/.env")
    stp.add_argument(
        "--download",
        action="append",
        choices=MODEL_SELECTORS,
        default=[],
        help="Download a profile’s GGUF (repeatable)",
    )
    stp.add_argument(
        "--stream",
        choices=("none", "jsonl"),
        default="none",
        help="Output format (none=single JSON, jsonl=streaming progress events)",
    )

    srv = sub.add_parser("server", help="Manage local llama-server lifecycle")
    srv.add_argument("action", choices=("start", "stop", "status"))

    exp = sub.add_parser("explain", help="Explain a Linux command and assess risk (read-only)")
    exp.add_argument("command", help="Command string to explain")

    scn = sub.add_parser("scan", help="Scan a directory for sizes and duplicate files (read-only)")
    scn.add_argument("path", nargs="?", default=".", help="Directory path to scan (default: .)")
    scn.add_argument("--top", type=int, default=10, help="Max largest files and duplicate groups to show")
    scn.add_argument("--max-depth", type=int, default=None, help="Maximum directory recursion depth")
    scn.add_argument("--no-duplicates", action="store_true", help="Skip multi-stage duplicate hashing")
    scn.add_argument("--exclude-hidden", action="store_true", help="Skip hidden files and directories")
    scn.add_argument(
        "--min-dup-size",
        type=int,
        default=1,
        help="Minimum file size in bytes to consider for duplicate hashing (default: 1)",
    )
    scn.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Stop scanning after this many regular files",
    )
    scn.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Maximum scan duration in seconds before truncating",
    )
    scn.add_argument(
        "--summarize",
        action="store_true",
        help="Summarize findings with local llama-server (requires hardware guard)",
    )

    ask = sub.add_parser("ask", help="Run the bounded local agent loop (default: read-only)")
    ask.add_argument("prompt", help="Natural-language request for tensey")
    ask.add_argument("--chat", action="store_true", help="Ask the model directly with persona and no tools")
    ask.add_argument("--conversation", metavar="ID|current", help="Use a saved conversation with --chat")
    ask.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum LLM turns in the agent loop (default: profile setting)",
    )
    ask.add_argument(
        "--allow-confirm",
        action="store_true",
        help="Enable CONFIRM_REQUIRED phase (still asks [y/N] on normalized paths before gio trash)",
    )
    ask.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress live agent working logs on stderr",
    )
    ask.add_argument(
        "--stream",
        choices=("none", "jsonl"),
        default="none",
        help="Output format (none=single JSON, jsonl=streaming events on stdout)",
    )
    ask.add_argument(
        "--cwd",
        default=None,
        help="Working directory context passed to the agent",
    )
    ask.add_argument("--agent-deadline", type=float, metavar="SECONDS",
                     help="Optional positive finite wall-clock budget for Agent mode")

    native = sub.add_parser("settings-confirmation", help="Internal Hikai confirmation transport")
    native.add_argument("--recover", action="store_true")
    native.add_argument("prompt", nargs="?", default="")

    conversation = sub.add_parser("conversation", help="Manage local chat history")
    actions = conversation.add_subparsers(dest="action", required=True)
    actions.add_parser("new", help="Create and select a new conversation")
    actions.add_parser("list", help="List saved conversations and the current selection")
    show = actions.add_parser("show", help="Show a saved conversation or the current one")
    show.add_argument("selector", nargs="?", default=CURRENT, metavar="ID|current")
    show.add_argument("--limit", type=int, help="Show only this many recent complete turns")
    use = actions.add_parser("use", help="Select a saved conversation as current")
    use.add_argument("selector", metavar="ID")
    use.add_argument("--limit", type=int, help="Also return this many recent complete turns")
    rename = actions.add_parser("rename", help="Set a saved conversation title")
    rename.add_argument("selector", metavar="ID")
    rename.add_argument("title")
    actions.add_parser("delete", help="Delete a saved conversation and its turns").add_argument("selector", metavar="ID")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "conversation":
            return cmd_conversation(args.action, getattr(args, "selector", CURRENT), getattr(args, "limit", None),
                                    getattr(args, "title", None))
        config = load_config(model=args.model, level=args.level)
        if args.subcommand == "settings-confirmation":
            return _native_settings(config, args.prompt, args.recover)
        if args.subcommand == "status":
            return cmd_status(config)
        if args.subcommand == "doctor":
            return cmd_doctor(config)
        if args.subcommand == "setup":
            return cmd_setup(
                config,
                storage_dir=args.storage_dir,
                server_bin=args.server_bin,
                model=args.model,
                level=args.level,
                download=args.download,
                stream=args.stream,
            )
        if args.subcommand == "server":
            return cmd_server(config, args.action)
        if args.subcommand == "explain":
            return cmd_explain(config, args.command)
        if args.subcommand == "scan":
            return cmd_scan(
                config,
                args.path,
                top_n=args.top,
                max_depth=args.max_depth,
                duplicates=not args.no_duplicates,
                exclude_hidden=args.exclude_hidden,
                min_dup_size=args.min_dup_size,
                max_files=args.max_files,
                timeout_s=args.timeout,
                summarize=args.summarize,
            )
        if args.subcommand == "ask":
            return cmd_ask(
                config,
                args.prompt,
                max_steps=args.max_steps,
                allow_confirm=args.allow_confirm,
                quiet=args.quiet,
                stream=args.stream,
                cwd=args.cwd,
                chat=args.chat,
                conversation=args.conversation,
                agent_deadline=args.agent_deadline,
            )
    except HardwareGuardError as exc:
        print(f"Blocked by hardware guard: {exc}", file=sys.stderr)
        return 2
    except (ConversationError, LlamaServerError, FileNotFoundError, NotADirectoryError, ValueError, SafetyViolationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 1

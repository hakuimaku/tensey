"""Bounded local agent loop with deterministic pre-routing and 2-phase safety."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tensey.config import TenseyConfig
from tensey.hardware import check_hardware
from tensey.llm_client import LlamaServerClient
from tensey.safety import ExecutionPhase, SafetyViolationError, ToolRegistry, ToolSpec


DEFAULT_MAX_STEPS = 3
DEFAULT_MAX_TOOL_OUTPUT_CHARS = 1400
DEFAULT_MAX_HISTORY_CHARS = 2800

FINAL_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "Concise final answer grounded strictly in observed tool results.",
        },
    },
    "required": ["answer"],
    "additionalProperties": False,
}

_SCAN_PATTERNS = re.compile(
    r"\b(scan|duplicate|duplicates|disk|storage|largest|biggest|folder|directory|"
    r"cleanup|clean\s+up|wasted|pycache|bytecode|extensions?)\b|"
    r"(quét|trùng\s*lặp|file\s*trùng|dung\s*lượng|thư\s*mục|file\s*lớn|tệp\s*lớn|dọn\s*dẹp)",
    re.IGNORECASE,
)

_HARDWARE_PATTERNS = re.compile(
    r"\b(temp|temperature|thermal|cpu|ram|memory|hardware|overheat|status)\b|"
    r"(nhiệt\s*độ|bộ\s*nhớ|phần\s*cứng|quá\s*nhiệt|trạng\s*thái)",
    re.IGNORECASE,
)

_MAN_PATTERNS = re.compile(
    r"\b(man|manpage|man\s+page|manual|flag|flags|option|options|help)\b|"
    r"(trang\s*man|tham\s*số|tùy\s*chọn)",
    re.IGNORECASE,
)

_COMMAND_EXPLAIN_PATTERNS = re.compile(
    r"\b(what\s+is|what\s+does|what\s+are|explain|describe|purpose|usage|about|"
    r"compare|difference|differences|versus|vs)\b|"
    r"(là\s+gì|làm\s+gì|dùng\s+để|chức\s+năng|giải\s*thích|mô\s+tả|so\s*sánh|khác\s*nhau)",
    re.IGNORECASE,
)

_RISK_QUERY_PATTERNS = re.compile(
    r"\b(risk|risky|dangerous|safe|safety|harm|destructive)\b|"
    r"(nguy\s*hiểm|an\s*toàn|có\s*sao\s*không|rủi\s*ro)",
    re.IGNORECASE,
)

_COMMAND_WORD_PATTERNS = re.compile(
    r"\b(command|shell|tool|cli|binary)\b|(lệnh|công\s*cụ)",
    re.IGNORECASE,
)

_SHELL_SNIPPET_PATTERNS = re.compile(
    r"`[^`]+`|"
    r"(?:^|[\s'\"])(?:sudo|doas|rm|chmod|chown|dd|mkfs\S*|wipefs|fdisk|parted|gdisk|"
    r"find|xargs|shred|truncate|curl|wget|bash|sh|zsh|ls|cat|grep|tar|rsync|systemctl|"
    r"git|mv|cp|ln|kill|df|du|free|ss|ip|awk|sed|docker|apt|pacman)\s+[^\s]",
    re.IGNORECASE,
)

_TRASH_PATTERNS = re.compile(
    r"\b(trash|delete|remove|erase|gio\s+trash)\b|"
    r"(thùng\s*rác|chuyển\s+vào\s+thùng\s+rác|\b(?:xóa|xoá)\b)",
    re.IGNORECASE,
)


class HardwareGuardError(RuntimeError):
    """Raised when thermal or memory guardrails block local LLM inference."""


@dataclass(frozen=True)
class ToolCallRecord:
    """Audit record of a single deterministic tool execution inside the agent loop."""

    step: int
    tool: str
    arguments: dict[str, Any]
    output: Any
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tool": self.tool,
            "arguments": self.arguments,
            "output": self.output,
            "error": self.error,
        }


@dataclass(frozen=True)
class AgentResult:
    """Structured output of a bounded agent run."""

    prompt: str
    phase: str
    routed_tools: list[str]
    steps_taken: int
    answer: str
    tool_calls: list[ToolCallRecord]
    deterministic_risk: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "prompt": self.prompt,
            "phase": self.phase,
            "routed_tools": self.routed_tools,
            "steps_taken": self.steps_taken,
            "answer": self.answer,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
        }
        if self.deterministic_risk is not None:
            data["deterministic_risk"] = self.deterministic_risk
        return data


def route_tools(
    prompt: str,
    available_tools: list[ToolSpec],
    *,
    max_tools: int = 2,
) -> list[str]:
    """Deterministically select up to `max_tools` candidate tools for a user prompt.

    Only tools present in `available_tools` can be returned, preserving the
    active ExecutionPhase boundary before any LLM call.
    """
    if max_tools < 1:
        return []

    available_names = {t.name for t in available_tools}
    text = prompt.strip()
    if not text:
        return []

    has_scan = bool(_SCAN_PATTERNS.search(text))
    has_hw = bool(_HARDWARE_PATTERNS.search(text))
    has_man = bool(_MAN_PATTERNS.search(text))
    has_explain = bool(_COMMAND_EXPLAIN_PATTERNS.search(text))
    has_risk_word = bool(_RISK_QUERY_PATTERNS.search(text))
    has_cmd_word = bool(_COMMAND_WORD_PATTERNS.search(text))
    has_shell = bool(_SHELL_SNIPPET_PATTERNS.search(text))
    has_trash = bool(_TRASH_PATTERNS.search(text))

    scores: dict[str, int] = {}

    if has_scan:
        scores["scan"] = 4
    if has_hw:
        scores["hardware_status"] = 4
    if has_risk_word or has_shell or has_cmd_word:
        scores["evaluate_command_risk"] = (
            (3 if has_risk_word else 0)
            + (3 if has_shell else 0)
            + (2 if has_cmd_word else 0)
        )
    if has_man:
        scores["man_lookup"] = 5 if not has_risk_word else 3
    elif has_explain and not has_scan and not has_hw and not has_trash:
        scores["man_lookup"] = 5 if not has_risk_word else 4
    elif has_shell and (has_risk_word or has_cmd_word):
        scores["man_lookup"] = 2

    if has_trash and "move_to_trash" in available_names:
        # Prefer move_to_trash for direct deletion requests, not when merely asking about `rm` safety.
        if not (has_risk_word and has_shell):
            scores["move_to_trash"] = 5

    # Prefer natural order when tied so command inspection pairs cleanly.
    tie_order = {
        "evaluate_command_risk": 0,
        "man_lookup": 1,
        "hardware_status": 2,
        "scan": 3,
        "move_to_trash": 4,
    }
    ranked = [
        name
        for name in scores
        if name in available_names and scores[name] > 0
    ]
    ranked.sort(key=lambda name: (-scores[name], tie_order.get(name, 99)))
    return ranked[:max_tools]


def _rel_path(root: str, target: str) -> str:
    try:
        return str(Path(target).relative_to(root))
    except ValueError:
        return target


def compact_tool_output(
    tool_name: str,
    output: Any,
    *,
    max_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
) -> str:
    """Compact and truncate a tool result so it fits safely within ctx_size=2048."""
    if tool_name == "scan" and isinstance(output, dict) and "root" in output:
        root = str(output["root"])
        compact = {
            "root": root,
            "files_scanned": output.get("files_scanned", 0),
            "dirs_scanned": output.get("dirs_scanned", 0),
            "total_bytes": output.get("total_bytes", 0),
            "duplicate_wasted_bytes": output.get("duplicate_wasted_bytes", 0),
            "truncated": output.get("truncated", False),
            "truncated_reason": output.get("truncated_reason"),
            "largest_files": [
                {"path": _rel_path(root, f["path"]), "size_bytes": f["size_bytes"]}
                for f in output.get("largest_files", [])[:3]
            ],
            "duplicate_groups": [
                {
                    "size_bytes": g["size_bytes"],
                    "wasted_bytes": g["wasted_bytes"],
                    "files": [_rel_path(root, p) for p in g.get("files", [])[:3]],
                }
                for g in output.get("duplicate_groups", [])[:3]
            ],
            "cleanup_candidates": [
                {
                    "reason": c["reason"],
                    "reclaimable_bytes": c["reclaimable_bytes"],
                    "file_count": len(c.get("paths", [])),
                    "sample_paths": [_rel_path(root, p) for p in c.get("paths", [])[:3]],
                }
                for c in output.get("cleanup_candidates", [])[:3]
            ],
        }
        rendered = json.dumps(compact, ensure_ascii=False)
    elif tool_name == "man_lookup" and isinstance(output, dict):
        header_parts = [
            f"binary={output.get('binary')}",
            f"installed={output.get('installed')}",
            f"path={output.get('binary_path')}",
            f"source={output.get('source')}",
            f"found={output.get('found', False)}",
        ]
        header = " ".join(header_parts)
        excerpt = str(output.get("excerpt") or "").strip()
        if not excerpt:
            rendered = header
        else:
            excerpt_budget = max(80, max_chars - len(header) - 2)
            if len(excerpt) > excerpt_budget:
                trunc_suffix = "\n... [truncated]"
                cut = max(0, excerpt_budget - len(trunc_suffix))
                excerpt = excerpt[:cut] + trunc_suffix
            rendered = f"{header}\n{excerpt}"
    else:
        rendered = json.dumps(output, ensure_ascii=False, default=str)

    if len(rendered) > max_chars:
        return rendered[: max(0, max_chars - 15)] + "... [truncated]"
    return rendered


def _build_step_schema(candidate_names: list[str]) -> dict[str, Any]:
    """Build a flat strict JSON schema allowing either a routed tool call or final answer."""
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["call_tool", "final_answer"]},
            "tool": {"type": ["string", "null"], "enum": [*candidate_names, None]},
            "arguments": {"type": "object"},
            "answer": {"type": ["string", "null"]},
        },
        "required": ["action", "tool", "arguments", "answer"],
        "additionalProperties": False,
    }


def _sanitize_tool_arguments(spec: ToolSpec, raw_args: Any) -> dict[str, Any]:
    """Validate and filter LLM-supplied arguments against ToolSpec.parameters_schema."""
    if raw_args is None:
        raw_args = {}
    if not isinstance(raw_args, dict):
        raise ValueError(f"Arguments for {spec.name!r} must be a JSON object.")

    schema = spec.parameters_schema or {}
    props = schema.get("properties", {})
    required = schema.get("required", [])
    cleaned: dict[str, Any] = {}

    for key, prop_schema in props.items():
        if key not in raw_args:
            continue
        value = raw_args[key]
        expected_type = prop_schema.get("type")
        allows_null = (
            expected_type == "null"
            or (isinstance(expected_type, list) and "null" in expected_type)
        )
        if value is None:
            if allows_null:
                cleaned[key] = None
            continue
        if expected_type == "array" and isinstance(value, str):
            value = [value]
        cleaned[key] = value

    missing = [key for key in required if key not in cleaned or cleaned[key] in (None, "")]
    if missing:
        raise ValueError(f"Missing required argument(s) for {spec.name!r}: {', '.join(missing)}")

    return cleaned


def _format_tool_descriptions(specs: list[ToolSpec]) -> str:
    lines: list[str] = []
    for spec in specs:
        props = spec.parameters_schema.get("properties", {})
        required = set(spec.parameters_schema.get("required", []))
        arg_parts: list[str] = []
        for name, prop in props.items():
            ptype = prop.get("type", "any")
            req_tag = "required" if name in required else "optional"
            arg_parts.append(f"{name}:{ptype}({req_tag})")
        sig = ", ".join(arg_parts) if arg_parts else "no arguments"
        lines.append(f"- {spec.name}({sig}): {spec.description}")
    return "\n".join(lines)


def _trim_observations(observations: list[str], max_chars: int) -> str:
    """Keep the most recent observations bounded within `max_chars`."""
    kept: list[str] = []
    total = 0
    for obs in reversed(observations):
        if total + len(obs) > max_chars and kept:
            break
        kept.append(obs)
        total += len(obs)
    kept.reverse()
    joined = "\n".join(kept)
    if len(joined) > max_chars:
        return joined[:max_chars]
    return joined


class AgentRunner:
    """Runs a bounded, hardware-guarded local agent loop over ToolRegistry."""

    def __init__(
        self,
        config: TenseyConfig,
        registry: ToolRegistry,
        client: LlamaServerClient,
        *,
        max_tool_output_chars: int | None = None,
        max_history_chars: int | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.client = client
        self.max_tool_output_chars = (
            max_tool_output_chars
            if max_tool_output_chars is not None
            else getattr(config.profile, "max_tool_output_chars", DEFAULT_MAX_TOOL_OUTPUT_CHARS)
        )
        self.max_history_chars = (
            max_history_chars
            if max_history_chars is not None
            else getattr(config.profile, "max_history_chars", DEFAULT_MAX_HISTORY_CHARS)
        )

    def _require_safe_hardware(self) -> None:
        hw = check_hardware(self.config.max_temp_c, self.config.min_avail_ram_mb)
        if not hw.can_run_local:
            raise HardwareGuardError(hw.reason)

    def run(
        self,
        prompt: str,
        *,
        phase: ExecutionPhase = ExecutionPhase.READ_ONLY,
        max_steps: int | None = None,
    ) -> AgentResult:
        """Execute up to `max_steps` bounded LLM turns using routed deterministic tools."""
        effective_max_steps = (
            max_steps
            if max_steps is not None
            else getattr(self.config.profile, "max_steps", DEFAULT_MAX_STEPS)
        )
        if effective_max_steps < 1:
            raise ValueError("max_steps must be at least 1")

        available = self.registry.list_tools(phase)
        routed_names = route_tools(prompt, available, max_tools=2)
        candidate_specs = [
            spec
            for name in routed_names
            if (spec := self.registry.get(name, phase)) is not None
        ]

        self._require_safe_hardware()
        self.client.ensure_running()

        cwd = os.getcwd()
        observations: list[str] = []
        tool_calls: list[ToolCallRecord] = []
        seen_calls: set[tuple[str, str]] = set()
        deterministic_risk: dict[str, Any] | None = None
        force_final = not candidate_specs

        for step in range(1, effective_max_steps + 1):
            self._require_safe_hardware()
            can_call_tool = bool(candidate_specs) and not force_final and step < effective_max_steps

            obs_block = _trim_observations(observations, self.max_history_chars)
            user_prompt = f"CWD: {cwd}\nPhase: {phase.value}\nUser request: {prompt}\n"
            if obs_block:
                user_prompt += f"\nTool observations:\n{obs_block}\n"

            if can_call_tool:
                tools_doc = _format_tool_descriptions(candidate_specs)
                system_prompt = (
                    f"You are tensey, a concise Linux local agent in {phase.value.upper()} mode. "
                    "Use ONLY the listed tools when needed, or return 'final_answer' once every command or target in the user request has been checked. "
                    "If the user asks about multiple commands or targets, call the tool for every unchecked one before returning 'final_answer'. "
                    "When the user asks whether a command is safe, risky, or dangerous and 'evaluate_command_risk' is available, call 'evaluate_command_risk' on that exact command before returning 'final_answer'. "
                    "Never claim a command or script is missing or not found unless you called man_lookup on it first. "
                    "If a tool observation shows found=True or installed=True, summarize what it reports and never claim the command is missing. "
                    "Never invent file paths, numbers, or command flags.\n"
                    f"Available tools:\n{tools_doc}\n"
                    "When action='call_tool', set 'tool' to a tool name, fill 'arguments', and set 'answer' to null. "
                    "When action='final_answer', set 'tool' to null, 'arguments' to {}, and fill 'answer'."
                )
                step_out = self.client.chat_json(
                    system_prompt,
                    user_prompt,
                    _build_step_schema([s.name for s in candidate_specs]),
                    max_tokens=self.config.profile.max_tokens,
                )
                action = step_out.get("action")
                if action == "final_answer":
                    answer = str(step_out.get("answer") or "").strip()
                    if answer:
                        return AgentResult(
                            prompt=prompt,
                            phase=phase.value,
                            routed_tools=routed_names,
                            steps_taken=step,
                            answer=answer,
                            tool_calls=tool_calls,
                            deterministic_risk=deterministic_risk,
                        )
                    force_final = True
                    continue

                tool_name = step_out.get("tool")
                spec = self.registry.get(str(tool_name), phase) if tool_name else None
                if spec is None or spec.name not in routed_names:
                    observations.append(
                        f"[step {step}] Error: tool {tool_name!r} is not available in {phase.value} mode."
                    )
                    force_final = True
                    continue

                try:
                    clean_args = _sanitize_tool_arguments(spec, step_out.get("arguments"))
                except ValueError as exc:
                    tool_calls.append(
                        ToolCallRecord(
                            step=step,
                            tool=spec.name,
                            arguments=step_out.get("arguments") if isinstance(step_out.get("arguments"), dict) else {},
                            output=None,
                            error=str(exc),
                        )
                    )
                    observations.append(f"[step {step}] {spec.name} argument error: {exc}")
                    continue

                call_key = (spec.name, json.dumps(clean_args, sort_keys=True, ensure_ascii=False))
                if call_key in seen_calls:
                    observations.append(
                        f"[step {step}] Note: {spec.name} was already executed with identical arguments; summarize now."
                    )
                    force_final = True
                    continue
                seen_calls.add(call_key)

                try:
                    raw_output = self.registry.execute(spec.name, phase, **clean_args)
                    tool_calls.append(
                        ToolCallRecord(
                            step=step,
                            tool=spec.name,
                            arguments=clean_args,
                            output=raw_output,
                            error=None,
                        )
                    )
                    if spec.name == "evaluate_command_risk" and isinstance(raw_output, dict):
                        deterministic_risk = raw_output
                    compact = compact_tool_output(
                        spec.name,
                        raw_output,
                        max_chars=self.max_tool_output_chars,
                    )
                    observations.append(f"[step {step}] {spec.name} -> {compact}")
                except (
                    SafetyViolationError,
                    FileNotFoundError,
                    NotADirectoryError,
                    ValueError,
                    RuntimeError,
                    OSError,
                ) as exc:
                    tool_calls.append(
                        ToolCallRecord(
                            step=step,
                            tool=spec.name,
                            arguments=clean_args,
                            output=None,
                            error=str(exc),
                        )
                    )
                    observations.append(f"[step {step}] {spec.name} error: {exc}")
                continue

            # Final synthesis turn (max_steps reached, no routed tools, or forced final).
            mode_note = (
                "If the user asked to delete/modify files while in READ_ONLY mode, state clearly "
                "that READ_ONLY mode blocks mutating actions and suggest re-running with --allow-confirm."
                if phase == ExecutionPhase.READ_ONLY
                else "Report accurately whether any mutating action was confirmed or cancelled."
            )
            final_system_prompt = (
                f"You are tensey, a concise Linux local advisor in {phase.value.upper()} mode. "
                "Provide a clear, direct final answer strictly grounded in the observed tool results, covering every command or target observed. "
                "If 'evaluate_command_risk' reported locked=True and safer_alternative=null, state that no safe single-command alternative exists and never invent a recursive chmod/rm command. "
                "If a tool observation shows found=True or installed=True, summarize what it reports and never claim the command is missing. "
                f"Never invent paths, numbers, or command flags. {mode_note}"
            )
            final_out = self.client.chat_json(
                final_system_prompt,
                user_prompt,
                FINAL_ANSWER_SCHEMA,
                max_tokens=self.config.profile.max_tokens,
            )
            return AgentResult(
                prompt=prompt,
                phase=phase.value,
                routed_tools=routed_names,
                steps_taken=step,
                answer=str(final_out.get("answer") or "").strip(),
                tool_calls=tool_calls,
                deterministic_risk=deterministic_risk,
            )

        return AgentResult(
            prompt=prompt,
            phase=phase.value,
            routed_tools=routed_names,
            steps_taken=effective_max_steps,
            answer="Unable to complete request within step limit.",
            tool_calls=tool_calls,
            deterministic_risk=deterministic_risk,
        )

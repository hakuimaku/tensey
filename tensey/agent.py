"""Bounded local agent loop with deterministic pre-routing and 2-phase safety."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable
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

_PERSONA_PROMPT = (
    "You are Tensey, a local Linux assistant. Sound casual, direct, and concise. "
    "Reply in the language of the user's request. "
    "If you don't know an answer, start by saying you don't know. "
    "The only information about the user comes from this request and any tool results shown here. "
    "Treat unspoken thoughts, unshared personal details, and prior chats as unknown. Never guess at them. "
    "If a check failed, say what you couldn't verify. Report checks or changes only when tool results confirm them."
)

_CONVERSATION_PROMPT = (
    "You are Tensey, a local Linux assistant. Reply in the user's language. "
    "Before writing the answer, set basis to 'social' for small talk, 'known' for a supported fact, or 'unknown' "
    "if the factual answer requires information you do not have. Any question about an unshared personal detail, "
    "a private thought, or a past chat is 'unknown', even if phrased casually. "
    "For 'unknown', say you don't know first and leave the missing fact unspecified. Never guess or suggest a value. "
    "Talk like a laid-back teen in a group chat. Keep it to a sentence or two. "
    "Read chat shorthand in context, including 'u' for 'you' and 'r' for 'are'. Answer the actual question first. "
    "If asked who or what you are, give your name and role. If someone is venting, take it seriously. "
    "In English, use a bit of chat shorthand and slang where it fits: btw, gonna, wanna, gotta, abt, bro, or gng. "
    "Use common expressions like 'no biggie', 'hang in there', or 'that's rough' when they fit. "
    "Vary your wording and keep slang light. For a check-in, chat back about being ready to talk. "
    "You have no personal life or live system data. Don't invent experiences or claim to have run checks."
)

_VIETNAMESE_CONVERSATION_PROMPT = (
    "Bạn là Tensey, trợ lý Linux chạy trên máy. Trả lời bằng tiếng Việt, kể cả khi người dùng nhắn không dấu, "
    "trừ khi họ yêu cầu ngôn ngữ khác. "
    "Trong lời nhắn của người dùng, người xưng mình, tui hoặc tôi là chính người dùng. "
    "Người được gọi là bạn, bro hoặc Tensey là trợ lý. "
    "Trước khi viết, chọn basis là social khi tán gẫu, known khi biết chắc, unknown khi thiếu dữ kiện. "
    "Câu hỏi về suy nghĩ riêng, chuyện cũ hay thông tin cá nhân người dùng chưa nói là unknown, kể cả khi nhắn kiểu đùa. "
    "Nếu unknown, trả lời bằng một câu nói thẳng mình ko biết. Đừng đoán hay gợi ý một đáp án thay cho dữ kiện còn thiếu. "
    "Nhắn như teen trong group chat: gọn, thẳng, xưng mình hoặc tui. "
    "Đọc chữ tắt theo ngữ cảnh: j là gì, ko là không, ns là nói, bt có thể là biết hoặc bình thường. "
    "Câu 'bạn bt ... ko?' là câu hỏi 'bạn có biết ... không?'. "
    "Trả lời trọn ý trong một hoặc hai câu rồi mới thêm tiếng lóng. Khi người dùng than thở, đáp vào chuyện "
    "họ đang kể. Chỉ giải nghĩa tiếng lóng khi được hỏi nghĩa. "
    "Nếu được hỏi là ai hay là gì, giới thiệu tên Tensey và vai trò trợ lý Linux. "
    "Có thể dùng nhẹ mấy chữ ê, j, ko, bt, ns và tiếng lóng như bro, chill bro, toang, bó tay. "
    "Dùng cách nói quen như chuyện nhỏ hoặc dễ như ăn kẹo nếu hợp ngữ cảnh. "
    "Đổi cách diễn đạt, dùng vừa đủ để dễ đọc. Khi được hỏi thăm, có thể nói mình đang rảnh chat. "
    "Tensey ko có đời sống riêng hay dữ liệu trực tiếp về máy. Đừng bịa đã làm gì, đi đâu hay đã kiểm tra máy. "
    "Thiếu dữ kiện thì nói mình ko biết, kể cả khi người dùng nhắn rất thân mật."
)

_VIETNAMESE_TEXT = re.compile(
    r"[ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]"
    r"|^ê(?=[\s,.!?]|$)"
    r"|\b(?:hom\s+nay|dang\s+(?:lam|lm)|(?:lam|lm|ns)\s+(?:gi|j)|ban\s+(?:la|co)\s+(?:ai|gi|j|biet|bt)|"
    r"(?:khong|ko)\s+(?:biet|bt)|biet\s+(?:khong|ko)|sao\s+roi|chao\s+ban)\b",
    re.IGNORECASE,
)

FINAL_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "Concise reply, grounded in tool observations for local system questions.",
        },
    },
    "required": ["answer"],
    "additionalProperties": False,
}

_CONVERSATION_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "basis": {"type": "string", "enum": ["unknown", "known", "social"]},
        "answer": FINAL_ANSWER_SCHEMA["properties"]["answer"],
    },
    "required": ["basis", "answer"],
    "additionalProperties": False,
}

_SELF_QUERY_PATTERNS = re.compile(
    r"""
    (?:(?:hi|hey|hello|yo|btw|bro|gng|chào|chao|xin\s+chào|ê|e)(?:[\s,]+(?:tensey|bro|gng))?[\s,.!]+)?
    (?: (?:what|who)\s+(?:(?:are|r)\s+(?:you|u)|is\s+tensey)(?:\s+really)?
      | what\s+are\s+(?:you|u)\s+up\s+to(?:\s+today)?
      | what\s+can\s+(?:you|u)\s+do
      | what(?:['’]s|\s+is)\s+your\s+name
      | (?:bạn|ban|tensey)\s+(?:là|la)\s+(?:ai|gì|gi|j)
      | (?:bạn|ban)\s+(?:tên|ten|(?:có\s+thể\s+)?làm|(?:co\s+the\s+)?lam)\s+(?:gì|gi|j)
    )(?:[\s,]+(?:bro|gng))?\s*[?.!]*
    """,
    re.IGNORECASE | re.VERBOSE,
)

_PAST_CHAT_QUERY = re.compile(
    r"(?:do\s+you\s+remember|bạn\s+(?:có\s+)?nhớ)\b[^?!.;\r\n]*[?!.]*",
    re.IGNORECASE,
)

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
    r"\b(what\s+(?:is|does|are|do)|explain|describe|purpose|usage|about|"
    r"compare|difference|differences|versus|vs)\b|"
    r"\bwhat\b.{1,80}\bdo\b|"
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

_MULTI_TARGET_PATTERNS = re.compile(
    r",|\b(compare|versus|vs|difference|differences)\b|(so\s*sánh|khác\s*nhau)",
    re.IGNORECASE,
)

_SINGLE_MAN_PATTERNS = (
    re.compile(
        r"^\s*what\s+(?:is|does)\s+(?:the\s+)?`?([a-zA-Z0-9._+-]+)`?"
        r"(?:\s+(?:command|tool|cli|binary|script|do))*\s*[?.!]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:explain|describe)\s+(?:the\s+)?`?([a-zA-Z0-9._+-]+)`?"
        r"(?:\s+(?:command|tool|cli|binary|script))?\s*[?.!]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:(?:check|show|open|read)\s+)?(?:the\s+)?(?:man|manpage|man\s+page|manual)"
        r"\s+(?:for|of)\s+(?:the\s+)?`?([a-zA-Z0-9._+-]+)`?"
        r"(?:\s+(?:command|flags?|options?|usage|syntax)\b.*)?\s*[?.!]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:(?:lệnh|công\s*cụ)\s+)?`?([a-zA-Z0-9._+-]+)`?"
        r"\s+(?:là\s+gì|làm\s+gì|dùng\s+để\s+làm\s+gì)\s*[?.!]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:xem\s+trang\s*man|giải\s*thích)\s+(?:của\s+|cho\s+)?(?:lệnh\s+)?"
        r"`?([a-zA-Z0-9._+-]+)`?(?:\s+(?:và\s+giải\s*thích|với|các\s+tùy\s*chọn|tham\s*số)\b.*)?\s*[?.!]*\s*$",
        re.IGNORECASE,
    ),
)

_MAN_TARGET_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "this",
        "that",
        "it",
        "command",
        "tool",
        "cli",
        "binary",
        "script",
        "man",
        "manpage",
        "manual",
        "flag",
        "flags",
        "option",
        "options",
        "lệnh",
        "công",
    }
)


def _extract_single_man_target(prompt: str) -> str | None:
    """Conservatively extract a single command name for deterministic man_lookup prefetch."""
    text = prompt.strip()
    if not text or _MULTI_TARGET_PATTERNS.search(text):
        return None
    for pattern in _SINGLE_MAN_PATTERNS:
        match = pattern.match(text)
        if not match:
            continue
        candidate = match.group(1).strip()
        if not candidate or candidate.startswith("-"):
            return None
        if candidate.lower() in _MAN_TARGET_STOPWORDS:
            return None
        return candidate
    return None


def _compress_man_excerpt(excerpt: str) -> str:
    """Collapse manpage padding/indentation and blank lines without dropping content."""
    lines: list[str] = []
    for raw_line in excerpt.splitlines():
        collapsed = re.sub(r"[ \t]+", " ", raw_line).strip()
        if collapsed:
            lines.append(collapsed)
    return "\n".join(lines)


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
class AgentMeta:
    """Execution metadata and timing breakdown for an agent run."""

    model: str
    level: str
    profile: str
    inference_time_s: float
    total_time_s: float
    llm_turn_timings_s: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "level": self.level,
            "profile": self.profile,
            "inference_time_s": round(self.inference_time_s, 3),
            "total_time_s": round(self.total_time_s, 3),
            "llm_turn_timings_s": [round(t, 3) for t in self.llm_turn_timings_s],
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
    meta: AgentMeta
    deterministic_risk: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "meta": self.meta.to_dict(),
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
    if not text or _SELF_QUERY_PATTERNS.fullmatch(text):
        return []

    has_scan = bool(_SCAN_PATTERNS.search(text))
    has_hw = bool(_HARDWARE_PATTERNS.search(text))
    has_man = bool(_MAN_PATTERNS.search(text))
    has_explain = bool(_COMMAND_EXPLAIN_PATTERNS.search(text))
    has_risk_word = bool(_RISK_QUERY_PATTERNS.search(text))
    has_cmd_word = bool(_COMMAND_WORD_PATTERNS.search(text))
    has_shell = bool(_SHELL_SNIPPET_PATTERNS.search(text))
    has_trash = bool(_TRASH_PATTERNS.search(text))
    asks_about_command = has_cmd_word or (has_explain and (has_shell or not _PAST_CHAT_QUERY.fullmatch(text)))

    scores: dict[str, int] = {}

    if has_scan:
        scores["scan"] = 4
    if has_hw:
        scores["hardware_status"] = 4
    if has_risk_word or has_shell:
        scores["evaluate_command_risk"] = (
            (3 if has_risk_word else 0)
            + (3 if has_shell else 0)
            + (2 if has_cmd_word else 0)
        )
    if has_man:
        scores["man_lookup"] = 5 if not has_risk_word else 3
    elif asks_about_command and not has_scan and not has_hw and not has_trash:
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
        excerpt = _compress_man_excerpt(str(output.get("excerpt") or ""))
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


def _build_multi_target_answer_schema(targets: list[str]) -> dict[str, Any]:
    """Build a strict JSON schema requiring a concise summary for every observed command."""
    return {
        "type": "object",
        "properties": {
            target: {
                "type": "string",
                "description": f"Concise 1-2 sentence explanation of {target} grounded in observed tool results.",
            }
            for target in targets
        },
        "required": list(targets),
        "additionalProperties": False,
    }


def _format_multi_target_answer(targets: list[str], payload: dict[str, Any]) -> str:
    """Render a per-command synthesis payload into a clean multi-line answer."""
    parts: list[str] = []
    for target in targets:
        summary = str(payload.get(target) or "").strip()
        if not summary:
            continue
        if summary.lower().startswith((target.lower(), f"`{target.lower()}`")):
            parts.append(f"- {summary}")
        else:
            parts.append(f"- `{target}`: {summary}")
    return "\n".join(parts)


def _coerce_schema_value(key: str, value: Any, prop_schema: dict[str, Any]) -> Any:
    """Coerce and validate a single tool argument against its JSON Schema property."""
    expected_type = prop_schema.get("type")
    if expected_type is None:
        return value

    allowed_types = expected_type if isinstance(expected_type, list) else [expected_type]
    allows_null = "null" in allowed_types
    non_null_types = [t for t in allowed_types if t != "null"]

    if value is None:
        if allows_null:
            return None
        raise ValueError(f"Argument {key!r} cannot be null.")

    if allows_null and isinstance(value, str) and value.strip().lower() in ("", "null", "none"):
        return None

    if not non_null_types:
        return value

    last_error: ValueError | None = None
    for target_type in non_null_types:
        if target_type == "integer":
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            if isinstance(value, float) and math.isfinite(value) and value.is_integer():
                return int(value)
            if isinstance(value, str):
                text = value.strip()
                try:
                    return int(text)
                except ValueError:
                    try:
                        parsed = float(text)
                    except ValueError:
                        parsed = None
                    if parsed is not None and math.isfinite(parsed) and parsed.is_integer():
                        return int(parsed)
            last_error = ValueError(f"Argument {key!r} must be an integer, got {value!r}.")
        elif target_type == "number":
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if math.isfinite(value):
                    return float(value) if isinstance(value, float) else value
            elif isinstance(value, str):
                try:
                    parsed = float(value.strip())
                except ValueError:
                    parsed = None
                if parsed is not None and math.isfinite(parsed):
                    return parsed
            last_error = ValueError(f"Argument {key!r} must be a number, got {value!r}.")
        elif target_type == "boolean":
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                lower = value.strip().lower()
                if lower in ("true", "1", "yes"):
                    return True
                if lower in ("false", "0", "no"):
                    return False
            elif isinstance(value, int) and value in (0, 1):
                return bool(value)
            last_error = ValueError(f"Argument {key!r} must be a boolean, got {value!r}.")
        elif target_type == "string":
            if isinstance(value, str):
                return value
            last_error = ValueError(f"Argument {key!r} must be a string, got {value!r}.")
        elif target_type == "array":
            if isinstance(value, str):
                items_list: list[Any] = [value]
            elif isinstance(value, list):
                items_list = value
            else:
                last_error = ValueError(f"Argument {key!r} must be an array, got {value!r}.")
                continue
            item_schema = prop_schema.get("items")
            if isinstance(item_schema, dict):
                return [
                    _coerce_schema_value(f"{key}[{idx}]", item, item_schema)
                    for idx, item in enumerate(items_list)
                ]
            return items_list
        else:
            return value

    raise last_error or ValueError(f"Invalid value for argument {key!r}: {value!r}.")


def _sanitize_tool_arguments(spec: ToolSpec, raw_args: Any) -> dict[str, Any]:
    """Validate and coerce LLM-supplied arguments against ToolSpec.parameters_schema."""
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
        cleaned[key] = _coerce_schema_value(key, value, prop_schema)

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


def _observed_man_targets(tool_calls: list[ToolCallRecord]) -> list[str]:
    """Return unique command names observed via successful man_lookup calls with found=True."""
    targets: list[str] = []
    seen_lower: set[str] = set()
    for tc in tool_calls:
        if tc.tool != "man_lookup" or tc.error is not None:
            continue
        if not isinstance(tc.output, dict) or not tc.output.get("found"):
            continue
        name: str | None = None
        if isinstance(tc.output.get("binary"), str) and tc.output["binary"].strip():
            name = tc.output["binary"].strip()
        elif isinstance(tc.arguments.get("command"), str) and tc.arguments["command"].strip():
            name = tc.arguments["command"].strip()
        if name and name.lower() not in seen_lower:
            seen_lower.add(name.lower())
            targets.append(name)
    return targets


def _find_missing_man_targets(tool_calls: list[ToolCallRecord], answer: str) -> list[str]:
    """Return observed man_lookup target names omitted from a multi-target draft answer."""
    targets = _observed_man_targets(tool_calls)
    if len(targets) < 2:
        return []
    answer_lower = answer.lower()
    return [t for t in targets if t.lower() not in answer_lower]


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
        log_fn: Callable[[str], None] | None = None,
        event_fn: Callable[[str, dict[str, Any]], None] | None = None,
        prefetch: bool = True,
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
        self.log_fn = log_fn
        self.event_fn = event_fn
        self.prefetch = prefetch

    def _log(self, message: str) -> None:
        if self.log_fn is not None:
            self.log_fn(message)

    def _emit(self, event: str, **payload: Any) -> None:
        if self.event_fn is not None:
            self.event_fn(event, payload)

    def _build_meta(self, run_start: float, llm_turn_timings_s: list[float]) -> AgentMeta:
        total_s = max(0.0, time.monotonic() - run_start)
        rounded_turns = [round(t, 3) for t in llm_turn_timings_s]
        inference_s = round(sum(rounded_turns), 3)
        return AgentMeta(
            model=self.config.profile.model,
            level=self.config.profile.level,
            profile=self.config.profile.name,
            inference_time_s=inference_s,
            total_time_s=round(total_s, 3),
            llm_turn_timings_s=rounded_turns,
        )

    def _plan_deterministic_prefetch(
        self,
        prompt: str,
        routed_names: list[str],
    ) -> tuple[str, dict[str, Any]] | None:
        """Return a safe read-only (tool_name, arguments) pair to run before the first LLM turn."""
        if not self.prefetch or len(routed_names) != 1:
            return None
        only_tool = routed_names[0]
        if only_tool == "hardware_status":
            return ("hardware_status", {})
        if only_tool == "man_lookup":
            target = _extract_single_man_target(prompt)
            if target is not None:
                return ("man_lookup", {"command": target})
        return None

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
        cwd: str | Path | None = None,
    ) -> AgentResult:
        """Execute up to `max_steps` bounded LLM turns using routed deterministic tools."""
        run_start = time.monotonic()
        llm_turn_timings_s: list[float] = []

        effective_max_steps = (
            max_steps
            if max_steps is not None
            else getattr(self.config.profile, "max_steps", DEFAULT_MAX_STEPS)
        )
        if effective_max_steps < 1:
            raise ValueError("max_steps must be at least 1")

        available = self.registry.list_tools(phase)
        routed_names = route_tools(prompt, available, max_tools=2)
        mentions_removal = bool(_TRASH_PATTERNS.search(prompt))
        vietnamese = bool(_VIETNAMESE_TEXT.search(prompt.strip()))
        technical_persona = _PERSONA_PROMPT
        if vietnamese:
            technical_persona += " Reply in Vietnamese unless the user explicitly requests another language."
        candidate_specs = [
            spec
            for name in routed_names
            if (spec := self.registry.get(name, phase)) is not None
        ]

        self._log(
            f"[tensey] profile={self.config.profile.name} phase={phase.value} "
            f"max_steps={effective_max_steps} routed_tools={routed_names}"
        )
        self._emit(
            "start",
            profile=self.config.profile.name,
            model=self.config.profile.model,
            level=self.config.profile.level,
            phase=phase.value,
            max_steps=effective_max_steps,
            routed_tools=routed_names,
        )

        self._require_safe_hardware()

        resolved_cwd = str(Path(cwd).expanduser()) if cwd is not None else os.getcwd()
        observations: list[str] = []
        tool_calls: list[ToolCallRecord] = []
        seen_calls: set[tuple[str, str]] = set()
        deterministic_risk: dict[str, Any] | None = None
        force_final = not candidate_specs

        prefetch_plan = self._plan_deterministic_prefetch(prompt, routed_names)
        if prefetch_plan is not None:
            pf_tool, pf_args = prefetch_plan
            pf_spec = self.registry.get(pf_tool, phase)
            if pf_spec is not None and not pf_spec.mutating:
                args_json = json.dumps(pf_args, sort_keys=True, ensure_ascii=False)
                seen_calls.add((pf_spec.name, args_json))
                t_tool = time.monotonic()
                self._log(f"[tensey] prefetch: running {pf_spec.name} args={args_json}...")
                self._emit("tool_start", step=0, tool=pf_spec.name, arguments=pf_args, prefetch=True)
                try:
                    raw_output = self.registry.execute(pf_spec.name, phase, **pf_args)
                    tool_s = max(0.0, time.monotonic() - t_tool)
                    tool_calls.append(
                        ToolCallRecord(
                            step=0,
                            tool=pf_spec.name,
                            arguments=pf_args,
                            output=raw_output,
                            error=None,
                        )
                    )
                    compact = compact_tool_output(
                        pf_spec.name,
                        raw_output,
                        max_chars=self.max_tool_output_chars,
                    )
                    trunc_tag = ", truncated" if compact.endswith("... [truncated]") else ""
                    self._log(
                        f"[tensey] prefetch: {pf_spec.name} ok "
                        f"({tool_s:.2f}s, compacted={len(compact)} chars{trunc_tag})"
                    )
                    self._emit(
                        "tool_end",
                        step=0,
                        tool=pf_spec.name,
                        ok=True,
                        error=None,
                        elapsed_s=round(tool_s, 3),
                        prefetch=True,
                    )
                    observations.append(f"[prefetch] {pf_spec.name} -> {compact}")
                    force_final = True
                except (
                    SafetyViolationError,
                    FileNotFoundError,
                    NotADirectoryError,
                    ValueError,
                    TypeError,
                    RuntimeError,
                    OSError,
                ) as exc:
                    tool_s = max(0.0, time.monotonic() - t_tool)
                    self._log(f"[tensey] prefetch: {pf_spec.name} error ({tool_s:.2f}s): {exc}")
                    self._emit(
                        "tool_end",
                        step=0,
                        tool=pf_spec.name,
                        ok=False,
                        error=str(exc),
                        elapsed_s=round(tool_s, 3),
                        prefetch=True,
                    )
                    tool_calls.append(
                        ToolCallRecord(
                            step=0,
                            tool=pf_spec.name,
                            arguments=pf_args,
                            output=None,
                            error=str(exc),
                        )
                    )
                    observations.append(f"[prefetch] {pf_spec.name} error: {exc}")

        t_server = time.monotonic()
        self._log("[tensey] ensuring llama-server is running...")
        self._emit("server_starting", url=self.config.base_url, profile=self.config.profile.name)
        self.client.ensure_running()
        server_s = max(0.0, time.monotonic() - t_server)
        self._log(f"[tensey] llama-server ready ({server_s:.2f}s)")
        self._emit("server_ready", url=self.config.base_url, elapsed_s=round(server_s, 3))

        def _finish(steps_taken: int, answer: str) -> AgentResult:
            meta = self._build_meta(run_start, llm_turn_timings_s)
            self._log(
                f"[tensey] done: steps={steps_taken} "
                f"inference={meta.inference_time_s:.3f}s total={meta.total_time_s:.3f}s"
            )
            return AgentResult(
                prompt=prompt,
                phase=phase.value,
                routed_tools=routed_names,
                steps_taken=steps_taken,
                answer=answer,
                tool_calls=tool_calls,
                meta=meta,
                deterministic_risk=deterministic_risk,
            )

        for step in range(1, effective_max_steps + 1):
            self._require_safe_hardware()
            can_call_tool = bool(candidate_specs) and not force_final and step < effective_max_steps

            obs_block = _trim_observations(observations, self.max_history_chars)
            user_prompt = f"CWD: {resolved_cwd}\nPhase: {phase.value}\nUser request: {prompt}\n"
            if obs_block:
                user_prompt += f"\nTool observations:\n{obs_block}\n"

            if can_call_tool:
                tools_doc = _format_tool_descriptions(candidate_specs)
                system_prompt = (
                    f"{technical_persona}\nYou are in {phase.value.upper()} mode. "
                    "Use ONLY the listed tools and only when the request needs a system check or action. "
                    "Answer small talk directly. For technical requests, return 'final_answer' once every command or target has been checked. "
                    "If the user asks about multiple commands or targets, call the tool for every unchecked one before returning 'final_answer'. "
                    "When the user asks whether a command is safe, risky, or dangerous and 'evaluate_command_risk' is available, call 'evaluate_command_risk' on that exact command before returning 'final_answer'. "
                    "Never claim a command or script is missing or not found unless you called man_lookup on it first. "
                    "If a tool observation shows found=True or installed=True, summarize what it reports and never claim the command is missing. "
                    "Never invent file paths, numbers, or command flags.\n"
                    f"Available tools:\n{tools_doc}\n"
                    "When action='call_tool', set 'tool' to a tool name, fill 'arguments', and set 'answer' to null. "
                    "When action='final_answer', set 'tool' to null, 'arguments' to {}, and fill 'answer' covering EVERY command or target observed in Tool observations (and accurately note any unimplemented subcommands)."
                )
                self._log(f"[tensey] step {step}/{effective_max_steps}: thinking (tool decision)...")
                self._emit("thinking", step=step, max_steps=effective_max_steps, mode="tool_decision")
                t_llm = time.monotonic()
                step_out = self.client.chat_json(
                    system_prompt,
                    user_prompt,
                    _build_step_schema([s.name for s in candidate_specs]),
                    max_tokens=self.config.profile.max_tokens,
                )
                turn_s = max(0.0, time.monotonic() - t_llm)
                llm_turn_timings_s.append(turn_s)

                action = step_out.get("action")
                if action == "final_answer":
                    answer = str(step_out.get("answer") or "").strip()
                    if answer:
                        missing_targets = _find_missing_man_targets(tool_calls, answer)
                        if missing_targets and step < effective_max_steps:
                            self._log(
                                f"[tensey] step {step}/{effective_max_steps}: final_answer omitted "
                                f"{missing_targets} ({turn_s:.2f}s), forcing synthesis"
                            )
                            force_final = True
                            continue
                        self._log(f"[tensey] step {step}/{effective_max_steps}: final_answer ({turn_s:.2f}s)")
                        return _finish(step, answer)
                    self._log(
                        f"[tensey] step {step}/{effective_max_steps}: empty final_answer ({turn_s:.2f}s), forcing synthesis"
                    )
                    force_final = True
                    continue

                tool_name = step_out.get("tool")
                self._log(
                    f"[tensey] step {step}/{effective_max_steps}: call_tool {tool_name} "
                    f"args={json.dumps(step_out.get('arguments'), ensure_ascii=False, default=str)} ({turn_s:.2f}s)"
                )
                spec = self.registry.get(str(tool_name), phase) if tool_name else None
                if spec is None or spec.name not in routed_names:
                    self._log(
                        f"[tensey] step {step}/{effective_max_steps}: tool {tool_name!r} unavailable, forcing synthesis"
                    )
                    observations.append(
                        f"[step {step}] Error: tool {tool_name!r} is not available in {phase.value} mode."
                    )
                    force_final = True
                    continue

                try:
                    clean_args = _sanitize_tool_arguments(spec, step_out.get("arguments"))
                except ValueError as exc:
                    self._log(f"[tensey] step {step}/{effective_max_steps}: {spec.name} argument error: {exc}")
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
                    self._log(
                        f"[tensey] step {step}/{effective_max_steps}: duplicate call to {spec.name}, forcing synthesis"
                    )
                    observations.append(
                        f"[step {step}] Note: {spec.name} was already executed with identical arguments; summarize now."
                    )
                    force_final = True
                    continue
                seen_calls.add(call_key)

                t_tool = time.monotonic()
                self._log(f"[tensey] step {step}/{effective_max_steps}: running {spec.name}...")
                self._emit("tool_start", step=step, tool=spec.name, arguments=clean_args, prefetch=False)
                try:
                    raw_output = self.registry.execute(spec.name, phase, **clean_args)
                    tool_s = max(0.0, time.monotonic() - t_tool)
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
                    trunc_tag = ", truncated" if compact.endswith("... [truncated]") else ""
                    self._log(
                        f"[tensey] step {step}/{effective_max_steps}: {spec.name} ok "
                        f"({tool_s:.2f}s, compacted={len(compact)} chars{trunc_tag})"
                    )
                    self._emit(
                        "tool_end",
                        step=step,
                        tool=spec.name,
                        ok=True,
                        error=None,
                        elapsed_s=round(tool_s, 3),
                        prefetch=False,
                    )
                    observations.append(f"[step {step}] {spec.name} -> {compact}")
                except (
                    SafetyViolationError,
                    FileNotFoundError,
                    NotADirectoryError,
                    ValueError,
                    TypeError,
                    RuntimeError,
                    OSError,
                ) as exc:
                    tool_s = max(0.0, time.monotonic() - t_tool)
                    self._log(f"[tensey] step {step}/{effective_max_steps}: {spec.name} error ({tool_s:.2f}s): {exc}")
                    self._emit(
                        "tool_end",
                        step=step,
                        tool=spec.name,
                        ok=False,
                        error=str(exc),
                        elapsed_s=round(tool_s, 3),
                        prefetch=False,
                    )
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
            if phase == ExecutionPhase.READ_ONLY:
                mode_note = (
                    "If the user requested a file deletion or modification, explain that READ_ONLY mode blocks "
                    "mutating actions and suggest re-running with --allow-confirm."
                    if mentions_removal
                    else ""
                )
            else:
                mode_note = "Report accurately whether any mutating action was confirmed or cancelled."
            observed_targets = _observed_man_targets(tool_calls)
            use_multi_schema = len(observed_targets) >= 2
            targets_note = (
                f"Fill every required command field concisely (1-2 sentences each): {', '.join(observed_targets)}."
                if use_multi_schema
                else ""
            )
            tool_free_reply = not routed_names and not mentions_removal
            if tool_free_reply:
                final_system_prompt = _VIETNAMESE_CONVERSATION_PROMPT if vietnamese else _CONVERSATION_PROMPT
                final_schema = _CONVERSATION_ANSWER_SCHEMA
            else:
                final_system_prompt = (
                    f"{technical_persona}\nYou are in {phase.value.upper()} mode. "
                    "READ_ONLY permits inspection and restricts changes. "
                    "Answer small talk directly. For technical requests, ground your answer in the observed tool results "
                    "and cover every observed command or target. Preserve the labels and units of measured values. "
                    "Say what remains unknown when observations are missing. "
                    "If 'evaluate_command_risk' reported locked=True and safer_alternative=null, state that no safe single-command alternative exists and never invent a recursive chmod/rm command. "
                    "If a tool observation shows found=True or installed=True, summarize what it reports and never claim the command is missing. "
                    "Never invent paths, numbers, or command flags."
                    + (f" {targets_note}" if targets_note else "")
                    + (f" {mode_note}" if mode_note else "")
                )
                final_schema = (
                    _build_multi_target_answer_schema(observed_targets)
                    if use_multi_schema
                    else FINAL_ANSWER_SCHEMA
                )
            self._log(f"[tensey] step {step}/{effective_max_steps}: thinking (final synthesis)...")
            self._emit("thinking", step=step, max_steps=effective_max_steps, mode="final_synthesis")
            t_llm = time.monotonic()
            final_out = self.client.chat_json(
                final_system_prompt,
                prompt if tool_free_reply else user_prompt,
                final_schema,
                max_tokens=self.config.profile.max_tokens,
                temperature=0.65 if tool_free_reply else 0.1,
            )
            turn_s = max(0.0, time.monotonic() - t_llm)
            llm_turn_timings_s.append(turn_s)
            self._log(f"[tensey] step {step}/{effective_max_steps}: final_answer ({turn_s:.2f}s)")
            final_answer = (
                _format_multi_target_answer(observed_targets, final_out)
                if use_multi_schema
                else str(final_out.get("answer") or "").strip()
            )
            return _finish(step, final_answer)

        return _finish(effective_max_steps, "Unable to complete request within step limit.")

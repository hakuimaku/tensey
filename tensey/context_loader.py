"""Repo-managed persona, trend, and HakuSpace knowledge context loader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from tensey.models import supports_expanded_agent_context
from tensey.hakuspace_knowledge import HakuSpaceKnowledge, MAX_QUERY, SLUG, lookup, script_query


CONTEXT_DIR = Path(__file__).resolve().parent / "context"
PERSONA_FILE = CONTEXT_DIR / "persona.md"
CHAT_PERSONA_FILE = CONTEXT_DIR / "chat_persona.md"
TRENDS_FILE = CONTEXT_DIR / "trends.md"
HAKUSPACE_FILE = CONTEXT_DIR / "hakuspace.md"

VALID_PERSONA_MODES = ("auto", "on", "off")
DEFAULT_MAX_PERSONA_CHARS = 2200
DEFAULT_MAX_TRENDS_CHARS = 450

_TOPIC_ALIASES: dict[str, tuple[str, ...]] = {
    "overview": ("overview", "intro", "about", "what", "là gì", "giới thiệu", "tổng quan", "hakuspace"),
    "modes": ("mode", "modes", "hikai", "classic", "quickshell", "waybar", "rofi", "swaync", "shell", "backend", "chế độ"),
    "scripts": ("script", "scripts", "core", "facade", "shared", "lib", "bin", "kịch bản", "lệnh", "ctl"),
    "configs": ("config", "configs", "dotfile", "dotfiles", "hakucfg", "once_configs", "cấu hình", "file", "quản lý"),
    "management": ("install", "update", "link", "unlink", "rollback", "doctor", "packages", "cài đặt", "cập nhật", "quản trị"),
    "keybindings": ("keybind", "keybinds", "keybinding", "hotkey", "shortcut", "phím tắt", "bind"),
    "troubleshooting": ("troubleshoot", "troubleshooting", "debug", "fix", "error", "log", "recover", "lỗi", "sửa lỗi"),
}


def resolve_persona_policy(model: str, level: str, override: str = "auto") -> str:
    """Return effective persona policy: 'always', 'chat_only', or 'off'."""
    norm = (override or "auto").strip().lower()
    if norm in ("on", "always", "true", "1"):
        return "always"
    if norm in ("off", "none", "false", "0"):
        return "off"
    if supports_expanded_agent_context(model, level):
        return "always"
    return "chat_only"


def _read_clean_lines(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    lines = [
        line.strip()
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return "\n".join(lines)


def persona_char_budget(ctx_size: int) -> int:
    """Scale the persona prompt budget to the model context window."""
    if ctx_size <= 2048:
        return 1300
    if ctx_size <= 3072:
        return 1700
    return DEFAULT_MAX_PERSONA_CHARS


def _truncate_at_line(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    newline = cut.rfind("\n")
    return (cut[:newline] if newline > 0 else cut).rstrip()


def load_persona_text(
    *,
    persona_file: Path = PERSONA_FILE,
    max_chars: int = DEFAULT_MAX_PERSONA_CHARS,
) -> str:
    """Load repo-managed persona instructions, trimmed on whole-line boundaries (priority order)."""
    return _truncate_at_line(_read_clean_lines(persona_file), max_chars)


def load_trends_text(
    *,
    trends_file: Path = TRENDS_FILE,
    max_chars: int = DEFAULT_MAX_TRENDS_CHARS,
) -> str:
    """Load repo-managed trend snippets; returns empty string when file has no active lines."""
    text = _read_clean_lines(trends_file)
    if not text:
        return ""
    if len(text) > max_chars:
        return text[:max_chars].rstrip()
    return text


def build_persona_block(
    *,
    persona_file: Path = PERSONA_FILE,
    trends_file: Path = TRENDS_FILE,
    max_persona_chars: int = DEFAULT_MAX_PERSONA_CHARS,
) -> str:
    """Build the combined persona + optional trends prompt block."""
    persona = load_persona_text(persona_file=persona_file, max_chars=max_persona_chars)
    if not persona:
        return ""
    parts = [f"Persona & style:\n{persona}"]
    trends = load_trends_text(trends_file=trends_file)
    if trends:
        parts.append(f"Trends/jokes you may weave in naturally:\n{trends}")
    return "\n\n".join(parts)


def load_hakuspace_sections(
    hakuspace_file: Path = HAKUSPACE_FILE,
) -> dict[str, str]:
    """Parse section-indexed HakuSpace knowledge from markdown (`## <section>`)."""
    if not hakuspace_file.is_file():
        return {}
    try:
        raw = hakuspace_file.read_text(encoding="utf-8")
    except OSError:
        return {}

    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in raw.splitlines():
        match = re.match(r"^##\s+([a-zA-Z0-9_-]+)\s*$", line.strip())
        if match:
            current = match.group(1).strip().lower()
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)

    return {
        key: "\n".join(lines).strip()
        for key, lines in sections.items()
        if "\n".join(lines).strip()
    }


def query_hakuspace_info(
    topic: str | None = None,
    *,
    hakuspace_file: Path = HAKUSPACE_FILE,
    max_chars: int = 1600,
    knowledge: HakuSpaceKnowledge | None = None,
) -> dict[str, Any]:
    """Use owned script metadata for catalog queries and curated context for portable topics."""
    request = topic or "overview"
    local = None
    term = request.strip().lower()
    if script_query(request) or (SLUG.fullmatch(term) and term not in {*_TOPIC_ALIASES, "all", "index", "hakuspace"}):
        reader = knowledge if knowledge is not None else HakuSpaceKnowledge()
        local = lookup(reader.index, request)
        if local["status"] != "provider_absent":
            return {"found": local["found"], "topic": request[:MAX_QUERY], "matched_topics": [],
                    "available_topics": [], "source": local["source"], "knowledge": local}
    sections = load_hakuspace_sections(hakuspace_file=hakuspace_file)
    available = list(sections.keys())
    if not sections:
        return {
            "found": False,
            "topic": topic or "overview",
            "matched_topics": [],
            "available_topics": [],
            "content": "",
            "source": "packaged_hakuspace_context",
        }

    raw_query = request[:MAX_QUERY].strip().lower()
    matched: list[str] = []

    if not raw_query or raw_query in ("all", "index", "overview", "hakuspace"):
        matched = ["overview"] if "overview" in sections else available[:1]
    elif raw_query in sections:
        matched = [raw_query]
    else:
        tokens = [tok for tok in re.split(r"[\s,;/|]+", raw_query) if tok]
        alias_hits: list[str] = []
        body_hits: list[str] = []
        for sec_name in available:
            aliases = _TOPIC_ALIASES.get(sec_name, (sec_name,))
            if any(alias in raw_query for alias in aliases):
                alias_hits.append(sec_name)
                continue
            body_lower = sections[sec_name].lower()
            if tokens and any(tok in body_lower for tok in tokens if len(tok) >= 3):
                body_hits.append(sec_name)
        matched = alias_hits + body_hits

    if not matched:
        matched = ["overview"] if "overview" in sections else available[:1]

    # Keep at most 2 sections so output fits comfortably inside small context budgets.
    selected = matched[:2]
    chunks = [f"[{name}]\n{sections[name]}" for name in selected]
    content = "\n\n".join(chunks)
    if len(content) > max_chars:
        content = content[: max(0, max_chars - 15)].rstrip() + "... [truncated]"

    return {
        "found": True,
        "topic": request[:MAX_QUERY],
        "matched_topics": selected,
        "available_topics": available,
        "content": content,
        "source": "packaged_hakuspace_context",
        **({"local_status": local["status"]} if local is not None else {}),
    }

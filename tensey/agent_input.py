"""Bounded natural-language matching, separate from original tool arguments."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from tensey.hakuspace_knowledge import normalized

MAX_INPUT_SAMPLE = 2048

# Keep a boundary between words on opposite sides of a literal. Rejoining them
# can accidentally turn unrelated prose into a multiword Settings alias.
_LITERAL = re.compile(
    r'```[\s\S]*?(?:```|$)|`[^`]*(?:`|$)|"[^"]*(?:"|$)|(?<!\w)\'[^\']*(?:\'|$)'
    r'|(?<!\S)(?:--?\w|\$|\S*[/_=]|\S+\.\w)\S*'
    r'|\b\d+(?:\.\d+)?\s*(?:K|°C|MiB|GiB|px|ms|%)?(?!\w)',
    re.IGNORECASE,
)
_COMMAND_CONTEXT = re.compile(
    r"\b(?:man(?! hinh)|manpage|command|lenh|linux|sudo|bash|zsh|help|cli|binary)\b"
    r"|^(?:nl literal|echo|cat|printf|shell|ls|grep|find|env|(?:which|type) nl)\b"
)
_VI_TEXT = re.compile(
    r"[ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]"
    r"|^ê\b|\b(?:cách|cài|trên|quét|giúp|gì|mình|báo|xóa|xoá|kiểm|lỗi|có|chào|âm|bật|tắt)\b",
    re.IGNORECASE,
)
_VI_PHRASE = re.compile(
    r"\b(?:la (?:gi|j)|(?:lam|lm)(?: viec)? (?:gi|j)|(?:ban|bro) (?:bt|biet) (?:minh|tui|toi)|"
    r"hom nay|dang (?:lam|lm|bat|tat)|ns (?:gi|j)|ban (?:la|co) (?:ai|gi|j|biet|bt)|"
    r"(?:khong|ko) (?:biet|bt)|biet (?:khong|ko)|sao roi|chao ban|xin chao|"
    r"cach cai|lam sao|huong dan|bao nhieu|nhu the nao|nhiet do|am luong|anh sang dem|"
    r"kiem tra|gia tri|mac dinh|hien tai|cai dat|cau hinh|cho xem|xem (?:hs|hikai|hakuspace|literal)|mo ta|giai thich|"
    r"chinh|(?:bat|tat) (?:hikai|nightlight|nl|dockbar|am thanh)|quet|khong|ntn|"
    r"dat (?:hs|hikai|hakuspace|literal)|duoc ko|co dang|bi loi|cong agent|phong chu)\b"
)
_SHELL_CUES = frozenset(("nightlight", "night", "nl", "hikai", "hakuspace", "cava", "dockbar",
                        "wallpaper", "font", "settings", "agent", "sfx", "sound", "chinh", "nhiet", "am", "cong"))
_VI_SHORT = {"ntn": "nhu the nao", "ko": "khong", "lm": "lam", "j": "gi", "bt": "biet"}


@dataclass(frozen=True)
class AgentInput:
    raw: str
    matching: str
    vietnamese: bool


def _mask_literal(match: re.Match[str]) -> str:
    token = match[0]
    if token[0] in ("'", '"') and token.endswith(token[0]):
        label = token[1:-1]
        if re.fullmatch(r"[^\W\d_]+(?: +[^\W\d_]+)*", label) and not _COMMAND_CONTEXT.search(normalized(label)):
            return f" {label} "
    return " literal "


def process_input(prompt: str | AgentInput) -> AgentInput:
    if isinstance(prompt, AgentInput):
        return prompt
    sample = unicodedata.normalize("NFC", prompt[:MAX_INPUT_SAMPLE])
    prose = _LITERAL.sub(_mask_literal, sample)
    folded = normalized(prose)
    # A translated gloss can name a setting without changing the language
    # of the surrounding question. Retain the gloss for matching.
    language_text = re.sub(r"\([^()]{1,96}\)", " ", prose)
    if not re.match(r"^\s*(?:how|what|which|where|can you|could you|please|show|read|check)\b", language_text, re.I):
        language_text = prose
    vietnamese = bool(_VI_TEXT.search(language_text) or _VI_PHRASE.search(normalized(language_text)))
    if _COMMAND_CONTEXT.search(folded) or re.search(r"[;|&<>]", sample):
        return AgentInput(prompt, folded, vietnamese)

    tokens = folded.split()
    words = set(tokens)
    scoped = bool(words & {"hakuspace", "hikai"}) or ("hs" in words and bool(words & _SHELL_CUES))
    expansions = {"nightlight": "night light"}
    if scoped:
        expansions.update(hs="hakuspace", nl="night light")
    if "ko" in words and words & _SHELL_CUES:
        vietnamese = True
    if vietnamese:
        expansions.update(_VI_SHORT)
    matching = " ".join(expansions.get(word, word) for word in tokens)
    matching = re.sub(r"\bnight light temp\b", "night light temperature", matching)
    return AgentInput(prompt, matching, vietnamese)

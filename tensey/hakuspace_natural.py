"""Natural HakuSpace fallback. Only V6 read handlers can supply evidence."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from tensey.agent_input import MAX_INPUT_SAMPLE, AgentInput
from tensey.hakuspace_concepts import NIGHT_LIGHT, SCREENSHOT, ConceptIndex
from tensey.hakuspace_knowledge import SCRIPT, SCRIPT_COMMAND, KnowledgeIndex, normalized
from tensey.hakuspace_response import MESSAGES, render_guide
from tensey.hakuspace_settings import (
    SETTING_MENTION, SETTINGS_WORDS, SHELL_WORDS, SettingsIntent, is_settings_mutation, setting_view,
)

_HINTS = ConceptIndex.routing_hints()
_OUTSIDE = re.compile(
    r"\b(?:man(?! hinh)|manpage|linux|command|lenh|bash|sudo|echo|printf|scan|quet|folder|directory|thu muc|"
    r"story|poem|translate|dich|safe|risk|risky|dangerous|nguy hiem|an toan|delete|trash|remove|xoa|cpu|gpu|process|service)\b"
)
_GUIDANCE = re.compile(r"\b(?:how (?:do|can|to|should|would)|cach|huong dan|lam sao|nhu the nao|the nao)\b")
_STATE = re.compile(r"\b(?:status|trang thai|dang (?:bat|tat)|co (?:bat|tat) khong|(?:is|whether) .+ (?:enabled|disabled|on|off|active|running))\b")
_TEMPERATURE = re.compile(r"\b(?:temp|temperature|warmth|how warm|nhiet do|kelvin)\b")
_TROUBLE = re.compile(r"\b(?:bi loi|gap loi|khong hoat dong|khong chay|broken|stopped working|not working|troubleshoot|error)\b")
_QUANTITY = re.compile(r"(?<![\w.+-])([0-9]{1,6})(?:\s*)(kelvin|K|%|px|MiB|ms|s)?(?!\w|\.\d)", re.I)


@dataclass(frozen=True)
class NaturalRoute:
    intent: str
    tool: str
    key: str | None = None
    setting: str | None = None
    script: str | None = None
    fuzzy: bool = False
    value: int | None = None
    unit: str | None = None
    view: str = "current"

    def read_intent(self, vietnamese: bool) -> SettingsIntent:
        if self.intent not in ("GET", "DESCRIBE") or self.setting is None:
            raise ValueError("Expected a read proposal")
        return SettingsIntent(self.intent.lower(), (self.setting,), view=self.view, vietnamese=vietnamese)


# Terms may be separated by articles or a product name. Require the
# subject and property together, and leave coordinated queries to the resolver.
_CONTEXT_SETTINGS = {
    "theme.font.size": (r"co chu",),
    "shell.dock.iconSize": (r"dock", r"icons?|bieu tuong", r"size|dimensions?|large|big|kich thuoc|co (?:icon|bieu tuong)"),
    "wallpaper.playback.loop": (r"wallpaper|hinh nen", r"loop|repeat|replay|lap lai"),
    "agent.env.maxTempC": (r"agent|assistant|tensey|tro ly", r"temperature|nhiet do", r"limit|threshold|nguong|gioi han"),
}


def _context_read(request: AgentInput, existing: SettingsIntent | None) -> NaturalRoute | None:
    text = request.matching
    raw = unicodedata.normalize("NFC", request.raw)
    if (existing and existing.status == "read_only") or is_settings_mutation(raw, normalized(raw)):
        return None
    # Accent folding conflates the size noun "cỡ" with the verb "có".
    if re.search(r"\bcó (?:chữ|icon|biểu tượng)\b", raw, re.I):
        return None
    if re.search(r"\b(?:radius|ban kinh|bo goc)\b", text) and re.search(r"\b(?:or|hay|hoac)\b", text):
        return NaturalRoute("CLARIFY", "hakuspace_settings")
    if (len(text.split()) > 24 or re.search(r"\b(?:and|va|or|hay|hoac|literal)\b", text)
            or _GUIDANCE.search(text) or _TROUBLE.search(text)):
        return None
    matches = [sid for sid, patterns in _CONTEXT_SETTINGS.items()
               if all(re.search(r"\b(?:" + pattern + r")\b", text) for pattern in patterns)]
    if len(matches) != 1:
        return None
    sid = matches[0]
    # A configured thermal limit is a preference, distinct from the range
    # of allowed values for that preference.
    words = re.sub(r"\bgioi han nhiet do\b", "nhiet do", text) if sid == "agent.env.maxTempC" else text
    op, view = setting_view(words, (sid,))
    return NaturalRoute(op.upper(), "hakuspace_settings", sid, sid, view=view)


def propose_route(request: AgentInput, existing: SettingsIntent | None) -> NaturalRoute | None:
    """Leave exact IDs, scripts, multi-reads, literal syntax and hard V6 exclusions alone."""
    raw, text = request.raw, request.matching
    if (len(raw) > MAX_INPUT_SAMPLE or SCRIPT.search(raw) or SETTING_MENTION.search(raw)
            or SCRIPT_COMMAND.fullmatch(raw.strip().rstrip("?")) or _OUTSIDE.search(text)
            or re.search(r"[`|;&$<>/\\=]|(?:^|\s)--?\w", raw)):
        return None
    if existing and (existing.alias or existing.ids or existing.op == "capabilities"
                     or existing.status not in ("read_only", "ambiguous_setting", "unsupported_setting")):
        return None
    scoped = bool(SHELL_WORDS.search(text))
    if not scoped and not re.search(r"\b(?:night\w*|blue light filter|eye comfort|anh sang dem|loc anh sang xanh|lam am man hinh)\b", text):
        return None
    ranking = _HINTS.rank(request)
    if ranking.ambiguous and ranking.matches[0].score >= 70:
        return NaturalRoute("CLARIFY", "hakuspace_settings")
    match = ranking.best
    if not match:
        return _context_read(request, existing) if scoped else None
    concept = match.concept
    if not scoped and concept.key != NIGHT_LIGHT:
        return None

    quantities = _QUANTITY.findall(raw)
    value, unit = None, None
    if len(quantities) == 1:
        number, suffix = quantities[0]
        value, unit = int(number), suffix or None

    op, view = setting_view(text, (concept.setting,))
    if _TROUBLE.search(text):
        intent = "TROUBLESHOOT"
    elif _GUIDANCE.search(text):
        intent = "HOW_TO"
    elif _STATE.search(text):
        if match.fuzzy or concept.key != NIGHT_LIGHT:
            return NaturalRoute("CLARIFY", "hakuspace_settings")
        intent = "STATUS"
    elif concept.setting and view in ("default", "constraints") and value is None:
        if concept.key == NIGHT_LIGHT and not _TEMPERATURE.search(text):
            return NaturalRoute("CLARIFY", "hakuspace_settings")
        intent = "DESCRIBE"
    elif re.search(r"\b(?:bat|enable|turn on)\b", text):
        intent = "ENABLE"
    elif re.search(r"\b(?:tat|disable|turn off)\b", text):
        intent = "DISABLE"
    elif quantities or re.search(r"\b(?:change|adjust|chinh|dat|set|toggle|switch|reset)\b", text) and not (
        text.startswith(("what ", "how ", "is ")) and text.endswith((" set", " set to"))
    ):
        intent = "SET"
    elif re.search(r"\b(?:script|scripts|controller)\b", text):
        intent = "LOOKUP"
    elif concept.key == NIGHT_LIGHT:
        intent = op.upper() if _TEMPERATURE.search(text) else "EXPLAIN"
    elif concept.key == SCREENSHOT:
        intent = "EXPLAIN"
    elif match.fuzzy and concept.setting:
        intent = op.upper()
    else:
        return None

    if existing and existing.status == "read_only" and intent not in ("HOW_TO", "SET", "ENABLE", "DISABLE"):
        return None
    if match.fuzzy and intent in ("SET", "ENABLE", "DISABLE"):
        return NaturalRoute("CLARIFY", "hakuspace_settings")
    if intent in ("EXPLAIN", "HOW_TO", "TROUBLESHOOT", "LOOKUP"):
        if not concept.script:
            return None
        tool = "hakuspace_info"
    else:
        if not concept.setting:
            return None
        tool = "hakuspace_settings"
    return NaturalRoute(intent, tool, concept.key, concept.setting, concept.script, match.fuzzy, value, unit, view)


def needs_catalog(request: AgentInput, settings: SettingsIntent | None) -> bool:
    """Reserve complete provider discovery for explicitly scoped unresolved label reads."""
    text = request.matching
    return bool(settings and settings.status in ("unsupported_setting", "ambiguous_setting")
                and not settings.ids and not settings.alias and SETTINGS_WORDS.search(text)
                and SHELL_WORDS.search(text) and not _OUTSIDE.search(text)
                and re.match(r"^(?:show|read|get|check|what is|xem|cho xem|kiem tra|gia tri) ", text)
                and not re.search(r"\b(?:default|runtime|effective|mac dinh|constraints|range|literal|and|va)\b", text))


def catalog_read(request: AgentInput, snapshot: KnowledgeIndex | None, catalog: dict) -> NaturalRoute | None:
    best = ConceptIndex(snapshot, catalog).rank(request).best
    if not best or not best.concept.setting or len(best.phrase.split()) < 2:
        return None
    op, view = setting_view(request.matching, (best.concept.setting,))
    return NaturalRoute(op.upper(), "hakuspace_settings", best.concept.key, best.concept.setting,
                        fuzzy=best.fuzzy, view=view)


def guide_answer(request: AgentInput, route: NaturalRoute, snapshot: KnowledgeIndex | None, observation: dict) -> str:
    """Bind even a fuzzy hit to the verified V6 record before quoting reviewed guidance."""
    vi = request.vietnamese
    missing = MESSAGES["unverified_guide"][vi]
    best = ConceptIndex(snapshot).rank(request).best
    if best is None or best.concept.key != route.key or best.concept.guide is None:
        return missing
    guide = best.concept.guide
    results = observation.get("results", [])
    if (observation.get("status") != "matched" or len(results) != 1
            or results[0].get("basename") != guide.script or results[0].get("fingerprint") != guide.fingerprint):
        return missing
    return render_guide(guide, route.intent, request.matching, vi)

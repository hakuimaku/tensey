"""Read-only retrieval over a V6 metadata snapshot. Candidates confer no authority."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tensey.agent_input import AgentInput, process_input
from tensey.hakuspace_response import VI_LABELS
from tensey.hakuspace_guides import GUIDES, NIGHT_LIGHT, SCREENSHOT, TEMPERATURE, Guide
from tensey.hakuspace_knowledge import ALIASES as SCRIPT_ALIASES, KnowledgeIndex, normalized
from tensey.hakuspace_settings import ALIASES as SETTING_ALIASES


# Additional search phrases are confined to the opt-in resolver. A concept
# must also be present in the current, attested capabilities.
_ASSIST_TERMS = {
    "runtime.idle.keepAwake": ("prevent sleep", "screen awake", "screen from sleeping", "giu sang man hinh",
                               "ngan man hinh ngu", "giu man hinh sang"),
    "general.settings.nightLightTemperature": ("loc anh sang ban dem", "nhiet do anh sang dem"),
    "wallpaper.playback.unloadDelaySec": ("wait before unloading", "delay before unloading", "unload timer",
                                          "do tre giai phong"),
    "agent.env.threads": ("so nhan xu ly", "processor threads", "core count"),
    "shell.dock.showTrash": ("garbage bin", "recycle bin", "thung rac"),
    "runtime.cava.dynamicPosition": ("tu chuyen cho", "waveform position", "vi tri song am"),
    "theme.font.size": ("lettering scale", "text scale", "kich thuoc chu"),
    "wallpaper.playback.hardwareDecode": ("giai ma video", "video decoding", "gpu decoding"),
    "general.settings.welcomeMsg": ("welcome popup", "greeting popup", "loi chao"),
    "wallpaper.playback.loop": ("playback loops", "playback loop", "background repeats", "lap media nen"),
    "shell.appearance.baseRadius": ("ui corner rounding", "panel rounding", "rounded option", "bo goc", "do cong"),
    "shell.roundedScreen.radius": ("rounded option", "bo goc", "do cong", "radius"),
    "agent.env.port": ("tcp port", "cong tcp"),
    "general.settings.accentColorBasedOnWallpaper": ("mau nhan", "accent colour"),
    "shell.sound.hover": ("di chuyen chuot len nut", "tieng khi di chuyen chuot", "hover audio"),
    "agent.env.maxTempC": ("nguong nhiet tro ly", "assistant thermal threshold"),
    "shell.chrome.actionLayerAnimation": ("animation timing", "thoi gian hoat anh"),
}


def extract_attested_catalog(
    catalog_output: dict[str, Any],
) -> tuple[frozenset[str], list[tuple[str, str, str, tuple[str, ...], str]]]:
    """Extract attested setting IDs and metadata tuples from capabilities output."""
    if isinstance(catalog_output.get("settings"), list):
        entries: list[tuple[str, str, str, tuple[str, ...], str]] = []
        for row in catalog_output["settings"]:
            if not (isinstance(row, dict) and isinstance(row.get("id"), str)):
                continue
            sid = str(row["id"])
            label = str(row.get("label") or sid)
            kind = str(row.get("type") or "")
            raw_aliases = row.get("aliases")
            aliases = tuple(str(item) for item in raw_aliases if isinstance(item, str)) if isinstance(raw_aliases, list) else ()
            description = str(row.get("description") or "")
            entries.append((sid, label, kind, aliases, description))
        return frozenset(item[0] for item in entries), entries
    ids = [sid for sid in catalog_output.get("ids") or () if isinstance(sid, str)]
    return frozenset(ids), [(sid, sid, "", (), "") for sid in ids]


@dataclass(frozen=True)
class Concept:
    key: str
    setting: str | None = None
    script: str | None = None
    guide: Guide | None = None


@dataclass(frozen=True)
class Match:
    concept: Concept
    score: int
    phrase: str
    fuzzy: bool = False


@dataclass(frozen=True)
class Ranking:
    matches: tuple[Match, ...] = ()

    @property
    def ambiguous(self):
        if len(self.matches) < 2:
            return False
        first = self.matches[0]
        return any(match.score == first.score or
                   (match.score >= 70 and f" {match.phrase} " not in f" {first.phrase} ")
                   for match in self.matches[1:])

    @property
    def best(self):
        if not self.matches or self.ambiguous or self.matches[0].score < 70:
            return None
        return self.matches[0]


def _one_edit(left: str, right: str) -> bool:
    """One insertion, deletion, substitution or adjacent transposition within a word."""
    if len(left) > len(right):
        left, right = right, left
    if len(left) < 4 or len(right) - len(left) > 1 or left[0] != right[0]:
        return False
    i = next((i for i, c in enumerate(left) if right[i] != c), len(left))
    if len(left) != len(right):
        return left[i:] == right[i + 1:]
    if i == len(left):
        return False
    return (left[i + 1:] == right[i + 1:] or
            left[i:i + 2] == right[i:i + 2][::-1] and left[i + 2:] == right[i + 2:])


def _near_phrase(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    if len(left) == 1 and len(left[0]) < 6:
        return False
    differences = [(a, b) for a, b in zip(left, right, strict=True) if a != b]
    if len(differences) != 1:
        return False
    typed, target = differences[0]
    # A three-letter word needs two or more exact neighbors before
    # accepting a single trailing keystroke.
    return (_one_edit(typed, target) or len(left) >= 3 and len(target) == 3
            and len(typed) == 4 and typed.startswith(target))


class ConceptIndex:
    """Build only from V6 data already validated by the caller for this request."""

    def __init__(self, knowledge: KnowledgeIndex | None = None, capabilities: dict | None = None):
        self.concepts = {}
        self._phrases = {}
        self._fuzzy = {}
        records = knowledge.records if knowledge and knowledge.status == "ready" else {}
        settings = {}
        if (capabilities and capabilities.get("status") == "ok"
                and capabilities.get("op") == "capabilities" and not capabilities.get("truncated")):
            _, entries = extract_attested_catalog(capabilities)
            settings = {sid: (label, *aliases, *SETTING_ALIASES.get(sid, ()))
                        for sid, label, _, aliases, _ in entries}

        for guide in GUIDES:
            script = records.get(guide.script)
            trusted = script is not None and script.fingerprint == guide.fingerprint
            setting = guide.setting if guide.setting in settings else None
            if trusted or setting:
                concept = Concept(guide.key, setting, guide.script if trusted else None, guide if trusted else None)
                self._add(concept, (*guide.aliases, *settings.pop(setting, ())))
        for sid, aliases in settings.items():
            self._add(Concept(sid, setting=sid), aliases)
        linked = {c.script: c for c in self.concepts.values() if c.script}
        for name, record in records.items():
            concept = linked.get(name, Concept(name, script=name))
            self._add(concept, (name.rsplit(".", 1)[0],))
            keywords = (record.domain, *record.tags)
            translated = [alias for alias, tags in SCRIPT_ALIASES.items() if set(tags).intersection(keywords)]
            self._add(concept, (*keywords, *translated), weak=True)

    @classmethod
    def for_assist(cls, capabilities):
        index = cls(capabilities=capabilities)
        for concept in index.concepts.values():
            sid = concept.setting
            index._add(concept, (*_ASSIST_TERMS.get(sid, ()), VI_LABELS.get(sid, "")))
        return index

    @classmethod
    def routing_hints(cls):
        """Static names can propose a V6 read, but cannot establish availability or supply a guide."""
        index = cls()
        for guide in GUIDES:
            extra = SETTING_ALIASES.get(guide.setting, ())
            index._add(Concept(guide.key, guide.setting, guide.script), (*guide.aliases, *extra))
        for sid, aliases in SETTING_ALIASES.items():
            if sid != TEMPERATURE:
                index._add(Concept(sid, setting=sid), aliases)
        return index

    def _add(self, concept, aliases, *, weak=False):
        self.concepts[concept.key] = concept
        for alias in aliases:
            words = tuple(normalized(alias).split())
            if not words or len(words) > 8:
                continue
            score = (30 if weak else 100) + len(words)
            candidates = self._phrases.setdefault(words, {})
            candidates[concept.key] = max(score, candidates.get(concept.key, 0))
            if not weak:
                self._fuzzy.setdefault((len(words), words[0][0]), set()).add(words)

    def rank(self, request: AgentInput | str) -> Ranking:
        tokens = process_input(request).matching.split()
        if len(tokens) > 48:
            return Ranking()
        found = {}
        for start in range(len(tokens)):
            for end in range(start + 1, min(start + 8, len(tokens)) + 1):
                words = tuple(tokens[start:end])
                exact = self._phrases.get(words, {})
                for key, score in exact.items():
                    if key not in found or score > found[key].score:
                        found[key] = Match(self.concepts[key], score, " ".join(words))
                if any(score >= 100 for score in exact.values()):
                    continue
                for candidate in sorted(self._fuzzy.get((len(words), words[0][0]), ())):
                    if _near_phrase(words, candidate):
                        for key, score in self._phrases[candidate].items():
                            if score >= 100 and (key not in found or score - 30 > found[key].score):
                                found[key] = Match(self.concepts[key], score - 30, " ".join(candidate), True)
        return Ranking(tuple(sorted(found.values(), key=lambda m: (-m.score, m.concept.key))))

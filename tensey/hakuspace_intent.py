"""Deterministic bounded classification for the Hikai mutation pilot."""

import re
import unicodedata
from dataclasses import dataclass

from tensey.hakuspace_settings import MUTATION, RUNTIME_IDS, SETTING_MENTION, VOWELS_VI


VOLUME, CONTROLS, HOVER = RUNTIME_IDS
PREFIX = r"(?:please |hay |lam on )?"
ASSIGN = r"(?:set|change|adjust|dat|chinh|thay doi)"
JOIN = r"(?:to|thanh|xuong|len|ve)"
IDENTIFIER = re.compile(
    rf"{PREFIX}(?:{ASSIGN} )?(?P<id>shell\.sound\.(?:volume|controls|hover))"
    rf"(?:\s*=\s*| {JOIN} )(?P<value>[a-z0-9% -]+)"
)
VOLUME_ASSIGNMENT = re.compile(
    rf"{PREFIX}{ASSIGN} (?:hikai (?:sound effects|effects) volume|am luong hieu ung(?: am thanh)? (?:cua )?hikai)"
    rf" {JOIN} (?P<value>[0-9 .%+-]+)"
)
BOOL_ASSIGNMENT = re.compile(
    rf"{PREFIX}(?P<verb>enable|disable|turn on|turn off|bat|tat) "
    r"(?P<label>hikai (?:control|hover) sounds|(?:hikai )?am thanh (?:dieu khien|hover)(?: (?:cua )?hikai)?)"
)
SCOPED = re.compile(r"\b(?:hikai|hakuspace|haku space)\b")
AUDIO_TARGET = re.compile(r"\b(?:volume|sound|sounds|audio|am luong|am thanh|hieu ung)\b")
MODIFY_AUDIO = re.compile(r"\b(?:system|speaker|microphone|sink|output|he thong|loa)\b")
UNSCOPED_VOLUME = re.compile(rf"^{PREFIX}{ASSIGN} (?:(?:the|my) )?(?:volume|am luong)\b")
BOOLEANS = {"true": True, "false": False, "on": True, "off": False, "bat": True, "tat": False}


@dataclass(frozen=True)
class MutationIntent:
    setting: str | None = None
    target: int | bool | None = None
    error: str | None = None
    vietnamese: bool = False


def classify_mutation(prompt):
    sample = prompt[:2048]
    decomposed = unicodedata.normalize("NFD", sample.casefold().replace("đ", "d"))
    text = "".join(char for char in decomposed if not unicodedata.combining(char)).strip()
    text = re.sub(r"[ \t]+", " ", text)
    candidate = text.removesuffix(".").removesuffix("!").rstrip()
    vietnamese = bool(VOWELS_VI.search(sample))
    if sample == prompt:
        match = IDENTIFIER.fullmatch(candidate)
        if match:
            setting, raw = match["id"], match["value"]
        elif match := VOLUME_ASSIGNMENT.fullmatch(candidate):
            setting, raw = VOLUME, match["value"]
        elif (match := BOOL_ASSIGNMENT.fullmatch(candidate)) and SCOPED.search(candidate):
            return MutationIntent(HOVER if "hover" in match["label"] else CONTROLS,
                                  match["verb"] in {"enable", "turn on", "bat"}, vietnamese=vietnamese)
        else:
            setting = None
        if setting is not None:
            if setting == VOLUME:
                if re.fullmatch(r"[0-9]{1,3} ?%?", raw) and (value := int(raw.rstrip("% "))) <= 100:
                    return MutationIntent(setting, value, vietnamese=vietnamese)
            elif raw in BOOLEANS:
                return MutationIntent(setting, BOOLEANS[raw], vietnamese=vietnamese)
            return MutationIntent(error="invalid_target", vietnamese=vietnamese)
    if (MUTATION.search(text) or "=" in text) and (
            SETTING_MENTION.search(sample) or SCOPED.search(text) and AUDIO_TARGET.search(text)
            or AUDIO_TARGET.search(text) and MODIFY_AUDIO.search(text) or UNSCOPED_VOLUME.search(text)):
        return MutationIntent(error="unsupported_mutation_request", vietnamese=vietnamese)
    return None

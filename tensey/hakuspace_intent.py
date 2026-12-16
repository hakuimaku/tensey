"""Deterministic bounded classification for the Hikai mutation pilot."""

import re
import unicodedata
from dataclasses import dataclass

from tensey.agent_input import process_input
from tensey.hakuspace_chrome import CHROME_IDS, CLOCK, DEVICES, TITLE, TRASH
from tensey.hakuspace_geometry import BASE_RADIUS, BORDER, GEOMETRY_INTENT_IDS, SCREEN_RADIUS
from tensey.hakuspace_settings import MUTATION, SETTING_MENTION, SOUND_VOLUME_ID
from tensey.hakuspace_visual import ACTION_STYLE, HOVER_LIFT, HOVER_SCALE, INTEGER_LIMITS, TAB_STYLE, VISUAL_IDS, accepted_visual


VOLUME = SOUND_VOLUME_ID
CONTROLS = "shell.sound.controls"
HOVER = "shell.sound.hover"
SYSTEM = "shell.sound.system"
PANELS = "shell.sound.panels"
GEOMETRY_NAMES = {item.casefold(): item for item in (*GEOMETRY_INTENT_IDS, *CHROME_IDS, *VISUAL_IDS)}
PREFIX = r"(?:please |hay |lam on )?"
ASSIGN = r"(?:set|change|adjust|dat|chinh|thay doi)"
JOIN = r"(?:to|thanh|xuong|len|ve)"
IDENTIFIER = re.compile(
    rf"{PREFIX}(?:{ASSIGN} )?(?P<id>shell\.(?:sound\.(?:volume|controls|hover|system|panels)|topbar\.(?:clock|windowtitle)|dock\.(?:showtrash|showdevices|hoverlift|hoverscale)|chrome\.(?:hakumenutabstyle|actionlayeranimation)|appearance\.baseradius|roundedscreen\.(?:radius|borderthickness)))"
    rf"(?:\s*=\s*| {JOIN} )(?P<value>[a-z0-9% -]+)"
)
VOLUME_ASSIGNMENT = re.compile(
    rf"{PREFIX}{ASSIGN} (?:hikai (?:sound effects|effects) volume|am luong hieu ung(?: am thanh)? (?:cua )?hikai)"
    rf" {JOIN} (?P<value>[0-9 .%+-]+)"
)
BOOL_ASSIGNMENT = re.compile(
    rf"{PREFIX}(?P<verb>enable|disable|turn on|turn off|bat|tat) "
    r"(?:hikai (?P<en>control|hover|system|panel) sounds|"
    r"(?:hikai )?am thanh (?P<vi>dieu khien|hover|he thong|ngan keo)(?: (?:cua )?hikai)?)"
)
GEOMETRY_PHRASES = {
    "hikai interface corner radius": BASE_RADIUS, "do bo goc giao dien hikai": BASE_RADIUS,
    "hikai screen corner radius": SCREEN_RADIUS, "do bo goc man hinh hikai": SCREEN_RADIUS,
    "hikai screen border thickness": BORDER, "do day vien man hinh hikai": BORDER,
}
GEOMETRY_ASSIGNMENT = re.compile(
    rf"{PREFIX}{ASSIGN} (?P<label>{'|'.join(GEOMETRY_PHRASES)}) {JOIN} (?P<value>[a-z0-9.+ -]+)"
)
CHROME_PHRASES = {
    "the hikai clock module": CLOCK, "dong ho tren thanh hikai": CLOCK,
    "the hikai window title module": TITLE, "hien thi tieu de cua so hikai": TITLE,
    "the hikai dock trash icon": TRASH, "bieu tuong thung rac tren dock hikai": TRASH,
    "devices in the hikai dock": DEVICES, "thiet bi tren dock hikai": DEVICES,
}
CHROME_ASSIGNMENT = re.compile(
    rf"{PREFIX}(?P<verb>enable|disable|show|hide|bat|tat|hien|an) (?P<name>{'|'.join(CHROME_PHRASES)})"
)
VISUAL_PHRASES = {
    "hikai dock hover lift": HOVER_LIFT, "do nang khi re chuot tren dock hikai": HOVER_LIFT,
    "hikai dock hover scale": HOVER_SCALE, "muc phong to khi re chuot tren dock hikai": HOVER_SCALE,
    "hakumenu tab style": TAB_STYLE, "kieu tab hakumenu": TAB_STYLE,
    "hikai action layer animation": ACTION_STYLE, "hieu ung mo action layer hikai": ACTION_STYLE,
}
VISUAL_ASSIGNMENT = re.compile(
    rf"{PREFIX}{ASSIGN} (?P<label>{'|'.join(VISUAL_PHRASES)}) {JOIN} (?P<value>[a-z0-9% .+-]+)"
)
AMBIGUOUS_VISUAL = re.compile(
    r"(?:make it bigger|increase the animation|doi giao dien|tang kich thuoc dock|tat moi hieu ung)"
)
AMBIGUOUS_CHROME = re.compile(r"^(?:show|hide|toggle|enable|disable|bat|tat|hien|an) (?:everything|the clock|the window title|devices|trash|tat ca)$")
AMBIGUOUS_GEOMETRY = re.compile(r"\b(?:radius|corner radius|border|do bo goc|do day vien|vien man hinh)\b")
BOOL_SETTINGS = {"control": CONTROLS, "dieu khien": CONTROLS, "hover": HOVER,
                 "system": SYSTEM, "he thong": SYSTEM, "panel": PANELS, "ngan keo": PANELS}
SCOPED = re.compile(r"\b(?:hikai|hakuspace|haku space)\b")
AUDIO_TARGET = re.compile(r"\b(?:volume|sound|sounds|audio|am luong|am thanh|hieu ung)\b")
MODIFY_AUDIO = re.compile(r"\b(?:system|speaker|microphone|sink|output|he thong|loa)\b")
UNSCOPED_VOLUME = re.compile(rf"^{PREFIX}{ASSIGN} (?:(?:the|my) )?(?:volume|am luong)\b")
AMBIGUOUS_AUDIO = re.compile(rf"{PREFIX}(?:mute linux|toggle sound|turn everything off)")
BOOLEANS = {"true": True, "false": False, "on": True, "off": False, "bat": True, "tat": False}


@dataclass(frozen=True)
class MutationIntent:
    setting: str | None = None
    target: int | bool | str | None = None
    error: str | None = None
    vietnamese: bool = False


def classify_mutation(prompt):
    sample = prompt[:2048]
    decomposed = unicodedata.normalize("NFD", sample.casefold().replace("đ", "d"))
    text = "".join(char for char in decomposed if not unicodedata.combining(char)).strip()
    text = re.sub(r"[ \t]+", " ", text)
    candidate = text.removesuffix(".").removesuffix("!").rstrip()
    candidate = re.sub(r"`(shell\.[a-z.]+)`", r"\1", candidate)
    vietnamese = process_input(sample).vietnamese
    if sample == prompt:
        match = IDENTIFIER.fullmatch(candidate)
        if match:
            setting, raw = GEOMETRY_NAMES.get(match["id"], match["id"]), match["value"]
        elif match := VOLUME_ASSIGNMENT.fullmatch(candidate):
            setting, raw = VOLUME, match["value"]
        elif match := GEOMETRY_ASSIGNMENT.fullmatch(candidate):
            setting, raw = GEOMETRY_PHRASES[match["label"]], match["value"]
        elif match := VISUAL_ASSIGNMENT.fullmatch(candidate):
            setting, raw = VISUAL_PHRASES[match["label"]], match["value"]
        elif match := CHROME_ASSIGNMENT.fullmatch(candidate):
            return MutationIntent(CHROME_PHRASES[match["name"]], match["verb"] in ("enable", "show", "bat", "hien"),
                                  vietnamese=vietnamese)
        elif (match := BOOL_ASSIGNMENT.fullmatch(candidate)) and SCOPED.search(candidate):
            return MutationIntent(BOOL_SETTINGS[match["en"] or match["vi"]],
                                  match["verb"] in {"enable", "turn on", "bat"}, vietnamese=vietnamese)
        else:
            setting = None
        if setting is not None:
            if setting == VOLUME:
                if re.fullmatch(r"[0-9]{1,3} ?%?", raw) and (value := int(raw.rstrip("% "))) <= 100:
                    return MutationIntent(setting, value, vietnamese=vietnamese)
            elif setting in GEOMETRY_INTENT_IDS:
                if re.fullmatch(r"-?(?:0|[1-9][0-9]{0,4})", raw):
                    return MutationIntent(setting, int(raw), vietnamese=vietnamese)
            elif setting == ACTION_STYLE:
                return MutationIntent(error="unsupported_mutation_request", vietnamese=vietnamese)
            elif setting in VISUAL_IDS:
                suffix = r" ?%?" if setting == HOVER_SCALE else ""
                if setting in INTEGER_LIMITS:
                    if re.fullmatch(rf"(?:0|[1-9][0-9]{{0,2}}){suffix}", raw) and accepted_visual(setting, value := int(raw.rstrip("% "))):
                        return MutationIntent(setting, value, vietnamese=vietnamese)
                elif accepted_visual(setting, raw) and re.search(rf"\b{raw}[.!]?\s*$", sample):
                    return MutationIntent(setting, raw, vietnamese=vietnamese)
            elif raw in BOOLEANS:
                return MutationIntent(setting, BOOLEANS[raw], vietnamese=vietnamese)
            return MutationIntent(error="invalid_target", vietnamese=vietnamese)
    if AMBIGUOUS_VISUAL.fullmatch(candidate) or AMBIGUOUS_CHROME.fullmatch(candidate) or AMBIGUOUS_AUDIO.fullmatch(candidate) or (MUTATION.search(text) or "=" in text or text.startswith(("doi ", "make ", "lam nho "))) and (
            SETTING_MENTION.search(sample) or SCOPED.search(text) and AUDIO_TARGET.search(text)
            or AUDIO_TARGET.search(text) and MODIFY_AUDIO.search(text) or UNSCOPED_VOLUME.search(text)
            or AMBIGUOUS_GEOMETRY.search(text) or re.match(r"^(?:doi|lam nho) .*bo goc", text)):
        return MutationIntent(error="unsupported_mutation_request", vietnamese=vietnamese)
    return None

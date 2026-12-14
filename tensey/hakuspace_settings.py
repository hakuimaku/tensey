"""Read the bounded Hikai Settings protocol through a fixed, attested controller."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from tensey.deadline import cap_timeout, check_deadline
from tensey.hakuspace_knowledge import (
    CATALOG_ID, DIGEST, SCRIPT, ProviderError, ReadMetrics, absolute_path, catalog_entries, file_identity,
    metadata_prefix, normalized, open_directory, read_catalog, read_regular, unique_object,
)


PROVIDER = "hakuspace.hikai.shell"
PROTOCOL = 1
PREFERENCE_SCHEMA = 16
CONTROLLER = "hikai_settings_ctl.py"
CONTROLLER_PATH = "hikai/" + CONTROLLER
ATTESTATION = ".hakuspace-settings.json"
MAX_CONTROLLER = 131072
MAX_ATTESTATION = 4096
MAX_REQUEST = 2048
MAX_RESPONSE = 16384
MAX_IDS = 10
TIMEOUT = 2.0
OPERATIONS = ("capabilities", "describe", "get")
SETTING_ID = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z][A-Za-z0-9]*){1,4}", re.ASCII)
REVISION = re.compile(r"sha256:[a-f0-9]{64}", re.ASCII)
VALUE_TYPES = {"boolean": bool, "integer": int, "enum": str}
SOURCES = ("persisted", "default_derived", "migrated_in_memory")
ERRORS = frozenset({
    "invalid_json", "invalid_request", "invalid_request_id", "invalid_request_fields", "request_too_large",
    "unsupported_protocol", "unsupported_operation", "invalid_setting_ids", "unsupported_setting",
    "preferences_busy", "preferences_too_large", "preferences_changed", "preferences_unavailable",
    "preferences_invalid", "response_too_large",
})


def reject_constant(_):
    raise ValueError("non-JSON constant")


def decode_json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object, parse_constant=reject_constant)


def valid_id(value):
    return isinstance(value, str) and len(value) <= 96 and SETTING_ID.fullmatch(value) is not None


def read_attestation(directory, metrics, revision=None):
    raw = read_regular(directory, ATTESTATION, MAX_ATTESTATION + 1, metrics, catalog=True)
    if len(raw) > MAX_ATTESTATION:
        raise ProviderError("invalid_attestation")
    document = decode_json(raw)
    expected = {**CATALOG_ID, "provider": PROVIDER}
    if revision is not None:
        expected["revision"] = revision
    if (type(document) is not dict or document.keys() != expected.keys() | {"sha256"}
            or type(document.get("version")) is not int
            or any(document.get(key) != value for key, value in expected.items())):
        raise ProviderError("invalid_attestation")
    digest = document["sha256"]
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        raise ProviderError("invalid_attestation")
    return digest


def read_controller(directory):
    fd = os.open(CONTROLLER, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory)
    try:
        before = os.fstat(fd)
        if (not stat.S_ISREG(before.st_mode) or before.st_uid not in (0, os.getuid())
                or before.st_mode & 0o022 or not before.st_mode & 0o111
                or not 0 < before.st_size <= MAX_CONTROLLER):
            raise ProviderError("untrusted_controller")
        with open(f"/proc/self/fd/{fd}", "rb", buffering=0) as stream:
            data = stream.read(MAX_CONTROLLER + 1)
        current = os.stat(CONTROLLER, dir_fd=directory, follow_symlinks=False)
        if len(data) != before.st_size or file_identity(before) != file_identity(current):
            raise ProviderError("controller_changed")
        return data
    finally:
        os.close(fd)


def select_controller(source_root, bin_dir):
    """Validate deployment identity and full content before producing executable bytes."""
    if source_root and bin_dir:
        raise ProviderError("ambiguous_provider")
    source = bool(source_root)
    root = absolute_path(source_root or bin_dir or os.environ.get("HAKU_BIN_DIR") or Path.home() / ".local/bin")
    if source:
        root = root / "src/core"
    metrics = ReadMetrics()
    with ExitStack() as stack:
        try:
            directory = stack.enter_context(open_directory(root))
            _, catalog = read_catalog(directory, metrics)
        except FileNotFoundError:
            raise ProviderError("provider_missing" if source or bin_dir or os.environ.get("HAKU_BIN_DIR")
                                else "provider_absent") from None
        entries = dict(catalog_entries(catalog, source))
        if CONTROLLER_PATH not in entries:
            raise ProviderError("controller_not_cataloged")
        mode = "source" if source else catalog["mode"]
        try:
            expected = read_attestation(directory, metrics, None if source else catalog["revision"])
        except FileNotFoundError:
            raise ProviderError("provider_unattested") from None
        parent = directory
        if mode == "symlink":
            target = absolute_path(catalog["source_root"])
            if target.parts[-2:] != ("src", "core") or os.readlink(CONTROLLER, dir_fd=directory) != str(target / CONTROLLER_PATH):
                raise ProviderError("redirected_controller")
            parent = stack.enter_context(open_directory(target))
            _, original = read_catalog(parent, metrics)
            if set(dict(catalog_entries(original, True))) != set(entries):
                raise ProviderError("conflicting_source_catalog")
            if read_attestation(parent, metrics) != expected:
                raise ProviderError("conflicting_controller_attestation")
        if mode != "copy":
            parent = stack.enter_context(open_directory("hikai", parent=parent))
        controller = read_controller(parent)
        if hashlib.sha256(controller).hexdigest() != expected:
            raise ProviderError("controller_digest_mismatch")
        if not source:
            prefix = metadata_prefix(io.BytesIO(controller), python=True)
            if hashlib.sha256(prefix).hexdigest() != entries[CONTROLLER_PATH]:
                raise ProviderError("controller_prefix_mismatch")
        return controller, mode


@contextmanager
def sealed_controller(code):
    fd = os.memfd_create("hikai-settings", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    with os.fdopen(fd, "wb") as stream:
        stream.write(code)
        stream.flush()
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS,
                    fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        yield fd


@dataclass
class TransportMetrics:
    subprocesses: int = 0
    request_bytes: int = 0
    response_bytes: int = 0


def run_provider(code, payload, metrics=None):
    """Invoke one isolated interpreter with a bounded pipe and deadline."""
    if len(payload) > MAX_REQUEST:
        raise ProviderError("request_too_large")
    deadline = time.monotonic() + cap_timeout(TIMEOUT)
    with sealed_controller(code) as fd, subprocess.Popen(
        [sys.executable, "-I", "-S", "-B", f"/proc/self/fd/{fd}", "settings-protocol"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={"HOME": str(Path.home()), "LANG": "C.UTF-8"}, cwd="/",
        pass_fds=(fd,), start_new_session=True,
    ) as process, selectors.DefaultSelector() as ready:
        if metrics is not None:
            metrics.subprocesses += 1
            metrics.request_bytes += len(payload)
        try:
            process.stdin.write(payload)
            process.stdin.close()
            ready.register(process.stdout, selectors.EVENT_READ)
            output = bytearray()
            while True:
                check_deadline()
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not ready.select(cap_timeout(remaining)):
                    check_deadline()
                    raise ProviderError("provider_timeout")
                chunk = os.read(process.stdout.fileno(), min(4096, MAX_RESPONSE + 1 - len(output)))
                if metrics is not None:
                    metrics.response_bytes += len(chunk)
                if not chunk:
                    break
                output.extend(chunk)
                if len(output) > MAX_RESPONSE:
                    raise ProviderError("response_too_large")
            if process.wait(timeout=cap_timeout(max(0.0, deadline - time.monotonic()))) != 0:
                raise ProviderError("provider_failed")
            return bytes(output)
        except subprocess.TimeoutExpired:
            check_deadline()
            raise ProviderError("provider_timeout") from None
        finally:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


def object_with(value, keys):
    return type(value) is dict and value.keys() == set(keys.split())


def valid_text(value, limit=240):
    return isinstance(value, str) and 0 < len(value) <= limit and value.isprintable()


def valid_strings(values, limit=10):
    return (isinstance(values, list) and len(values) <= limit and all(valid_text(v, 96) for v in values)
            and len(set(values)) == len(values))


def valid_scalar(value, kind):
    return type(value) is VALUE_TYPES[kind] and (kind != "enum" or valid_text(value, 96))


def valid_definition(row):
    if not object_with(row, "id storage_key provider label description type default default_source constraints "
                            "unit ui_step effect dependencies conditions availability access"):
        return False
    kind = row["type"]
    if kind not in tuple(VALUE_TYPES) or not valid_scalar(row["default"], kind):
        return False
    constraints = row["constraints"]
    if kind == "enum":
        if (not object_with(constraints, "values") or not valid_strings(constraints["values"])
                or row["default"] not in constraints["values"]):
            return False
    elif kind == "integer":
        if not object_with(constraints, "minimum maximum step"):
            return False
        low, high, step = (constraints[key] for key in ("minimum", "maximum", "step"))
        if not (type(low) is int and type(high) is int and low <= row["default"] <= high
                and (step is None or (type(step) is int and step > 0))):
            return False
    elif constraints != {}:
        return False
    conditions = row["conditions"]
    dependencies = row["dependencies"]
    return (
        row["provider"] == PROVIDER and row["storage_key"] == row["id"].partition(".")[2]
        and row["default_source"] == "schema_16" and row["effect"] == "live_binding"
        and valid_text(row["label"], 96) and valid_text(row["description"])
        and (row["unit"] is None or (kind == "integer" and valid_text(row["unit"], 12)))
        and (row["ui_step"] is None or (kind == "integer" and type(row["ui_step"]) is int and row["ui_step"] > 0))
        and row["availability"] == {"status": "supported", "reason": "qualified_pilot_read"}
        and object_with(row["access"], "read write verify_runtime")
        and row["access"]["read"] is True and row["access"]["write"] is False and row["access"]["verify_runtime"] is False
        and object_with(conditions, "shells compositors runtime_requirements")
        and all(valid_strings(value) for value in conditions.values())
        and isinstance(dependencies, list) and len(dependencies) <= 4
        and all(object_with(dep, "id equals ui") and valid_id(dep["id"]) and type(dep["equals"]) is bool
                and dep["ui"] == "collapse" for dep in dependencies)
    )


def valid_value(row, document_source):
    if not object_with(row, "id type unit preference dependency effective"):
        return False
    kind = row["type"]
    state = row["preference"]
    if (kind not in tuple(VALUE_TYPES) or type(state) is not dict or state.get("source") not in SOURCES
            or (row["unit"] is not None and (kind != "integer" or not valid_text(row["unit"], 12)))):
        return False
    source = state["source"]
    expected = "source value persisted" if source == "persisted" else "source value"
    if not object_with(state, expected) or not valid_scalar(state["value"], kind):
        return False
    if source == "persisted" and (not valid_scalar(state["persisted"], kind) or state["persisted"] != state["value"]):
        return False
    if source != document_source and not (source == "persisted" and document_source == "migrated_in_memory"):
        return False
    dependency = row["dependency"]
    return (
        row["effective"] == {"status": "unverified", "reason": "no_authoritative_runtime_observation"}
        and (dependency == {"status": "none"} or (
            object_with(dependency, "status id evidence") and dependency["status"] in ("satisfied", "inactive")
            and valid_id(dependency["id"]) and dependency["evidence"] == "preference_snapshot"
        ))
    )


def validate_response(raw, request):
    try:
        response = decode_json(raw)
    except (ValueError, RecursionError):
        raise ProviderError("invalid_provider_response") from None
    base = "version preference_schema provider request_id op status"
    if type(response) is not dict or response.get("provider") != PROVIDER:
        raise ProviderError("invalid_provider_response")
    if type(response.get("version")) is not int or response["version"] != PROTOCOL:
        raise ProviderError("incompatible_protocol")
    if type(response.get("preference_schema")) is not int or response["preference_schema"] != PREFERENCE_SCHEMA:
        raise ProviderError("incompatible_preference_schema")
    if response.get("request_id") != request["request_id"] or response.get("op") != request["op"]:
        raise ProviderError("invalid_provider_response")
    status = response.get("status")
    if status != "ok":
        if not object_with(response, base) or not isinstance(status, str) or status not in ERRORS:
            raise ProviderError("invalid_provider_response")
        return response
    op = request["op"]
    if op == "capabilities":
        ids = response.get("ids")
        if (not object_with(response, base + " ids write") or not isinstance(ids, list) or not 1 <= len(ids) <= MAX_IDS
                or not all(valid_id(i) for i in ids) or len(set(ids)) != len(ids) or response["write"] is not False):
            raise ProviderError("invalid_provider_response")
        return response
    expected = base + (" settings" if op == "describe" else " settings document_source revision")
    if (not object_with(response, expected) or not isinstance(response["settings"], list)
            or len(response["settings"]) != len(request["ids"])):
        raise ProviderError("invalid_provider_response")
    if op == "get":
        source, revision = response["document_source"], response["revision"]
        if (source not in SOURCES or (revision is not None if source == "default_derived"
                                     else not isinstance(revision, str) or not REVISION.fullmatch(revision))):
            raise ProviderError("invalid_provider_response")
    for setting_id, row in zip(request["ids"], response["settings"]):
        if type(row) is not dict or row.get("id") != setting_id:
            raise ProviderError("invalid_provider_response")
        if not (valid_definition(row) if op == "describe" else valid_value(row, source)):
            raise ProviderError("invalid_provider_response")
    return response


def query_settings(op, ids=None, *, source_root=None, bin_dir=None, metrics=None):
    """Only accept the fixed three read operations and bounded stable IDs."""
    if op not in OPERATIONS:
        return {"status": "read_only", "op": None}
    if op == "capabilities":
        if ids is not None:
            return {"status": "invalid_setting_ids", "op": op}
    elif (not isinstance(ids, (tuple, list)) or not 1 <= len(ids) <= MAX_IDS
          or not all(valid_id(i) for i in ids) or len(set(ids)) != len(ids)):
        return {"status": "invalid_setting_ids", "op": op}
    request = {"version": PROTOCOL, "request_id": uuid4().hex, "op": op}
    if ids is not None:
        request["ids"] = list(ids)
    try:
        check_deadline()
        controller, mode = select_controller(source_root, bin_dir)
        payload = json.dumps(request, separators=(",", ":")).encode("ascii")
        raw = run_provider(controller, payload, metrics)
        return {**validate_response(raw, request), "mode": mode}
    except ProviderError as error:
        return {"status": str(error), "op": op}
    except FileNotFoundError:
        return {"status": "provider_unavailable", "op": op}
    except (OSError, ValueError, RecursionError):
        return {"status": "invalid_provider", "op": op}


ALIASES = {
    "shell.sound.enabled": ("sound effects", "shell sounds", "am thanh hieu ung", "hieu ung am thanh", "am hieu ung"),
    "shell.sound.volume": ("sound effects volume", "sfx volume", "shell sound volume", "am luong hieu ung",
                           "am luong am hieu ung", "am luong hieu ung am thanh"),
    "shell.sound.system": ("system and alert sounds", "system alert sounds", "notification sounds",
                           "am thanh canh bao", "am bao", "am thong bao"),
    "shell.sound.panels": ("drawer sounds", "navigation sounds", "panel sounds", "am thanh ngan keo",
                           "am thanh dieu huong", "am khi chuyen tab"),
    "shell.sound.controls": ("control sounds", "button sounds", "switch sounds", "am thanh nut bam",
                             "am khi bam nut", "am thanh cong tac"),
    "shell.sound.hover": ("hover sounds", "hover feedback", "hover sound", "am khi re chuot",
                          "am thanh khi di chuot", "am thanh re chuot"),
    "shell.chrome.barVisibilityMode": ("shell bar visibility", "status bar visibility", "bar auto hide",
                                       "shell bar auto hide", "status bar auto hide", "an thanh trang thai",
                                       "hien thi thanh trang thai", "an thanh shell"),
    "shell.chrome.navigationOpenTrigger": ("navigation logo trigger", "navigation trigger", "logo trigger",
                                           "mo dieu huong bang logo", "cach mo bang dieu huong",
                                           "kich hoat logo dieu huong"),
    "shell.dock.showTrash": ("show trash", "trash shortcut", "trash icon", "hien thung rac", "bieu tuong thung rac",
                            "loi tat thung rac"),
    "shell.dock.showDevices": ("show mounted devices", "mounted device shortcuts", "mounted devices",
                              "hien thiet bi da gan", "thiet bi da gan", "o dia da gan"),
}
SETTING_MENTION = re.compile(
    r"(?<![\w./-])(?:shell|wallpaper|agent|general|theme|runtime)\.[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z][A-Za-z0-9]*){1,3}(?![\w/-]|\.[\w])"
)
MUTATION = re.compile(
    r"\b(?:set|change|adjust|increase|decrease|toggle|enable|disable|reset|restore|switch|update|write|apply|"
    r"turn (?:on|off)|make|cap nhat|dat|chinh|thay doi|tang|giam|bat|tat|khoi phuc|ghi|ap dung|chuyen sang)\b"
)
SETTINGS_WORDS = re.compile(r"\b(?:settings?|preferences?|cai dat|tuy chon|thiet lap|cau hinh)\b")
SHELL_WORDS = re.compile(r"\b(?:hikai|hakuspace|haku space)\b")
DISCOVERY = re.compile(r"\b(?:list|discover|capabilities|supported settings|available settings|what settings|"
                       r"which settings|liet ke|danh sach|ho tro|co nhung)\b")
VOWELS_VI = re.compile(r"[ăâđêôơưàáảãạèéẻẽẹìíỉĩịòóỏõọùúủũụỳýỷỹỵấ-ự]", re.IGNORECASE)


@dataclass(frozen=True)
class SettingsIntent:
    op: str
    ids: tuple[str, ...] = ()
    view: str = "current"
    status: str | None = None
    vietnamese: bool = False
    synthesize: bool = False

    @property
    def arguments(self):
        return {"op": self.op, **({"ids": list(self.ids)} if self.ids else {})}


def resolve_intent(prompt):
    sample = prompt[:2048]
    text = normalized(SCRIPT.sub(" ", sample))
    exact = tuple(dict.fromkeys(SETTING_MENTION.findall(sample)))
    scoped = bool(SHELL_WORDS.search(text))
    has_settings = bool(SETTINGS_WORDS.search(text))
    vietnamese = bool(VOWELS_VI.search(sample))
    framed = ":" in sample and normalized(sample.split(":", 1)[0]) in {"setting", "settings", "cai dat", "tuy chon"}
    aliases = [
        (len(phrase), match.start(), match.end(), key)
        for key, phrases in ALIASES.items() for phrase in phrases
        for match in re.finditer(r"\b" + re.escape(phrase) + r"\b", text)
    ]
    has_distinction = bool(re.search(r"\b(?:volume|visibility|navigation|am luong|thanh trang thai|"
                                     r"su hien thi|dieu huong|autohide|dock|taskbar)\b", text))
    if not (exact or framed or scoped and (has_settings or aliases or has_distinction)):
        return None
    if len(prompt) > len(sample):
        return SettingsIntent("get", status="query_too_large", vietnamese=vietnamese)
    mutation_text = re.sub(r"\bcai dat\b", "settings", text)
    imperative = bool(re.search(r"^(?:please\s+|hay\s+|lam on\s+)?(?:set|change|adjust|increase|decrease|"
                               r"toggle|enable|disable|reset|restore|apply|write|turn|make|dat|tang|giam|bat|tat|"
                               r"chinh|doi|cap nhat)\b", mutation_text) or re.search(
                                   r"\b(?:please|hay) (?:show trash|hien thung rac|hien thiet bi|de)\b", mutation_text,
                               ))
    if imperative or MUTATION.search(mutation_text):
        return SettingsIntent("get", status="read_only", vietnamese=vietnamese)
    if "=" in sample:
        return SettingsIntent("get", status="read_only", vietnamese=vietnamese)
    if not exact and re.search(r"\b(?:system (?:audio |output )?volume|am luong he thong|dock(?:bar)? visibility|"
                               r"window manager configuration|hien thi dock|cau hinh trinh quan ly cua so)\b", text):
        return SettingsIntent("get", status="out_of_scope", vietnamese=vietnamese)
    if exact:
        ids = exact
    else:
        found = []
        for _, start, end, key in sorted(aliases, reverse=True):
            if not any(start < right and end > left for left, right, _ in found):
                found.append((start, end, key))
        ids = tuple(dict.fromkeys(key for _, _, key in sorted(found)))
    if not ids:
        if DISCOVERY.search(text) or text in {"hikai settings", "hakuspace settings", "settings", "cai dat hikai"}:
            return SettingsIntent("capabilities", view="capabilities", vietnamese=vietnamese)
        if re.search(r"\b(?:volume|am luong|visibility|hien thi)\b", text):
            return SettingsIntent("get", status="ambiguous_setting", vietnamese=vietnamese)
        return SettingsIntent("get", status="unsupported_setting", vietnamese=vietnamese)
    if len(ids) > MAX_IDS:
        return SettingsIntent("get", status="too_many_settings", vietnamese=vietnamese)
    if not exact and len(ids) > 1 and not (re.search(r"[,;]", sample)
                                           or re.search(r"\b(?:and|with|compare|va|cung|so sanh)\b", text)):
        return SettingsIntent("get", status="ambiguous_setting", vietnamese=vietnamese)
    if re.search(r"\b(?:default|mac dinh)\b", text):
        op, view = "describe", "default"
    elif re.search(r"\b(?:range|allowed|valid values|constraints|minimum|maximum|within|"
                   r"khoang|pham vi|gioi han|hop le|cho phep)\b", text):
        op, view = "describe", "constraints"
    elif re.search(r"\b(?:effective|applied|runtime|dang ap dung|thuc te|dang hoat dong)\b", text):
        op, view = "get", "effective"
    elif re.search(r"\b(?:describe|description|meaning|what does|mo ta|nghia la|dung de lam gi)\b", text):
        op, view = "describe", "description"
    else:
        op, view = "get", "current"
    synthesize = len(ids) > 1 and bool(re.search(r"\b(?:compare and explain|so sanh va giai thich)\b", text))
    return SettingsIntent(op, ids, view, vietnamese=vietnamese, synthesize=synthesize)


MESSAGES = {
    "read_only": ("Hikai Settings discovery is read-only. No change was applied.",
                  "Tra cứu Cài đặt Hikai chỉ cho phép đọc. Chưa có thay đổi nào được áp dụng."),
    "ambiguous_setting": ("Specify Hikai sound-effects volume or the exact shell bar, Dock visibility, or setting ID.",
                          "Hãy chỉ rõ âm lượng hiệu ứng Hikai, thanh shell, chế độ hiển thị Dock hoặc mã cài đặt."),
    "out_of_scope": ("This is outside the Hikai Settings pilot. System volume, Dock visibility and compositor configuration are separate.",
                     "Mục này ngoài phạm vi thử nghiệm. Âm lượng hệ thống, hiển thị Dock và cấu hình trình tổng hợp là các mục riêng."),
    "unsupported_setting": ("The requested setting is outside the qualified Hikai Settings pilot.",
                            "Mục yêu cầu ngoài phạm vi Cài đặt Hikai đã xác minh."),
}
SOURCE_LABELS = {
    "persisted": ("persisted", "đã lưu"), "default_derived": ("default, no preference file", "mặc định, chưa có tệp cài đặt"),
    "migrated_in_memory": ("migrated in memory", "chuyển đổi trong bộ nhớ"),
}


def render_settings(output, intent):
    status = output["status"]
    lang = intent.vietnamese
    if status != "ok":
        if status in MESSAGES:
            return MESSAGES[status][lang]
        return (f"Không thể đọc Cài đặt Hikai ({status})." if lang else f"Hikai Settings read unavailable ({status}).")
    if intent.op == "capabilities":
        title = "Cài đặt Hikai hỗ trợ đọc" if lang else "Readable Hikai settings"
        return title + "\n" + "\n".join(output["ids"])
    lines = []
    for row in output["settings"]:
        prefix = row["id"] + " — "
        if intent.op == "describe":
            if intent.view == "default":
                line = ("Mặc định " if lang else "Default ") + json.dumps(row["default"])
                if row["unit"]:
                    line += row["unit"]
            elif intent.view == "constraints":
                rules = row["constraints"]
                if row["type"] == "integer":
                    line = f"{rules['minimum']}–{rules['maximum']}{row['unit'] or ''}"
                    if row["ui_step"] is not None:
                        line += (f", bước UI {row['ui_step']}" if lang else f", UI step {row['ui_step']}")
                    if rules["step"] is None:
                        line += ", mọi số nguyên trong khoảng" if lang else ", any integer in range"
                elif row["type"] == "enum":
                    line = ", ".join(rules["values"])
                else:
                    line = "true hoặc false" if lang else "true or false"
            else:
                line = row["description"]
        else:
            if intent.view == "effective":
                line = "Giá trị runtime chưa xác minh" if lang else "Effective runtime value unverified"
            else:
                value = row["preference"]
                line = json.dumps(value["value"]) + (row["unit"] or "") + f" ({SOURCE_LABELS[value['source']][lang]})"
                if row["dependency"]["status"] == "inactive":
                    line += ", điều kiện hiệu ứng âm thanh không thỏa" if lang else ", sound-effects dependency inactive"
                line += ", runtime chưa xác minh" if lang else ", effective runtime unverified"
        lines.append(prefix + line)
    return "\n".join(lines)


def compact_settings(output, max_chars):
    evidence = {"provider": output.get("provider"), "status": output["status"], "settings": [], "truncated": False}

    def serialize():
        return json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))

    for row in output.get("settings", []):
        relevant = ("id", "type", "description", "default", "constraints", "unit", "ui_step", "dependencies"
                    ) if output.get("op") == "describe" else ("id", "type", "unit", "preference", "dependency", "effective")
        evidence["settings"].append({name: row[name] for name in relevant if name in row})
        if len(serialize()) > max_chars:
            evidence["settings"].pop()
            evidence["truncated"] = True
            break
    return serialize()

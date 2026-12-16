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
from contextlib import ExitStack, contextmanager, nullcontext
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
RUNTIME_PROTOCOL = 2
EXTENDED_RUNTIME_PROTOCOL = 5
RUNTIME_IDS = ("shell.sound.volume", "shell.sound.controls", "shell.sound.hover")
SOUND_VOLUME_ID = "shell.sound.volume"
EXTENDED_RUNTIME_IDS = (*RUNTIME_IDS, "shell.sound.system", "shell.sound.panels")
RUNTIME_PROVIDER = "hakuspace.hikai.sound"
PREFERENCE_SCHEMA = 16
CONTROLLER = "hikai_settings_ctl.py"
CONTROLLER_PATH = "hikai/" + CONTROLLER
ATTESTATION = ".hakuspace-settings.json"
MAX_CONTROLLER = 131072
MAX_ATTESTATION = 4096
MAX_REQUEST = 2048
MAX_RESPONSE = 16384
MAX_IDS = 10
MAX_RENDER_ROWS = 8
MAX_OBSERVATION_BYTES = 1400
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


def read_controller(directory, filename=CONTROLLER):
    fd = os.open(filename, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory)
    try:
        before = os.fstat(fd)
        if (not stat.S_ISREG(before.st_mode) or before.st_uid not in (0, os.getuid())
                or before.st_mode & 0o022 or not before.st_mode & 0o111
                or not 0 < before.st_size <= MAX_CONTROLLER):
            raise ProviderError("untrusted_controller")
        with open(f"/proc/self/fd/{fd}", "rb", buffering=0) as stream:
            data = stream.read(MAX_CONTROLLER + 1)
        current = os.stat(filename, dir_fd=directory, follow_symlinks=False)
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
    ipc_subprocesses: int = 0


@contextmanager
def system_python():
    alias = Path("/usr/bin/python3")
    executable = alias.resolve(strict=True)
    if executable.parent != alias.parent:
        raise ProviderError("untrusted_mutation_interpreter")
    for path in (alias, *alias.parents):
        info = path.lstat()
        if info.st_uid != 0 or (not stat.S_ISLNK(info.st_mode) and info.st_mode & 0o022):
            raise ProviderError("untrusted_mutation_interpreter")
    fd = os.open(executable, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022 or not info.st_mode & 0o111:
            raise ProviderError("untrusted_mutation_interpreter")
        yield fd
    finally:
        os.close(fd)


def run_provider(code, payload, metrics=None, *, owner=False):
    """Invoke one isolated interpreter with a bounded pipe and deadline."""
    if len(payload) > MAX_REQUEST:
        raise ProviderError("request_too_large")
    deadline = time.monotonic() + cap_timeout(TIMEOUT)
    env = {"HOME": str(Path.home()), "LANG": "C.UTF-8"}
    # Only the desktop session's fixed discovery inputs cross the provider boundary.
    for name in ("XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "WAYLAND_DISPLAY"):
        value = os.environ.get(name)
        if value and len(value) <= 512:
            env[name] = value
    with (system_python() if owner else nullcontext(None)) as interpreter, sealed_controller(code) as fd, subprocess.Popen(
        [sys.executable if interpreter is None else f"/proc/self/fd/{interpreter}",
         "-I", "-S", "-B", f"/proc/self/fd/{fd}", "settings-protocol"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env=env, cwd="/",
        pass_fds=(fd,) if interpreter is None else (fd, interpreter), start_new_session=True,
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


def valid_definition(row, runtime_capable=False):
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
        and row["access"]["read"] is True and row["access"]["write"] is False
        and row["access"]["verify_runtime"] is runtime_capable
        and object_with(conditions, "shells compositors runtime_requirements")
        and all(valid_strings(value) for value in conditions.values())
        and isinstance(dependencies, list) and len(dependencies) <= 4
        and all(object_with(dep, "id equals ui") and valid_id(dep["id"]) and type(dep["equals"]) is bool
                and dep["ui"] == "collapse" for dep in dependencies)
    )


def valid_value(row, document_source, has_runtime=False):
    if not object_with(row, "id type unit preference dependency effective" + (" observed" if has_runtime else "")):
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
        (has_runtime or row["effective"] == {"status": "unverified", "reason": "no_authoritative_runtime_observation"})
        and (dependency == {"status": "none"} or (
            object_with(dependency, "status id evidence") and dependency["status"] in ("satisfied", "inactive")
            and valid_id(dependency["id"]) and dependency["evidence"] == "preference_snapshot"
        ))
    )


RUNTIME_ERRORS = (
    "runtime_directory_unavailable", "runtime_configuration_unavailable", "runtime_display_unavailable",
    "untrusted_runtime_client", "untrusted_runtime_instance", "runtime_timeout", "runtime_output_too_large",
    "runtime_ipc_unavailable", "invalid_runtime_response", "ambiguous_runtime", "runtime_absent",
    "runtime_session_changed", "stale_runtime_sample", "preference_override", "runtime_unavailable",
)
RUNTIME_FLAGS = "wayland compositor_ready ready loading saving pending dirty conflicted invalid"
CORRELATIONS = ("matched", "preference_changed", "revision_unavailable", "revision_mismatch")
EFFECTIVE_REASONS = {
    "inactive": ("classic_shell", "sound_disabled"),
    "unavailable": ("unsupported_compositor", "compositor_unconfirmed", "sound_backend_unavailable"),
    "conflict": ("target_conflict", "store_conflict"),
    "unverified": ("store_unavailable", "store_busy", "draft_active", "consumer_mismatch", *CORRELATIONS[1:]),
}


def valid_runtime_envelope(runtime, revision, source, sample_version, provider, domain_field):
    if type(runtime) is not dict or type(runtime.get("ipc_calls")) is not int or not 0 <= runtime["ipc_calls"] <= 3:
        return False
    if runtime.get("status") == "unavailable":
        return object_with(runtime, "status reason ipc_calls") and runtime["reason"] in RUNTIME_ERRORS
    if not object_with(runtime, "status provider version instance shell compositor revision source correlation age_ms ipc_calls "
                                + domain_field + " " + RUNTIME_FLAGS):
        return False
    observed_revision, observed_source = runtime["revision"], runtime["source"]
    return (
        runtime["status"] == "observed" and runtime["ipc_calls"] == 3 and runtime["provider"] == provider
        and type(runtime["version"]) is int and runtime["version"] == sample_version
        and isinstance(runtime["instance"], str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{5,63}", runtime["instance"], re.ASCII) is not None
        and runtime["shell"] in ("hikai", "classic") and runtime["compositor"] in ("hyprland", "niri", "mango", "none", "ext")
        and type(runtime["age_ms"]) is int and 0 <= runtime["age_ms"] <= 1000
        and all(type(runtime[key]) is bool for key in RUNTIME_FLAGS.split())
        and observed_source in (None, *SOURCES)
        and (observed_revision is None if observed_source in (None, "default_derived")
             else isinstance(observed_revision, str) and REVISION.fullmatch(observed_revision) is not None)
        and runtime["correlation"] in CORRELATIONS
        and (runtime["correlation"] != "matched" or (revision is not None and (observed_revision, observed_source) == (revision, source)))
    )


def valid_runtime(runtime, revision, source, sample_version=1):
    if not valid_runtime_envelope(runtime, revision, source, sample_version, RUNTIME_PROVIDER, "sound"):
        return False
    if runtime["status"] == "unavailable":
        return True
    sound = runtime["sound"]
    return (
        object_with(sound, "master enabled available master_draft daemon mute")
        and all(type(sound[key]) is bool for key in ("master", "enabled", "available", "master_draft"))
        and sound["daemon"] in ("ready", "starting", "stopped", "failed")
        and sound["mute"] in ("unknown", "reported_muted", "reported_unmuted")
    )


def valid_observed_value(row, runtime):
    observed, effective = row["observed"], row["effective"]
    expected_kind = "integer" if row["id"] == SOUND_VOLUME_ID else "boolean"
    if row["type"] != expected_kind or row["dependency"].get("id") != "shell.sound.enabled":
        return False
    if runtime["status"] == "unavailable":
        return observed is None and effective == {"status": "unverified", "reason": runtime["reason"]}
    if (not object_with(observed, "value draft conflict")
            or not valid_scalar(observed["value"], expected_kind) or type(observed["draft"]) is not bool
            or type(observed["conflict"]) is not bool or type(effective) is not dict):
        return False
    if effective.get("status") == "verified":
        sound = runtime["sound"]
        return (object_with(effective, "status reason value") and effective["reason"] == "configured_consumer"
                and valid_scalar(effective["value"], expected_kind)
                and effective["value"] == observed["value"] == row["preference"]["value"]
                and not observed["draft"] and not observed["conflict"] and not sound["master_draft"]
                and runtime["shell"] == "hikai" and runtime["compositor"] in ("hyprland", "niri", "mango")
                and (row["id"] in RUNTIME_IDS or runtime["compositor"] == "niri")
                and runtime["wayland"] and runtime["compositor_ready"] and runtime["ready"] and runtime["correlation"] == "matched"
                and not any(runtime[key] for key in ("loading", "saving", "pending", "conflicted", "invalid"))
                and row["dependency"]["status"] == "satisfied"
                and sound["master"] and sound["enabled"] and sound["available"] and sound["daemon"] == "ready")
    status = effective.get("status")
    return (object_with(effective, "status reason") and isinstance(status, str) and status in EFFECTIVE_REASONS
            and effective["reason"] in EFFECTIVE_REASONS[status])


def validate_response(raw, request):
    try:
        response = decode_json(raw)
    except (ValueError, RecursionError):
        raise ProviderError("invalid_provider_response") from None
    base = "version preference_schema provider request_id op status"
    if type(response) is not dict or response.get("provider") != PROVIDER:
        raise ProviderError("invalid_provider_response")
    fallback = (request["version"] in (RUNTIME_PROTOCOL, EXTENDED_RUNTIME_PROTOCOL) and response.get("version") == PROTOCOL
                and response.get("status") == "unsupported_protocol")
    if type(response.get("version")) is not int or (response["version"] != request["version"] and not fallback):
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
    extended = response["version"] == EXTENDED_RUNTIME_PROTOCOL
    observes_runtime = response["version"] in (RUNTIME_PROTOCOL, EXTENDED_RUNTIME_PROTOCOL)
    runtime_ids = EXTENDED_RUNTIME_IDS if extended else RUNTIME_IDS
    if op == "capabilities":
        ids = response.get("ids")
        if (not object_with(response, base + " ids write" + (" runtime_ids" if observes_runtime else ""))
                or not isinstance(ids, list) or not 1 <= len(ids) <= MAX_IDS
                or not all(valid_id(i) for i in ids) or len(set(ids)) != len(ids) or response["write"] is not False):
            raise ProviderError("invalid_provider_response")
        if observes_runtime and (response["runtime_ids"] != list(runtime_ids)
                                 or not set(runtime_ids).issubset(ids) or (extended and ids != list(runtime_ids))):
            raise ProviderError("invalid_provider_response")
        return response
    expected = base + (" settings" if op == "describe" else " settings document_source revision")
    if extended and (op != "get" or not 1 <= len(request["ids"]) <= len(runtime_ids)
                     or any(name not in runtime_ids for name in request["ids"])):
        raise ProviderError("invalid_provider_response")
    if observes_runtime and op == "get":
        expected += " runtime"
    if (not object_with(response, expected) or not isinstance(response["settings"], list)
            or len(response["settings"]) != len(request["ids"])):
        raise ProviderError("invalid_provider_response")
    if op == "get":
        source, revision = response["document_source"], response["revision"]
        if (source not in SOURCES or (revision is not None if source == "default_derived"
                                     else not isinstance(revision, str) or not REVISION.fullmatch(revision))):
            raise ProviderError("invalid_provider_response")
        runtime = response.get("runtime")
        if observes_runtime and (not valid_runtime(runtime, revision, source, 2 if extended else 1)
                                 if any(i in runtime_ids for i in request["ids"]) else runtime is not None):
            raise ProviderError("invalid_provider_response")
    for setting_id, row in zip(request["ids"], response["settings"]):
        if type(row) is not dict or row.get("id") != setting_id:
            raise ProviderError("invalid_provider_response")
        runtime_capable = observes_runtime and setting_id in runtime_ids
        valid = (valid_definition(row, runtime_capable) if op == "describe" else
                 valid_value(row, source, runtime_capable) and (not runtime_capable or valid_observed_value(row, runtime)))
        if not valid:
            raise ProviderError("invalid_provider_response")
    return response


def valid_read_request(op, ids):
    if op not in OPERATIONS:
        return "read_only"
    if op == "capabilities":
        return "invalid_setting_ids" if ids is not None else None
    elif (not isinstance(ids, (tuple, list)) or not 1 <= len(ids) <= MAX_IDS
          or not all(valid_id(i) for i in ids) or len(set(ids)) != len(ids)):
        return "invalid_setting_ids"
    return None


def legacy_settings(controller, op, ids, metrics, protocol=RUNTIME_PROTOCOL):
    request = {"version": protocol, "request_id": uuid4().hex, "op": op}
    if ids is not None:
        request["ids"] = list(ids)
    payload = json.dumps(request, separators=(",", ":")).encode("ascii")
    response = validate_response(run_provider(controller, payload, metrics), request)
    if protocol == RUNTIME_PROTOCOL and response["version"] == PROTOCOL and response["status"] == "unsupported_protocol":
        request["version"] = PROTOCOL
        payload = json.dumps(request, separators=(",", ":")).encode("ascii")
        response = validate_response(run_provider(controller, payload, metrics), request)
    return response


def query_settings(op, ids=None, *, source_root=None, bin_dir=None, metrics=None, protocol=RUNTIME_PROTOCOL):
    """Only accept the fixed three legacy read operations and bounded stable IDs."""
    if status := valid_read_request(op, ids):
        return {"status": status, "op": op if op in OPERATIONS else None}
    try:
        check_deadline()
        controller, mode = select_controller(source_root, bin_dir)
        return {**legacy_settings(controller, op, ids, metrics, protocol), "mode": mode}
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
    "general.settings.welcomeMsg": ("welcome message", "welcome notification", "thong bao chao mung", "loi chao mung"),
    "general.settings.nightLightTemperature": ("night light temperature", "night light warmth", "nhiet do anh sang dem", "nhiet do loc anh sang xanh"),
    "general.settings.ramThresholdMb": ("ram warning threshold", "ram threshold", "nguong canh bao ram"),
    "general.settings.wallInterval": ("wallpaper interval", "change wallpaper every", "chu ky doi hinh nen", "thoi gian doi hinh nen"),
    "general.settings.accentColorMode": ("wallpaper accent color", "accent color mode", "che do mau nhan", "che do mau chu dao"),
    "general.settings.accentColorBasedOnWallpaper": ("accent from wallpaper", "mau nhan theo hinh nen", "mau chu dao theo hinh nen"),
    "general.settings.hakuClockFontSize": ("widget clock size", "haku clock font size", "co chu dong ho"),
    "general.settings.hakuGeneralFontSize": ("widget text size", "haku general font size", "co chu widget"),
    "general.settings.hakuTerminalFontSize": ("widget terminal size", "haku terminal font size", "co chu terminal"),
    "theme.font.family": ("font family", "typeface", "ten phong chu", "phong chu he thong", "kieu chu"),
    "theme.font.size": ("font size", "co chu he thong", "kich thuoc phong chu", "kich thuoc chu"),
    "wallpaper.browser.filter": ("wallpaper filter", "browser filter", "bo loc hinh nen"),
    "wallpaper.browser.sort": ("wallpaper sort", "browser sort", "sap xep hinh nen"),
    "wallpaper.playback.hardwareDecode": ("hardware decode", "wallpaper hardware decode", "giai ma phan cung"),
    "wallpaper.playback.loop": ("wallpaper loop", "loop wallpaper", "lap video hinh nen"),
    "wallpaper.playback.pauseWhenFullscreen": ("pause when fullscreen", "wallpaper pause fullscreen", "tam dung khi toan man hinh"),
    "wallpaper.playback.profile": ("wallpaper profile", "playback profile", "ho so phat hinh nen"),
    "wallpaper.playback.unloadDelaySec": ("unload delay", "wallpaper unload delay", "do tre giai phong"),
    "wallpaper.playback.unloadWhenHidden": ("unload when hidden", "wallpaper unload hidden", "giai phong khi an"),
    "wallpaper.proxy.buildPolicy": ("proxy build policy", "wallpaper proxy policy", "chinh sach tao proxy"),
    "wallpaper.proxy.maxCacheMiB": ("proxy cache size", "wallpaper cache size", "max cache", "kich thuoc bo nho dem proxy", "bo nho dem proxy"),
    "agent.env.model": ("agent model", "tensey model", "configured model", "mo hinh agent", "mo hinh tensey", "model cau hinh"),
    "agent.env.level": ("agent level", "tensey level", "reasoning level", "muc suy luan agent", "cap do agent", "cap do tensey"),
    "agent.env.port": ("agent port", "tensey port", "cong agent", "cong tensey", "cong may chu agent"),
    "agent.env.threads": ("agent threads", "tensey threads", "cpu threads", "so luong cpu agent", "luong agent"),
    "agent.env.maxTempC": ("agent max temp", "tensey max temp", "max temp", "nhiet do toi da agent", "nguong nhiet agent"),
    "agent.env.minAvailRamMb": ("agent min ram", "tensey min ram", "min available ram", "ram kha dung toi thieu agent", "ram toi thieu agent"),
    "runtime.cava.enabled": ("cava visualizer", "cava enabled", "hien thi song am cava", "song am cava", "trinh phat song am cava"),
    "runtime.cava.colorMode": ("cava color mode", "cava color", "che do mau cava"),
    "runtime.cava.dynamicPosition": ("cava dynamic position", "cava dynamic", "vi tri dong cava"),
    "runtime.cava.height": ("cava height", "visualizer height", "chieu cao cava"),
    "runtime.cava.position": ("cava position", "visualizer position", "vi tri cava"),
    "runtime.dockbar.enabled": ("dockbar enabled", "dockbar", "thanh dockbar", "trang thai dockbar"),
    "runtime.idle.keepAwake": ("keep awake", "idle inhibit", "caffeine", "giu man hinh sang", "chong tat man hinh"),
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
ALIAS_QUERY = re.compile(r"(?:(describe|mô tả) +)?(?:(?:Hikai|HakuSpace) +)?"
                         r"(?:settings?|cài đặt|tùy chọn) *: *([^\r\n]{1,120})", re.IGNORECASE)
RUNTIME_ALIAS_QUERY = re.compile(r"(?:runtime settings?|trạng thái cài đặt) *: *([^\r\n]{1,120})", re.IGNORECASE)


@dataclass(frozen=True)
class SettingsIntent:
    op: str
    ids: tuple[str, ...] = ()
    view: str = "current"
    status: str | None = None
    vietnamese: bool = False
    synthesize: bool = False
    alias: str | None = None

    @property
    def arguments(self):
        args = {"op": self.op}
        if self.ids:
            args["ids"] = list(self.ids)
        if self.alias is not None:
            args["alias"] = self.alias
        if self.view == "effective":
            args["runtime"] = True
        return args


def is_settings_mutation(sample, text):
    mutation_text = re.sub(r"\bcai dat\b", "settings", text)
    mutation_text = re.sub(r"\bdang ap dung\b", "runtime", mutation_text)
    mutation_text = re.sub(r"\bchinh sach\b", "policy", mutation_text)
    mutation_text = re.sub(r"\btat ca\b", "all", mutation_text)
    mutation_text = re.sub(
        r"\b(?:(?:co\s+)?dang\s+(?:bat|tat|dat)(?:\s+(?:khong|ko|chua|hay\s+(?:tat|bat)))?|co\s+(?:bat|tat)\s+(?:khong|ko|chua))\b",
        " ",
        mutation_text,
    )
    imperative = bool(re.search(r"^(?:please\s+|hay\s+|lam on\s+)?(?:set|change|adjust|increase|decrease|"
                                r"toggle|enable|disable|reset|restore|apply|write|turn|make|dat|tang|giam|bat|tat|"
                                r"chinh|doi|cap nhat)\b", mutation_text) or re.search(
                                    r"\b(?:please|hay) (?:show trash|hien thung rac|hien thiet bi|de)\b", mutation_text,
                                ))
    return imperative or bool(MUTATION.search(mutation_text)) or ("=" in sample)


def resolve_intent(prompt):
    sample = prompt[:2048]
    text = normalized(SCRIPT.sub(" ", sample))
    exact = tuple(dict.fromkeys(SETTING_MENTION.findall(sample)))
    scoped = bool(SHELL_WORDS.search(text))
    has_settings = bool(SETTINGS_WORDS.search(text))
    vietnamese = bool(VOWELS_VI.search(sample))
    alias_query = ALIAS_QUERY.fullmatch(sample.strip())
    runtime_alias = RUNTIME_ALIAS_QUERY.fullmatch(sample.strip())
    aliases = [
        (len(phrase), match.start(), match.end(), key)
        for key, phrases in ALIASES.items() for phrase in phrases
        for match in re.finditer(r"\b" + re.escape(phrase) + r"\b", text)
    ]
    has_distinction = bool(re.search(r"\b(?:volume|visibility|navigation|am luong|thanh trang thai|"
                                     r"su hien thi|dieu huong|autohide|dock|taskbar|font|phong chu|wallpaper|"
                                     r"hinh nen|tensey|ram|bo nho)\b", text))
    if not (exact or alias_query or runtime_alias or scoped and (has_settings or aliases or has_distinction)):
        return None
    if len(prompt) > len(sample):
        return SettingsIntent("get", status="query_too_large", vietnamese=vietnamese)
    if is_settings_mutation(sample, text):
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
        ids = tuple(dict.fromkeys(key for _, _, key in sorted(found))) if (scoped or has_settings or runtime_alias or len(aliases) >= 1 and not alias_query) else ()
        if not exact and alias_query and all(ord(ch) < 128 for ch in alias_query[2]):
            ids = ()
    if runtime_alias and not exact and not ids:
        return SettingsIntent("get", view="effective", vietnamese=vietnamese, alias=runtime_alias[1].strip())
    if not ids:
        if DISCOVERY.search(text) or text in {"hikai settings", "hakuspace settings", "settings", "cai dat hikai"}:
            return SettingsIntent("capabilities", view="capabilities", vietnamese=vietnamese)
        if alias_query:
            description, label = alias_query.groups()
            op, view = ("describe", "description") if description else ("get", "current")
            return SettingsIntent(op, view=view, vietnamese=vietnamese, alias=label.strip())
        if re.search(r"\b(?:volume|am luong|visibility|hien thi|font|phong chu|wallpaper|hinh nen|tensey|ram|bo nho)\b", text):
            return SettingsIntent("get", status="ambiguous_setting", vietnamese=vietnamese)
        return SettingsIntent("get", status="unsupported_setting", vietnamese=vietnamese)
    if len(ids) > MAX_IDS:
        return SettingsIntent("get", status="too_many_settings", vietnamese=vietnamese)
    if not exact and len(ids) > 1 and not (re.search(r"[,;]", sample)
                                           or re.search(r"\b(?:and|with|compare|va|cung|so sanh)\b", text)):
        return SettingsIntent("get", status="ambiguous_setting", vietnamese=vietnamese)
    intent_text = normalized(SCRIPT.sub(" ", SETTING_MENTION.sub(" ", sample)))
    if re.search(r"\b(?:default|mac dinh)\b", intent_text):
        op, view = "describe", "default"
    elif re.search(r"\b(?:range|allowed|valid values|constraints|minimum|maximum|within|"
                   r"khoang|pham vi|gioi han|hop le|cho phep)\b", intent_text):
        op, view = "describe", "constraints"
    elif runtime_alias or re.search(r"\b(?:effective|applied|runtime|dang ap dung|thuc te|hieu luc|dang hoat dong)\b", intent_text):
        op, view = "get", "effective"
    elif re.search(r"\b(?:describe|description|meaning|what does|mo ta|nghia la|dung de lam gi)\b", intent_text):
        op, view = "describe", "description"
    else:
        op, view = "get", "current"
    synthesize = len(ids) > 1 and bool(re.search(r"\b(?:compare and explain|so sanh va giai thich)\b", intent_text))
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
    "runtime_extension_unavailable": ("Effective runtime unverified. This Hikai controller does not support extended Sound observation.",
                                      "Runtime chưa xác minh. Controller Hikai này chưa hỗ trợ quan sát Sound mở rộng."),
}
SOURCE_LABELS = {
    "persisted": ("persisted", "đã lưu"), "default_derived": ("default, no preference file", "mặc định, chưa có tệp cài đặt"),
    "migrated_in_memory": ("migrated in memory", "chuyển đổi trong bộ nhớ"),
}


RUNTIME_LABELS = {
    "configured_consumer": ("verified configured consumer state", "đã xác minh cấu hình đang dùng"),
    "classic_shell": ("inactive in Classic", "không hoạt động trong Classic"),
    "sound_disabled": ("sound effects disabled", "hiệu ứng âm thanh đang tắt"),
    "sound_backend_unavailable": ("sound backend unavailable", "backend âm thanh chưa sẵn sàng"),
    "unsupported_compositor": ("compositor unqualified", "compositor chưa được xác minh"),
    "compositor_unconfirmed": ("no compositor state observed", "chưa quan sát được trạng thái compositor"),
    "target_conflict": ("target draft conflicts with disk", "bản nháp của mục này xung đột với tệp"),
    "store_conflict": ("Settings draft conflict", "bản nháp Cài đặt có xung đột"),
    "store_busy": ("Settings reload or save pending", "Cài đặt đang chờ đọc lại hoặc lưu"),
    "consumer_absent": ("no applicable mounted bar consumer", "chưa có thành phần thanh công cụ phù hợp"),
    "chrome_unsettled": ("bar layout is transitioning", "bố cục thanh công cụ đang chuyển đổi"),
    "geometry_unsettled": ("Geometry consumers are not settled", "các thành phần Geometry chưa ổn định"),
    "draft_active": ("unsaved draft active", "đang dùng bản nháp chưa lưu"),
    "revision_mismatch": ("runtime has accepted a different revision", "runtime đã đọc revision khác"),
    "preference_changed": ("preferences changed during the read", "tệp tùy chọn thay đổi trong lúc đọc"),
    "revision_unavailable": ("no comparable revision", "thiếu revision để đối chiếu"),
    "preference_override": ("runtime uses a preference override", "runtime dùng tệp tùy chọn thay thế"),
    "ambiguous_runtime": ("multiple Hikai sessions", "có nhiều phiên Hikai"),
}


def render_value(row, lang):
    state = row["preference"]
    unit = row["unit"] or ""
    line = json.dumps(state["value"]) + display_unit(unit) + f" ({SOURCE_LABELS[state['source']][lang]})"
    if row.get("dependency", {}).get("status") == "inactive":
        line += ", điều kiện hiệu ứng âm thanh không thỏa" if lang else ", sound-effects dependency inactive"
    elif any(item["status"] == "inactive" for item in row.get("dependency_status", [])):
        line += " · điều kiện phụ thuộc chưa thỏa" if lang else " · preference dependency inactive"
    observed = row.get("observed")
    if observed is not None:
        line += (" · runtime quan sát được " if lang else " · observed runtime ") + json.dumps(observed["value"]) + display_unit(unit)
    effective = row["effective"]
    reason = RUNTIME_LABELS.get(effective["reason"])
    if reason is not None:
        if effective["status"] == "unverified":
            line += " · runtime chưa xác minh" if lang else " · effective runtime unverified"
        return line + " · " + reason[lang]
    return line + (" · runtime chưa xác minh" if lang else " · effective runtime unverified")


def display_unit(unit):
    return unit if unit in ("", "%") else " " + unit


def render_settings(output, intent, max_chars=MAX_OBSERVATION_BYTES):
    status = output["status"]
    lang = intent.vietnamese
    if status != "ok":
        if status == "ambiguous_setting" and output.get("candidates"):
            label = "Hãy chọn mã cài đặt" if lang else "Choose a setting ID"
            return bounded_settings_lines([label, *output["candidates"]], False, lang, max_chars)
        if status in MESSAGES:
            return MESSAGES[status][lang]
        if intent.view == "effective":
            return (f"Runtime Hikai chưa xác minh ({status})." if lang
                    else f"Effective Hikai runtime unverified ({status}).")
        return (f"Không thể đọc Cài đặt Hikai ({status})." if lang else f"Hikai Settings read unavailable ({status}).")
    if intent.op == "capabilities":
        title = "Cài đặt Hikai hỗ trợ đọc" if lang else "Readable Hikai settings"
        ids = output["ids"]
        return bounded_settings_lines([title, *ids[:MAX_RENDER_ROWS]], len(ids) > MAX_RENDER_ROWS or output.get("truncated"),
                                      lang, max_chars)
    lines = []
    for row in output["settings"][:MAX_RENDER_ROWS]:
        prefix = row["id"] + " — "
        if intent.op == "describe":
            if intent.view == "default":
                line = ("Mặc định " if lang else "Default ") + json.dumps(row["default"])
                if row["unit"]:
                    line += display_unit(row["unit"])
            elif intent.view == "constraints":
                rules = row["constraints"]
                if row["type"] == "integer":
                    if rules["maximum"] is None:
                        line = f"≥{rules['minimum']}{display_unit(row['unit'] or '')}"
                    else:
                        line = f"{rules['minimum']}–{rules['maximum']}{display_unit(row['unit'] or '')}"
                    if row["ui_step"] is not None:
                        line += (f", bước UI {row['ui_step']}" if lang else f", UI step {row['ui_step']}")
                    quantum = rules.get("quantum", rules.get("step"))
                    if quantum in (None, 1):
                        line += ", mọi số nguyên trong khoảng" if lang else ", any integer in range"
                    else:
                        line += f", bội số của {quantum}" if lang else f", multiples of {quantum}"
                elif row["type"] == "enum":
                    line = ", ".join(rules["values"])
                elif row["type"] == "string":
                    line = (f"chuỗi không rỗng (tối đa {rules['max_bytes']} byte)" if lang
                            else f"nonempty string (up to {rules['max_bytes']} bytes)")
                else:
                    line = "true hoặc false" if lang else "true or false"
            else:
                line = row["description"]
        else:
            line = render_value(row, lang)
        lines.append(prefix + line)
    return bounded_settings_lines(lines, len(output["settings"]) > MAX_RENDER_ROWS, lang, max_chars)


def bounded_settings_lines(lines, truncated, lang, budget):
    note = "Đã rút gọn kết quả." if lang else "Result truncated."
    budget = max(0, budget)
    while lines and len("\n".join([*lines, note] if truncated else lines)) > budget:
        lines.pop()
        truncated = True
    return "\n".join([*lines, note] if truncated else lines)[:budget]


def compact_settings(output, max_chars):
    budget = min(max_chars, MAX_OBSERVATION_BYTES)
    rows = output.get("settings", [])
    evidence = {"provider": output.get("provider"), "status": output["status"], "settings": [],
                "truncated": bool(output.get("truncated")) or len(rows) > MAX_RENDER_ROWS}

    def serialize():
        return json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))

    if len(serialize().encode("utf-8")) > budget:
        return "{}" if budget >= 2 else ""
    for row in rows[:MAX_RENDER_ROWS]:
        relevant = ("id", "type", "description", "default", "constraints", "unit", "ui_step", "dependencies"
                    ) if output.get("op") == "describe" else ("id", "type", "unit", "preference", "dependency",
                                                              "dependency_status", "effective", "observed")
        compact = {name: row[name] for name in relevant if name in row and row[name] is not None}
        if "consumer" in compact.get("observed", {}):
            compact["observed"] = {"value": compact["observed"]["value"]}
        evidence["settings"].append(compact)
        if len(serialize().encode("utf-8")) > budget:
            evidence["settings"].pop()
            evidence["truncated"] = True
            break
    return serialize()

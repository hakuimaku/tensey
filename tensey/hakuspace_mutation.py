"""Strict Settings v3 transport and single-operation confirmation."""

import json
import os
import re
import secrets
import selectors
import stat
import sys
import termios
import time
from dataclasses import dataclass

from tensey.deadline import AgentInterruption, cap_timeout
from tensey.hakuspace_chrome import CHROME_IDS, CLOCK, DEVICES, TITLE, TRASH
from tensey.hakuspace_geometry import BASE_RADIUS, GEOMETRY_BOUNDS, GEOMETRY_IDS, SCREEN_RADIUS
from tensey.hakuspace_visual import (HOVER_LIFT, HOVER_SCALE, TAB_STYLE, UNITS, VISUAL_IDS,
                                    accepted_visual, visual_constraints)
from tensey.hakuspace_knowledge import ProviderError
from tensey.hakuspace_settings import (
    MAX_REQUEST, PREFERENCE_SCHEMA, PROVIDER, REVISION, SOUND_VOLUME_ID, decode_json,
    object_with, run_provider, select_controller,
)


VERSION = 3
TOKEN = re.compile(r"[a-f0-9]{32}", re.ASCII)
INSTANCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{5,63}", re.ASCII)
PHASES = ("previewed", "authorized", "dispatching", "publishing", "terminal")
FIXTURE_CHANNELS = ("isolated_tty", "isolated_test")
OWNER_CHANNELS = ("qualified_tty", "qualified_native")
FIXTURE_MUTATION_IDS = ("shell.sound.volume", "shell.sound.controls", "shell.sound.hover")
OWNER_MUTATION_IDS = (*FIXTURE_MUTATION_IDS, "shell.sound.system", "shell.sound.panels")
OUTCOMES = ("cancelled", "rejected", "authorized_noop", "persisted_verified", "published_superseded", "publication_uncertain")
ERRORS = ("invalid_request_fields", "invalid_authorization", "invalid_channel", "invalid_target", "unsupported_setting",
          "experiment_disabled", "experiment_unavailable", "journal_invalid", "journal_busy", "journal_capacity",
          "unknown_operation", "operation_in_progress", "approval_consumed", "confirmation_mismatch",
          "confirmation_required", "runtime_ineligible", "preferences_unavailable", "canonical_document_required",
          "response_too_large", "unsupported_protocol", "unsupported_operation", "qualification_disabled", "session_changed")
OUTCOME_REASONS = {
    "cancelled": ("superseded_preview", "cancelled_by_client", "confirmation_declined"),
    "rejected": ("preview_expired", "dispatch_expired", "session_changed", "stale_revision", "runtime_ineligible",
                 "preferences_unavailable", "canonical_document_required", "dependency_inactive", "guard_rejected",
                 "guard_expired", "preferences_busy", "publication_unavailable"),
    "authorized_noop": ("already_current",),
    "persisted_verified": ("independent_readback", "recovered_readback"),
    "published_superseded": ("readback_diverged",),
    "publication_uncertain": ("publication_unproven",),
}
OBSERVATION_REASONS = (
    "not_eligible", "revision_superseded", "preferences_unavailable", "session_changed", "configured_consumer",
    "runtime_ineligible", "runtime_directory_unavailable", "runtime_configuration_unavailable", "runtime_display_unavailable",
    "untrusted_runtime_client", "untrusted_runtime_instance", "runtime_timeout", "runtime_output_too_large",
    "runtime_ipc_unavailable", "invalid_runtime_response", "ambiguous_runtime", "runtime_absent", "runtime_session_changed",
    "stale_runtime_sample", "preference_override", "runtime_unavailable", "classic_shell", "unsupported_compositor",
    "compositor_unconfirmed", "target_conflict", "store_conflict", "store_unavailable", "store_busy", "draft_active",
    "preference_changed", "revision_unavailable", "revision_mismatch", "consumer_mismatch", "sound_disabled",
    "sound_backend_unavailable", "geometry_unsettled", "chrome_unsettled", "consumer_absent",
)


class MutationProtocolError(ValueError):
    pass


def matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def typed_value(setting, value):
    if setting in VISUAL_IDS:
        return accepted_visual(setting, value)
    if setting in GEOMETRY_IDS:
        return valid_integer(value, GEOMETRY_BOUNDS)
    return valid_integer(value, 100) if setting == SOUND_VOLUME_ID else type(value) is bool


def valid_integer(value, limit):
    return type(value) is int and 0 <= value <= limit


def valid_operation(row, request):
    if not object_with(row, "operation phase setting previous target revision session channel outcome reason result_revision expires_in_ms timings_us ipc_calls"):
        return False
    setting = row["setting"]
    phase, outcome = row["phase"], row["outcome"]
    timings = row["timings_us"]
    allowed = (*OWNER_MUTATION_IDS, *GEOMETRY_IDS, *CHROME_IDS, *VISUAL_IDS) if "qualification" in request else FIXTURE_MUTATION_IDS
    return (
        matches(TOKEN, row["operation"]) and row["operation"] == request.get("operation", row["operation"])
        and setting in allowed and typed_value(setting, row["previous"]) and typed_value(setting, row["target"])
        and matches(REVISION, row["revision"]) and matches(INSTANCE, row["session"])
        and row["channel"] in (OWNER_CHANNELS if "qualification" in request else FIXTURE_CHANNELS) and phase in PHASES
        and valid_integer(row["expires_in_ms"], 30_000) and valid_integer(row["ipc_calls"], 8)
        and (row["result_revision"] is None or matches(REVISION, row["result_revision"]))
        and (phase == "terminal" and outcome in OUTCOMES and row["reason"] in OUTCOME_REASONS[outcome]
             or phase != "terminal" and outcome is None and row["reason"] is None)
        and (outcome not in ("authorized_noop", "persisted_verified", "published_superseded", "publication_uncertain")
             or matches(REVISION, row["result_revision"]))
        and (outcome != "authorized_noop" or row["previous"] == row["target"] and row["result_revision"] == row["revision"])
        and type(timings) is dict and timings.keys() <= {"guard", "lock_wait", "lock_held", "guard_grant", "journal", "persistence", "read_back"}
        and all(valid_integer(item, 60_000_000) for item in timings.values())
    )


def validate_mutation_response(raw, request):
    try:
        response = decode_json(raw)
    except (ValueError, RecursionError):
        raise MutationProtocolError("invalid_mutation_response") from None
    base = "version preference_schema provider request_id op status"
    if (type(response) is not dict or type(response.get("version")) is not int or response["version"] != VERSION
            or type(response.get("preference_schema")) is not int or response["preference_schema"] != PREFERENCE_SCHEMA
            or response.get("provider") != PROVIDER or response.get("request_id") != request["request_id"]
            or response.get("op") != request["op"]):
        raise MutationProtocolError("invalid_mutation_response")
    status = response.get("status")
    if status != "ok":
        if object_with(response, base) and status in ERRORS:
            return response
        raise MutationProtocolError("invalid_mutation_response")
    operation = response.get("operation")
    op = request["op"]
    extra = " preview" if op == "preview" else " observation" if op == "status" else ""
    if not object_with(response, base + " operation" + extra) or not valid_operation(operation, request):
        raise MutationProtocolError("invalid_mutation_response")
    if op == "preview":
        preview = response["preview"]
        setting = operation["setting"]
        geometry = setting in GEOMETRY_IDS
        if setting in VISUAL_IDS:
            dependency, effect = "idle_visual_consumer", "configured_visual_effect"
        elif geometry:
            dependency, effect = "settled_geometry", "configured_geometry_consumer"
        elif setting in CHROME_IDS:
            dependency, effect = "settled_chrome_host", "configured_chrome_visibility"
        else:
            dependency, effect = "sound_enabled", "configured_sound_consumer"
        if (operation["phase"] != "previewed" or operation["setting"] != request["setting"]
                or operation["target"] != request["target"] or type(operation["target"]) is not type(request["target"])
                or operation["channel"] != request["channel"]
                or not object_with(preview, "challenge no_op constraints effect dependency target_draft unrelated_draft conflict eligible")
                or not matches(TOKEN, preview["challenge"]) or preview["eligible"] is not True
                or preview["no_op"] is not (operation["previous"] == operation["target"])
                or preview["target_draft"] is not False or preview["conflict"] is not False
                or type(preview["unrelated_draft"]) is not bool or preview["dependency"] != dependency
                or preview["effect"] != effect):
            raise MutationProtocolError("invalid_mutation_response")
        if operation["setting"] == SOUND_VOLUME_ID:
            bounds = preview["constraints"]
            if (not object_with(bounds, "minimum maximum step") or type(bounds["minimum"]) is not int
                    or type(bounds["maximum"]) is not int or bounds != {"minimum": 0, "maximum": 100, "step": None}):
                raise MutationProtocolError("invalid_mutation_response")
        elif geometry:
            bounds = preview["constraints"]
            if (not object_with(bounds, "minimum maximum quantum")
                    or not all(valid_integer(bounds[k], GEOMETRY_BOUNDS) for k in bounds)
                    or bounds["quantum"] < 1 or bounds["minimum"] > bounds["maximum"]
                    or any(not bounds["minimum"] <= value <= bounds["maximum"] or value % bounds["quantum"]
                           for value in (operation["previous"], operation["target"]))):
                raise MutationProtocolError("invalid_mutation_response")
        elif setting in VISUAL_IDS:
            bounds = preview["constraints"]
            expected = visual_constraints(setting)
            if (bounds != expected or type(bounds) is not dict
                    or any(type(bounds[key]) is not type(value) for key, value in expected.items())):
                raise MutationProtocolError("invalid_mutation_response")
        elif preview["constraints"] != {}:
            raise MutationProtocolError("invalid_mutation_response")
    if op == "status":
        observation = response["observation"]
        if (not object_with(observation, "current_revision runtime reason ipc_calls runtime_us")
                or observation["runtime"] not in ("verified", "unverified") or observation["reason"] not in OBSERVATION_REASONS
                or not valid_integer(observation["ipc_calls"], 3) or not valid_integer(observation["runtime_us"], 2_000_000)
                or (observation["current_revision"] is not None and not matches(REVISION, observation["current_revision"]))):
            raise MutationProtocolError("invalid_mutation_response")
        if observation["runtime"] == "verified" and (
                operation["outcome"] not in ("authorized_noop", "persisted_verified")
                or observation["reason"] != "configured_consumer" or observation["ipc_calls"] != 3
                or observation["current_revision"] != operation["result_revision"]):
            raise MutationProtocolError("invalid_mutation_response")
    return response


@dataclass(frozen=True)
class MutationPreview:
    operation: str
    setting: str
    previous: int | bool | str
    target: int | bool | str
    revision: str
    session: str
    channel: str
    challenge: str
    expires_in_ms: int
    ipc_calls: int
    unrelated_draft: bool
    deadline: float


class MutationClient:
    def __init__(self, credential, *, channel, client_id=None, source_root=None, bin_dir=None):
        if not matches(TOKEN, credential) or channel not in self.channels:
            raise MutationProtocolError("invalid_mutation_client")
        self.credential = credential
        self.client_id = secrets.token_hex(16) if client_id is None else client_id
        if not matches(TOKEN, self.client_id):
            raise MutationProtocolError("invalid_fixture_client")
        self.channel = channel
        self.source_root = source_root
        self.bin_dir = bin_dir
        self.previews = {}

    def request(self, op, *, metrics=None, **fields):
        if op not in ("preview", "authorize", "commit", "cancel", "status"):
            raise MutationProtocolError("unsupported_operation")
        expected = {"setting", "target", "channel"} if op == "preview" else {"operation"}
        if op == "authorize":
            expected |= {"challenge", "decision"}
        if fields.keys() != expected:
            raise MutationProtocolError("invalid_request_fields")
        request = {"version": VERSION, "op": op, "request_id": secrets.token_hex(16), self.credential_key: self.credential,
                   "client": self.client_id, **fields}
        payload = json.dumps(request, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(payload) > MAX_REQUEST:
            raise MutationProtocolError("request_too_large")
        code, _ = select_controller(self.source_root, self.bin_dir)
        response = (run_provider(code, payload, metrics, owner=True) if self.credential_key == "qualification"
                    else run_provider(code, payload, metrics))
        reply = validate_mutation_response(response, request)
        row = reply.get("operation")
        if row:
            if metrics is not None and self.credential_key == "qualification":
                metrics.ipc_subprocesses += row["ipc_calls"]
            prior = self.previews.get(row["operation"])
            if prior and any(row[key] != getattr(prior, key) for key in ("setting", "previous", "target", "revision", "session", "channel")):
                raise MutationProtocolError("mutated_preview")
        return reply

    def preview(self, setting, target, metrics=None):
        started = time.monotonic()
        reply = self.request("preview", metrics=metrics, setting=setting, target=target, channel=self.channel)
        if reply["status"] != "ok":
            raise MutationProtocolError(reply["status"])
        row = reply["operation"]
        fields = {key: row[key] for key in ("operation", "setting", "previous", "target", "revision", "session", "channel", "expires_in_ms", "ipc_calls")}
        preview = MutationPreview(**fields, challenge=reply["preview"]["challenge"],
                                  unrelated_draft=reply["preview"]["unrelated_draft"],
                                  deadline=started + row["expires_in_ms"] / 1000)
        self.previews[preview.operation] = preview
        return preview

    def authorize(self, preview, decision, metrics=None):
        if type(decision) is not bool or self.previews.get(preview.operation) != preview:
            raise MutationProtocolError("confirmation_mismatch")
        return self.request("authorize", metrics=metrics, operation=preview.operation, challenge=preview.challenge,
                            decision="approve" if decision else "decline")

    def commit(self, preview, metrics=None):
        if self.previews.get(preview.operation) != preview:
            raise MutationProtocolError("confirmation_mismatch")
        return self.request("commit", metrics=metrics, operation=preview.operation)

    def cancel(self, preview, metrics=None):
        if self.previews.get(preview.operation) != preview:
            raise MutationProtocolError("confirmation_mismatch")
        return self.request("cancel", metrics=metrics, operation=preview.operation)

    def status(self, operation, metrics=None):
        return self.request("status", metrics=metrics, operation=operation)

    def wait_status(self, operation, *, timeout=3.0, verify_runtime=False, metrics=None, on_sample=None):
        deadline = time.monotonic() + timeout
        while True:
            reply = self.status(operation, metrics)
            if on_sample is not None:
                on_sample(reply)
            row = reply.get("operation", {})
            if row.get("phase") == "terminal":
                if (not verify_runtime or row["outcome"] not in ("persisted_verified", "authorized_noop")
                        or reply["observation"]["runtime"] == "verified"):
                    return reply
            if time.monotonic() >= deadline or reply["status"] not in ("ok", "journal_busy"):
                return reply
            time.sleep(0.035)


class FixtureMutationClient(MutationClient):
    credential_key = "fixture"
    channels = FIXTURE_CHANNELS


class QualifiedMutationClient(MutationClient):
    credential_key = "qualification"
    channels = OWNER_CHANNELS


def display_value(setting, value):
    if setting in VISUAL_IDS:
        return f"{value}{UNITS[setting]}"
    return f"{value} px" if setting in GEOMETRY_IDS else f"{value}%" if setting == SOUND_VOLUME_ID else "On" if value else "Off"


LABELS = {
    HOVER_LIFT: "Hikai Dock hover lift", HOVER_SCALE: "Hikai Dock hover scale",
    TAB_STYLE: "HakuMenu tab style",
    CLOCK: "Hikai bar clock", TITLE: "Hikai window title module",
    TRASH: "Hikai Dock Trash icon", DEVICES: "Hikai Dock device icons",
    SOUND_VOLUME_ID: "Hikai sound effects volume",
    BASE_RADIUS: "Hikai interface corner radius",
    SCREEN_RADIUS: "Hikai physical screen corner radius",
    "shell.sound.controls": "Hikai control sounds",
    "shell.sound.hover": "Hikai hover sounds",
    "shell.sound.system": "Hikai system sounds",
    "shell.sound.panels": "Hikai panel sounds",
}


VISUAL_CONFIRMATION = {
    HOVER_LIFT: "Idle Niri Dock. Updates the configured lift from 0 to 48 px at full hover",
    HOVER_SCALE: "Idle Niri Dock. Updates configured growth from 0 to 100% at full hover",
    TAB_STYLE: "Idle HakuMenu. Updates the tab indicator style to underline or pill",
}


def public_preview(preview):
    geometry = preview.setting in GEOMETRY_IDS
    dependency = ("Settled Niri layout. Updates interface or screen corner geometry" if geometry else
                  "Settled Niri bar host. Updates configured visibility" if preview.setting in CHROME_IDS else
                  "Hikai sound effects enabled and runtime ready")
    fields = {}
    if preview.setting in VISUAL_IDS:
        dependency = VISUAL_CONFIRMATION[preview.setting]
        fields["constraints"] = visual_constraints(preview.setting)
    return {
        "operation": preview.operation, "setting": preview.setting, "label": LABELS[preview.setting],
        "current": preview.previous, "target": preview.target,
        "unit": UNITS.get(preview.setting, " px" if geometry else "%" if preview.setting == SOUND_VOLUME_ID else ""),
        **fields,
        "dependency": dependency, "eligible": True, "conflict": False,
        "unrelated_draft": preview.unrelated_draft, "expires_in_ms": max(0, int((preview.deadline - time.monotonic()) * 1000)),
    }


def confirm_tty_preview(preview):
    """Read a new, operation-specific response from the controlling terminal."""
    fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY | os.O_CLOEXEC | os.O_NONBLOCK)
    try:
        evidence = public_preview(preview)
        seconds = evidence["expires_in_ms"] / 1000
        termios.tcflush(fd, termios.TCIFLUSH)
        draft_warning = "Other Settings drafts will be kept.\n" if evidence["unrelated_draft"] else ""
        choices = evidence.get("constraints", {}).get("values")
        value_choices = "Allowed values: " + ", ".join(choices) + ".\n" if choices else ""
        prompt = (f"{evidence['label']} ({preview.setting})\n"
                  f"Current {display_value(preview.setting, preview.previous)} → target {display_value(preview.setting, preview.target)}\n"
                  f"{evidence['dependency']}. Eligible, no conflict. Expires in {seconds:.1f}s.\n"
                  f"{value_choices}{draft_warning}"
                  f"Type apply {preview.operation} to confirm or press Enter to cancel.\n")
        written = prompt.encode()
        if os.write(fd, written) != len(written):
            raise OSError("incomplete confirmation display")
        reply = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            while len(reply) < 128:
                remaining = cap_timeout(preview.deadline - time.monotonic())
                if remaining <= 0 or not selector.select(remaining):
                    return "expired"
                chunk = os.read(fd, 128 - len(reply))
                if not chunk:
                    return "decline"
                reply.extend(chunk)
                if b"\n" in reply:
                    return "approve" if reply == f"apply {preview.operation}\n".encode("ascii") else "decline"
        return "decline"
    finally:
        os.close(fd)


def terminal_outcome(status):
    operation = status.get("operation", {})
    observation = status.get("observation", {})
    outcome = operation.get("outcome")
    if outcome == "persisted_verified":
        if observation.get("reason") == "revision_superseded":
            return "published_superseded", "revision_superseded"
        if observation.get("runtime") != "verified":
            return "persisted_runtime_unverified", observation.get("reason") or "runtime_unavailable"
    if not outcome or outcome == "publication_uncertain":
        return "unknown", operation.get("reason") or status["status"]
    return outcome, operation["reason"]


def execute_confirmed_mutation(client, setting, target, confirm, *, metrics=None):
    """Drive a single owner operation. Once commit is attempted, only status resolves its outcome."""
    started = time.monotonic_ns()
    timings = {}
    failures = (OSError, ProviderError, MutationProtocolError, AgentInterruption, KeyboardInterrupt)

    def timed(name, action, *args):
        before = time.monotonic_ns()
        try:
            return action(*args)
        finally:
            timings[name] = round((time.monotonic_ns() - before) / 1_000_000, 3)

    def result(outcome, reason, status=None):
        return {
            "setting": setting, "target": target, "outcome": outcome, "reason": reason,
            "current_revision": status.get("observation", {}).get("current_revision") if status else None,
            "timings_ms": timings, "inference_requests": 0,
            "machine_ms": round((time.monotonic_ns() - started) / 1_000_000 - timings.get("confirmation", 0), 3),
        }

    try:
        preview = timed("preview", client.preview, setting, target, metrics)
    except failures as error:
        reason = str(error) if isinstance(error, (MutationProtocolError, ProviderError)) else "provider_unavailable"
        return result("rejected", reason)
    try:
        decision = timed("confirmation", confirm, preview)
    except failures:
        decision = "decline"
    if decision != "approve" or time.monotonic() >= preview.deadline:
        try:
            timed("cancel", client.cancel, preview, metrics)
        except failures:
            pass
        expired = decision == "expired" or time.monotonic() >= preview.deadline
        return result("rejected" if expired else "cancelled", "preview_expired" if expired else "confirmation_declined")
    confirmed_at = time.monotonic_ns()

    def observation(reply):
        elapsed = round((time.monotonic_ns() - confirmed_at) / 1_000_000, 3)
        runtime_us = reply.get("observation", {}).get("runtime_us")
        if type(runtime_us) is int and runtime_us > 0:
            timings["runtime_sample"] = runtime_us / 1000
        if reply.get("operation", {}).get("outcome") == "persisted_verified":
            timings.setdefault("confirmation_to_persistence", elapsed)
        if reply.get("observation", {}).get("runtime") == "verified":
            timings.setdefault("confirmation_to_runtime", elapsed)

    try:
        approval = timed("authorize", client.authorize, preview, True, metrics)
    except failures:
        return result("rejected", "authorization_unavailable")
    approved = approval.get("operation", {})
    if approved.get("phase") != "authorized":
        return result(approved.get("outcome") or "rejected", approved.get("reason") or approval["status"])
    try:
        timed("commit_dispatch", client.commit, preview, metrics)
    except failures:
        pass
    try:
        status = timed("status", lambda: client.wait_status(preview.operation, verify_runtime=True,
                                                           metrics=metrics, on_sample=observation))
    except failures:
        return result("unknown", "status_unavailable")
    return result(*terminal_outcome(status), status)


def native_parent():
    parent = f"/proc/{os.getppid()}"
    try:
        expected = os.stat("/usr/bin/quickshell", follow_symlinks=False)
        return (stat.S_ISREG(expected.st_mode) and expected.st_uid == 0 and not expected.st_mode & 0o022
                and os.stat(parent).st_uid == os.getuid() and os.path.samestat(expected, os.stat(f"{parent}/exe"))
                and stat.S_ISFIFO(os.fstat(0).st_mode) and stat.S_ISFIFO(os.fstat(1).st_mode))
    except OSError:
        return False


def native_frame(event, **fields):
    print(json.dumps({"confirmation_version": 1, "event": event, **fields},
                     separators=(",", ":"), ensure_ascii=True), flush=True)


def read_native_frame(deadline):
    fd = sys.stdin.fileno()
    data = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while len(data) < 256:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                return None
            chunk = os.read(fd, 256 - len(data))
            if not chunk:
                return None
            data.extend(chunk)
            if b"\n" in data:
                try:
                    return decode_json(data)
                except (ValueError, RecursionError):
                    return None
    return None


def confirm_native_preview(client, preview):
    native_frame("preview", **public_preview(preview), client=client.client_id)
    reply = read_native_frame(preview.deadline)
    if time.monotonic() >= preview.deadline or reply == {"operation": preview.operation, "decision": "expire"}:
        return "expired"
    if reply == {"operation": preview.operation, "decision": "approve"}:
        return "approve"
    return "decline"


def confirm_fixture_preview(preview):
    with open("/dev/tty", encoding="utf-8") as terminal_input, open("/dev/tty", "w", encoding="utf-8") as terminal_output:
        terminal_output.write(f"Isolated Hikai fixture {preview.session}\n{preview.setting}\n"
                              f"Current {json.dumps(preview.previous)} → requested {json.dumps(preview.target)}\n"
                              f"Revision {preview.revision}\nType 'apply {preview.operation}' to authorize this operation.\n")
        terminal_output.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(terminal_input, selectors.EVENT_READ)
            if not selector.select(preview.expires_in_ms / 1000):
                return False
        return terminal_input.readline(128).rstrip("\r\n") == f"apply {preview.operation}"

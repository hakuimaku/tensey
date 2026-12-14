"""Settings v3 client for the isolated mutation harness. No Agent tool imports it."""

import json
import re
import secrets
import selectors
import time
from dataclasses import dataclass

from tensey.hakuspace_settings import (
    MAX_REQUEST, PREFERENCE_SCHEMA, PROVIDER, REVISION, RUNTIME_IDS, decode_json,
    object_with, run_provider, select_controller,
)


VERSION = 3
TOKEN = re.compile(r"[a-f0-9]{32}", re.ASCII)
INSTANCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{5,63}", re.ASCII)
PHASES = ("previewed", "authorized", "dispatching", "publishing", "terminal")
OUTCOMES = ("cancelled", "rejected", "authorized_noop", "persisted_verified", "published_superseded", "publication_uncertain")
ERRORS = ("invalid_request_fields", "invalid_authorization", "invalid_channel", "invalid_target", "unsupported_setting",
          "experiment_disabled", "experiment_unavailable", "journal_invalid", "journal_busy", "journal_capacity",
          "unknown_operation", "operation_in_progress", "approval_consumed", "confirmation_mismatch",
          "confirmation_required", "runtime_ineligible", "preferences_unavailable", "canonical_document_required",
          "response_too_large", "unsupported_protocol", "unsupported_operation")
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
    "sound_backend_unavailable",
)


class MutationProtocolError(ValueError):
    pass


def matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def typed_value(setting, value):
    return type(value) is (int if setting == RUNTIME_IDS[0] else bool)


def valid_integer(value, limit):
    return type(value) is int and 0 <= value <= limit


def valid_operation(row, request):
    if not object_with(row, "operation phase setting previous target revision session channel outcome reason result_revision expires_in_ms timings_us ipc_calls"):
        return False
    setting = row["setting"]
    phase, outcome = row["phase"], row["outcome"]
    timings = row["timings_us"]
    return (
        matches(TOKEN, row["operation"]) and row["operation"] == request.get("operation", row["operation"])
        and setting in RUNTIME_IDS and typed_value(setting, row["previous"]) and typed_value(setting, row["target"])
        and matches(REVISION, row["revision"]) and matches(INSTANCE, row["session"])
        and row["channel"] in ("isolated_test", "isolated_tty") and phase in PHASES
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
        if (operation["phase"] != "previewed" or operation["setting"] != request["setting"]
                or operation["target"] != request["target"] or type(operation["target"]) is not type(request["target"])
                or operation["channel"] != request["channel"]
                or not object_with(preview, "challenge no_op constraints effect dependency target_draft unrelated_draft conflict eligible")
                or not matches(TOKEN, preview["challenge"]) or preview["eligible"] is not True
                or preview["no_op"] is not (operation["previous"] == operation["target"])
                or preview["target_draft"] is not False or preview["conflict"] is not False
                or type(preview["unrelated_draft"]) is not bool or preview["dependency"] != "sound_enabled"
                or preview["effect"] != "configured_sound_consumer"):
            raise MutationProtocolError("invalid_mutation_response")
        if operation["setting"] == RUNTIME_IDS[0]:
            bounds = preview["constraints"]
            if (not object_with(bounds, "minimum maximum step") or type(bounds["minimum"]) is not int
                    or type(bounds["maximum"]) is not int or bounds["step"] is not None
                    or not all(bounds["minimum"] <= operation[name] <= bounds["maximum"] for name in ("target", "previous"))):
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
    previous: int | bool
    target: int | bool
    revision: str
    session: str
    channel: str
    challenge: str
    expires_in_ms: int
    ipc_calls: int


class FixtureMutationClient:
    def __init__(self, fixture, *, channel, client_id=None, source_root=None, bin_dir=None):
        if not matches(TOKEN, fixture) or channel not in ("isolated_test", "isolated_tty"):
            raise MutationProtocolError("invalid_fixture_client")
        self.fixture = fixture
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
        request = {"version": VERSION, "op": op, "request_id": secrets.token_hex(16), "fixture": self.fixture,
                   "client": self.client_id, **fields}
        payload = json.dumps(request, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(payload) > MAX_REQUEST:
            raise MutationProtocolError("request_too_large")
        code, _ = select_controller(self.source_root, self.bin_dir)
        reply = validate_mutation_response(run_provider(code, payload, metrics), request)
        row = reply.get("operation")
        if row:
            prior = self.previews.get(row["operation"])
            if prior and any(row[key] != getattr(prior, key) for key in ("setting", "previous", "target", "revision", "session", "channel")):
                raise MutationProtocolError("mutated_preview")
        return reply

    def preview(self, setting, target, metrics=None):
        reply = self.request("preview", metrics=metrics, setting=setting, target=target, channel=self.channel)
        if reply["status"] != "ok":
            raise MutationProtocolError(reply["status"])
        row = reply["operation"]
        fields = {key: row[key] for key in ("operation", "setting", "previous", "target", "revision", "session", "channel", "expires_in_ms", "ipc_calls")}
        preview = MutationPreview(**fields, challenge=reply["preview"]["challenge"])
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

    def wait_status(self, operation, *, timeout=3.0, verify_runtime=False, metrics=None):
        deadline = time.monotonic() + timeout
        while True:
            reply = self.status(operation, metrics)
            row = reply.get("operation", {})
            if row.get("phase") == "terminal":
                if (not verify_runtime or row["outcome"] not in ("persisted_verified", "authorized_noop")
                        or reply["observation"]["runtime"] == "verified"):
                    return reply
            if time.monotonic() >= deadline or reply["status"] not in ("ok", "journal_busy"):
                return reply
            time.sleep(0.035)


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

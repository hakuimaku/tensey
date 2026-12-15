"""Bounded validation and selection for the attested Shell Settings v4 reader."""

import json
import re
from uuid import uuid4

from tensey.deadline import check_deadline
from tensey.hakuspace_knowledge import ProviderError, normalized
from tensey.hakuspace_settings import (
    ERRORS, EXTENDED_RUNTIME_IDS, EXTENDED_RUNTIME_PROTOCOL, MAX_IDS, MAX_RENDER_ROWS, MAX_REQUEST, MAX_RESPONSE,
    PREFERENCE_SCHEMA, PROVIDER, REVISION, RUNTIME_IDS, SOURCES,
    decode_json, legacy_settings, object_with, run_provider, select_controller, valid_id, valid_read_request,
)


VERSION = 4
OPERATIONS = ("capabilities", "list", "describe", "get")
LIMITS = {"catalog_ids": 256, "page_rows": 24, "request_ids": MAX_IDS, "id_bytes": 96,
          "request_bytes": MAX_REQUEST, "response_bytes": MAX_RESPONSE}
MAX_PAGES = 11
MAX_ENUMERATION_BYTES = 128 * 1024
BASE = "version preference_schema provider request_id op status"
TYPES = ("boolean", "integer", "enum")
ERRORS_V4 = ERRORS | {"stale_catalog", "invalid_page_limit", "invalid_prefix", "unsupported_prefix",
                      "invalid_cursor", "preference_override"}
UNVERIFIED = {"status": "unverified", "reason": "no_authoritative_runtime_observation"}
AVAILABILITY = {"status": "supported", "shells": ["hikai"], "compositors": ["hyprland", "niri", "mango"]}
CATALOG_ID = re.compile(r"[A-Za-z][A-Za-z0-9.-]{0,95}", re.ASCII)


def require(ok):
    if not ok:
        raise ProviderError("invalid_v4_response")


def bounded_text(value, limit):
    return type(value) is str and 0 < len(value.encode("utf-8")) <= limit and value.isprintable()


def integer(value, minimum=-(2**53 - 1), maximum=2**53 - 1):
    return type(value) is int and minimum <= value <= maximum


def digest(value):
    return type(value) is str and REVISION.fullmatch(value) is not None


def tokens(value, count, size):
    return (type(value) is list and len(value) <= count and all(bounded_text(item, size) for item in value)
            and len(value) == len(set(value)))


def shell_id(value):
    return valid_id(value) and value.startswith("shell.")


def qualified_prefix(value):
    return value is None or value == "shell" or shell_id(value)


def validate_summary(row):
    require(shell_id(row["id"]) and bounded_text(row["label"], 120)
            and row["type"] in TYPES and row["availability"] == AVAILABILITY)


def validate_domain(kind, rules):
    if kind == "boolean":
        require(rules == {})
    elif kind == "enum":
        require(object_with(rules, "values") and tokens(rules["values"], 16, 64) and bool(rules["values"]))
    else:
        require(object_with(rules, "minimum maximum quantum"))
        low, high, quantum = rules["minimum"], rules["maximum"], rules["quantum"]
        require(integer(low) and integer(high) and low <= high and integer(quantum, 1)
                and low % quantum == 0 and high % quantum == 0)


def fits(value, kind, rules):
    if kind == "boolean":
        return type(value) is bool
    if kind == "enum":
        return type(value) is str and value in rules["values"]
    return integer(value, rules["minimum"], rules["maximum"]) and value % rules["quantum"] == 0


def validate_dependencies(deps, setting):
    require(type(deps) is list and len(deps) <= 8)
    seen = set()
    for row in deps:
        require(object_with(row, "id behavior equals") or object_with(row, "id behavior one_of"))
        name = row["id"]
        require(valid_id(name) and name.startswith(("shell.", "runtime.")) and name not in seen and name != setting)
        require(row["behavior"] in ("disable", "collapse", "hide"))
        if "equals" in row:
            require(type(row["equals"]) is bool or integer(row["equals"]) or bounded_text(row["equals"], 64))
        else:
            require(tokens(row["one_of"], 16, 64) and bool(row["one_of"]))
        seen.add(name)


def validate_scalar(row, setting, source):
    fields = "id label type availability catalog_id storage_key default description aliases constraints unit ui_step dependencies access"
    require(object_with(row, fields + (" preference dependency_status effective" if source else "")))
    validate_summary(row)
    require(row["id"] == setting and row["storage_key"] == setting.partition(".")[2]
            and type(row["catalog_id"]) is str and CATALOG_ID.fullmatch(row["catalog_id"])
            and bounded_text(row["description"], 240) and tokens(row["aliases"], 8, 64)
            and (row["unit"] is None or bounded_text(row["unit"], 32))
            and (row["ui_step"] is None or (row["type"] == "integer" and integer(row["ui_step"], 1)))
            and object_with(row["access"], "read write verify_runtime") and row["access"]["read"] is True
            and row["access"]["write"] is False and row["access"]["verify_runtime"] is False)
    kind, rules = row["type"], row["constraints"]
    validate_domain(kind, rules)
    require(fits(row["default"], kind, rules))
    validate_dependencies(row["dependencies"], setting)
    if source is None:
        return
    preference = row["preference"]
    require(type(preference) is dict and preference.get("source") in SOURCES)
    persisted = preference["source"] == "persisted"
    require(object_with(preference, "source value persisted" if persisted else "source value"))
    require(fits(preference["value"], kind, rules))
    require(preference["source"] == source or (source == "migrated_in_memory" and persisted))
    if persisted:
        require(type(preference["persisted"]) is type(preference["value"]) and preference["persisted"] == preference["value"])
    if source == "default_derived":
        require(preference["value"] == row["default"])
    require(row["effective"] == UNVERIFIED)
    states = row["dependency_status"]
    require(type(states) is list and len(states) == len(row["dependencies"]))
    for state, declared in zip(states, row["dependencies"], strict=True):
        require(object_with(state, "id status evidence") and state["id"] == declared["id"])
        expected = ("satisfied", "inactive") if shell_id(state["id"]) else ("unverified",)
        evidence = "preference_snapshot" if shell_id(state["id"]) else "runtime_not_observed"
        require(state["status"] in expected and state["evidence"] == evidence)


def validate_page(reply, request, catalog_size):
    require(object_with(reply, BASE + " catalog_revision prefix after_id limit total count truncated next_after_id settings"))
    prefix, after, limit = (request.get("prefix"), request.get("after_id"), request.get("limit", LIMITS["page_rows"]))
    total, count, rows = reply["total"], reply["count"], reply["settings"]
    require(reply["prefix"] == prefix and reply["after_id"] == after and type(reply["limit"]) is int and reply["limit"] == limit
            and integer(total, 1, catalog_size) and (prefix not in (None, "shell") or total == catalog_size)
            and integer(count, 1, min(total, limit)) and type(rows) is list and len(rows) == count
            and type(reply["truncated"]) is bool)
    last = after
    for row in rows:
        require(object_with(row, "id label type availability"))
        validate_summary(row)
        name = row["id"]
        require((prefix is None or name.startswith(prefix + ".")) and (last is None or name > last))
        last = name
    more = reply["truncated"]
    require(reply["next_after_id"] == (last if more else None))
    require(not more or (count == limit and count < total))
    if after is None:
        require(count == min(total, limit) and more == (count < total))
    else:
        require(count < total)


def validate_response(raw, request, catalog_size=None):
    require(type(raw) is bytes and len(raw) <= MAX_RESPONSE)
    reply = decode_json(raw)
    op = request["op"]
    require(type(reply) is dict and reply.get("provider") == PROVIDER and reply.get("request_id") == request["request_id"]
            and reply.get("op") == op and type(reply.get("preference_schema")) is int
            and reply["preference_schema"] == PREFERENCE_SCHEMA and type(reply.get("version")) is int)
    if (op == "capabilities" and reply["version"] == 1 and reply.get("status") == "unsupported_protocol"
            and object_with(reply, BASE)):
        return reply
    require(reply["version"] == VERSION and type(reply.get("status")) is str)
    if reply["status"] != "ok":
        require(reply["status"] in ERRORS_V4 and object_with(reply, BASE))
        return reply
    require(digest(reply.get("catalog_revision")))
    if op == "capabilities":
        require(object_with(reply, BASE + " catalog_revision catalog_size operations write limits")
                and reply["operations"] == list(OPERATIONS) and reply["write"] is False
                and integer(reply["catalog_size"], 1, LIMITS["catalog_ids"])
                and reply["limits"] == LIMITS and all(type(x) is int for x in reply["limits"].values()))
        return reply
    require(reply["catalog_revision"] == request["catalog_revision"])
    if op == "list":
        validate_page(reply, request, catalog_size)
        return reply
    fields = BASE + " catalog_revision settings"
    require(object_with(reply, fields + (" document_source revision" if op == "get" else "")))
    source = None
    if op == "get":
        source = reply["document_source"]
        require(source in SOURCES and (reply["revision"] is None if source == "default_derived" else digest(reply["revision"])))
    require(type(reply["settings"]) is list and len(reply["settings"]) == len(request["ids"]))
    for row, setting in zip(reply["settings"], request["ids"], strict=True):
        validate_scalar(row, setting, source)
    if source is not None:
        values = {row["id"]: row["preference"]["value"] for row in reply["settings"]}
        for row in reply["settings"]:
            for rule, observed in zip(row["dependencies"], row["dependency_status"], strict=True):
                if rule["id"] in values:
                    value = values[rule["id"]]
                    allowed = rule.get("one_of", [rule.get("equals")])
                    matching = any(type(value) is type(candidate) and value == candidate for candidate in allowed)
                    require(observed["status"] == ("satisfied" if matching else "inactive"))
    return reply


class ScalarReader:
    """Keep one attested executable snapshot across negotiation and pagination."""

    def __init__(self, controller, metrics=None):
        self.controller = controller
        self.metrics = metrics
        self.received = 0
        self.capability = self.request("capabilities")

    def request(self, op, **fields):
        check_deadline()
        request = {"version": VERSION, "request_id": uuid4().hex, "op": op, **fields}
        size = None
        if op != "capabilities":
            request["catalog_revision"] = self.capability["catalog_revision"]
            size = self.capability["catalog_size"]
        payload = json.dumps(request, separators=(",", ":"), allow_nan=False).encode("ascii")
        raw = run_provider(self.controller, payload, self.metrics)
        self.received += len(raw)
        try:
            return validate_response(raw, request, size)
        except (UnicodeError, TypeError, KeyError, ValueError, RecursionError) as error:
            raise ProviderError("invalid_v4_response") from error

    def pages(self, prefix=None, *, complete=True):
        if not qualified_prefix(prefix):
            return {"status": "invalid_prefix", "op": "list"}
        rows = []
        initial = self.received
        cursor = total = None
        for page_number in range(1, MAX_PAGES + 1):
            page = self.request("list", prefix=prefix, after_id=cursor, limit=LIMITS["page_rows"])
            if page["status"] != "ok":
                return page
            remaining = self.received - initial
            require(remaining <= MAX_ENUMERATION_BYTES and (total is None or total == page["total"]))
            total = page["total"]
            rows.extend(page["settings"])
            require((len(rows) < total) if page["truncated"] else len(rows) == total)
            if not complete or not page["truncated"]:
                return {**page, "settings": rows, "ids": [row["id"] for row in rows],
                        "pages": page_number, "page_bytes": remaining}
            cursor = page["next_after_id"]
        raise ProviderError("enumeration_limit")

    def resolve_alias(self, alias):
        query = normalized(alias)
        initial = self.received
        listed = self.pages()
        if listed["status"] != "ok":
            return listed
        found = []
        for start in range(0, len(listed["ids"]), MAX_IDS):
            response = self.request("describe", ids=listed["ids"][start:start + MAX_IDS])
            require(self.received - initial <= MAX_ENUMERATION_BYTES)
            if response["status"] != "ok":
                return response
            found.extend(row["id"] for row in response["settings"]
                         if any(normalized(text) == query for text in (row["label"], *row["aliases"])))
        if len(found) != 1:
            return {"status": "ambiguous_setting" if found else "unsupported_setting", "candidates": found[:MAX_RENDER_ROWS]}
        return {"status": "ok", "ids": found}


def runtime_read(controller, ids, metrics):
    if all(name in RUNTIME_IDS for name in ids):
        return legacy_settings(controller, "get", ids, metrics)
    result = legacy_settings(controller, "get", ids, metrics, EXTENDED_RUNTIME_PROTOCOL)
    if result["version"] == 1:
        return {"op": "get", "status": "runtime_extension_unavailable"}
    return result


def scalar_read(reader, op, ids, *, runtime=False):
    qualified = [name for name in ids if name in EXTENDED_RUNTIME_IDS] if runtime and op == "get" else []
    if len(qualified) == len(ids):
        return runtime_read(reader.controller, qualified, reader.metrics)
    result = reader.request(op, ids=list(ids))
    if not qualified or result["status"] != "ok":
        return result
    sampled = runtime_read(reader.controller, qualified, reader.metrics)
    if sampled["status"] == "runtime_extension_unavailable":
        return result
    if sampled["status"] != "ok":
        return sampled
    if (sampled["revision"], sampled["document_source"]) == (result["revision"], result["document_source"]):
        samples = {row["id"]: row for row in sampled["settings"]}
        for row in result["settings"]:
            observation = samples.get(row["id"])
            if (observation is not None and observation["type"] == row["type"]
                    and observation["preference"] == row["preference"]):
                row["effective"] = observation["effective"]
                if "observed" in observation:
                    row["observed"] = observation["observed"]
    return result


def query_agent_settings(op, ids=None, *, alias=None, runtime=False, prefix=None, complete=False,
                         source_root=None, bin_dir=None, metrics=None):
    """Use v4 for preferences and explicit runtime reads for qualified Sound IDs."""
    if op not in ("capabilities", "get", "describe"):
        return {"status": "read_only", "op": None}
    if alias is None:
        if status := valid_read_request(op, ids):
            return {"status": status, "op": op}
    elif ids is not None or op == "capabilities" or not bounded_text(alias, 120) or not normalized(alias):
        return {"status": "invalid_setting_ids", "op": op}
    if prefix is not None and (op != "capabilities" or not qualified_prefix(prefix)):
        return {"status": "invalid_prefix", "op": op}
    try:
        check_deadline()
        controller, mode = select_controller(source_root, bin_dir)
        if runtime and op == "get" and ids and all(name in EXTENDED_RUNTIME_IDS for name in ids):
            return {**runtime_read(controller, ids, metrics), "mode": mode}
        reader = ScalarReader(controller, metrics)
        cap = reader.capability
        if cap["version"] == 1:
            if alias is not None or prefix is not None:
                return {"status": "unsupported_setting", "op": op}
            return {**legacy_settings(controller, op, ids, metrics), "mode": mode}
        if cap["status"] != "ok":
            return {**cap, "mode": mode}
        if op == "capabilities":
            return {**reader.pages(prefix, complete=complete), "op": op, "mode": mode}
        if alias is not None:
            match = reader.resolve_alias(alias)
            if match["status"] != "ok":
                return {**match, "op": op}
            ids = match["ids"]
        result = scalar_read(reader, op, ids, runtime=runtime)
        return {**result, "mode": mode}
    except ProviderError as error:
        return {"status": str(error), "op": op}
    except FileNotFoundError:
        return {"status": "provider_unavailable", "op": op}
    except (OSError, ValueError, RecursionError):
        return {"status": "invalid_provider", "op": op}

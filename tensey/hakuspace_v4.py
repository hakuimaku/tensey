"""Bounded validation and selection for the attested Shell Settings v4 reader."""

import json
import re
from uuid import uuid4

from tensey.deadline import check_deadline
from tensey.hakuspace_chrome import CHROME_IDS, CHROME_PROVIDER, consumer_matches, valid_consumer
from tensey.hakuspace_visual import (HOVER_LIFT, HOVER_SCALE, VISUAL_DOMAIN, VISUAL_IDS, VISUAL_PROVIDER,
                                    visual_constraints, visual_consumer, visual_matches)
from tensey.hakuspace_geometry import BASE_RADIUS, DOMAIN_PROTOCOL, GEOMETRY_IDS, GEOMETRY_PROVIDER, frame_matches, valid_frame
from tensey.hakuspace_knowledge import ProviderError, normalized
from tensey.hakuspace_settings import (
    EFFECTIVE_REASONS, ERRORS, EXTENDED_RUNTIME_IDS, EXTENDED_RUNTIME_PROTOCOL, MAX_IDS, MAX_RENDER_ROWS, MAX_REQUEST, MAX_RESPONSE,
    PREFERENCE_SCHEMA, PROVIDER, REVISION, RUNTIME_IDS, SOURCES,
    decode_json, legacy_settings, object_with, run_provider, select_controller, valid_id, valid_read_request,
    valid_runtime_envelope, validate_response as validate_legacy_response,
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


DOMAINS = {"sound": list(EXTENDED_RUNTIME_IDS), "geometry": list(GEOMETRY_IDS)}
DISCOVER_DOMAINS = {**DOMAINS, "chrome": list(CHROME_IDS)}
QUERY_DOMAINS = {**DISCOVER_DOMAINS, VISUAL_DOMAIN: list(VISUAL_IDS)}


def validate_geometry_row(row, setting, source, runtime, *, chrome=False, visual=False):
    require(type(row) is dict and "observed" in row and "effective" in row)
    observed, effective = row["observed"], row["effective"]
    preference_row = {key: value for key, value in row.items() if key != "observed"}
    validate_scalar({**preference_row, "effective": UNVERIFIED}, setting, source)
    if visual:
        require(row["constraints"] == visual_constraints(setting))
        expected = ("integer", "px") if setting == HOVER_LIFT else ("integer", "%") if setting == HOVER_SCALE else ("enum", None)
    else:
        expected = ("boolean", None) if chrome else ("integer", "px")
    require((row["type"], row["unit"]) == expected)
    if runtime["status"] == "unavailable":
        require(observed is None and effective == {"status": "unverified", "reason": runtime["reason"]})
        return
    require(object_with(observed, "id value draft conflict dependencies_clean consumer") and observed["id"] == setting
            and fits(observed["value"], row["type"], row["constraints"])
            and all(type(observed[key]) is bool for key in ("draft", "conflict", "dependencies_clean")))
    consumer = observed["consumer"]
    require(type(consumer) is list)
    value = row["preference"]["value"]
    if visual:
        require(len(consumer) <= 8 and all(visual_consumer(host, setting) for host in consumer)
                and len({host["output"] for host in consumer}) == len(consumer))
        matches = bool(consumer) and all(visual_matches(host, setting, value) for host in consumer)
    elif chrome:
        require(len(consumer) <= 8 and all(valid_consumer(host, setting) for host in consumer)
                and len({host["output"] for host in consumer}) == len(consumer))
        matches = (bool(consumer) and len({host["host"] for host in consumer}) == 1
                   and all(consumer_matches(host, setting, value) for host in consumer))
    elif setting == BASE_RADIUS:
        require(len(consumer) == 4 and all(integer(item, 0, 96) for item in consumer))
        matches = consumer == [value, (8 * value + 3) // 6, (14 * value + 3) // 6, 4 * value]
    else:
        require(len(consumer) <= 8 and all(valid_frame(frame) for frame in consumer)
                and len({row["output"] for row in consumer}) == len(consumer))
        matches = bool(consumer) and all(frame_matches(frame, value) for frame in consumer)
    require(type(effective) is dict)
    if effective.get("status") == "verified":
        require(object_with(effective, "status reason value") and effective["reason"] == "configured_consumer"
                and type(effective["value"]) is type(value) and effective["value"] == observed["value"] == value and matches
                and not observed["draft"] and not observed["conflict"] and observed["dependencies_clean"]
                and source == "persisted" and runtime["correlation"] == "matched" and runtime["stable"]
                and runtime["shell"] == "hikai" and runtime["compositor"] == "niri"
                and runtime["wayland"] and runtime["compositor_ready"] and runtime["ready"]
                and not any(runtime[key] for key in ("invalid", "pending", "loading", "saving", "conflicted")))
    else:
        reasons = {**EFFECTIVE_REASONS, "unverified": (*EFFECTIVE_REASONS["unverified"], *(("chrome_unsettled", "consumer_absent")
                   if chrome or visual else ("geometry_unsettled",)))}
        status = effective.get("status")
        require(object_with(effective, "status reason") and type(status) is str and status in reasons
                and effective["reason"] in reasons[status])


def validate_domain_response(raw, request):
    require(type(raw) is bytes and len(raw) <= MAX_RESPONSE)
    reply = decode_json(raw)
    require(type(reply) is dict and reply.get("provider") == PROVIDER and reply.get("request_id") == request["request_id"]
            and reply.get("op") == request["op"] and type(reply.get("preference_schema")) is int
            and reply["preference_schema"] == PREFERENCE_SCHEMA and type(reply.get("version")) is int)
    status, domain = reply.get("status"), request.get("domain")
    legacy_status = "unsupported_operation" if request["op"] == "discover" else "unsupported_protocol"
    if reply["version"] == 1 and status == legacy_status and object_with(reply, BASE):
        return reply
    require(reply["version"] == DOMAIN_PROTOCOL and reply.get("domain") == domain and type(status) is str)
    fields = BASE + " domain"
    if status != "ok":
        require(status in ERRORS_V4 and object_with(reply, fields))
        return reply
    if request["op"] in ("capabilities", "discover"):
        domains = DISCOVER_DOMAINS if request["op"] == "discover" else DOMAINS
        require(object_with(reply, fields + " domains write") and reply["domains"] == domains and reply["write"] is False)
    elif request["op"] == "domain_info":
        require(domain in QUERY_DOMAINS and object_with(reply, fields + " ids write")
                and reply["ids"] == QUERY_DOMAINS[domain] and reply["write"] is False)
    elif domain == "sound":
        projected = {key: value for key, value in reply.items() if key != "domain"}
        projected["version"] = EXTENDED_RUNTIME_PROTOCOL
        validate_legacy_response(json.dumps(projected, allow_nan=False).encode(), {**request, "version": EXTENDED_RUNTIME_PROTOCOL})
    else:
        require(domain in ("geometry", "chrome", VISUAL_DOMAIN) and object_with(reply, fields + " document_source revision settings runtime"))
        source, revision, runtime = reply["document_source"], reply["revision"], reply["runtime"]
        provider = {"geometry": GEOMETRY_PROVIDER, "chrome": CHROME_PROVIDER, VISUAL_DOMAIN: VISUAL_PROVIDER}[domain]
        require(source in SOURCES and (revision is None if source == "default_derived" else digest(revision))
                and valid_runtime_envelope(runtime, revision, source, 1, provider, "stable")
                and (runtime["status"] == "unavailable" or type(runtime["stable"]) is bool)
                and type(reply["settings"]) is list and len(reply["settings"]) == len(request["ids"]))
        for row, setting in zip(reply["settings"], request["ids"], strict=True):
            validate_geometry_row(row, setting, source, runtime, chrome=domain == "chrome", visual=domain == VISUAL_DOMAIN)
    return reply


def domain_request(controller, metrics, op, **fields):
    check_deadline()
    request = {"version": DOMAIN_PROTOCOL, "request_id": uuid4().hex, "op": op, **fields}
    raw = run_provider(controller, json.dumps(request, separators=(",", ":")).encode("ascii"), metrics)
    try:
        reply = validate_domain_response(raw, request)
    except (ProviderError, UnicodeError, TypeError, KeyError, ValueError, RecursionError) as error:
        raise ProviderError("invalid_domain_response") from error
    if metrics is not None and "runtime" in reply:
        metrics.ipc_subprocesses += reply["runtime"]["ipc_calls"]
    return reply


def merge_runtime(result, sampled):
    if (sampled["revision"], sampled["document_source"]) != (result["revision"], result["document_source"]):
        return
    samples = {row["id"]: row for row in sampled["settings"]}
    for row in result["settings"]:
        observation = samples.get(row["id"])
        if observation is not None and observation["type"] == row["type"] and observation["preference"] == row["preference"]:
            row["effective"] = observation["effective"]
            if "observed" in observation:
                row["observed"] = observation["observed"]


def scalar_read(reader, op, ids, *, runtime=False):
    sound = [name for name in ids if name in EXTENDED_RUNTIME_IDS] if runtime and op == "get" else []
    geometry = [name for name in ids if name in GEOMETRY_IDS] if runtime and op == "get" else []
    chrome = [name for name in ids if name in CHROME_IDS] if runtime and op == "get" else []
    visual = [name for name in ids if name in VISUAL_IDS] if runtime and op == "get" else []
    if sound and len(sound) == len(ids):
        return runtime_read(reader.controller, sound, reader.metrics)
    result = reader.request(op, ids=list(ids))
    if result["status"] != "ok":
        return result
    samples = []
    if visual:
        extension = domain_request(reader.controller, reader.metrics, "domain_info", domain=VISUAL_DOMAIN)
        if extension["status"] == "ok":
            samples.append(domain_request(reader.controller, reader.metrics, "get", domain=VISUAL_DOMAIN, ids=visual))
        elif extension["status"] != "unsupported_operation":
            return extension
    if chrome or geometry:
        capability = domain_request(reader.controller, reader.metrics, "discover" if chrome else "capabilities")
        if chrome and capability["status"] == "unsupported_operation":
            capability = domain_request(reader.controller, reader.metrics, "capabilities")
        if capability["status"] == "ok":
            samples.extend(
                domain_request(reader.controller, reader.metrics, "get", domain=domain, ids=subset)
                for domain, subset in (("sound", sound), ("geometry", geometry), ("chrome", chrome))
                if subset and domain in capability.get("domains", DOMAINS)
            )
            sound = []
        elif capability["version"] != 1:
            return capability
    if sound:
        sampled = runtime_read(reader.controller, sound, reader.metrics)
        if sampled["status"] != "runtime_extension_unavailable":
            samples.append(sampled)
    for sampled in samples:
        if sampled["status"] != "ok":
            return sampled
    identities = {
        (sampled["runtime"]["instance"], sampled["runtime"]["shell"], sampled["runtime"]["compositor"])
        for sampled in samples if sampled.get("runtime", {}).get("status") == "observed"
    }
    matching_visual_revision = not visual or all(
        (sampled["revision"], sampled["document_source"]) == (result["revision"], result["document_source"])
        for sampled in samples
    )
    if len(identities) <= 1 and matching_visual_revision:
        for sampled in samples:
            merge_runtime(result, sampled)
    return result


def query_agent_settings(op, ids=None, *, alias=None, runtime=False, prefix=None, complete=False,
                         source_root=None, bin_dir=None, metrics=None):
    """Use v4 for preferences and explicit runtime reads for qualified domains."""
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

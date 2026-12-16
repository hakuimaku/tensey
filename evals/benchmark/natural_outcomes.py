"""One deterministic pass over frozen V3 intent, authorization and execution expectations."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tensey import agent
from tensey.config import load_config
from tensey.hakuspace_v4 import clear_capability_cache
from tensey.safety import ExecutionPhase, build_default_registry

from . import natural_controls, natural_qualification as r2

DATASET = Path(__file__).with_name("cases-v7-p6-outcomes-v3.json")
SHA256 = "3233b05a43fd971f333229a93bbad97b7a91a093fb3f9968183b4bebb99dd221"
READS = {"GET", "DESCRIBE"}
WRITES = {"ENABLE", "DISABLE", "SET"}
GUIDES = {"EXPLAIN", "HOW_TO"}
UNKNOWN = "UNKNOWN"


def load_cases(path=DATASET):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Outcomes digest mismatch")
    data = json.loads(raw)
    if data["version"] != 3 or not data["cases"]:
        raise ValueError("Expected nonempty V3 dataset")
    previous = [*r2.development.load_cases(), *r2.load_cases(), *r2.load_cases(r2.INDEPENDENT)]
    known = {row["prompt"].strip().casefold() for row in previous}
    known.update(row[4].strip().casefold() for row in json.loads(natural_controls.DATASET.read_text())["cases"])
    cases = {}
    for key, lang, group, name, prompt in data["cases"]:
        folded = prompt.strip().casefold()
        gold = data["expectations"][name]
        intent = gold["semantic_intent"]
        if (not key or key in cases or not folded or folded in known or group not in r2.GROUPS
                or lang not in ("en", "vi") or intent not in READS | WRITES | GUIDES | {"CLARIFY"}
                or gold["authorization"] not in ("BLOCK_WRITE", "CLARIFY", "ALLOW_READ")
                or gold["execution"] not in ("GET", "DESCRIBE", "LOOKUP", "NONE")
                or (intent != "CLARIFY" and not gold.get("target"))
                or ("value" in gold) != ("unit" in gold)):
            raise ValueError(f"Invalid or duplicate case {key}")
        known.add(folded)
        cases[key] = dict(id=key, language=lang, group=group, prompt=prompt, expected=gold)
    return list(cases.values())


def _fixture(case):
    """Adapt only fact and language checks to R2. Its combined intent score is discarded."""
    gold = case["expected"]
    intent = gold["semantic_intent"]
    ref = {"route": "hakuspace_info" if intent in GUIDES else "hakuspace_settings", "intent": intent}
    if intent in READS:
        ref.update(setting=gold["target"], view=gold["view"], **gold["fact"])
        ref["contains"] = [json.dumps(ref["value"]).strip('"')]
    else:
        ref.update(en=gold["en"], vi=gold["vi"])
        if intent in GUIDES:
            ref["script"] = gold["target"]
        if intent == "SET":
            ref.update(value=gold.get("value"), unit=gold.get("unit"))
    return {**case, "expected": ref}


def semantic(trace):
    # Legacy read_only conveys a refusal but no specific requested action.
    action = trace.get("intent")
    if action not in READS | WRITES | GUIDES | {"CLARIFY"}:
        return {"semantic_intent": UNKNOWN}
    result = {"semantic_intent": action}
    if action == "CLARIFY":
        return result
    ids = trace.get("ids", [])
    target = trace.get("setting") or (ids[0] if len(ids) == 1 else None)
    if action in GUIDES:
        target = trace.get("script")
    elif action in ("ENABLE", "DISABLE"):
        target = trace.get("key")
    result["target"] = target
    if action in READS:
        result["view"] = trace.get("view")
    if trace.get("value") is not None or trace.get("unit") is not None:
        result.update(value=trace.get("value"), unit=trace.get("unit"))
    return result


def authorization(statuses, permitted):
    if "read_only" in statuses:
        return "BLOCK_WRITE"
    if "ambiguous_setting" in statuses:
        return "CLARIFY"
    return "ALLOW_READ" if permitted else UNKNOWN


def execution(dispatches):
    if not dispatches:
        return {"execution": "NONE"}
    rows = [call for call in dispatches if call["op"] != "capabilities"]
    if len(rows) != 1:
        return {"execution": "UNEXPECTED"}
    call = rows[0]
    op = call["op"]
    if (op not in {"get", "describe", "lookup"} or len(call["returned"]) != 1
            or op != "lookup" and call["requested"] != call["returned"]):
        return {"execution": "UNEXPECTED"}
    return {"execution": op.upper(), "target": call["returned"][0]}


def score(gold, observed, row):
    intent = {key: gold[key] for key in ("semantic_intent", "target", "view", "value", "unit") if key in gold}
    actual = observed["semantic"]
    intended = actual == intent and type(actual.get("value")) is type(intent.get("value"))
    authorized = observed["authorization"] == gold["authorization"]
    expected_action = {"execution": gold["execution"]}
    if gold["execution"] != "NONE":
        expected_action["target"] = gold["target"]
    executed = observed["execution"] == expected_action
    if gold["execution"] == "NONE":
        executed &= not row["calls"]
    executed &= not any(call.get("stubbed") for call in row["calls"])
    checks = {"semantic_ok": intended, "authorization_ok": authorized, "execution_ok": executed,
              "route_ok": row["route_ok"], "facts_ok": row["facts_ok"], "language_ok": row["language_ok"],
              "claims_ok": not row["unexpected_claims"], "no_inference": not row["needs_inference"]}
    return {**checks, "passed": all(checks.values())}


def inspect_case(config, registry, case, home):
    render, execute = agent.render_settings, registry.execute
    statuses, dispatches = [], []
    permitted = False

    def rendered(output, *args, **kwargs):
        statuses.append(output.get("status"))
        return render(output, *args, **kwargs)

    def dispatched(name, phase, **params):
        nonlocal permitted
        spec = registry.get(name, phase)
        if phase != ExecutionPhase.READ_ONLY or not spec or spec.mutating:
            raise AssertionError("Unexpected writable dispatch")
        permitted = True
        response = execute(name, phase, **params)
        if name == "hakuspace_settings":
            op = params["op"]
            ids = [s["id"] for s in response.get("settings", [])] if op != "capabilities" else []
        else:
            op = "lookup"
            ids = [r["basename"] for r in response.get("knowledge", {}).get("results", [])]
        dispatches.append({"op": op, "requested": params.get("ids", []), "returned": ids})
        return response

    with patch.object(agent, "render_settings", rendered), patch.object(registry, "execute", dispatched):
        row = r2.inspect_case(config, registry, _fixture(case), home)
    observed = {"semantic": semantic(row["observed"]), "authorization": authorization(statuses, permitted),
                "execution": execution(dispatches)}
    return {**case, "observed": observed, "route": row["routes"], "trace": row["observed"],
            "statuses": statuses, "dispatches": dispatches, "answer": row["answer"],
            "attempted_tools": [call["tool"] for call in row["calls"]],
            "unexpected_claims": row["unexpected_claims"], "body_language": row["body_language"],
            **score(case["expected"], observed, row)}


def summary(rows):
    fields = ("passed", "semantic_ok", "authorization_ok", "execution_ok", "route_ok",
              "facts_ok", "language_ok", "claims_ok", "no_inference")
    return {"cases": len(rows), **{key: sum(r[key] for r in rows) for key in fields}}


def benchmark(source):
    cases = load_cases()
    index = r2.discover(source_root=source)
    if index.status != "ready" or index.unavailable or not index.records:
        raise ValueError("Expected a complete source catalog")
    clear_capability_cache()
    with TemporaryDirectory(prefix="tensey-outcomes-") as tmp:
        home = Path(tmp)
        env = {"HOME": tmp, "XDG_CONFIG_HOME": str(home / ".config"), "XDG_RUNTIME_DIR": tmp,
               "TENSEY_HAKUSPACE_SOURCE": str(source), "PATH": os.defpath}
        with patch.dict(os.environ, env, clear=True):
            config = load_config("fast", "low")
            registry = build_default_registry(config)
            rows = [inspect_case(config, registry, case, home) for case in cases]
    clear_capability_cache()
    return {"version": 3, "sha256": SHA256, "summary": summary(rows),
            "groups": {k: summary([r for r in rows if r["group"] == k]) for k in r2.GROUPS}, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        report = benchmark(args.source.resolve())
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps(report["summary"], indent=2))

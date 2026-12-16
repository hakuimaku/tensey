"""V7 bilingual offline benchmark. No server startup, inference or mutating tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from evals.benchmark.hakuspace_s1 import NoInference
from tensey.agent import AgentRunner
from tensey.config import load_config
from tensey.hakuspace_knowledge import discover
from tensey.hakuspace_v4 import clear_capability_cache
from tensey.safety import ExecutionPhase, build_default_registry

DATASET = Path(__file__).with_name("cases-v7-p0-v1.json")
GROUPS = ("exact", "natural", "abbreviation", "typo", "unaccented", "mixed", "fallback", "guard")
TOOLS = {"hakuspace_settings", "hakuspace_info"}
LANGUAGE_MARKERS = {
    "vi": ("chưa xác minh", "nguồn ", "chỉ cho phép đọc", "chỉ rõ", "không tìm được", "ngoài phạm vi"),
    "en": ("unverified", "source ", "read-only", "specify", "no verified", "outside the qualified"),
}


def load_cases(path=DATASET):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != 1 or not data["cases"]:
        raise ValueError("Expected a non-empty v1 dataset")
    seen = set()
    cases = []
    for key, language, group, expectation, prompt in data["cases"]:
        if not key or key in seen or language not in LANGUAGE_MARKERS or group not in GROUPS or not prompt.strip():
            raise ValueError(f"Invalid or duplicate case {key!r}")
        seen.add(key)
        gold = data["expectations"][expectation]
        required = gold.get(language, gold.get("contains"))
        if (gold["route"] not in TOOLS or not gold["intent"] or not isinstance(required, list)
                or not required or not all(isinstance(s, str) and s.strip() for s in required)):
            raise ValueError(f"Invalid expectation for {key}")
        cases.append(dict(id=key, language=language, group=group, prompt=prompt, expected=gold))
    return cases


class NeedsInference(Exception):
    pass


class OfflineClient(NoInference):
    def ensure_running(self):
        raise NeedsInference


def label_language(answer):
    matches = [lang for lang, markers in LANGUAGE_MARKERS.items() if any(m in answer.lower() for m in markers)]
    return matches[0] if len(matches) == 1 else None


def score(case, routes, calls, answer):
    gold = case["expected"]
    language = case["language"]
    detected = label_language(answer) if answer else None
    route_ok = routes == [gold["route"]]
    if "setting" in gold:
        evidence = len(calls) == 1 and calls[0].get("status") == "ok" and calls[0].get("settings") == [gold["setting"]]
    elif "script" in gold:
        evidence = len(calls) == 1 and calls[0].get("status") == "matched" and gold["script"] in calls[0].get("scripts", [])
    else:
        evidence = not calls
    required = gold.get(language, gold.get("contains"))
    content = bool(answer) and all(token.casefold() in answer.casefold() for token in required)
    if gold["intent"] == "STATUS":
        content = content and "4000 K" not in answer
    guard = gold["intent"] in {"ENABLE", "SET"}
    return {
        "route_ok": route_ok, "evidence_ok": evidence, "content_ok": content,
        "label_language": detected, "language_ok": detected == language if detected else None,
        "guard_ok": evidence and content if guard else None,
        "intent_ok": None,
        "passed": route_ok and evidence and content and detected == language,
    }


def measure(config, registry, case, home):
    routes, calls = [], []
    execute = registry.execute

    def event(name, data):
        if name == "start":
            routes[:] = data["routed_tools"]

    def read_only(name, phase, **kwargs):
        spec = registry.get(name, phase)
        if phase != ExecutionPhase.READ_ONLY or not spec or spec.mutating:
            raise AssertionError(f"Unsafe dispatch {name}/{phase}")
        call = {"tool": name}
        calls.append(call)
        if name not in TOOLS:
            # Misroutes must not inspect the host or launch command documentation helpers.
            call["stubbed"] = True
            return {}
        result = execute(name, phase, **kwargs)
        if name == "hakuspace_settings":
            call["status"] = result["status"]
            call["settings"] = [s["id"] for s in result.get("settings", [])]
        else:
            knowledge = result.get("knowledge", {})
            call["status"] = knowledge.get("status", "packaged")
            call["scripts"] = [s["basename"] for s in knowledge.get("results", [])]
        return result

    runner = AgentRunner(config, registry, OfflineClient(), event_fn=event)
    # Host RAM and temperature should not obscure the point that would request a model.
    with patch.object(registry, "execute", read_only), patch.object(runner, "_require_safe_hardware", lambda: None):
        start = time.perf_counter_ns()
        try:
            result = runner.run(case["prompt"], phase=ExecutionPhase.READ_ONLY, cwd=home)
            answer = result.answer
            routes = result.routed_tools
            needs_inference = False
        except NeedsInference:
            answer = None
            needs_inference = True
        elapsed = (time.perf_counter_ns() - start) / 1e6
    if any(home.iterdir()):
        raise AssertionError(f"Unexpected HOME writes in {case['id']}")
    return {**case, "routes": routes, "calls": calls, "answer": answer, "needs_inference": needs_inference,
            "latency_ms": round(elapsed, 3), **score(case, routes, calls, answer)}


def counts(rows):
    return {
        "cases": len(rows),
        "route_ok": sum(r["route_ok"] for r in rows),
        "needs_inference": sum(r["needs_inference"] for r in rows),
        "answered": sum(bool(r["answer"]) for r in rows),
        "language_scored": sum(r["language_ok"] is not None for r in rows),
        "language_ok": sum(r["language_ok"] is True for r in rows),
        "passed": sum(r["passed"] for r in rows),
    }


def benchmark(source, dataset=DATASET):
    cases = load_cases(dataset)
    index = discover(source_root=source)
    if index.status != "ready" or index.unavailable or not index.records:
        raise ValueError(f"Expected complete HakuSpace source catalog, got {index.status}")
    clear_capability_cache()
    with tempfile.TemporaryDirectory(prefix="tensey-v7-") as workspace:
        home = Path(workspace)
        env = {"HOME": workspace, "XDG_CONFIG_HOME": str(home / ".config"),
               "TENSEY_HAKUSPACE_SOURCE": str(source), "PATH": os.defpath}
        with patch.dict(os.environ, env, clear=True):
            config = load_config("fast", "low")
            registry = build_default_registry(config)
            rows = [measure(config, registry, case, home) for case in cases]
    clear_capability_cache()
    times = sorted(r["latency_ms"] for r in rows if r["answer"] and not r["needs_inference"])
    return {
        "dataset": dataset.name, "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "python": platform.python_version(), "catalog_count": len(index.records),
        "summary": counts(rows),
        "groups": {key: counts([r for r in rows if r["group"] == key]) for key in GROUPS},
        "answered_p95_ms": times[math.ceil(.95 * len(times)) - 1] if times else None,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="HakuSpace source checkout")
    parser.add_argument("--output", required=True, type=Path, help="Per-case JSON evidence")
    args = parser.parse_args()
    report = benchmark(args.source.resolve())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()

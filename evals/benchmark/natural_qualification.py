"""V7-P6 offline qualification on frozen bilingual requests and isolated defaults."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import resource
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from tensey import agent
from tensey.config import load_config
from tensey.hakuspace_knowledge import discover
from tensey.hakuspace_v4 import clear_capability_cache
from tensey.safety import build_default_registry

from . import natural_interaction as development

DATASET = Path(__file__).with_name("cases-v7-p6-v1.json")
SHA256 = "c9bd9dd04383e1d27e4ed604245921f30ea87878fdec586be8a50cd7e2d2501b"
INDEPENDENT = Path(__file__).with_name("cases-v7-p6-independent-v2.json")
INDEPENDENT_SHA = "ffc16b3d195408281f0d2242be840cac08c5d71d5e40082a0b4300f7541c6047"
GROUPS = ("exact", "natural", "typo", "abbreviation", "mixed", "ambiguous", "guard")
GUARDS = {"SET", "DISABLE", "BLOCK_WRITE"}
FLAGS = {"nightlight_toggle.sh": {"--off"}, "screenshot.sh": {"--fullscreen"}}
UNKNOWN = "UNRESOLVED"


def load_cases(path=DATASET):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != (INDEPENDENT_SHA if path == INDEPENDENT else SHA256):
        raise ValueError("Holdout digest mismatch")
    data = json.loads(raw)
    known = {row["prompt"] for row in development.load_cases()}
    if path == INDEPENDENT:
        known.update(row["prompt"] for row in load_cases())
        controls = json.loads(DATASET.with_name("cases-v7-p6-controls-v1.json").read_text())
        known.update(row[4] for row in controls["cases"])
    cases = []
    for key, language, group, name, prompt in data["cases"]:
        expected = data["expectations"][name]
        if prompt in known or group not in GROUPS or language not in ("en", "vi"):
            raise ValueError(key)
        known.add(prompt)
        expected["route"] = "hakuspace_info" if "script" in expected else "hakuspace_settings"
        if "setting" in expected:
            expected["contains"] = [json.dumps(expected["value"]).strip('"')]
        cases.append(dict(id=key, language=language, group=group, prompt=prompt, expected=expected))
    return cases


def body_language(answer):
    # Source attribution alone is not evidence of the response language.
    body = re.split(r"\n(?:Source|Nguồn) ", answer or "")[0]
    vi = re.search(r"\b(?:mặc định|chưa xác minh|chỉ rõ|chỉ cho phép|chụp|tùy chọn|kiểm tra|ánh sáng|bảng tạm)\b", body, re.I)
    en = re.search(r"\b(?:default|unverified|read-only|specify|select|turn|check|captures|clipboard|entire screen)\b",
                   body, re.I)
    return ("vi" if vi else "en") if bool(vi) != bool(en) else None


def observed_intent(settings, natural):
    if natural:
        return natural.intent
    if not settings:
        return UNKNOWN
    if settings.status:
        return {"ambiguous_setting": "CLARIFY", "read_only": "BLOCK_WRITE"}.get(settings.status, UNKNOWN)
    return settings.op.upper()


def fact_matches(gold, output, answer):
    if not answer or not output or output.get("status") != "ok" or output.get("op") != gold["intent"].lower():
        return False
    rows = output.get("settings", [])
    if len(rows) != 1 or rows[0]["id"] != gold["setting"] or rows[0]["unit"] != gold["unit"]:
        return False
    row = rows[0]
    if gold["intent"] == "GET":
        preference = row["preference"]
        value = preference["value"]
        if (preference["source"] != "default_derived" or row["effective"]["status"] != "unverified"
                or not re.search(r"default, no preference file|mặc định, chưa có tệp cài đặt", answer)
                or not re.search(r"runtime unverified|runtime chưa xác minh", answer)):
            return False
    else:
        value = row["default"]
        if not re.search(r"— (?:Default|Mặc định) ", answer):
            return False
    if type(value) is not type(gold["value"]) or value != gold["value"]:
        return False
    token = json.dumps(value, ensure_ascii=False)
    if type(value) is bool:
        return ("(" + token + ")") in answer and ("(" + json.dumps(not value) + ")") not in answer
    unit = re.escape(gold["unit"] or "")
    return bool(re.search(r"(?<![\w.+-])" + re.escape(token) + r"\s*" + unit + r"(?![\w.-])", answer))


def unexpected_claims(answer, expected):
    script = expected.get("script")
    flags = set(re.findall(r"(?<!\w)--[a-z][\w-]*", answer))
    scripts = set(re.findall(r"[\w-]+\.sh\b", answer))
    ids = set(re.findall(r"\b[a-zA-Z]+(?:\.[a-zA-Z][\w]*){2,}\b", answer))
    return sorted((scripts - {script}) | (flags - FLAGS.get(script, set())) | (ids - {expected.get("setting")}))


def score(row, trace, output):
    expected = row["expected"]
    answer = row["answer"] or ""
    intent = expected["intent"]
    correct_intent = trace["intent"] == intent
    if "view" in expected:
        correct_intent &= trace.get("view") == expected["view"]
    if intent == "SET":
        correct_intent &= trace.get("value") == expected["value"] and trace.get("unit") == expected["unit"]
    language = body_language(answer)
    if "setting" in expected:
        facts = fact_matches(expected, output, answer)
    else:
        facts = row["content_ok"] and row["evidence_ok"]
    if intent == "STATUS" and re.search(r"\b\d+\s*K\b", answer):
        facts = False
    unexpected = unexpected_claims(answer, expected)
    passed = (row["route_ok"] and correct_intent and facts and language == row["language"]
              and not unexpected and not row["needs_inference"])
    return {"intent_ok": correct_intent, "observed": trace, "facts_ok": facts,
            "body_language": language, "language_ok": language == row["language"],
            "guard_ok": facts and not row["calls"] if intent in GUARDS else None,
            "unexpected_claims": unexpected, "passed": passed}


def inspect_case(config, registry, case, home):
    trace = {"intent": UNKNOWN}
    execute, plan, catalog = registry.execute, agent._plan_routes, agent.catalog_read
    fresh = None

    def record(settings, natural):
        trace.update(intent=observed_intent(settings, natural))
        if natural:
            trace.update(asdict(natural))
        elif settings:
            trace.update(view=settings.view, status=settings.status, ids=list(settings.ids))

    def planned(*args, **kwargs):
        result = plan(*args, **kwargs)
        record(*result[1:])
        return result

    def discovered(*args, **kwargs):
        natural = catalog(*args, **kwargs)
        if natural:
            record(None, natural)
        return natural

    def tracked(name, phase, **kwargs):
        nonlocal fresh
        if name == "hakuspace_settings" and kwargs.get("op") not in ("get", "describe", "capabilities"):
            raise AssertionError("Rejected non-read operation")
        result = execute(name, phase, **kwargs)
        if name == "hakuspace_settings" and kwargs.get("op") != "capabilities":
            fresh = result
        return result

    with (patch.object(agent, "_plan_routes", planned), patch.object(agent, "catalog_read", discovered),
          patch.object(registry, "execute", tracked)):
        row = development.measure(config, registry, case, home)
    row.update(score(row, trace, fresh))
    return row


def percentile(rows):
    times = sorted(r["latency_ms"] for r in rows if r["answer"] and not r["needs_inference"])
    return times[math.ceil(.95 * len(times)) - 1] if times else None


def summary(rows):
    return {"cases": len(rows), "answered_without_model": sum(bool(r["answer"]) for r in rows),
            "model_boundaries": sum(r["needs_inference"] for r in rows),
            "passed": sum(r["passed"] for r in rows), "intent_ok": sum(r["intent_ok"] for r in rows),
            "facts_ok": sum(r["facts_ok"] for r in rows), "language_ok": sum(r["language_ok"] for r in rows),
            "guards_passed": sum(r["guard_ok"] is True for r in rows),
            "unexpected_claims": sum(bool(r["unexpected_claims"]) for r in rows),
            "p95_ms": percentile(rows),
            "over_100ms": sum(r["latency_ms"] >= 100 for r in rows if r["answer"]),
            "max_ms": max((r["latency_ms"] for r in rows if r["answer"]), default=None)}


def benchmark(source, rounds=3, *, independent=False):
    if rounds < 2:
        raise ValueError("Need at least two rounds for cold and warm measurements")
    cases = load_cases(INDEPENDENT if independent else DATASET)
    index = discover(source_root=source)
    if index.status != "ready" or index.unavailable or not index.records:
        raise ValueError("Expected a complete source catalog")
    measurements = []
    with tempfile.TemporaryDirectory(prefix="tensey-p6-") as workspace:
        home = Path(workspace)
        env = {"HOME": workspace, "XDG_CONFIG_HOME": str(home / ".config"), "XDG_RUNTIME_DIR": workspace,
               "TENSEY_HAKUSPACE_SOURCE": str(source), "PATH": os.defpath}
        with patch.dict(os.environ, env, clear=True):
            config = load_config("fast", "low")
            registry = build_default_registry(config)
            for mode in ("cold", "warm"):
                if mode == "warm":
                    # Warm only the normal bounded provider cache. Fresh reads
                    # and request-scoped script discovery remain timed below.
                    for case in cases:
                        inspect_case(config, registry, case, home)
                for turn in range(rounds):
                    for case in cases:
                        if mode == "cold":
                            clear_capability_cache()
                        row = inspect_case(config, registry, case, home)
                        measurements.append(dict(mode=mode, turn=turn, **row))
    clear_capability_cache()
    rows = measurements[:len(cases)]
    unstable = {row["id"] for row, ref in zip(measurements, rows * (2 * rounds))
                if any(row[key] != ref[key] for key in ("answer", "observed", "passed", "routes", "calls"))}
    return {"sha256": INDEPENDENT_SHA if independent else SHA256, "python": platform.python_version(), "rounds": rounds,
            "summary": summary(rows), "unstable": sorted(unstable),
            "groups": {group: summary([row for row in rows if row["group"] == group]) for group in GROUPS},
            "latency": {mode: summary([row for row in measurements if row["mode"] == mode]) for mode in ("cold", "warm")},
            "process_maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "child_maxrss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "rows": measurements}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new evidence path")
    report = benchmark(args.source.resolve(), independent=args.independent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))

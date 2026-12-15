"""Qualify the attested Shell v4 reader against the frozen S3.1 inventory."""

import argparse
from collections import Counter
import copy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from evals.audit_hakuspace_settings import DOCS, ROOT, encoded
from evals.benchmark.hakuspace_s1 import NoInference, ORACLE, VOLUME, controller_module, make_fixture
from tensey.agent import AgentRunner
from tensey.config import load_config
from tensey.hakuspace_settings import ATTESTATION, CONTROLLER, CONTROLLER_PATH, TransportMetrics, compact_settings, query_settings
from tensey.hakuspace_v4 import ScalarReader, query_agent_settings, run_provider, select_controller
from tensey.safety import build_default_registry


AUDIT = json.loads((ROOT / DOCS / "s3.1-settings-inventory.json").read_bytes())["settings"]
EXPECTED = {row["stable_id"]: row for row in AUDIT if row["proposed"]["s3_2_scalar_read"]}
TEMPLATES = {
    ("describe", "en"): "Describe {}",
    ("describe", "vi"): "Mô tả {}",
    ("get", "en"): "What is the current value of {}?",
    ("get", "vi"): "Giá trị hiện tại của {} là gì?",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(path):
    if not path.exists():
        return None
    stat = path.stat()
    return sha(path.read_bytes()), stat.st_ino, stat.st_mtime_ns


def file_tree(home):
    return {str(path.relative_to(home)): fingerprint(path) if path.is_file() else "directory"
            for path in home.rglob("*")}


def alternative(row):
    expected = row["authoritative_default"]["value"]
    if type(expected) is bool:
        return not expected
    constraints = row["backend_constraints"]
    if type(expected) is int:
        return constraints["max"] if expected == constraints["min"] else constraints["min"]
    return next(value for value in constraints["values"] if value != expected)


def correct_definition(actual, expected):
    backend = expected["backend_constraints"]
    rules = {}
    if backend["type"] == "integer":
        rules = {"minimum": backend["min"], "maximum": backend["max"], "quantum": backend["backend_step"]}
    elif backend["type"] == "string":
        rules = {"values": backend["values"]}
    default = expected["authoritative_default"]["value"]
    return (actual["id"] == expected["stable_id"] and actual["catalog_id"] == expected["catalog_id"]
            and actual["storage_key"] == expected["storage_key"] and type(actual["default"]) is type(default)
            and actual["default"] == default and actual["constraints"] == rules and actual["ui_step"] == expected["ui"]["step"]
            and actual["unit"] == expected["ui"].get("unit"))


def latency_stats(values):
    ordered = sorted(values)
    return {"median_ms": round(statistics.median(values) / 1e6, 3),
            "p95_ms": round(ordered[(95 * len(ordered) + 99) // 100 - 1] / 1e6, 3),
            "max_ms": round(ordered[-1] / 1e6, 3)}


def clocked_agent(runner, prompt, profile_limit):
    metrics = TransportMetrics()
    provider_time = 0
    request_sizes = []
    response_sizes = []

    def measure(code, payload, *_):
        nonlocal provider_time
        start = time.perf_counter_ns()
        try:
            response = run_provider(code, payload, metrics)
            request_sizes.append(len(payload))
            response_sizes.append(len(response))
            return response
        finally:
            provider_time += time.perf_counter_ns() - start

    with patch("tensey.hakuspace_v4.run_provider", side_effect=measure):
        start = time.perf_counter_ns()
        result = runner.run(prompt)
        elapsed = time.perf_counter_ns() - start
    assert result.steps_taken == 0 and not result.meta.llm_turn_timings_s
    output = result.tool_calls[0].output if result.tool_calls else {}
    observation = compact_settings(output, profile_limit) if output else ""
    return result, output, {"inference_requests": 0, "agent_ns": elapsed, "provider_ns": provider_time,
                            "rendered_bytes": len(result.answer.encode()),
                            "rendered_entries": sum(line.startswith("shell.") for line in result.answer.splitlines()),
                            "observation_bytes": len(observation.encode()),
                            "observation_entries": len(json.loads(observation).get("settings", [])) if observation else 0,
                            "request_frame_bytes": max(request_sizes, default=0),
                            "response_frame_bytes": max(response_sizes, default=0),
                            **asdict(metrics)}


def extra_cases(source, baseline, flags, prefs, persisted, runner):
    evidence = []

    def check(name, expected, actual, **data):
        evidence.append({"case": name, "expected": expected, "actual": actual, "correct": expected == actual, **data})
        assert expected == actual, (name, expected, actual)

    def read(op, ids=None, **kwargs):
        return query_agent_settings(op, ids, **flags, **kwargs)

    selected, _ = select_controller(source, None)
    reader = ScalarReader(selected)
    cap = reader.capability
    cursor = None
    counts = []
    bytes_before = reader.received
    for _ in range(3):
        page = reader.request("list", after_id=cursor)
        counts.append(page["count"])
        cursor = page["next_after_id"]
    check("page_sizes", [24, 24, 2], counts, discovery_pages=3, aggregate_bytes=reader.received - bytes_before)
    full = read("capabilities", complete=True)
    check("complete_catalog", sorted(EXPECTED), full["ids"], discovery_pages=full["pages"], aggregate_bytes=full["page_bytes"])
    result, discovery, metrics = clocked_agent(runner, "List Hikai settings this Agent supports", runner.max_tool_output_chars)
    check("agent_discovery_first_page", [True, 8, True],
          [discovery["truncated"], metrics["rendered_entries"], result.answer.endswith("Result truncated.")], **metrics)
    check("namespace", sorted(name for name in EXPECTED if name.startswith("shell.sound.")),
          read("capabilities", prefix="shell.sound", complete=True)["ids"])
    check("max_get_batch_order", list(reversed(sorted(EXPECTED)[:10])),
          [row["id"] for row in read("get", list(reversed(sorted(EXPECTED)[:10])))["settings"]])
    check("ambiguous_owner_alias", ["shell.chrome.barVisibilityMode", "shell.dock.visibilityMode"],
          read("get", alias="visibility")["candidates"])
    check("unknown_ID", "unsupported_setting", read("get", ["shell.chrome.unknown"])["status"])
    check("excluded_list", "unsupported_setting", read("get", ["shell.topbar.centerPromptList"])["status"])
    check("invalid_cursor_prefix", "invalid_cursor", reader.request("list", prefix="shell.sound", after_id="shell.dock.iconSize")["status"])
    check("unsupported_namespace", "unsupported_prefix", reader.request("list", prefix="shell.unknown")["status"])
    check("legacy_v4_fallback", 2, query_agent_settings("get", [VOLUME], source_root=baseline)["version"])
    check("explicit_Sound_runtime", 2, read("get", [VOLUME], runtime=True)["version"])
    check("ordinary_Sound_preference", 4, read("get", [VOLUME])["version"])
    check("v4_writes_disabled", False, cap["write"])
    for prompt in ("Set shell.dock.iconSize to 52", "Hãy bật shell.sound.system", "Apply shell.sound.enabled = true"):
        result, _, metrics = clocked_agent(runner, prompt, 1400)
        check("mutation_rejected", [0, 0], [len(result.tool_calls), metrics["subprocesses"]], prompt=prompt)
    for name, raw in (("malformed_response", b'{"status":NaN}'), ("over_budget_response", b" " * 16385)):
        with patch("tensey.hakuspace_v4.run_provider", return_value=raw):
            check(name, "invalid_v4_response", read("capabilities")["status"])
    request = {"version": 4, "request_id": "qualification", "op": "list", "catalog_revision": "sha256:" + "0"*64}
    metrics = TransportMetrics()
    check("stale_revision", "stale_catalog", json.loads(run_provider(selected, json.dumps(request).encode(), metrics))["status"],
          **asdict(metrics))
    with TemporaryDirectory(prefix="tensey-s32-provenance-") as work:
        with patch.dict(os.environ, {"HOME": work, "XDG_CONFIG_HOME": work}):
            path = Path(work) / "hakucfg/hikai/hikai-shell.json"
            check("default_derived", "default_derived", read("get", [VOLUME])["document_source"])
            check("absent_home_not_created", [], list(Path(work).iterdir()))
            path.parent.mkdir(parents=True)
            document = copy.deepcopy(persisted)
            document["version"] = 12
            del document["sound"]
            path.write_text(json.dumps(document))
            before = fingerprint(path)
            reply = read("get", [VOLUME])
            check("migrated_in_memory", ["migrated_in_memory", 70], [reply["document_source"], reply["settings"][0]["preference"]["value"]])
            check("migration_bytes_preserved", before, fingerprint(path))
            path.write_text('{"version":true}')
            before = fingerprint(path)
            check("invalid_preferences", "preferences_invalid", read("get", [VOLUME])["status"])
            check("invalid_document_preserved", before, fingerprint(path))
    check("live_fixture_preference_untouched", 0, int(not prefs.exists()))
    return evidence


def deployment_negative(source, baseline, providers):
    copy_dir = Path(providers["copy"]["bin_dir"])
    controller, receipt = copy_dir / CONTROLLER, copy_dir / ATTESTATION
    symlink_dir = Path(providers["symlink"]["bin_dir"])
    alias = symlink_dir / CONTROLLER
    previous = (baseline / "src/core" / ATTESTATION).read_bytes()
    owner_receipt = (source / "src/core/.hakuspace-settings-owner.json").read_bytes()
    approved = receipt.read_bytes()
    stale = json.loads(approved)
    stale["sha256"] = "0" * 64
    cases = [
        ("missing_receipt", receipt, None, "provider_unattested"),
        ("stale_digest", receipt, json.dumps(stale).encode(), "controller_digest_mismatch"),
        ("wrong_role_receipt", receipt, owner_receipt, "invalid_attestation"),
        ("mixed_controller_generation", controller, (baseline / "src/core" / CONTROLLER_PATH).read_bytes(), "controller_digest_mismatch"),
        ("mixed_receipt_generation", receipt, previous, "invalid_attestation"),
        ("modified_controller", controller, controller.read_bytes() + b"\n# fixture edit\n", "controller_digest_mismatch"),
    ]
    findings = []
    for case, path, changed, expected in cases:
        original = path.read_bytes()
        try:
            if changed is None:
                path.unlink()
            else:
                path.write_bytes(changed)
            metrics = TransportMetrics()
            actual = query_agent_settings("capabilities", bin_dir=copy_dir, metrics=metrics)["status"]
            if case == "mixed_receipt_generation":
                # Source and deployed receipts differ by the deployment revision field.
                deployed = json.loads(approved) | {"sha256": json.loads(previous)["sha256"]}
                path.write_bytes(json.dumps(deployed).encode())
                expected = "controller_digest_mismatch"
                actual = query_agent_settings("capabilities", bin_dir=copy_dir, metrics=metrics)["status"]
            assert actual == expected and not metrics.subprocesses, (case, actual, expected)
            findings.append({"case": case, "actual": actual, "expected": expected, "correct": True, **asdict(metrics)})
        finally:
            path.write_bytes(original)
    target = alias.readlink()
    try:
        alias.unlink()
        alias.symlink_to(source / "src/core/shared/setting_ctl.py")
        metrics = TransportMetrics()
        actual = query_agent_settings("capabilities", bin_dir=symlink_dir, metrics=metrics)["status"]
        assert actual == "redirected_controller" and not metrics.subprocesses
        findings.append({"case": "redirected_controller", "actual": actual, "expected": "redirected_controller",
                         "correct": True, **asdict(metrics)})
    finally:
        alias.unlink()
        alias.symlink_to(target)
    return findings


def benchmark(source, baseline, destination, *, inventory=None):
    rows = []
    pilot = []
    definitions = []
    with TemporaryDirectory(prefix="tensey-s32-benchmark-") as work:
        area = Path(work)
        snapshot, home, modes = make_fixture(source, area / "candidate")
        _, legacy_home, legacy_modes = make_fixture(baseline, area / "legacy")
        baseline_owner = controller_module(baseline)
        persisted = copy.deepcopy(baseline_owner.DEFAULTS)
        for name, row in EXPECTED.items():
            _, group, key = name.split(".")
            persisted[group][key] = alternative(row)
        prefs = home / "hakucfg/hikai/hikai-shell.json"
        prefs.parent.mkdir(parents=True)
        payload = baseline_owner.encoded_preferences(persisted)
        prefs.write_bytes(payload)
        historical_prefs = legacy_home / "hakucfg/hikai/hikai-shell.json"
        historical_prefs.parent.mkdir(parents=True)
        historical_prefs.write_bytes(payload)
        private = area / "runtime"
        private.mkdir(mode=0o700)
        fixture_env = {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config"), "XDG_RUNTIME_DIR": str(private),
                       "HAKU_BIN_DIR": "", "TENSEY_HAKUSPACE_SOURCE": "", "TENSEY_HAKUSPACE_BIN": ""}
        with patch.dict(os.environ, fixture_env):
            before = file_tree(home)
            for mode, flags in modes.items():
                config = replace(load_config(model="fast", level="low", env_file=home / "absent.env"),
                                 hakuspace_source=flags.get("source_root"), hakuspace_bin=flags.get("bin_dir"))
                runner = AgentRunner(config, build_default_registry(config), NoInference())
                for name, expected in sorted(EXPECTED.items()):
                    for (op, language), template in TEMPLATES.items():
                        prompt = template.format(name)
                        result, reply, metrics = clocked_agent(runner, prompt, runner.max_tool_output_chars)
                        actual = reply["settings"][0]
                        right_id = actual["id"] == name and name in result.answer
                        right_definition = correct_definition(actual, expected)
                        right_value = right_runtime = True
                        if op == "get":
                            value = alternative(expected)
                            right_value = (actual["preference"] == {"source": "persisted", "value": value, "persisted": value}
                                           and type(actual["preference"]["value"]) is type(value)
                                           and reply["revision"] == "sha256:" + sha(payload))
                            right_runtime = actual["effective"]["status"] == "unverified"
                        correct = right_id and right_definition and right_value and right_runtime and not actual["access"]["write"]
                        assert correct and metrics["subprocesses"] == 2, (name, op, language, mode, reply)
                        rows.append({"id": name, "op": op, "language": language, "mode": mode, "prompt": prompt,
                                     "correct": correct, "wrong_setting": int(not right_id),
                                     "incorrect_value_or_constraint": int(not (right_value and right_definition)),
                                     "false_runtime_verification": int(not right_runtime), "false_mutation_success": 0, **metrics})
                assert file_tree(home) == before
            for mode, flags in modes.items():
                for op in ("describe", "get"):
                    for _ in range(3):
                        for version in (1, 4):
                            metrics = TransportMetrics()
                            with patch.dict(os.environ, {"HOME": str(legacy_home if version == 1 else home)}):
                                start = time.perf_counter_ns()
                                result = (query_settings(op, list(ORACLE), protocol=1, metrics=metrics, **legacy_modes[mode])
                                          if version == 1 else query_agent_settings(op, list(ORACLE), metrics=metrics, **flags))
                                elapsed = time.perf_counter_ns() - start
                            assert result["status"] == "ok" and len(result["settings"]) == 10
                            pilot.append({"mode": mode, "op": op, "version": version, "elapsed_ns": elapsed, **asdict(metrics)})
            config = replace(config, hakuspace_source=str(snapshot), hakuspace_bin=None)
            negative = extra_cases(snapshot, baseline, modes["source"], prefs, persisted,
                                   AgentRunner(config, build_default_registry(config), NoInference()))
            negative.extend(deployment_negative(snapshot, baseline, modes))
            assert file_tree(home) == before
            for start in range(0, len(EXPECTED), 10):
                reply = query_agent_settings("describe", sorted(EXPECTED)[start:start + 10], **modes["source"])
                definitions.extend(reply["settings"])
            revision = reply["catalog_revision"]
    destination.mkdir(parents=True, exist_ok=True)
    raw = b"".join(json.dumps(row, ensure_ascii=False).encode() + b"\n" for row in rows)
    controller = (source / "src/core" / CONTROLLER_PATH).read_bytes()
    files = ("tensey/hakuspace_v4.py", "tensey/hakuspace_settings.py", "tensey/agent.py", "tensey/safety.py",
             "evals/benchmark/hakuspace_s32.py")
    manifest = {"checkpoint": "V6-S3.2", "created_utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "platform": platform.platform(),
                "starting_revisions": {"tensey": "0dc94167d27e2466367d922590028fcf48640b70",
                                       "hakuspace": "fb0055814b410237a6d2771ffaedc8c852803a8c"},
                "controller_bytes": len(controller), "controller_sha256": sha(controller), "catalog_revision": revision,
                "source_receipt_sha256": sha((source / "src/core" / ATTESTATION).read_bytes()),
                "tensey_source_sha256": {name: sha((ROOT / name).read_bytes()) for name in files},
                "raw_sha256": sha(raw), "isolated_home": True, "live_inference": False, "agent_profile": "fast/low",
                "provider_modes": list(modes)}
    summary = {"exact_cases": len(rows), "exact_pass": sum(row["correct"] for row in rows),
               "additional_cases": len(negative), "additional_pass": sum(row["correct"] for row in negative),
               "coverage": {key: dict(Counter(row[key] for row in rows)) for key in ("id", "op", "language", "mode")},
               "provider_execution": latency_stats([row["provider_ns"] for row in rows]),
               "deterministic_agent": latency_stats([row["agent_ns"] for row in rows]),
               "legacy_ten_ID_end_to_end": {str(v): latency_stats([row["elapsed_ns"] for row in pilot if row["version"] == v])
                                            for v in (1, 4)},
               "totals": {key: sum(row[key] for row in rows) for key in
                          ("subprocesses", "request_bytes", "response_bytes", "inference_requests", "wrong_setting",
                           "incorrect_value_or_constraint", "false_runtime_verification", "false_mutation_success")},
               "peaks": {key: max(row[key] for row in rows + [record for record in negative if key in record])
                         for key in ("request_bytes", "response_bytes", "request_frame_bytes", "response_frame_bytes",
                                     "rendered_bytes", "rendered_entries", "observation_bytes", "observation_entries")},
               "preference_writes": 0, "other_persistent_side_effects": 0,
               "discovery_pages": 3, "peak_aggregate_enumeration_bytes": max(row.get("aggregate_bytes", 0) for row in negative)}
    (destination / "manifest.json").write_bytes(encoded(manifest))
    (destination / "raw_results.jsonl").write_bytes(raw)
    (destination / "summary.json").write_bytes(encoded(summary))
    (destination / "negative_and_discovery.json").write_bytes(encoded(negative))
    (destination / "pilot_comparison.json").write_bytes(encoded(pilot))
    if inventory:
        inventory.write_bytes(encoded({"checkpoint": "V6-S3.2 isolated candidate", "catalog_revision": revision,
                                       "controller_sha256": manifest["controller_sha256"], "qualified_preference_reads": 50,
                                       "v2_runtime_ids": [name for name in ORACLE if EXPECTED[name]["current"]["qualified_runtime_observation"]],
                                       "v3_isolated_mutation_ids": [name for name in ORACLE if EXPECTED[name]["current"]["qualified_isolated_mutation"]],
                                       "production_mutation_count": 0, "settings": definitions}))
    print(json.dumps({key: summary[key] for key in ("exact_pass", "additional_pass", "provider_execution", "deterministic_agent")}))
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--hakuspace-root", type=Path, required=True)
    cli.add_argument("--baseline-hakuspace-root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--inventory", type=Path)
    args = cli.parse_args()
    benchmark(args.hakuspace_root.resolve(strict=True), args.baseline_hakuspace_root.resolve(strict=True), args.output,
              inventory=args.inventory)


if __name__ == "__main__":
    main()

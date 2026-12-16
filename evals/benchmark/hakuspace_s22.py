"""Run the Settings v3 isolated benchmark or one explicitly confirmed fixture operation."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from evals.benchmark.hakuspace_s1 import NoInference, make_fixture
from tensey.agent import AgentRunner
from tensey.config import load_config
from tensey.hakuspace_mutation import FixtureMutationClient, MutationProtocolError, confirm_fixture_preview, validate_mutation_response
from tensey.hakuspace_settings import ATTESTATION, CONTROLLER_PATH, RUNTIME_IDS, TransportMetrics, query_settings
from tensey.safety import build_default_registry


VOLUME, CONTROLS, HOVER = RUNTIME_IDS


def load_fixture(root):
    directory = str(root / "tests")
    spec = importlib.util.spec_from_file_location("hakuspace_mutation_benchmark_fixture", root / "tests/test_settings_mutation.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, directory)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(directory)
    if not module.tools_available():
        raise RuntimeError("Labwc, Niri and the system Quickshell package are required")
    return module.MutationFixture


def timed(action, *args):
    started = time.monotonic_ns()
    result = action(*args)
    return result, (time.monotonic_ns() - started) // 1000


def evidence(path):
    info = path.stat()
    data = path.read_bytes()
    return info.st_ino, info.st_mtime_ns, hashlib.sha256(data).hexdigest()


def metrics_row(measures):
    return {key: sum(getattr(item, attribute) for item in measures)
            for key, attribute in (("provider_subprocesses", "subprocesses"), ("request_bytes", "request_bytes"),
                                   ("response_bytes", "response_bytes"))}


def settled_status(client, opid, *, verify, metrics):
    deadline = time.monotonic() + 3
    count = 0
    while True:
        response = client.status(opid, metrics)
        row = response.get("operation", {})
        observation = response.get("observation", {})
        count += observation.get("ipc_calls", 0)
        if row.get("phase") == "terminal" and (not verify or observation.get("runtime") == "verified"):
            return response, count
        if time.monotonic() >= deadline:
            raise AssertionError(response)
        time.sleep(0.03)


def authorized(rows, fixture, client, mode, setting, value, *, confirm=None, fault=None):
    timings = {}
    measures = [TransportMetrics() for _ in range(4)]
    before = evidence(fixture.preferences)
    document = json.loads(fixture.preferences.read_bytes())
    expected = json.loads(fixture.preferences.read_bytes())
    key = setting.rsplit(".", 1)[-1]
    expected["sound"][key] = value
    started = time.monotonic_ns()
    preview, timings["preview"] = timed(client.preview, setting, value, measures[0])
    assert preview.previous == document["sound"][key] and preview.target == value and preview.setting == setting
    human_wait_started = time.monotonic_ns()
    decision = confirm(preview) if confirm is not None else True
    human_wait_us = (time.monotonic_ns() - human_wait_started) // 1000 if confirm is not None else 0
    assert evidence(fixture.preferences) == before
    approval, timings["authorization"] = timed(client.authorize, preview, decision, measures[1])
    if not decision:
        assert approval["operation"]["outcome"] == "cancelled" and evidence(fixture.preferences) == before
        print("Fixture operation declined.")
        return
    assert approval["operation"]["phase"] == "authorized", approval
    commit, timings["commit_dispatch"] = timed(client.commit, preview, measures[2])
    assert commit["status"] == "ok" and commit["operation"]["phase"] == "dispatching", commit
    timings["guard_acquisition"] = commit["operation"]["timings_us"]["guard"]
    status_started = time.monotonic_ns()
    reply, status_ipc = settled_status(client, preview.operation, verify=fault != "replace_error", metrics=measures[3])
    timings["status_wait"] = (time.monotonic_ns() - status_started) // 1000
    row, observation = reply["operation"], reply["observation"]
    after = evidence(fixture.preferences)
    actual = json.loads(fixture.preferences.read_bytes())
    expected_outcome = ("publication_uncertain" if fault == "replace_error" else
                        "authorized_noop" if preview.previous == preview.target else "persisted_verified")
    assert row["outcome"] == expected_outcome, reply
    if fault == "after_publication":
        assert row["reason"] == "recovered_readback", reply
    if fault == "replace_error":
        assert after == before and observation["runtime"] == "unverified", reply
        expected = document
    else:
        assert observation["runtime"] == "verified" and observation["current_revision"] == row["result_revision"], reply
        assert (before == after) == (expected_outcome == "authorized_noop")
    if confirm is not None:
        print(json.dumps(reply, indent=2))
    wrong = int(actual["sound"][key] != expected["sound"][key])
    actual["sound"][key] = expected["sound"][key]
    unrelated = int(actual != expected)
    assert wrong == unrelated == 0
    timings["total"] = (time.monotonic_ns() - started) // 1000 - human_wait_us
    timings.update(row["timings_us"])
    timings["runtime_verification"] = observation["runtime_us"]
    rows.append({"fixture": "actual_runtime_fault_injected" if fault else "actual_runtime", "kind": fault or "authorized",
                 "mode": mode, "setting": setting, "previous": preview.previous, "target": value, "outcome": row["outcome"],
                 "runtime": observation["runtime"], "recovery_correct": row["outcome"] == expected_outcome,
                 "timings_us": timings, "ipc_subprocesses": commit["operation"]["ipc_calls"] + preview.ipc_calls + 3 + status_ipc,
                 "owner_worker_subprocesses": 1,
                 "inference_requests": 0, "unauthorized_publications": 0, "wrong_targets": wrong,
                 "unrelated_mutations": unrelated, "false_successes": 0, **metrics_row(measures)})


def rejected_operations(rows, fixture, client, provider):
    before = evidence(fixture.preferences)
    metrics = TransportMetrics()
    preview = client.preview(VOLUME, 39, metrics)
    for case, attempt, expected in (
        ("missing_approval", lambda: client.commit(preview, metrics), "confirmation_required"),
        ("forged_approval", lambda: client.request("authorize", metrics=metrics, operation=preview.operation,
                                                   challenge="a" * 32, decision="approve"), "confirmation_mismatch"),
        ("negative_confirmation", lambda: client.authorize(preview, False, metrics), "ok"),
    ):
        before_metrics = metrics_row([metrics])
        reply, elapsed = timed(attempt)
        assert reply["status"] == expected and evidence(fixture.preferences) == before, reply
        if case == "negative_confirmation":
            assert reply["operation"]["outcome"] == "cancelled", reply
        delta = {key: value - before_metrics[key] for key, value in metrics_row([metrics]).items()}
        rows.append({"kind": case, "fixture": "actual_runtime", "timings_us": {"total": elapsed}, "inference_requests": 0,
                     "owner_worker_subprocesses": 0, "ipc_subprocesses": 0, "unauthorized_publications": 0,
                     "wrong_targets": 0, "unrelated_mutations": 0, "false_successes": 0, **delta})
    assert query_settings("commit", [VOLUME], **provider)["status"] == "read_only"
    config = load_config(model="fast", level="low", env_file=fixture.home / "absent.env")
    runner = AgentRunner(config, build_default_registry(config), NoInference())
    with patch.dict(os.environ, {"TENSEY_HAKUSPACE_SOURCE": provider["source_root"]}), \
            patch("tensey.hakuspace_settings.subprocess.Popen", side_effect=AssertionError("mutation spawned")):
        response = runner.run("Set Hikai Settings sound effects volume to 39")
    assert response.steps_taken == 0 and not response.tool_calls and "read-only" in response.answer
    assert evidence(fixture.preferences) == before
    rows.append({"kind": "agent_write_denied", "fixture": "actual_runtime", "provider_subprocesses": 0,
                 "ipc_subprocesses": 0, "owner_worker_subprocesses": 0, "request_bytes": 0, "response_bytes": 0, "inference_requests": 0,
                 "unauthorized_publications": 0, "wrong_targets": 0, "unrelated_mutations": 0, "false_successes": 0})


def malformed_results(rows):
    request = {"op": "commit", "version": 3, "request_id": "fixture", "operation": "1" * 32}
    base = {"version": 3, "preference_schema": 16, "provider": "hakuspace.hikai.shell",
            "request_id": "fixture", "op": "commit", "status": "confirmation_required"}
    for kind, response in (("correlation_mismatch", base | {"request_id": "different"}),
                           ("unexpected_success_fields", base | {"status": "ok", "approved": True}),
                           ("unsupported_protocol_response", base | {"version": 2})):
        started = time.monotonic_ns()
        try:
            validate_mutation_response(json.dumps(response).encode(), request)
        except MutationProtocolError:
            rows.append({"fixture": "mocked", "kind": kind, "timings_us": {"total": (time.monotonic_ns() - started) // 1000},
                         "inference_requests": 0, "owner_worker_subprocesses": 0, "unauthorized_publications": 0, "wrong_targets": 0,
                         "unrelated_mutations": 0, "false_successes": 0})
        else:
            raise AssertionError(kind)


def run_fixture(root, rows, repeats, interactive):
    fixture_class = load_fixture(root)
    with tempfile.TemporaryDirectory(prefix="s22b-") as directory:
        area = Path(directory)
        _, home, providers = make_fixture(root, area)
        with fixture_class(area, root=root, home=home) as fixture:
            fixture.start_ready()
            with patch.dict(os.environ, fixture.env, clear=True):
                if interactive:
                    client = FixtureMutationClient(fixture.permit, channel="isolated_tty", **providers["source"])
                    authorized(rows, fixture, client, "source", *interactive, confirm=confirm_fixture_preview)
                    return
                client = FixtureMutationClient(fixture.permit, channel="isolated_test", **providers["source"])
                rejected_operations(rows, fixture, client, providers["source"])
                for mode, flags in providers.items():
                    client = FixtureMutationClient(fixture.permit, channel="isolated_test", **flags)
                    for _ in range(repeats):
                        sound = json.loads(fixture.preferences.read_bytes())["sound"]
                        for setting, target in ((VOLUME, 37 if sound["volume"] != 37 else 100),
                                                (CONTROLS, not sound["controls"]), (HOVER, not sound["hover"])):
                            authorized(rows, fixture, client, mode, setting, target)
                value = json.loads(fixture.preferences.read_bytes())["sound"]["volume"]
                authorized(rows, fixture, client, mode, VOLUME, value)
    for fault in ("after_publication", "replace_error"):
        with tempfile.TemporaryDirectory(prefix="s22f-") as directory:
            with fixture_class(Path(directory), root=root) as fixture:
                fixture.inject_worker_fault(fault)
                fixture.start_ready()
                with patch.dict(os.environ, fixture.env, clear=True):
                    client = FixtureMutationClient(fixture.permit, channel="isolated_test", source_root=root)
                    authorized(rows, fixture, client, "source", VOLUME, 53, fault=fault)
    malformed_results(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hakuspace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/v6/s2.2"))
    parser.add_argument("--repeats", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--interactive", nargs=2, metavar=("SETTING", "JSON_TARGET"))
    args = parser.parse_args()
    root = args.hakuspace_root.resolve()
    rows = []
    if args.interactive:
        setting, target = args.interactive
        run_fixture(root, rows, 1, (setting, json.loads(target)))
        return
    run_fixture(root, rows, args.repeats, None)
    owner_files = (f"src/core/{CONTROLLER_PATH}", f"src/core/{ATTESTATION}",
                   "src/home/.config/quickshell/hakuspace/services/ShellSettingsStore.qml",
                   "tests/SettingsMutationFixture.qml", "tests/settings_runtime_fixture.qml", "tests/test_settings_mutation.py")
    tensey = Path(__file__).resolve().parents[2]
    tensey_files = ("tensey/hakuspace_mutation.py", "tensey/hakuspace_settings.py", "evals/benchmark/hakuspace_s22.py")
    manifest = {"benchmark": "V6-S2.2", "version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "platform": platform.platform(), "repeats": args.repeats,
                "runtime": "actual Quickshell and Hikai sound worker in isolated Niri under headless Labwc",
                "raw_records": len(rows), "fixture_counts": {kind: sum(row["fixture"] == kind for row in rows)
                    for kind in ("actual_runtime", "actual_runtime_fault_injected", "mocked")},
                "live_inference": False, "owner_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in owner_files},
                "tensey_sha256": {name: hashlib.sha256((tensey / name).read_bytes()).hexdigest() for name in tensey_files}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "raw_results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    successful = [row["timings_us"]["total"] for row in rows if row["kind"] == "authorized" and row["outcome"] == "persisted_verified"]
    print(f"{len(rows)} raw results, {len(successful)} verified writes, median {statistics.median(successful) / 1000:.2f} ms")


if __name__ == "__main__":
    main()

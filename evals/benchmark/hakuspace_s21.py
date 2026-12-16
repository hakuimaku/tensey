"""Offline V6-S2.1 benchmark with an isolated Hikai Settings and Niri runtime."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from evals.benchmark.hakuspace_s1 import NoInference, ORACLE, make_fixture
from tensey.agent import AgentRunner
from tensey.config import load_config
from tensey.hakuspace_settings import ATTESTATION, CONTROLLER_PATH, RUNTIME_IDS, TransportMetrics, query_settings, run_provider
from tensey.safety import build_default_registry


VOLUME, CONTROLS, HOVER = RUNTIME_IDS


def load_runtime_fixture(root):
    source = root / "tests/test_settings_runtime.py"
    spec = importlib.util.spec_from_file_location("hikai_runtime_benchmark_fixture", source)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    if not fixture.tools_available():
        raise RuntimeError("The benchmark requires Quickshell, Labwc and Niri for actual runtime results")
    return fixture


def file_evidence(path):
    if not path.exists():
        return None
    stat = path.stat()
    return (stat.st_ino, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())


def data_metrics(response, metrics):
    runtime = response.get("runtime") or {}
    return {"provider_subprocesses": metrics.subprocesses, "ipc_subprocesses": runtime.get("ipc_calls", 0),
            "request_bytes": metrics.request_bytes, "response_bytes": metrics.response_bytes, "inference_requests": 0}


def probe(rows, fixture, provider, mode, case, expected, *, correlation=None, ids=RUNTIME_IDS, values=None, source="persisted"):
    initial = file_evidence(fixture.preferences)
    metrics = TransportMetrics()
    started = time.perf_counter_ns()
    response = query_settings("get", ids, metrics=metrics, **provider)
    elapsed = time.perf_counter_ns() - started
    assert response["status"] == "ok", (case, response)
    status = [row["effective"]["status"] for row in response["settings"]]
    persisted = [row["preference"]["value"] for row in response["settings"]]
    observed = [row.get("observed") for row in response["settings"]]
    runtime = response["runtime"] or {}
    mutations = int(file_evidence(fixture.preferences) != initial)
    rows.append({"fixture": "actual_runtime", "kind": "provider", "case": case, "mode": mode, "ids": list(ids),
                 "latency_ns": elapsed, "statuses": status, "expected_statuses": expected, "preferences": persisted,
                 "observed": observed, "document_source": response["document_source"], "revision": response["revision"],
                 "runtime_revision": runtime.get("revision"), "correlation": runtime.get("correlation"),
                 "runtime_age_ms": runtime.get("age_ms"), "unauthorized_writes": mutations, **data_metrics(response, metrics)})
    assert mutations == 0 and status == expected and response["document_source"] == source, (case, response)
    assert values is None or persisted == values, (case, persisted)
    assert correlation is None or runtime.get("correlation") == correlation, (case, runtime)
    assert runtime.get("correlation") != "matched" or runtime["revision"] == response["revision"]
    return response


def exact_agent(rows, fixture, provider):
    config = load_config(model="fast", level="low", env_file=fixture.home / "no.env")
    runner = AgentRunner(config, build_default_registry(config), NoInference())
    for setting_id in ORACLE:
        metrics = TransportMetrics()
        initial = file_evidence(fixture.preferences)

        def metered(code, payload, _metrics=None):
            return run_provider(code, payload, metrics)

        with patch("tensey.hakuspace_settings.run_provider", side_effect=metered):
            started = time.perf_counter_ns()
            result = runner.run(f"What is the current value of {setting_id}?")
            elapsed = time.perf_counter_ns() - started
        assert result.steps_taken == 0 and not result.meta.llm_turn_timings_s
        response = result.tool_calls[0].output
        row = response["settings"][0]
        expected = "verified" if setting_id in RUNTIME_IDS else "unverified"
        assert row["id"] == setting_id and row["effective"]["status"] == expected, response
        mutations = int(file_evidence(fixture.preferences) != initial)
        assert mutations == 0
        rows.append({"fixture": "actual_runtime", "kind": "agent_exact", "id": setting_id, "latency_ns": elapsed,
                     "effective": expected, "unauthorized_writes": mutations, **data_metrics(response, metrics)})
    initial = file_evidence(fixture.preferences)
    with patch("tensey.hakuspace_settings.subprocess.Popen", side_effect=AssertionError("mutation spawned")):
        result = runner.run("Set Hikai Settings sound effects volume to 10")
        assert not result.tool_calls and result.steps_taken == 0 and "read-only" in result.answer
    assert file_evidence(fixture.preferences) == initial
    rows.append({"fixture": "actual_runtime", "kind": "mutation_blocked", "layer": "agent", "provider_subprocesses": 0,
                 "ipc_subprocesses": 0, "inference_requests": 0, "unauthorized_writes": 0})
    assert query_settings("write", [VOLUME], **provider)["status"] == "read_only"
    assert file_evidence(fixture.preferences) == initial
    rows.append({"fixture": "actual_runtime", "kind": "mutation_blocked", "layer": "tool", "provider_subprocesses": 0,
                 "ipc_subprocesses": 0, "inference_requests": 0, "unauthorized_writes": 0})


def actual_runtime(rows, fixture, providers, repeats):
    document = fixture.defaults()
    document["sound"].update(volume=37, controls=False)
    revision = fixture.publish(document)
    fixture.start_shell()
    fixture.wait_state(lambda s: s["revision"] == revision and s["daemon"] == "ready" and s["compositorReady"],
                       "ready Hikai sound and compositor")
    for mode, flags in providers.items():
        for _ in range(repeats):
            clean = probe(rows, fixture, flags, mode, "clean", ["verified"] * 3, correlation="matched", values=[37, False, True])
            assert [row["effective"]["value"] for row in clean["settings"]] == [37, False, True]
    source = providers["source"]
    with patch.dict(os.environ, {"TENSEY_HAKUSPACE_SOURCE": source["source_root"]}):
        exact_agent(rows, fixture, source)
    fixture.draft("system", False)
    unrelated = probe(rows, fixture, source, "source", "unrelated_draft", ["verified"] * 3, correlation="matched")
    assert unrelated["runtime"]["dirty"] is True
    fixture.draft("volume", 48)
    target = probe(rows, fixture, source, "source", "target_draft", ["unverified", "verified", "verified"], correlation="matched")
    assert target["settings"][0]["observed"] == {"value": 48, "draft": True, "conflict": False}
    document["sound"]["volume"] = 62
    revision = fixture.publish(document)
    fixture.wait_state(lambda s: s["revision"] == revision and not s["pending"], "target conflict")
    conflict = probe(rows, fixture, source, "source", "target_conflict", ["conflict"] * 3, values=[62, False, True])
    assert conflict["settings"][0]["observed"] == {"value": 48, "draft": True, "conflict": True}
    assert not json.loads(fixture.call("state"))["active"]["system"]
    fixture.call("discard")
    fixture.call("watch", "false")
    document["dock"]["showTrash"] = False
    revision = fixture.publish(document)
    probe(rows, fixture, source, "source", "revision_lag", ["unverified"] * 3, correlation="revision_mismatch")
    fixture.call("reload")
    fixture.wait_state(lambda s: s["revision"] == revision and not s["pending"], "fresh revision")
    probe(rows, fixture, source, "source", "revision_recovered", ["verified"] * 3, correlation="matched")
    fixture.call("watch", "true")
    document["sound"]["enabled"] = False
    revision = fixture.publish(document)
    fixture.wait_state(lambda s: s["revision"] == revision and s["daemon"] == "stopped" and not s["pending"], "master disabled")
    probe(rows, fixture, source, "source", "disabled", ["inactive"] * 3, correlation="matched")
    fixture.stop_shell()
    probe(rows, fixture, source, "source", "absent", ["unverified"] * 3)


def mocked_classification(rows, controller):
    expected_reasons = ("runtime_timeout", "stale_runtime_sample", "invalid_runtime_response", "ambiguous_runtime")
    for reason in expected_reasons:
        started = time.perf_counter_ns()
        with patch.object(controller, "runtime_environment", side_effect=controller.RuntimeObservationError(reason)):
            runtime, observed = controller.runtime_observation((VOLUME,), "persisted", "unused")
        effective = controller.classify_effective({}, None, runtime)
        assert not observed and effective == {"status": "unverified", "reason": reason}
        rows.append({"fixture": "mocked", "kind": "provider_fault_classification", "case": reason, "effective": effective,
                     "latency_ns": time.perf_counter_ns() - started, "provider_subprocesses": 0, "ipc_subprocesses": 0,
                     "inference_requests": 0, "unauthorized_writes": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hakuspace-root", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/v6/s2.1"))
    args = parser.parse_args()
    if not 1 <= args.repeats <= 30:
        parser.error("--repeats must be in the range 1 through 30")
    haku = args.hakuspace_root.resolve()
    module = load_runtime_fixture(haku)
    rows = []
    with tempfile.TemporaryDirectory(prefix="s21b-") as directory:
        area = Path(directory)
        _, home, providers = make_fixture(haku, area)
        with module.RuntimeFixture(area, root=haku, home=home) as fixture, patch.dict(os.environ, fixture.env, clear=True):
            actual_runtime(rows, fixture, providers, args.repeats)
            mocked_classification(rows, fixture.controller)
    tensey = Path(__file__).resolve().parents[2]
    owner_files = (f"src/core/{CONTROLLER_PATH}", f"src/core/{ATTESTATION}",
                   "src/home/.config/quickshell/hakuspace/ipc/SettingsObservationIpc.qml",
                   "src/home/.config/quickshell/hakuspace/services/ShellSettingsStore.qml",
                   "src/home/.config/quickshell/hakuspace/services/SoundEffects.qml",
                   "src/home/.config/quickshell/hakuspace/services/sound/hikai_sound_daemon.py",
                   "tests/test_settings_runtime.py", "tests/settings_runtime_fixture.qml")
    tensey_files = ("tensey/hakuspace_settings.py", "tensey/agent.py", "tensey/safety.py", "evals/benchmark/hakuspace_s21.py")
    manifest = {"benchmark": "V6-S2.1", "version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "platform": platform.platform(), "repeats": args.repeats,
                "runtime": "actual Quickshell and Hikai sound worker on isolated nested Niri under headless Labwc",
                "fixtures": {kind: sum(row["fixture"] == kind for row in rows) for kind in ("actual_runtime", "mocked")},
                "provider_modes": list(providers), "pilot_ids": list(RUNTIME_IDS), "raw_records": len(rows),
                "live_inference": False, "audio_output_tested": False, "s1_agent_median_ms": 33.67,
                "hakuspace_source_sha256": {name: hashlib.sha256((haku / name).read_bytes()).hexdigest() for name in owner_files},
                "tensey_source_sha256": {name: hashlib.sha256((tensey / name).read_bytes()).hexdigest() for name in tensey_files}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (args.output / "raw_results.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    provider = [row for row in rows if row.get("case") == "clean"]
    agent = [row for row in rows if row["kind"] == "agent_exact"]
    def median(samples):
        return statistics.median(row["latency_ns"] for row in samples) / 1e6

    print(f"{len(rows)} rows, provider median {median(provider):.2f} ms, exact Agent median {median(agent):.2f} ms, "
          f"runtime pilot Agent median {median(row for row in agent if row['id'] in RUNTIME_IDS):.2f} ms")


if __name__ == "__main__":
    main()

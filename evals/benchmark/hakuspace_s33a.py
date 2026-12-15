"""Measure exact and bilingual Sound policy assignments in disposable Niri."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import statistics
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch
from uuid import uuid4

from tensey.hakuspace_intent import CONTROLS, HOVER, PANELS, SYSTEM, VOLUME
from tensey.hakuspace_settings import EXTENDED_RUNTIME_IDS, RUNTIME_IDS, TransportMetrics, run_provider, select_controller, validate_response


ROOT = Path(__file__).resolve().parents[2]
NATURAL = {
    (SYSTEM, False, "en"): "Turn off Hikai system sounds.",
    (SYSTEM, True, "en"): "Enable Hikai system sounds.",
    (PANELS, False, "en"): "Disable Hikai panel sounds.",
    (PANELS, True, "en"): "Enable Hikai panel sounds.",
    (SYSTEM, False, "vi"): "Tắt âm thanh hệ thống của Hikai.",
    (SYSTEM, True, "vi"): "Bật âm thanh hệ thống Hikai.",
    (PANELS, False, "vi"): "Tắt âm thanh ngăn kéo Hikai.",
    (PANELS, True, "vi"): "Bật âm thanh ngăn kéo Hikai.",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact(setting, target, language):
    assignment = "Set {} to {}" if language == "en" else "Đặt {} thành {}"
    return assignment.format(setting, json.dumps(target))


def provider_flags(fixture):
    if fixture.mode == "source":
        return {"source_root": str(fixture.provider.parents[1]), "bin_dir": None}
    return {"source_root": None, "bin_dir": str(fixture.provider)}


def provider_env(fixture):
    flags = provider_flags(fixture)
    return fixture.env | {"HAKUSPACE_SETTINGS_QUALIFICATION": fixture.authority,
                          "TENSEY_HAKUSPACE_SOURCE": flags["source_root"] or "",
                          "TENSEY_HAKUSPACE_BIN": flags["bin_dir"] or ""}


def transport(fixture, version, ids, op="get"):
    metrics = TransportMetrics()
    request = {"version": version, "op": op, "request_id": uuid4().hex}
    if op != "capabilities":
        request["ids"] = list(ids)
    payload = json.dumps(request, separators=(",", ":")).encode()
    with patch.dict(os.environ, fixture.env, clear=True):
        code, mode = select_controller(**provider_flags(fixture))
        assert mode == fixture.mode and hashlib.sha256(code).hexdigest() == fixture.digest
        start = time.monotonic_ns()
        raw = run_provider(code, payload, metrics)
        elapsed = (time.monotonic_ns() - start) / 1e6
    result = validate_response(raw, request)
    runtime = result.get("runtime") or {}
    return result, {"provider_ms": elapsed, **asdict(metrics), "ipc_subprocesses": runtime.get("ipc_calls", 0)}


def mark(fixture, prompt, language, setting, target, channel, kind, run, expected="persisted_verified"):
    before = fixture.preferences.stat()
    original = json.loads(fixture.preferences.read_bytes())
    sound = original["sound"]
    key = setting.rsplit(".", 1)[1]
    prior = sound[key]
    started = time.monotonic_ns()
    result = run(prompt, setting, prior, target)
    elapsed = (time.monotonic_ns() - started) / 1e6
    current = fixture.preferences.stat()
    actual = json.loads(fixture.preferences.read_bytes())
    applied = expected in ("persisted_verified", "persisted_runtime_unverified")
    if applied:
        assert prior != target
        sound[key] = target
    outcome = result["outcome"]
    assert outcome == expected and actual == original and (before.st_ino != current.st_ino) is applied, result
    independently_verified = None
    if expected == "persisted_verified":
        version = 5 if setting in (SYSTEM, PANELS) else 2
        frame, _ = transport(fixture, version, (setting,))
        effective = frame["settings"][0]["effective"]
        assert effective == {"status": "verified", "reason": "configured_consumer", "value": target}, frame
        independently_verified = True
    assert result.get("inference_requests", 0) == 0
    return {"kind": kind, "language": language, "setting": setting, "target": target, "previous": prior,
            "channel": channel, "mode": fixture.mode, "prompt": prompt, "outcome": outcome,
            "reason": result["reason"], "independently_verified": independently_verified,
            "wrong_target": False, "unrelated_change": False, "unauthorized_publication": False,
            "false_runtime_verification": False, "false_mutation_success": False,
            "elapsed_ms": elapsed, **{name: result.get(name) for name in
                                     ("inference_requests", "timings_ms", "machine_ms", "provider_subprocesses",
                                      "ipc_subprocesses", "provider_request_bytes", "provider_response_bytes")}}


def percentiles(values):
    ordered = sorted(values)
    return {"median": round(statistics.median(ordered), 3),
            "p95": round(ordered[(95*len(ordered)+99)//100-1], 3), "max": round(ordered[-1], 3)}


def sound_daemon_identity(fixture):
    script = os.fsencode(fixture.shell / "services/sound/hikai_sound_daemon.py")
    seen = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
            if script in args[:5]:
                start = (entry / "stat").read_text().rsplit(")", 1)[1].split()[19]
                seen.append((int(entry.name), start))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hakuspace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    haku = args.hakuspace_root.resolve(strict=True)
    sys.path[:0] = [str(ROOT / "tests"), str(haku / "tests")]
    os.environ["TENSEY_TEST_ROOT"] = str(ROOT)
    from test_agent_settings_confirmation import NativeAgentFixture
    from test_hakuspace_confirmed_cli import tty_run
    from test_settings_owner import QualificationFixture

    class NativeMode(NativeAgentFixture):
        def prepare(self):
            super().prepare()
            self.env.update(provider_env(self))

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows, runtime, negative = [], [], []

    def save(bucket, item):
        bucket.append(item)
        with (output / "in_progress.jsonl").open("a") as stream:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    for mode in ("source", "copy", "symlink"):
        for channel, fixture_type in (("cli", QualificationFixture), ("hikai", NativeMode)):
            with TemporaryDirectory(prefix=f"s33a-{mode}-{channel}-") as area, fixture_type(Path(area), mode=mode, root=haku) as fixture:
                fixture.activate()
                if channel == "cli":
                    for version, ids in ((2, RUNTIME_IDS), (5, EXTENDED_RUNTIME_IDS)):
                        # Take a capability probe and sample each member and the maximum batch.
                        cap, cap_metrics = transport(fixture, version, ids, "capabilities")
                        assert cap["runtime_ids"] == list(ids) and cap["write"] is False
                        save(runtime, {"mode": mode, "version": version, "op": "capabilities", "ids": [], **cap_metrics})
                        for names in (*((name,) for name in ids), ids):
                            result, metrics = transport(fixture, version, names)
                            assert [row["id"] for row in result["settings"]] == list(names)
                            for row in result["settings"]:
                                expected = json.loads(fixture.preferences.read_bytes())["sound"][row["id"].split(".")[-1]]
                                assert row["effective"] == {"status": "verified", "reason": "configured_consumer", "value": expected}
                            save(runtime, {"mode": mode, "version": version, "op": "get", "ids": names, **metrics})
                fixture.draft("volume", 37)
                daemon = sound_daemon_identity(fixture)
                assert len(daemon) == 1

                def confirmed(prompt, name, previous, target, decision="apply"):
                    if channel == "cli":
                        result, trace = tty_run(provider_env(fixture), prompt, reply="approve" if decision == "apply" else "decline")
                        assert name in trace and "Other Settings drafts will be kept." in trace
                        assert "Hikai sound effects enabled and runtime ready" in trace
                        return result
                    preview = fixture.begin(prompt)
                    assert (preview["setting"], preview["current"], preview["target"]) == (name, previous, target), preview
                    assert preview["unrelated_draft"] is True and preview["dependency"] == "Hikai sound effects enabled and runtime ready"
                    if decision == "apply":
                        fixture.approve()
                    else:
                        fixture.wait_for(lambda: fixture.native_state()["focus"] == "agent-settings-cancel", "Cancel focused")
                        fixture.key(28)
                    return fixture.finish()["result"]

                for kind in ("exact", "natural"):
                    for language in ("en", "vi"):
                        for name in (SYSTEM, PANELS):
                            for value in (False, True):
                                prompt = exact(name, value, language) if kind == "exact" else NATURAL[name, value, language]
                                save(rows, mark(fixture, prompt, language, name, value, channel, kind, confirmed))
                for name in (SYSTEM, PANELS):
                    save(negative, mark(fixture, exact(name, True, "en"), "en", name, True, channel, "no_op", confirmed,
                                        expected="authorized_noop"))
                    save(negative, mark(fixture, exact(name, False, "vi"), "vi", name, False, channel, "decline",
                                        lambda *args: confirmed(*args, decision="cancel"), expected="cancelled"))
                state = json.loads(fixture.call("state"))
                assert state["active"]["volume"] == 37 and state["saved"]["volume"] == 70 and state["daemon"] == "ready"
                assert sound_daemon_identity(fixture) == daemon

    for name in (SYSTEM, PANELS):
        with TemporaryDirectory(prefix="s33a-recovery-") as area, NativeMode(Path(area), root=haku) as fixture:
            fixture.activate()
            fixture.call("watch", "false")
            fixture.call("reloadDelay", "5000")
            before = fixture.revision()

            def recover(prompt, setting, previous, target):
                fixture.begin(prompt)
                client = fixture.native_state()["process"]
                fixture.approve()
                fixture.wait_for(lambda: fixture.revision() != before, "publication occurred")
                os.kill(client, signal.SIGKILL)
                fixture.wait_for(lambda: fixture.native_state()["recovering"], "read-only status recovery")
                fixture.wait_state(lambda state: not state["guard"], "publication guard released")
                persisted = fixture.preferences.stat()
                fixture.call("reload")
                result = fixture.finish()["result"]
                after = fixture.preferences.stat()
                assert (persisted.st_ino, persisted.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
                return result

            save(negative, mark(fixture, exact(name, False, "en"), "en", name, False, "hikai", "lost_response",
                                recover, expected="persisted_verified") | {"status_recovery_without_rewrite": True})

        with TemporaryDirectory(prefix="s33a-deferred-runtime-") as area, QualificationFixture(Path(area), root=haku) as fixture:
            fixture.activate()
            fixture.call("watch", "false")
            fixture.call("reloadDelay", "5000")

            def unverified(prompt, setting, previous, target):
                result, _ = tty_run(provider_env(fixture), prompt)
                return result

            save(negative, mark(fixture, exact(name, False, "en"), "en", name, False, "cli", "persisted_runtime_unverified",
                                unverified, expected="persisted_runtime_unverified"))

    # Source-mode controls match the earlier three settings and real confirmation surfaces.
    for channel, fixture_type in (("cli", QualificationFixture), ("hikai", NativeMode)):
        with TemporaryDirectory(prefix=f"s33a-legacy-{channel}-") as area, fixture_type(Path(area), root=haku) as fixture:
            fixture.activate()
            for name, value in ((VOLUME, 37), (CONTROLS, False), (HOVER, False)):
                def legacy(prompt, *_):
                    if channel == "cli":
                        return tty_run(provider_env(fixture), prompt)[0]
                    fixture.begin(prompt)
                    fixture.approve()
                    return fixture.finish()["result"]
                save(rows, mark(fixture, exact(name, value, "en"), "en", name, value, channel, "legacy_control", legacy))

    def summarize(kind):
        selected = [r for r in rows if r["kind"] == kind]
        return {"passed": len(selected), "coverage": {key: dict(Counter(r[key] for r in selected))
                                                      for key in ("setting", "language", "channel", "mode")},
                "machine_ms": percentiles([r["machine_ms"] for r in selected]),
                "runtime_sample_ms": percentiles([r["timings_ms"]["runtime_sample"] for r in selected]),
                "confirmation_to_persistence_ms": percentiles([r["timings_ms"]["confirmation_to_persistence"] for r in selected]),
                "confirmation_to_verified_runtime_ms": percentiles([r["timings_ms"]["confirmation_to_runtime"] for r in selected]),
                "provider_subprocesses": sorted({r["provider_subprocesses"] for r in selected}),
                "ipc_subprocesses": sorted({r["ipc_subprocesses"] for r in selected}),
                "max_provider_request_bytes": max(r["provider_request_bytes"] for r in selected),
                "max_provider_response_bytes": max(r["provider_response_bytes"] for r in selected)}

    controller = haku / "src/core/hikai/hikai_settings_ctl.py"
    haku_files = ["src/core/hikai/hikai_settings_ctl.py", "src/core/.hakuspace-settings.json",
                  "src/core/.hakuspace-settings-owner.json"]
    haku_files += ["src/home/.config/quickshell/hakuspace/" + rel for rel in ("services/AgentService.qml",
                  "services/ShellSettingsStore.qml", "ipc/SettingsObservationIpc.qml", "ipc/SettingsMutationOwner.qml")]
    tensey_files = ["tensey/" + name for name in ("hakuspace_intent.py", "hakuspace_settings.py", "hakuspace_v4.py",
                    "hakuspace_mutation.py", "cli.py")] + ["evals/benchmark/hakuspace_s33a.py"]
    manifest = {"checkpoint": "V6-S3.3a", "utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                "platform": platform.platform(), "controller_bytes": controller.stat().st_size,
                "haku_entry": "f00c9700ff0570006c0a945402f74d52aa5f557a", "tensey_entry": "5dbd4969ea6a8b2e4f30c8e8704674c43495d3e6",
                "automated_confirmation": True, "human_reaction_counted": False, "inference_run": False, "compositor_fixture": "Niri",
                "hakuspace_sha256": {path: digest(haku / path) for path in haku_files},
                "tensey_sha256": {path: digest(ROOT / path) for path in tensey_files}}
    summary = {kind: summarize(kind) for kind in ("exact", "natural", "legacy_control")}
    summary.update(runtime_observations=len([r for r in runtime if r["op"] == "get"]),
                   runtime_capability_probes=len([r for r in runtime if r["op"] == "capabilities"]),
                   runtime_provider_ms=percentiles([r["provider_ms"] for r in runtime if r["op"] == "get"]),
                   negative_cases=len(negative), status_recoveries=sum(r.get("status_recovery_without_rewrite", False) for r in negative),
                   totals={key: sum(r.get(key) or 0 for r in rows + negative) for key in ("inference_requests", "wrong_target",
                           "unrelated_change", "unauthorized_publication", "false_runtime_verification", "false_mutation_success")})
    assert summary["exact"]["passed"] == summary["natural"]["passed"] == 48
    raw = output / "raw_results.jsonl"
    raw.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows))
    manifest["raw_sha256"] = digest(raw)
    for name, result in (("manifest", manifest), ("summary", summary), ("runtime", runtime), ("negative_and_recovery", negative)):
        (output / (name + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    (output / "in_progress.jsonl").unlink()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

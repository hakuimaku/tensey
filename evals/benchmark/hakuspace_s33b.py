"""Measure isolated Niri Geometry reads and trusted confirmations without inference."""

import argparse
import fcntl
from collections import Counter
from dataclasses import asdict
import json
import os
import secrets
import subprocess
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from evals.benchmark.hakuspace_s33a import exact, percentiles, provider_env, provider_flags, sound_daemon_identity
from tensey.hakuspace_geometry import BASE_RADIUS, GEOMETRY_IDS, SCREEN_RADIUS
from tensey.hakuspace_settings import TransportMetrics, select_controller
from tensey.hakuspace_v4 import DOMAINS, domain_request

ROOT = Path(__file__).resolve().parents[2]
LABELS = {
    BASE_RADIUS: ("Hikai interface corner radius", "độ bo góc giao diện Hikai"),
    SCREEN_RADIUS: ("Hikai screen corner radius", "độ bo góc màn hình Hikai"),
}
MISMATCHES = ("wrong_target", "unrelated_change", "unauthorized_publication",
              "false_runtime_verification", "false_mutation_success", "external_side_effect")


def prompt_for(kind, language, setting, value):
    if kind == "exact":
        return exact(setting, value, language)
    label = LABELS[setting][language == "vi"]
    return f"Đặt {label} thành {value}." if language == "vi" else f"Set {label} to {value}."


def observation(fixture, settings, *, op="get"):
    metrics = TransportMetrics()
    fields = {"domain": "geometry", "ids": list(settings)} if op == "get" else {}
    with patch.dict(os.environ, fixture.env, clear=True):
        controller, mode = select_controller(**provider_flags(fixture))
        assert mode == fixture.mode and controller == fixture.code
        started = time.monotonic_ns()
        reply = domain_request(controller, metrics, op, **fields)
    return reply, {"machine_ms": (time.monotonic_ns() - started) / 1e6, **asdict(metrics),
                   "ipc_subprocesses": reply.get("runtime", {}).get("ipc_calls", 0)}


def preference_value(document, setting):
    _, section, key = setting.split(".")
    return document[section][key]


def summarize(rows):
    output = {}
    for kind in ("exact", "natural"):
        selected = [row for row in rows if row["kind"] == kind]
        output[kind] = {
            "passed": len(selected),
            "coverage": {key: dict(Counter(row[key] for row in selected))
                         for key in ("setting", "domain", "language", "channel", "mode")},
            "machine_ms": percentiles([row["machine_ms"] for row in selected]),
            "runtime_sample_ms": percentiles([row["timings_ms"]["runtime_sample"] for row in selected]),
            "confirmation_to_persistence_ms": percentiles([row["timings_ms"]["confirmation_to_persistence"] for row in selected]),
            "confirmation_to_verified_runtime_ms": percentiles([row["timings_ms"]["confirmation_to_runtime"] for row in selected]),
            "provider_subprocesses": sorted({row["provider_subprocesses"] for row in selected}),
            "ipc_subprocesses": sorted({row["ipc_subprocesses"] for row in selected}),
            "max_provider_request_bytes": max(row["provider_request_bytes"] for row in selected),
            "max_provider_response_bytes": max(row["provider_response_bytes"] for row in selected),
        }
    output["totals"] = {key: sum(row.get(key) or 0 for row in rows) for key in ("inference_requests", *MISMATCHES)}
    output["other_cases"] = dict(Counter(row["kind"] for row in rows if row["kind"] not in ("exact", "natural")))
    return output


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
    from test_settings_geometry import GeometryFixture

    class AppearanceProbe(GeometryFixture):
        def prepare(self):
            super().prepare()
            shell = self.shell / "shell.qml"
            shell.write_text(shell.read_text().replace("ShellRoot {", "ShellRoot {\n    DesktopColorScheme {}", 1))
            bin_dir = self.home / ".local/bin"
            self.appearance_log = self.area / "appearance-calls"
            self.env.update(PATH=str(bin_dir) + ":/usr/bin:/bin", GSETTINGS_BACKEND="memory",
                            GEOMETRY_APPEARANCE_LOG=str(self.appearance_log))
            for name in ("gsettings", "appearance_ctl.sh"):
                probe = bin_dir / name
                probe.write_text('#!/bin/sh\nprintf "%s\\n" "${0##*/}" >> "$GEOMETRY_APPEARANCE_LOG"\n')
                probe.chmod(0o700)
            (bin_dir / "kitty_theme_ctl.py").write_text(
                'import os\nwith open(os.environ["GEOMETRY_APPEARANCE_LOG"], "a") as stream:\n'
                '    stream.write("kitty_theme_ctl.py\\n")\n')

        def activate(self):
            super().activate()
            expected = {"gsettings", "appearance_ctl.sh", "kitty_theme_ctl.py"}
            self.initial_calls = self.wait_for(
                lambda: (calls if expected.issubset(calls := self.appearance_log.read_text().splitlines()) else None)
                if self.appearance_log.exists() else None, "initial appearance hooks completed")

        def assert_no_appearance_changes(self):
            assert self.appearance_log.read_text().splitlines() == self.initial_calls

    class NativeGeometry(NativeAgentFixture, AppearanceProbe):
        def prepare(self):
            super().prepare()
            self.env.update(provider_env(self))

    rows = []
    args.output.mkdir(parents=True, exist_ok=True)

    def save(row):
        rows.append(row)
        with (args.output / "raw_results.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def confirm(fixture, channel, prompt, setting, previous, target, approve=True):
        if channel == "cli":
            result, trace = tty_run(provider_env(fixture), prompt, reply="approve" if approve else "decline")
            assert setting in trace and f"{previous} px" in trace and f"{target} px" in trace and "Settled Niri layout" in trace, trace
            return result
        preview = fixture.begin(prompt)
        assert (preview["setting"], preview["current"], preview["target"], preview["unit"]) == (setting, previous, target, " px"), preview
        assert preview["unrelated_draft"] is True and "Settled Niri layout" in preview["dependency"], preview
        if approve:
            fixture.approve()
        else:
            fixture.wait_for(lambda: fixture.native_state()["focus"] == "agent-settings-cancel", "Cancel focused")
            fixture.key(28)
        return fixture.finish()["result"]

    def measure(fixture, setting, target, channel, kind, language="en", expected="persisted_verified", interact=None):
        prompt = prompt_for(kind, language, setting, target)
        document = json.loads(fixture.preferences.read_bytes())
        before = fixture.preferences.stat()
        previous = preference_value(document, setting)
        start = time.monotonic_ns()
        result = (interact or confirm)(fixture, channel, prompt, setting, previous, target)
        elapsed = (time.monotonic_ns() - start) / 1e6
        published = expected in ("persisted_verified", "persisted_runtime_unverified")
        if published:
            _, section, key = setting.split(".")
            assert previous != target
            document[section][key] = target
        assert result["outcome"] == expected, result
        assert json.loads(fixture.preferences.read_bytes()) == document
        assert (fixture.preferences.stat().st_ino != before.st_ino) is published
        independently_verified = None
        if expected == "persisted_verified":
            sample, _ = observation(fixture, (setting,))
            independently_verified = sample["settings"][0]["effective"] == {
                "status": "verified", "reason": "configured_consumer", "value": target}
            assert independently_verified, sample
        assert result.get("inference_requests") in ((None, 0) if kind == "lost_response" else (0,)), result
        assert not sound_daemon_identity(fixture)
        fixture.assert_no_appearance_changes()
        save({"kind": kind, "domain": "geometry", "language": language, "setting": setting, "target": target, "previous": previous,
              "channel": channel, "mode": fixture.mode, "prompt": prompt, "outcome": result["outcome"], "elapsed_ms": elapsed,
              "independently_verified": independently_verified, **dict.fromkeys(MISMATCHES, False),
              **{key: result.get(key) for key in ("inference_requests", "timings_ms", "machine_ms", "provider_subprocesses",
                                            "ipc_subprocesses", "provider_request_bytes", "provider_response_bytes")}})

    raw = args.output / "raw_results.jsonl"
    with raw.open("x"):
        pass
    for mode in ("source", "copy", "symlink"):
        for channel, fixture_type in (("cli", AppearanceProbe), ("hikai", NativeGeometry)):
            with TemporaryDirectory(prefix=f"s33b-{mode}-{channel}-") as area, fixture_type(Path(area), mode=mode, root=haku) as fixture:
                fixture.activate()
                fixture.draft("hover", not fixture.defaults()["sound"]["hover"])
                if channel == "cli":
                    reply, metrics = observation(fixture, (), op="capabilities")
                    assert reply["domains"] == DOMAINS and reply["write"] is False, reply
                    save({"kind": "capabilities", "mode": mode, "domain": "geometry", **metrics})
                    for names in ((BASE_RADIUS,), (SCREEN_RADIUS,), GEOMETRY_IDS):
                        reply, metrics = observation(fixture, names)
                        assert [row["id"] for row in reply["settings"]] == list(names), reply
                        assert all(row["effective"]["status"] == "verified" for row in reply["settings"]), reply
                        save({"kind": "runtime", "mode": mode, "domain": "geometry", "ids": names, **metrics})
                for kind in ("exact", "natural"):
                    for language in ("en", "vi"):
                        for setting in GEOMETRY_IDS:
                            for value in (0, 24):
                                measure(fixture, setting, value, channel, kind, language)
                for setting in GEOMETRY_IDS:
                    measure(fixture, setting, 24, channel, "no_op", expected="authorized_noop")
                    measure(fixture, setting, 0, channel, "cancel", expected="cancelled",
                            interact=lambda *fields: confirm(*fields, approve=False))
                state = json.loads(fixture.call("state"))
                assert state["active"]["hover"] != state["saved"]["hover"] and state["daemon"] == "stopped", state

    for setting in GEOMETRY_IDS:
        with TemporaryDirectory(prefix="s33b-recovery-") as area, NativeGeometry(Path(area), root=haku) as fixture:
            fixture.activate()
            fixture.draft("hover", not fixture.defaults()["sound"]["hover"])
            fixture.call("watch", "false")
            fixture.call("reloadDelay", "5000")
            original = fixture.revision()

            def recover(fixture, _channel, prompt, *_):
                fixture.begin(prompt)
                process = fixture.native_state()["process"]
                fixture.approve()
                fixture.wait_for(lambda: fixture.revision() != original, "publication occurred")
                os.kill(process, signal.SIGKILL)
                fixture.wait_for(lambda: fixture.native_state()["recovering"], "status recovery")
                fixture.wait_state(lambda state: not state["guard"], "released publication guard")
                persisted = fixture.preferences.stat()
                fixture.call("reload")
                result = fixture.finish()["result"]
                after = fixture.preferences.stat()
                assert (persisted.st_ino, persisted.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
                return result

            measure(fixture, setting, 24, "hikai", "lost_response", interact=recover)
        with TemporaryDirectory(prefix="s33b-unverified-") as area, AppearanceProbe(Path(area), root=haku) as fixture:
            fixture.activate()
            fixture.call("watch", "false")
            fixture.call("reloadDelay", "5000")
            measure(fixture, setting, 24, "cli", "persisted_runtime_unverified", expected="persisted_runtime_unverified")

    class GuardProbe(AppearanceProbe):
        def prepare(self):
            super().prepare()
            shell = self.shell / "shell.qml"
            text = shell.read_text().replace('geometryQualification: true',
                                             'geometryQualification: true\n            fixtureGrantDelay: 1800')
            text = text.replace("    Variants {\n        model: Quickshell.screens",
                                "    property bool geometryOutputs: true\n    Variants {\n        model: geometryOutputs ? Quickshell.screens : []")
            text = text.replace("        function geometryLayout(", "        function geometryOutputsReady(visible: bool) "
                                "{ geometryOutputs = visible }\n"
                                "        function geometryGuardState(path: string): string { "
                                "return JSON.stringify({draft: GeometrySettingsState.draft(path), "
                                "dependencies_clean: GeometrySettingsState.guardsClean(path)}) }\n"
                                "        function geometryLayout(")
            shell.write_text(text)

    for setting in GEOMETRY_IDS:
        with TemporaryDirectory(prefix="s33b-guard-") as area, GuardProbe(Path(area), root=haku) as fixture:
            fixture.activate()
            channel = "qualified_tty"
            preview = {"setting": setting, "target": 24, "channel": channel}
            initial = fixture.revision()

            def record(case, status):
                save({"kind": "safety", "case": case, "setting": setting, "status": status, "domain": "geometry"})

            def request_preview():
                return fixture.request("preview", **preview)

            def approved():
                row = request_preview()
                assert row["status"] == "ok", row
                fields = {"operation": row["operation"]["operation"], "challenge": row["preview"]["challenge"],
                          "decision": "approve"}
                answer = fixture.request("authorize", **fields)
                assert answer["operation"]["phase"] == "authorized", answer
                return fields

            def terminal(operation):
                def check():
                    result = fixture.request("status", operation=operation)
                    return result if result.get("operation", {}).get("phase") == "terminal" else None

                return fixture.wait_for(check, "terminal Geometry operation")

            denied = fixture.request("preview", authority="0" * 32, **preview)
            assert denied["status"] == "qualification_disabled", denied
            record("production_token_denied", denied["status"])
            result = request_preview()
            operation = result["operation"]["operation"]
            for fields, expected in (({"operation": operation, "challenge": "0" * 32}, "confirmation_mismatch"),
                                     ({"operation": secrets.token_hex(16), "challenge": result["preview"]["challenge"]},
                                      "unknown_operation")):
                forgery = fixture.request("authorize", decision="approve", **fields)
                assert forgery["status"] == expected, forgery
                record(expected, forgery["status"])
            fixture.request("cancel", operation=operation)

            _, section, key = setting.split(".")
            fixture.geometry_draft(section, key, 1)
            rejected = request_preview()
            assert rejected["status"] == "runtime_ineligible", rejected
            record("target_draft", rejected["status"])
            fixture.call("discard")

            fixture.call("geometryOutputsReady", "false")
            row, = fixture.query((setting,))["settings"]
            assert row["effective"] == {"status": "unverified", "reason": "geometry_unsettled"}, row
            record("mounted_output_consumer_removed", row["effective"]["reason"])
            fixture.call("geometryOutputsReady", "true")
            fixture.wait_for(lambda: json.loads(fixture.call("geometryFrames")), "remounted frames")

            fields = approved()
            operation = fields["operation"]
            consumed = fixture.request("authorize", **fields)
            assert consumed["status"] == "approval_consumed", consumed
            record("authorization_replay", consumed["status"])
            path = fixture.journal / (operation + ".json")
            journal = json.loads(path.read_bytes())
            journal["expires_ms"] = 1
            path.write_text(json.dumps(journal))
            expiry = terminal(operation)
            assert expiry["operation"]["reason"] == "preview_expired", expiry
            record("preview_expiry", expiry["operation"]["reason"])

            operation = approved()["operation"]
            submitted = fixture.request("commit", operation=operation)
            assert submitted["status"] == "ok", submitted
            fixture.wait_state(lambda state: state["awaitingGrant"], "guarded Geometry worker")
            directory = os.open(fixture.preferences.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                try:
                    fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    record("cooperating_writer_blocked", "locked")
                else:
                    raise AssertionError("worker released the preferences lock before grant")
            finally:
                os.close(directory)
            fixture.geometry_draft(section, key, 1)
            fixture.geometry_draft("chrome", "statusEdge", "left")
            state = json.loads(fixture.call("geometryGuardState", f"{section}.{key}"))
            assert state == {"draft": False, "dependencies_clean": True}, state
            record("guard_blocks_target_and_dependency_drafts", "protected")
            expiry = terminal(operation)
            assert expiry["operation"]["reason"] == "guard_expired", expiry
            fixture.wait_state(lambda state: not state["guard"], "guard released after expiry")
            record("guard_expiry", expiry["operation"]["reason"])

            operation = approved()["operation"]
            fixture.request("commit", operation=operation)
            worker = fixture.wait_state(lambda state: state["awaitingGrant"] and state["commitWorker"], "prepared worker")
            os.kill(worker["commitWorker"], signal.SIGKILL)
            fixture.wait_state(lambda state: not state["guard"], "killed worker guard released")
            failure = terminal(operation)
            assert failure["operation"]["outcome"] in ("publication_uncertain", "rejected"), failure
            assert failure["observation"]["runtime"] == "unverified"
            assert fixture.revision() == initial
            record("worker_loss_before_publish", failure["operation"]["outcome"])

            operation = approved()["operation"]
            external = json.loads(fixture.preferences.read_bytes())
            external["dock"]["showTrash"] = not external["dock"]["showTrash"]
            revision = fixture.publish(external)
            fixture.call("reload")
            fixture.wait_state(lambda state: state["revision"] == revision, "different persisted preference revision")
            stale = fixture.request("commit", operation=operation)
            assert stale["operation"]["reason"] == "stale_revision", stale
            assert json.loads(fixture.preferences.read_bytes()) == external
            record("whole_document_revision_changed", stale["operation"]["reason"])

            operation = approved()["operation"]
            fixture.stop_shell()
            fixture.start_shell()
            session = fixture.request("commit", operation=operation)
            assert session["status"] == "session_changed", session
            assert fixture.revision() == revision
            record("runtime_session_changed", session["status"])

    with TemporaryDirectory(prefix="s33b-work-area-") as area, AppearanceProbe(Path(area), root=haku) as fixture:
        fixture.activate()
        probe = fixture.start_process("work-area", ["/usr/bin/quickshell", "-p",
                                      str(haku / "tests/hikai/leftbar/harness/client.qml")], fixture.env)
        def native_dimensions():
            result = subprocess.run(["/usr/bin/quickshell", "ipc", "--pid", str(probe.pid), "call",
                                     "leftbarClient", "geometry"], env=fixture.env, check=True,
                                    capture_output=True, text=True, timeout=2)
            response = json.loads(result.stdout)
            return [response["width"], response["height"]]

        document = json.loads(fixture.preferences.read_bytes())
        unreserved = None
        for edge in ("top", "left", "bottom"):
            fixture.call("geometryLayout", str(edge == "bottom").lower())
            document["chrome"]["statusEdge"] = "left" if edge == "left" else "top"
            for border in (0, 3, 6):
                document["roundedScreen"]["borderThickness"] = border
                revision = fixture.publish(document)
                fixture.call("reload")
                fixture.wait_state(lambda state: state["revision"] == revision, "reservation preferences accepted")
                frame, = fixture.wait_for(lambda: json.loads(fixture.call("geometryFrames")), "reservation consumers ready")
                assert frame["edge"] == edge and frame["border"] == border, frame
                if unreserved is None:
                    unreserved = fixture.wait_for(native_dimensions, "maximized Wayland probe without reservations")
                    assert min(unreserved) > 0
                zones = {key: frame[key] for key in ("horizontal", "left", "right")}
                used = {key: zone[1] if zone[0] else 0 for key, zone in zones.items()}
                expected = [unreserved[0] - used["left"] - used["right"], unreserved[1] - used["horizontal"]]
                try:
                    dimensions = fixture.wait_for(lambda: size if (size := native_dimensions()) == expected else None,
                                                  "compositor applied layer-shell reservations", timeout=2)
                except AssertionError:
                    dimensions = native_dimensions()
                save({"kind": "niri_work_area", "layout": edge, "border": border, "output": frame["output"],
                      "dimensions": dimensions, "unreserved": unreserved, "expected": expected,
                      "matches_expected": dimensions == expected, "reservations": zones})

    summary = summarize(rows)
    assert summary["exact"]["passed"] == summary["natural"]["passed"] == 48 and not any(summary["totals"].values())
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

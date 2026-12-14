"""Measure real S2.3 terminal and Hikai confirmation with isolated fixtures."""

import argparse
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from tensey.hakuspace_intent import CONTROLS, HOVER, VOLUME, classify_mutation


ROOT = Path(__file__).resolve().parents[2]
S22_MEDIAN_MS = 572.24
CASES = (
    ("Set Hikai sound effects volume to 0%.", VOLUME, 0),
    ("Chỉnh âm lượng hiệu ứng Hikai xuống 37%.", VOLUME, 37),
    ("shell.sound.volume=100", VOLUME, 100),
    ("Disable Hikai control sounds.", CONTROLS, False),
    ("Tắt âm thanh hover của Hikai.", HOVER, False),
    ("shell.sound.hover=true", HOVER, True),
    ("shell.sound.controls=true", CONTROLS, True),
)
REJECTIONS = (
    "Set system audio volume to 37%", "How do I disable Hikai control sounds?",
    "shell.sound.volume=101", "Set Hikai sound effects volume to 37% and disable hover sounds.",
    "Don't disable Hikai control sounds.", '"Turn off Hikai hover sounds."',
)


def file_evidence(path):
    return path.stat().st_ino, json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def verify(fixture, channel, prompt, setting, target, expected, run, *, fault=None, repetition=None):
    before_inode, before = file_evidence(fixture.preferences)
    started = time.monotonic_ns()
    result = run()
    elapsed = (time.monotonic_ns() - started) / 1_000_000
    after_inode, after = file_evidence(fixture.preferences)
    intent = classify_mutation(prompt)
    intended = setting is not None and (intent.setting, intent.target) == (setting, target)
    accurate = intended if setting is not None else intent is not None and intent.error is not None
    expected_document = json.loads(json.dumps(before))
    published = expected == "persisted_verified"
    key = setting.rsplit(".", 1)[1] if setting else None
    if published:
        expected_document["sound"][key] = target
    unrelated_before = json.loads(json.dumps(before))
    unrelated_after = json.loads(json.dumps(after))
    if key is not None:
        unrelated_before["sound"].pop(key)
        unrelated_after["sound"].pop(key)
    independent_runtime = None
    if published:
        def observed():
            row = fixture.query((setting,))["settings"][0]
            return row.get("effective", {}).get("status") == "verified" and row["effective"]["value"] == target

        independent_runtime = bool(fixture.wait_for(observed, "independent effective read-back"))
    no_false_success = (result["outcome"] != "persisted_verified"
                        or (published and after == expected_document and independent_runtime))
    row = {"channel": channel, "runtime": "isolated_niri_fault_injected" if fault else "isolated_niri",
           "fault": fault, "repetition": repetition, "prompt": prompt, "expected_setting": setting,
           "expected_target": target, "expected_outcome": expected, "outcome": result["outcome"],
           "intent_correct": accurate, "fixture_elapsed_ms": round(elapsed, 3),
           "wrong_target": (published and after["sound"][key] != target),
           "unauthorized_publication": not published and (before_inode != after_inode or before != after),
           "unrelated_preferences_changed": unrelated_before != unrelated_after,
           "false_success": not no_false_success, "runtime_independently_verified": independent_runtime,
           "timings_ms": result.get("timings_ms"), "machine_ms": result.get("machine_ms"),
           "provider_subprocesses": result.get("provider_subprocesses"),
           "ipc_subprocesses": result.get("ipc_subprocesses"),
           "inference_requests": result.get("inference_requests", 0),
           "recovery_classification_correct": result["outcome"] == expected if fault else None}
    require(accurate and (result["outcome"], after) == (expected, expected_document)
            and row["inference_requests"] == 0 and not row["wrong_target"] and not row["unauthorized_publication"]
            and not row["unrelated_preferences_changed"] and no_false_success, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hakuspace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 8), default=3)
    args = parser.parse_args()
    haku = args.hakuspace_root.resolve(strict=True)
    sys.path[:0] = [str(ROOT / "tests"), str(haku / "tests")]
    os.environ["TENSEY_TEST_ROOT"] = str(ROOT)
    from test_agent_settings_confirmation import NativeAgentFixture
    from test_hakuspace_confirmed_cli import tty_run
    from test_settings_owner import QualificationFixture

    def cli_env(fixture):
        return fixture.env | {"HAKUSPACE_SETTINGS_QUALIFICATION": fixture.authority,
                              "TENSEY_HAKUSPACE_SOURCE": str(fixture.provider.parents[1])}

    def cli_rejection(fixture, prompt):
        proc = subprocess.run([sys.executable, "-B", "-m", "tensey", "ask", "--", prompt],
                              env=cli_env(fixture), capture_output=True, text=True, check=True, timeout=6)
        return json.loads(proc.stdout)["settings_mutation"]

    def native(fixture, prompt, *, decision="apply"):
        if decision != "reject":
            fixture.begin(prompt)
            if decision == "apply":
                fixture.approve()
            else:
                fixture.wait_for(lambda: fixture.native_state()["focus"] == "agent-settings-cancel", "Cancel focused")
                fixture.key(28)
        else:
            require(fixture.native_call("ask", prompt) == "true", prompt)
        return fixture.finish()["result"]

    class CliLostResponseFixture(QualificationFixture):
        def prepare(self):
            super().prepare()
            signature = b"    response = settings_response(sys.stdin.buffer.read(REQUEST_BYTES + 1))\n"
            require(self.code.count(signature) == 1, "controller serve hook changed")
            self.code = self.code.replace(signature, signature +
                b"    if response.get('op') == 'commit' and response.get('operation', {}).get('phase') == 'dispatching':\n"
                b"        sys.exit(91)\n")
            self.source.write_bytes(self.code)
            self.digest = sha(self.source)
            for name in (".hakuspace-settings.json", self.controller.OWNER_RECEIPT):
                path = self.provider / name
                record = json.loads(path.read_bytes())
                path.write_text(json.dumps({**record, "sha256": self.digest}))
            self.env["HAKUSPACE_S23_DIGEST"] = self.digest

    rows = []
    for channel, fixture_type in (("cli", QualificationFixture), ("hikai", NativeAgentFixture)):
        for index in range(args.repeats):
            with tempfile.TemporaryDirectory(prefix=f"s23-benchmark-{channel}-") as temp:
                with fixture_type(Path(temp), root=haku) as fixture:
                    fixture.activate()
                    for prompt, setting, target in CASES:
                        def run():
                            return tty_run(cli_env(fixture), prompt)[0] if channel == "cli" else native(fixture, prompt)

                        rows.append(verify(fixture, channel, prompt, setting, target, "persisted_verified", run, repetition=index))
                    if index != 0:
                        continue
                    prompt = "shell.sound.volume=100"
                    rows.append(verify(fixture, channel, prompt, VOLUME, 100, "authorized_noop", run))
                    prompt = "shell.sound.volume=37"
                    rows.append(verify(fixture, channel, prompt, VOLUME, 37, "cancelled",
                                       lambda: tty_run(cli_env(fixture), prompt, reply="decline")[0] if channel == "cli"
                                       else native(fixture, prompt, decision="cancel")))
                    for prompt in REJECTIONS:
                        rows.append(verify(fixture, channel, prompt, None, None, "rejected",
                                           lambda: cli_rejection(fixture, prompt) if channel == "cli"
                                           else native(fixture, prompt, decision="reject")))

    prompt = "shell.sound.volume=37"
    with tempfile.TemporaryDirectory(prefix="s23-benchmark-lost-cli-") as temp, CliLostResponseFixture(Path(temp), root=haku) as fixture:
        fixture.activate()
        rows.append(verify(fixture, "cli", prompt, VOLUME, 37, "persisted_verified",
                           lambda: tty_run(cli_env(fixture), prompt)[0], fault="lost_post_dispatch_provider_response"))
    with tempfile.TemporaryDirectory(prefix="s23-benchmark-lost-hikai-") as temp, NativeAgentFixture(Path(temp), root=haku) as fixture:
        fixture.activate()
        fixture.call("watch", "false")
        before = fixture.revision()

        def native_recovery():
            fixture.begin(prompt)
            client = fixture.native_state()["process"]
            fixture.approve()
            fixture.wait_for(lambda: fixture.revision() != before, "publication occurred")
            os.kill(client, signal.SIGKILL)
            fixture.wait_for(lambda: fixture.native_state()["recovering"], "read-only recovery process")
            fixture.call("reload")
            return fixture.finish()["result"]

        rows.append(verify(fixture, "hikai", prompt, VOLUME, 37, "persisted_verified", native_recovery,
                           fault="client_died_after_publication"))
    summaries = {}
    for channel in ("cli", "hikai"):
        selected = [row for row in rows if row["channel"] == channel and row["outcome"] == "persisted_verified" and not row["fault"]]
        values = {"machine": [row["machine_ms"] for row in selected]}
        for name in ("preview", "confirmation", "authorize", "confirmation_to_persistence", "confirmation_to_runtime"):
            values[name] = [row["timings_ms"][name] for row in selected]
        summaries[channel] = {"count": len(selected), "median_ms": {name: round(statistics.median(samples), 3)
                              for name, samples in values.items()},
                              "provider_subprocesses": sorted({row["provider_subprocesses"] for row in selected}),
                              "ipc_subprocesses": sorted({row["ipc_subprocesses"] for row in selected})}
    tensey_sources = ("tensey/cli.py", "tensey/hakuspace_intent.py", "tensey/hakuspace_mutation.py",
                      "tensey/hakuspace_settings.py", "tests/test_hakuspace_confirmed_cli.py",
                      "evals/benchmark/hakuspace_s23.py")
    shell = "src/home/.config/quickshell/hakuspace/"
    owner_sources = ("src/core/hikai/hikai_settings_ctl.py", "src/core/.hakuspace-settings.json",
                     "src/core/.hakuspace-settings-owner.json", shell + "services/AgentService.qml",
                     shell + "components/agent/AgentSurface.qml", shell + "ipc/SettingsMutationOwner.qml",
                     "tests/test_settings_owner.py", "tests/test_agent_settings_confirmation.py")
    manifest = {"benchmark": "V6-S2.3", "version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "automated_confirmation": True, "live_inference": False, "human_time_measured": False,
                "s22_reference_median_ms": S22_MEDIAN_MS, "rows": len(rows),
                "fixture_mode": "source", "summary": summaries,
                "tensey_source_sha256": {relative: sha(ROOT / relative) for relative in tensey_sources},
                "haku_source_sha256": {relative: sha(haku / relative) for relative in owner_sources}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "raw_results.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

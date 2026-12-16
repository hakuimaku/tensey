"""Exercise actual Chrome consumers and trusted confirmations in private Niri."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.benchmark.hakuspace_s33a import exact, percentiles, provider_env, provider_flags, sound_daemon_identity
from tensey.hakuspace_chrome import CHROME_IDS, CLOCK, DEVICES, TITLE, TRASH
from tensey.hakuspace_settings import TransportMetrics, select_controller
from tensey.hakuspace_v4 import domain_request

ROOT = Path(__file__).resolve().parents[2]
PHRASES = {
    CLOCK: ("the Hikai clock module", "đồng hồ trên thanh Hikai"),
    TITLE: ("the Hikai window title module", "hiển thị tiêu đề cửa sổ Hikai"),
    TRASH: ("the Hikai Dock trash icon", "biểu tượng thùng rác trên Dock Hikai"),
    DEVICES: ("devices in the Hikai Dock", "thiết bị trên Dock Hikai"),
}
VI_TRUE = {CLOCK: "Bật", TITLE: "Bật", TRASH: "Hiện", DEVICES: "Hiện"}
VI_FALSE = {CLOCK: "Tắt", TITLE: "Tắt", TRASH: "Ẩn", DEVICES: "Ẩn"}


def prompt_for(setting, value, language, natural):
    if not natural:
        return exact(setting, value, language)
    if language == "vi":
        return f"{(VI_TRUE if value else VI_FALSE)[setting]} {PHRASES[setting][1]}."
    return f"{'Show' if value else 'Hide'} {PHRASES[setting][0]}."


def sample(fixture, names):
    with patch.dict(os.environ, fixture.env, clear=True):
        controller, mode = select_controller(**provider_flags(fixture))
        assert mode == fixture.mode and controller == fixture.code
        metrics = TransportMetrics()
        reply = domain_request(controller, metrics, "get", domain="chrome", ids=list(names))
    return reply, metrics


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--hakuspace-root", type=Path, required=True)
    args.add_argument("--output", type=Path, required=True)
    args = args.parse_args()
    haku = args.hakuspace_root.resolve(strict=True)
    sys.path[:0] = [str(ROOT / "tests"), str(haku / "tests")]
    os.environ["TENSEY_TEST_ROOT"] = str(ROOT)
    from test_agent_settings_confirmation import NativeAgentFixture
    from test_hakuspace_confirmed_cli import tty_run
    from test_settings_chrome import ChromeFixture

    class NativeChrome(NativeAgentFixture, ChromeFixture):
        def prepare(self):
            super().prepare()
            self.env.update(provider_env(self))

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []

    def save(row):
        rows.append(row)
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()

    def settings(fixture, surface, kind, setting, target, language="en", outcome="persisted_verified", recover=False):
        prompt = prompt_for(setting, target, language, kind == "natural")
        original = json.loads(fixture.preferences.read_bytes())
        before = fixture.preferences.stat()
        _, section, key = setting.split(".")
        previous = original[section][key]
        apply = outcome != "cancelled"
        if surface == "tty":
            result, trace = tty_run(provider_env(fixture), prompt, reply="approve" if apply else "decline")
            assert setting in trace and "settled niri bar host" in trace.lower(), trace
        else:
            preview = fixture.begin(prompt)
            assert (preview["setting"], preview["current"], preview["target"], preview["unit"]) == (setting, previous, target, ""), preview
            assert preview["unrelated_draft"] and "visibility" in preview["dependency"]
            if apply:
                process = fixture.native_state()["process"]
                original_revision = fixture.revision()
                fixture.approve()
                if recover:
                    fixture.wait_for(lambda: fixture.revision() != original_revision, "Chrome publication")
                    os.kill(process, signal.SIGKILL)
                    fixture.wait_for(lambda: fixture.native_state()["recovering"], "read-only recovery")
                    fixture.wait_state(lambda state: not state["guard"], "owner guard released")
                    written = fixture.preferences.stat()
                    fixture.call("reload")
            else:
                fixture.wait_for(lambda: fixture.native_state()["focus"] == "agent-settings-cancel", "Cancel focused")
                fixture.key(28)
            result = fixture.finish()["result"]
            if recover:
                after = fixture.preferences.stat()
                assert (written.st_ino, written.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
        assert result["outcome"] == outcome and result.get("inference_requests") in ((None, 0) if recover else (0,)), result
        published = outcome in ("persisted_verified", "persisted_runtime_unverified")
        if published:
            assert previous is not target
            original[section][key] = target
        assert json.loads(fixture.preferences.read_bytes()) == original
        assert (fixture.preferences.stat().st_ino != before.st_ino) is published
        runtime_host = None
        independent = None
        if outcome == "persisted_verified":
            reply, metrics = sample(fixture, (setting,))
            row, = reply["settings"]
            assert row["effective"] == {"status": "verified", "reason": "configured_consumer", "value": target}, reply
            assert metrics.subprocesses == 1
            runtime_host = row["observed"]["consumer"][0]["host"]
            independent = {"request_bytes": metrics.request_bytes, "response_bytes": metrics.response_bytes,
                           "ipc_subprocesses": reply["runtime"]["ipc_calls"], "consumer": row["observed"]["consumer"]}
        assert not sound_daemon_identity(fixture)
        save({"kind": kind, "mode": fixture.mode, "surface": surface, "setting": setting, "language": language, "target": target,
              "previous": previous, "outcome": outcome, "host": runtime_host, "independent": independent, "prompt": prompt,
              "wrong_target": False, "unauthorized_publication": False, "unrelated_change": False, "false_runtime_verification": False,
              "false_mutation_success": False, **{name: result.get(name) for name in ("machine_ms", "inference_requests",
              "provider_subprocesses", "ipc_subprocesses", "provider_request_bytes", "provider_response_bytes", "timings_ms")}})

    with (args.output / "raw_results.jsonl").open("x") as stream:
        for mode in ("source", "copy", "symlink"):
            for surface, fixture_type in (("tty", ChromeFixture), ("native", NativeChrome)):
                with TemporaryDirectory(prefix="s33c1-matrix-") as area, fixture_type(Path(area), root=haku, mode=mode) as fixture:
                    fixture.activate()
                    fixture.draft("hover", not fixture.defaults()["sound"]["hover"])
                    for kind in ("exact", "natural"):
                        for language in ("en", "vi"):
                            for setting in CHROME_IDS:
                                for value in (False, True):
                                    settings(fixture, surface, kind, setting, value, language)
                    for setting in CHROME_IDS:
                        settings(fixture, surface, "no_op", setting, True, outcome="authorized_noop")
                        settings(fixture, surface, "cancel", setting, False, outcome="cancelled")
                    state = json.loads(fixture.call("state"))
                    assert state["active"]["hover"] != state["saved"]["hover"]
        for setting in CHROME_IDS:
            with TemporaryDirectory(prefix="s33c1-recovery-") as area, NativeChrome(Path(area), root=haku) as fixture:
                fixture.activate()
                fixture.draft("hover", not fixture.defaults()["sound"]["hover"])
                fixture.call("watch", "false")
                fixture.call("reloadDelay", "5000")
                settings(fixture, "native", "lost_response", setting, False, recover=True)
            with TemporaryDirectory(prefix="s33c1-unverified-") as area, ChromeFixture(Path(area), root=haku) as fixture:
                fixture.activate()
                fixture.call("watch", "false")
                fixture.call("reloadDelay", "5000")
                settings(fixture, "tty", "runtime_unverified", setting, False, outcome="persisted_runtime_unverified")

    summary = {"case_counts": dict(Counter(row["kind"] for row in rows)), "automated_confirmation": True,
               "human_reaction_in_machine_latency": False}
    for kind in ("exact", "natural"):
        selected = [row for row in rows if row["kind"] == kind]
        assert len(selected) == 96
        summary[kind] = {"passed": len(selected), "coverage": {key: dict(Counter(row[key] for row in selected))
                         for key in ("setting", "mode", "surface", "language", "host")},
                         "machine_ms": percentiles([row["machine_ms"] for row in selected]),
                         "timings_ms": {key: percentiles([row["timings_ms"][key] for row in selected])
                                        for key in ("runtime_sample", "confirmation_to_persistence", "confirmation_to_runtime")},
                         "counts": {key: sorted({row[key] for row in selected}) for key in ("provider_subprocesses", "ipc_subprocesses")},
                         "max_bytes": {key: max(row[key] for row in selected) for key in ("provider_request_bytes", "provider_response_bytes")}}
    summary["totals"] = {key: sum(row.get(key) or 0 for row in rows) for key in ("inference_requests", "wrong_target",
                          "unauthorized_publication", "unrelated_change", "false_runtime_verification", "false_mutation_success")}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

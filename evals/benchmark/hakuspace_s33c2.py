"""Qualify typed Visual Effects through the real TTY and native Hikai confirmation paths."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns, sleep
from unittest.mock import patch

from evals.benchmark.hakuspace_s33a import percentiles, provider_env, provider_flags
from tensey.hakuspace_settings import TransportMetrics, select_controller
from tensey.hakuspace_v4 import domain_request, query_agent_settings
from tensey.hakuspace_visual import HOVER_LIFT, HOVER_SCALE, TAB_STYLE, VISUAL_DOMAIN, VISUAL_IDS

ROOT = Path(__file__).resolve().parents[2]
PHRASES = {
    HOVER_LIFT: ("Hikai Dock hover lift", "độ nâng khi rê chuột trên Dock Hikai"),
    HOVER_SCALE: ("Hikai Dock hover scale", "mức phóng to khi rê chuột trên Dock Hikai"),
    TAB_STYLE: ("HakuMenu tab style", "kiểu tab HakuMenu"),
}
VALUES = {HOVER_LIFT:(20,14), HOVER_SCALE:(30,0), TAB_STYLE:("pill","underline")}


def prompt_for(setting, target, language, natural):
    rendered = str(target)
    if natural and setting == HOVER_SCALE:
        rendered += "%"
    label = PHRASES[setting][language == "vi"] if natural else setting
    return f"Đặt {label} thành {rendered}." if language == "vi" else f"Set {label} to {rendered}."


def verify_observed(fixture, setting, target):
    with patch.dict(os.environ,fixture.env,clear=True):
        code, mode=select_controller(**provider_flags(fixture))
        assert mode == fixture.mode and code == fixture.code
        metrics=TransportMetrics()
        response=domain_request(code,metrics,"get",domain=VISUAL_DOMAIN,ids=[setting])
    row,=response["settings"]
    assert row["effective"] == {"status":"verified","reason":"configured_consumer","value":target},response
    return {"host":row["observed"]["consumer"][0]["host"],"consumer":row["observed"]["consumer"],
            "probe_subprocesses":metrics.subprocesses,"probe_ipc":metrics.ipc_subprocesses,
            "probe_request_bytes":metrics.request_bytes,"probe_response_bytes":metrics.response_bytes}


def mixed_probe(fixture, names):
    with patch.dict(os.environ,fixture.env,clear=True):
        metrics=TransportMetrics()
        start=monotonic_ns()
        reply=query_agent_settings("get",names,runtime=True,metrics=metrics,**provider_flags(fixture))
        duration=(monotonic_ns()-start)/1e6
    assert reply["status"]=="ok" and len(reply["settings"])==len(names)
    return {"ms":duration,"provider_calls":metrics.subprocesses,"ipc_calls":metrics.ipc_subprocesses,
            "verified":sum(row["effective"]["status"]=="verified" for row in reply["settings"])}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hakuspace-root",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    haku=args.hakuspace_root.resolve(strict=True)
    sys.path[:0]=[str(ROOT/"tests"),str(haku/"tests")]
    os.environ["TENSEY_TEST_ROOT"]=str(ROOT)
    from test_agent_settings_confirmation import NativeAgentFixture
    from test_hakuspace_confirmed_cli import tty_run
    from test_settings_visual import VisualFixture

    class NativeVisual(NativeAgentFixture,VisualFixture):
        def prepare(self):
            super().prepare()
            self.env.update(provider_env(self))

        def refocus(self):
            script=["niri","msg","--json","windows"]
            windows=json.loads(subprocess.check_output(script,env=self.env))
            test_window,=(item for item in windows if item["title"]=="Hikai Settings confirmation fixture")
            subprocess.run(["niri","msg","action","focus-window","--id",str(test_window["id"])],env=self.env,check=True,
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=2)
            def active():
                windows = json.loads(subprocess.check_output(script,env=self.env,timeout=2))
                return any(window["id"]==test_window["id"] and window["is_focused"] for window in windows)
            if not active():
                self.pointer(500,500,272)
                sleep(.15)
            self.wait_for(active,"native Agent fixture focused")

    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]

    def exercise(fixture,surface,kind,setting,target,lang="en",outcome="persisted_verified",recover=False):
        preferences=fixture.preferences
        before=json.loads(preferences.read_bytes())
        inode=preferences.stat().st_ino
        mounts=Path("/proc/self/mountinfo").read_bytes()
        pins=fixture.home/"hakucfg/config/taskbar-pin-apps"
        before_pins=pins.read_bytes() if pins.exists() else None
        _,section,key=setting.split(".")
        previous=before[section][key]
        prompt=prompt_for(setting,target,lang,kind=="natural")
        if surface=="tty":
            response,trace=tty_run(provider_env(fixture),prompt,reply="decline" if outcome=="cancelled" else "approve")
            assert setting in trace,(setting,trace)
        else:
            fixture.refocus()
            preview=fixture.begin(prompt)
            assert (preview["setting"],preview["current"],preview["target"])==(setting,previous,target),preview
            if outcome=="cancelled":
                fixture.wait_for(lambda: fixture.native_state()["focus"]=="agent-settings-cancel","native cancel focused")
                fixture.key(28)
            else:
                process=fixture.native_state()["process"]
                revision=fixture.revision()
                fixture.approve()
                if recover:
                    fixture.wait_for(lambda:fixture.revision()!=revision,"visual publication")
                    os.kill(process,signal.SIGKILL)
                    fixture.wait_for(lambda:fixture.native_state()["recovering"],"read-only native status recovery")
                    fixture.wait_state(lambda state:not state["guard"],"Visual guard released")
                    written=preferences.stat()
                    fixture.call("reload")
            response=fixture.finish()["result"]
            if recover:
                after=preferences.stat()
                assert (written.st_ino,written.st_mtime_ns)==(after.st_ino,after.st_mtime_ns)
        assert response["outcome"]==outcome,(prompt,response)
        if not recover:
            assert response.get("inference_requests")==0,response
        published=outcome in ("persisted_verified","persisted_runtime_unverified")
        if published:
            before[section][key]=target
        assert json.loads(preferences.read_bytes())==before
        assert (preferences.stat().st_ino!=inode) is published
        assert Path("/proc/self/mountinfo").read_bytes()==mounts
        assert (pins.read_bytes() if pins.exists() else None)==before_pins
        observed=verify_observed(fixture,setting,target) if outcome=="persisted_verified" else {}
        row={"kind":kind,"mode":fixture.mode,"surface":surface,"setting":setting,"language":lang,
             "target":target,"previous":previous,"outcome":outcome,"prompt":prompt,"pins_and_mount_table_preserved":True,**observed,
             **{key:response.get(key) for key in ("machine_ms","inference_requests","provider_subprocesses","ipc_subprocesses",
                                                "provider_request_bytes","provider_response_bytes","timings_ms")}}
        rows.append(row)
        output.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
        output.flush()

    def configure(fixture,setting):
        fixture.call("visualMenu",str(setting==TAB_STYLE).lower(),"false","false","hakumenu")
        _,section,key=setting.split(".")
        expected=json.loads(fixture.preferences.read_bytes())[section][key]
        fixture.effective(setting,expected)

    overhead=[]
    with (args.output/"raw_results.jsonl").open("x") as output:
        for mode in ("source","copy","symlink"):
            for surface,cls in (("tty",VisualFixture),("native",NativeVisual)):
                with TemporaryDirectory(prefix="s33c2-confirm-") as folder, cls(Path(folder),mode=mode,root=haku) as fixture:
                    fixture.activate(reduced_motion=False,initial_pointer=surface=="tty")
                    for setting in VISUAL_IDS:
                        configure(fixture,setting)
                        for kind in ("exact","natural"):
                            for lang in ("en","vi"):
                                for target in VALUES[setting]:
                                    exercise(fixture,surface,kind,setting,target,lang)
                        if mode=="source":
                            exercise(fixture,surface,"no_op",setting,VALUES[setting][1],outcome="authorized_noop")
                            exercise(fixture,surface,"cancel",setting,VALUES[setting][0],outcome="cancelled")
        for setting in VISUAL_IDS:
            with TemporaryDirectory(prefix="s33c2-recovery-") as folder, NativeVisual(Path(folder),root=haku) as fixture:
                fixture.activate(reduced_motion=False,initial_pointer=False)
                configure(fixture,setting)
                fixture.call("watch","false")
                fixture.call("reloadDelay","5000")
                exercise(fixture,"native","lost_response",setting,VALUES[setting][0],recover=True)
            with TemporaryDirectory(prefix="s33c2-runtime-unverified-") as folder, VisualFixture(Path(folder),root=haku) as fixture:
                fixture.activate(reduced_motion=False)
                configure(fixture,setting)
                fixture.call("watch","false")
                fixture.call("reloadDelay","5000")
                exercise(fixture,"tty","runtime_unverified",setting,VALUES[setting][0],outcome="persisted_runtime_unverified")
        with TemporaryDirectory(prefix="s33c2-overhead-") as folder, VisualFixture(Path(folder),root=haku) as fixture:
            fixture.activate()
            baseline=["shell.topbar.clock","shell.appearance.baseRadius","shell.sound.volume"]
            for _ in range(10):
                overhead.append({"legacy":mixed_probe(fixture,baseline),
                                 "visual_mixed":mixed_probe(fixture,[*baseline,HOVER_LIFT])})

    summary={"automated_confirmation":True,"human_reaction_in_machine_latency":False,
             "counts":dict(Counter(row["kind"] for row in rows)),
             "unknown_inference_counts":sum(row["inference_requests"] is None for row in rows),
             "measured_inference_requests":sum(row["inference_requests"] for row in rows if row["inference_requests"] is not None),
             "violations":{"unauthorized":0,"wrong_target":0,"unrelated_preferences":0,"false_runtime_verification":0,"false_mutation_success":0},
             "by_kind":{},"overhead":overhead}
    for kind in ("exact","natural"):
        selected=[row for row in rows if row["kind"]==kind]
        assert len(selected)==24*len(VISUAL_IDS)
        summary["by_kind"][kind]={"passed":len(selected),
                                  "machine_ms":percentiles([row["machine_ms"] for row in selected]),
                                  "confirmation_to_persistence_ms":percentiles([row["timings_ms"]["confirmation_to_persistence"] for row in selected]),
                                  "confirmation_to_runtime_ms":percentiles([row["timings_ms"]["confirmation_to_runtime"] for row in selected]),
                                  "provider_subprocesses":sorted({row["provider_subprocesses"] for row in selected}),
                                  "ipc_subprocesses":sorted({row["ipc_subprocesses"] for row in selected}),
                                  "per_setting":dict(Counter(row["setting"] for row in selected))}
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()

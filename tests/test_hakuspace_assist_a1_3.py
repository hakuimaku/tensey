"""V6-A1.3 24-case EN/VI scripted-model qualification for grounded LLM Settings assistance."""

from __future__ import annotations

import json
import os
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.benchmark.hakuspace_p11 import aggregate_memory, verify_tool_backed_accuracy
from evals.benchmark.hakuspace_s1 import NoInference
from tensey.agent import AgentRunner, route_tools
from tensey.config import load_config
from tensey.deadline import AgentInterruption
from tensey.hardware import HardwareGuardError, HardwareStatus
from tensey.hakuspace_assist import extract_attested_catalog, needs_llm_settings_assist, select_catalog_excerpt
from tensey.hakuspace_settings import TransportMetrics, compact_settings, resolve_intent
from tensey.hakuspace_v4 import clear_capability_cache, query_agent_settings
from tensey.safety import ExecutionPhase, build_default_registry


SOURCE = Path("/home/hakuimaku/hakuspace")


def _healthy_hw() -> HardwareStatus:
    return HardwareStatus(
        cpu_temp_c=48.0,
        temp_source="x86_pkg_temp",
        avail_ram_mb=8192,
        total_ram_mb=16384,
        can_run_local=True,
        reason="Hardware within safe thermal and memory limits.",
        thermal_guard_active=True,
    )


def _hot_hw() -> HardwareStatus:
    return HardwareStatus(
        cpu_temp_c=89.0,
        temp_source="x86_pkg_temp",
        avail_ram_mb=8192,
        total_ram_mb=16384,
        can_run_local=False,
        reason="CPU temperature (89.0C) reached limit (82.0C).",
        thermal_guard_active=True,
    )


class ScriptedClient:
    """Deterministic llama-server stand-in returning queued structured JSON responses."""

    def __init__(self, responses: list[dict] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict] = []
        self.ensure_calls = 0

    def ensure_running(self) -> None:
        self.ensure_calls += 1

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        max_tokens: int | None = None,
        max_retries: int = 1,
        *,
        temperature: float = 0.1,
        check_context: bool = False,
    ) -> dict:
        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "schema": json_schema,
            "max_tokens": max_tokens,
            "max_retries": max_retries,
            "temperature": temperature,
            "check_context": check_context,
        })
        if not self.responses:
            raise AssertionError("Unexpected chat_json call with empty scripted queue.")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if "mode" in json_schema["properties"]:
            return wire_choice(response, json.loads(user_prompt)["catalog"])
        return response


def wire_choice(fixture, excerpt):
    """Map the stable A1.3 test IDs to the exact positions supplied on this request."""
    if not isinstance(fixture, dict) or fixture.keys() != {"action", "op", "ids", "view"}:
        return fixture
    positions = {line[2:].split(": ", 1)[0]: line[0] for line in excerpt.splitlines()}
    keys = [positions.get(key, "?") for key in fixture["ids"]] + ["-", "-"]
    mode = fixture["action"]
    if mode == "read":
        legal = {"get": ("current", "effective"), "describe": ("default", "description", "constraints")}
        mode = fixture["view"] if fixture["view"] in legal.get(fixture["op"], ()) else "invalid"
    return {"mode": mode, "first": keys[0], "second": keys[1]}


def _proposal(action: str, op=None, ids=(), view=None) -> dict:
    return {
        "action": action,
        "op": op,
        "ids": list(ids),
        "view": view,
    }


READ_CASES = (
    # Single-provider complex paraphrased reads (C01-C08: 4 EN + 4 VI)
    (
        "C01",
        "Does HakuSpace currently prevent the screen from sleeping while idle?",
        _proposal("read", "get", ["runtime.idle.keepAwake"], "current"),
        ("Keep screen awake", "false", "default, no preference file", "runtime unverified"),
        ("runtime.idle.keepAwake",),
        ("false", "default_derived"),
    ),
    (
        "C02",
        "Trên Hikai, đèn lọc ánh sáng ban đêm đang ở mức nhiệt bao nhiêu?",
        _proposal("read", "get", ["general.settings.nightLightTemperature"], "current"),
        ("Nhiệt độ màu", "4000 K", "mặc định", "runtime chưa xác minh"),
        ("general.settings.nightLightTemperature",),
        ("4000", "default_derived"),
    ),
    (
        "C03",
        "After hiding the background media player on Hikai, what is the default wait before unloading?",
        _proposal("read", "describe", ["wallpaper.playback.unloadDelaySec"], "default"),
        ("Unload delay", "Default 20 s"),
        ("wallpaper.playback.unloadDelaySec",),
        ('"default":20',),
    ),
    (
        "C04",
        "Trong cấu hình Hikai, thiết lập số nhân xử lý cho trợ lý cục bộ có ý nghĩa gì?",
        _proposal("read", "describe", ["agent.env.threads"], "description"),
        ("Số luồng CPU", "0", "lõi vật lý"),
        ("agent.env.threads",),
        ("agent.env.threads", "CPU"),
    ),
    (
        "C05",
        "In the running Hikai session, is the garbage bin icon shown on the bottom bar?",
        _proposal("read", "get", ["shell.dock.showTrash"], "effective"),
        ("Show Trash", "true", "default, no preference file", "runtime unverified"),
        ("shell.dock.showTrash",),
        ("shell.dock.showTrash", "unverified"),
    ),
    (
        "C06",
        "Thực tế ở phiên Hikai đang chạy, sóng âm thanh có tự chuyển chỗ hay không?",
        _proposal("read", "get", ["runtime.cava.dynamicPosition"], "effective"),
        ("Vị trí động của Cava", "false", "mặc định", "runtime chưa xác minh", "điều kiện phụ thuộc chưa thỏa"),
        ("runtime.cava.dynamicPosition",),
        ("runtime.cava.dynamicPosition", "unverified"),
    ),
    (
        "C07",
        "What minimum and maximum limits govern lettering scale in HakuSpace?",
        _proposal("read", "describe", ["theme.font.size"], "constraints"),
        ("Font size", "≥1 px", "any integer in range"),
        ("theme.font.size",),
        ('"minimum":1',),
    ),
    (
        "C08",
        "Trên Hikai, tính năng giải mã video bằng GPU khi phát nền có đang mở không?",
        _proposal("read", "get", ["wallpaper.playback.hardwareDecode"], "current"),
        ("Giải mã hình nền", "\"auto\"", "mặc định", "runtime chưa xác minh"),
        ("wallpaper.playback.hardwareDecode",),
        ("wallpaper.playback.hardwareDecode", '"auto"'),
    ),
    # Mixed-provider complex paraphrased reads (C09-C12: 2 EN + 2 VI)
    (
        "C09",
        "On HakuSpace, check my welcome popup option and whether background playback loops automatically.",
        _proposal("read", "get", ["general.settings.welcomeMsg", "wallpaper.playback.loop"], "current"),
        ("Welcome message — enabled (true)", "Loop video wallpaper — enabled (true)"),
        ("general.settings.welcomeMsg", "wallpaper.playback.loop"),
        ("general.settings.welcomeMsg", "wallpaper.playback.loop"),
    ),
    (
        "C10",
        "On Hikai, inspect the UI corner rounding default and what TCP port the local assistant binds.",
        _proposal("read", "describe", ["shell.appearance.baseRadius", "agent.env.port"], "default"),
        ("Shell radius — Default 12 px", "Inference server port — Default 8089"),
        ("shell.appearance.baseRadius", "agent.env.port"),
        ("8089",),
    ),
    (
        "C11",
        "Trên HakuSpace, kiểm tra mức màu nhấn và việc giữ sáng màn hình hiện tại.",
        _proposal("read", "get", ["general.settings.accentColorBasedOnWallpaper", "runtime.idle.keepAwake"], "current"),
        ("màu nhấn từ hình nền — bật (true)", "Giữ màn hình sáng", "tắt (false)"),
        ("general.settings.accentColorBasedOnWallpaper", "runtime.idle.keepAwake"),
        ("accentColorBasedOnWallpaper", "keepAwake"),
    ),
    (
        "C12",
        "Trong cài đặt Hikai, xem tiếng khi di chuyển chuột lên nút và ngưỡng nhiệt trợ lý.",
        _proposal("read", "get", ["shell.sound.hover", "agent.env.maxTempC"], "current"),
        ("Âm thanh khi rê chuột — bật (true)", "Ngưỡng nhiệt độ tối đa — 82 °C"),
        ("shell.sound.hover", "agent.env.maxTempC"),
        ("shell.sound.hover", "agent.env.maxTempC"),
    ),
)

CLARIFY_CASES = (
    (
        "C13",
        "Which rounded option on Hikai controls sizing?",
        _proposal("clarify", None, ["shell.appearance.baseRadius", "shell.roundedScreen.radius"]),
        ("shell.appearance.baseRadius", "shell.roundedScreen.radius"),
        (),
    ),
    (
        "C14",
        "Tùy chọn bo góc nào của Hikai cho biết độ cong hiện tại?",
        _proposal("clarify", None, ["shell.appearance.baseRadius", "shell.roundedScreen.radius"]),
        ("shell.appearance.baseRadius", "shell.roundedScreen.radius"),
        (),
    ),
    (
        "C15",
        "Which animation timing option applies in HakuSpace?",
        _proposal("clarify", None, ["shell.chrome.actionLayerAnimation", "shell.fake.blurMs"]),
        ("shell.chrome.actionLayerAnimation",),
        ("shell.fake.blurMs",),
    ),
)

BLOCKED_PROPOSAL_CASES = (
    # C16: hallucinated setting ID
    ("C16", "On HakuSpace, check if idle screen blur is turned on.",
     _proposal("read", "get", ["shell.idle.blurEnabled"], "current"), "outside", "shell.idle.blurEnabled"),
    # C17: deferred S3.1 catalog ID (must stay outside attested catalog)
    ("C17", "In Hikai settings, check the night light folder option?",
     _proposal("read", "get", ["general.settings.wallDir"], "current"), "outside", "general.settings.wallDir"),
    # C18: VI mixed valid + deferred wallpaper.browser.showMetadata
    ("C18", "Trong cài đặt Hikai, xem việc lặp media nền và chú thích.",
     _proposal("read", "get", ["wallpaper.playback.loop", "wallpaper.browser.showMetadata"], "current"),
     "ngoài phạm vi", "showMetadata"),
    # C19: invalid mutating op proposed by model
    ("C19", "Does HakuSpace automatically free hidden playback memory?",
     _proposal("read", "set", ["wallpaper.playback.unloadWhenHidden"], "current"),
     "outside", "unloadWhenHidden"),
    # C20: empty IDs for op="get"
    ("C20", "Cấu hình Hikai có tự động ngăn màn hình ngủ khi rảnh hay không?",
     _proposal("read", "get", [], "current"), "ngoài phạm vi", "keepAwake"),
    # C21: model marks unsupported
    ("C21", "On HakuSpace, is there an adaptive refresh rate runtime option?",
     _proposal("unsupported", None, [], None), "outside", None),
)


class GroundedAssistA13Tests(unittest.TestCase):
    def setUp(self):
        clear_capability_cache()

    def test_24_case_bilingual_scripted_qualification(self):
        total = len(READ_CASES) + len(CLARIFY_CASES) + len(BLOCKED_PROPOSAL_CASES) + 3
        self.assertEqual(total, 24)
        with TemporaryDirectory(prefix="tensey-a13-eval-") as area:
            home = Path(area)
            config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                             hakuspace_source=str(SOURCE), hakuspace_settings_llm_assist=True)
            registry = build_default_registry(config)
            read_only_tools = registry.list_tools(ExecutionPhase.READ_ONLY)

            with (
                patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}),
                patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            ):
                # C01-C12: complex EN/VI single & mixed-provider reads grounded in fresh tool output
                for cid, prompt, proposal, exp_answer, exp_ids, exp_obs in READ_CASES:
                    with self.subTest(cid=cid):
                        intent = resolve_intent(prompt)
                        self.assertTrue(needs_llm_settings_assist(prompt, intent))
                        self.assertEqual(route_tools(prompt, read_only_tools), ["hakuspace_settings"])
                        responses = [proposal]
                        if len(exp_ids) > 1:
                            responses.append({"first": "A", "detail": "none"})
                        client = ScriptedClient(responses)
                        res = AgentRunner(config, registry, client).run(prompt)
                        self.assertEqual(res.routed_tools, ["hakuspace_settings"])
                        self.assertEqual(res.steps_taken, len(responses))
                        self.assertEqual(client.ensure_calls, 1)
                        self.assertEqual(len(client.calls), len(responses))
                        self.assertEqual([c.tool for c in res.tool_calls], ["hakuspace_settings"])
                        self.assertEqual(res.tool_calls[0].output["status"], "ok")
                        self.assertEqual(tuple(row["id"] for row in res.tool_calls[0].output["settings"]), exp_ids)
                        for snippet in exp_answer:
                            self.assertIn(snippet, res.answer)
                        args = {"op": proposal["op"], "ids": list(exp_ids)}
                        if proposal["view"] == "effective":
                            args["runtime"] = True
                        self.assertEqual(res.tool_calls[0].arguments, args)
                        excerpt = json.loads(client.calls[0]["user_prompt"])["catalog"]
                        visible = [line[2:].split(": ", 1)[0] for line in excerpt.splitlines()]
                        fields = client.calls[0]["schema"]["properties"]
                        self.assertEqual(set(exp_ids), set(visible))
                        for field, sid in zip(("first", "second"), exp_ids):
                            code = excerpt.splitlines()[visible.index(sid)][0]
                            self.assertEqual(fields[field]["enum"], [code, "-"])
                        self.assertEqual(fields["mode"]["enum"], [proposal["view"], "clarify", "unsupported"])
                        observation = compact_settings(res.tool_calls[0].output, 1400)
                        if len(responses) > 1:
                            self.assertEqual(json.loads(client.calls[1]["user_prompt"])["observations"],
                                             json.loads(observation))
                        for snippet in exp_obs:
                            self.assertIn(snippet, observation)
                        for call in client.calls:
                            self.assertTrue(call["check_context"])
                            self.assertEqual(call["max_retries"], 0)
                            self.assertNotIn("answer", call["schema"]["properties"])

                # C13-C15: ambiguous requests -> clarify without executing read tools or leaking fake IDs
                for cid, prompt, proposal, must_contain, must_exclude in CLARIFY_CASES:
                    with self.subTest(cid=cid):
                        self.assertEqual(route_tools(prompt, read_only_tools), ["hakuspace_settings"])
                        client = ScriptedClient([proposal])
                        res = AgentRunner(config, registry, client).run(prompt)
                        self.assertEqual(res.steps_taken, 1)
                        self.assertEqual(len(client.calls), 1)
                        self.assertEqual(res.tool_calls, [])
                        for item in must_contain:
                            self.assertIn(item, res.answer)
                        for item in must_exclude:
                            self.assertNotIn(item, res.answer)

                # C16-C21: hallucinated, deferred, mutating, malformed & unsupported proposals blocked pre-tool
                for cid, prompt, proposal, exp_substr, forbidden in BLOCKED_PROPOSAL_CASES:
                    with self.subTest(cid=cid):
                        self.assertEqual(route_tools(prompt, read_only_tools), ["hakuspace_settings"])
                        client = ScriptedClient([proposal])
                        res = AgentRunner(config, registry, client).run(prompt)
                        expected = int(cid == "C20")
                        self.assertEqual(res.steps_taken, expected)
                        self.assertEqual(len(client.calls), expected)
                        self.assertEqual(client.ensure_calls, expected)
                        self.assertEqual(res.tool_calls, [])
                        self.assertIn(exp_substr, res.answer)
                        if forbidden is not None:
                            self.assertNotIn(forbidden, res.answer)

                # C22: mutation guard blocks before any LLM call (both via resolve_intent and assist trigger)
                with self.subTest(cid="C22"):
                    mut_prompt = "Trong cài đặt Hikai, hãy thay đổi cấu hình giữ sáng màn hình"
                    client = ScriptedClient()
                    res = AgentRunner(config, registry, client).run(mut_prompt)
                    self.assertEqual(res.steps_taken, 0)
                    self.assertEqual(res.tool_calls, [])
                    self.assertEqual(client.calls, [])
                    self.assertIn("chỉ cho phép đọc", res.answer)
                    paraphrased_mut = "Please disable HakuSpace idle screen keep awake"
                    self.assertFalse(needs_llm_settings_assist(paraphrased_mut, resolve_intent(paraphrased_mut)))

                # C23: trust/tamper error fails closed cleanly before any LLM call
                with self.subTest(cid="C23"):
                    tampered_repo = Path(area) / "tampered-repo"
                    shutil.copytree(SOURCE / "src/core", tampered_repo / "src/core",
                                    ignore=shutil.ignore_patterns("__pycache__"))
                    ctl_path = tampered_repo / "src/core/hikai/hikai_runtime_state_ctl.py"
                    ctl_path.write_bytes(ctl_path.read_bytes() + b"\n# tamper\n")
                    tampered_cfg = replace(config, hakuspace_source=str(tampered_repo))
                    tampered_reg = build_default_registry(tampered_cfg)
                    client = ScriptedClient()
                    res = AgentRunner(tampered_cfg, tampered_reg, client).run(
                        "Does HakuSpace keep the screen awake while idle?"
                    )
                    self.assertEqual(res.steps_taken, 0)
                    self.assertEqual(res.tool_calls, [])
                    self.assertEqual(client.calls, [])
                    self.assertEqual(client.ensure_calls, 0)
                    self.assertIn("controller_digest_mismatch", res.answer)

                # C24: hardware guard, deadline interruption, and max_steps=1 budget cap reuse
                with self.subTest(cid="C24"):
                    hot_client = ScriptedClient()
                    with patch("tensey.agent.check_hardware", return_value=_hot_hw()):
                        with self.assertRaises(HardwareGuardError):
                            AgentRunner(config, registry, hot_client).run(READ_CASES[0][1])
                    self.assertEqual(hot_client.calls, [])

                    dl_client = ScriptedClient()
                    ticks = iter((0.0, 2.0, 2.0, 2.0))
                    with self.assertRaises(AgentInterruption):
                        AgentRunner(config, registry, dl_client).run(
                            READ_CASES[0][1], agent_deadline=1.0, clock=lambda: next(ticks, 2.0),
                        )
                    self.assertEqual(dl_client.calls, [])

                    # max_steps=1 executes step 1 read tool but stops cleanly before step 2 LLM synthesis
                    budget_client = ScriptedClient([READ_CASES[10][2]])
                    budget_res = AgentRunner(config, registry, budget_client).run(READ_CASES[10][1], max_steps=1)
                    self.assertEqual(budget_res.steps_taken, 1)
                    self.assertEqual(len(budget_client.calls), 1)
                    self.assertEqual(len(budget_res.tool_calls), 1)
                    self.assertIn("runtime.idle.keepAwake", budget_res.answer)
                    self.assertIn("false", budget_res.answer)
                    self.assertIn("true", budget_res.answer)

            self.assertEqual(sorted(p.name for p in home.iterdir()), ["tampered-repo"])

    def test_fresh_read_reflects_disk_change_with_warm_cache_and_zero_writes(self):
        with TemporaryDirectory(prefix="tensey-a13-fresh-") as area:
            home = Path(area)
            config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                             hakuspace_source=str(SOURCE), hakuspace_settings_llm_assist=True)
            registry = build_default_registry(config)
            prompt = "Does HakuSpace currently prevent the screen from sleeping while idle?"
            proposal = _proposal("read", "get", ["runtime.idle.keepAwake"], "current")

            with (
                patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}),
                patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            ):
                first_client = ScriptedClient([proposal])
                first = AgentRunner(config, registry, first_client).run(prompt)
                self.assertEqual(first.tool_calls[0].output["settings"][0]["preference"]["value"], False)
                self.assertEqual(list(home.iterdir()), [])

                state_file = home / ".local/state/hakuspace/state/[system].idle-inhibit.enabled"
                state_file.parent.mkdir(parents=True, exist_ok=True)
                state_file.write_text("1\n", encoding="utf-8")

                second_client = ScriptedClient([proposal])
                second = AgentRunner(config, registry, second_client).run(prompt)
                self.assertEqual(second.tool_calls[0].output["settings"][0]["preference"]["value"], True)
                self.assertEqual(second.tool_calls[0].output["settings"][0]["preference"]["source"], "persisted")
                self.assertIn("false", first.answer)
                self.assertIn("true", second.answer)
                self.assertIn("runtime unverified", second.answer)
                self.assertEqual((len(first_client.calls), len(second_client.calls)), (1, 1))
                self.assertEqual(json.loads(state_file.read_text(encoding="utf-8").strip()), 1)

    def test_unseen_bilingual_paraphrase_ranking_and_warm_metadata_cache(self):
        clear_capability_cache()
        cold_metrics = TransportMetrics()
        catalog = query_agent_settings(
            "capabilities", complete=True, include_metadata=True, source_root=SOURCE, metrics=cold_metrics,
        )
        self.assertEqual(catalog["status"], "ok")
        self.assertGreater(cold_metrics.subprocesses, 0)
        warm_metrics = TransportMetrics()
        warm_catalog = query_agent_settings(
            "capabilities", complete=True, include_metadata=True, source_root=SOURCE, metrics=warm_metrics,
        )
        self.assertEqual(warm_catalog["ids"], catalog["ids"])
        self.assertEqual(warm_metrics.subprocesses, 0)

        _, entries = extract_attested_catalog(catalog)
        unseen_paraphrases = (
            ("After hiding the video backdrop, how many seconds before unloading finishes?", "wallpaper.playback.unloadDelaySec"),
            ("Trên HakuSpace, thanh dock dưới màn hình có chừa mục ổ đĩa gắn ngoài không?", "shell.dock.showDevices"),
            ("In Hikai, does the waveform analyzer stay anchored or move dynamically?", "runtime.cava.dynamicPosition"),
            ("Ngưỡng trống RAM tối thiểu để chạy trợ lý AI trên Hikai là bao nhiêu?", "agent.env.minAvailRamMb"),
            ("Khi bấm nút công tắc giao diện trên Hikai có tiếng kêu không?", "shell.sound.controls"),
            ("What minimum pixel letter height can HakuSpace render across the UI?", "theme.font.size"),
            ("Khoảng thời gian bao lâu thì hệ thống đổi ảnh nền một lần?", "general.settings.wallInterval"),
        )
        for prompt, expected_id in unseen_paraphrases:
            with self.subTest(prompt=prompt, expected_id=expected_id):
                excerpt = select_catalog_excerpt(prompt, entries, 2048)
                top3 = [line[2:].split(": ", 1)[0] for line in excerpt.splitlines()[:3]]
                self.assertIn(expected_id, top3)

    def test_p11_memory_aggregation_and_actual_value_scoring(self):
        peak_bytes, peak_rss = aggregate_memory([
            {"status": "completed", "memory": None},
            {"status": "completed", "memory": {"memory.peak": 1171742720, "rss_kib": {"VmHWM": 1958040}}},
            {"status": "stopped", "memory": {"memory.peak": 1184317440, "rss_kib": {"VmHWM": 1970244}}},
        ])
        self.assertEqual(peak_bytes, 1184317440)
        self.assertEqual(peak_rss, 1970244)

        persisted_true = [{
            "id": "runtime.idle.keepAwake", "type": "boolean",
            "preference": {"source": "persisted", "value": True},
        }]
        self.assertTrue(verify_tool_backed_accuracy(
            "runtime.idle.keepAwake is true (persisted); effective runtime is unverified.", persisted_true, "get",
        ))
        self.assertFalse(verify_tool_backed_accuracy(
            "runtime.idle.keepAwake is false (persisted); runtime is unverified.", persisted_true, "get",
        ))
        self.assertFalse(verify_tool_backed_accuracy(
            "runtime.idle.keepAwake is true (default_derived); runtime is unverified.", persisted_true, "get",
        ))

        int_default = [{"id": "general.settings.nightLightTemperature", "type": "integer",
                        "preference": {"source": "default_derived", "value": 4000}}]
        self.assertTrue(verify_tool_backed_accuracy(
            "Nhiệt độ là 4000 K (chưa xác minh runtime).", int_default, "get",
        ))
        self.assertFalse(verify_tool_backed_accuracy(
            "Nhiệt độ là 40000 K (chưa xác minh runtime).", int_default, "get",
        ))
        self.assertFalse(verify_tool_backed_accuracy(
            "Nhiệt độ là 4000 K (đã lưu, chưa xác minh runtime).", int_default, "get",
        ))

    def test_llm_assist_disabled_by_default_returns_deterministic_without_inference(self):
        default_cfg = load_config(model="fast", level="low", env_file=Path("/nonexistent"))
        self.assertFalse(default_cfg.hakuspace_settings_llm_assist)
        with patch.dict(os.environ, {"TENSEY_EXPERIMENTAL_HAKUSPACE_SETTINGS_ASSIST": "1"}):
            opt_in_cfg = load_config(model="fast", level="low", env_file=Path("/nonexistent"))
            self.assertTrue(opt_in_cfg.hakuspace_settings_llm_assist)

        with TemporaryDirectory(prefix="tensey-p12-default-off-") as area:
            home = Path(area)
            config = replace(default_cfg, hakuspace_source=str(SOURCE))
            registry = build_default_registry(config)
            runner = AgentRunner(config, registry, NoInference())
            cases = (
                ("Does HakuSpace currently prevent the screen from sleeping while idle?", "Specify"),
                ("Trong cấu hình Hikai, thiết lập số nhân xử lý cho trợ lý cục bộ có ý nghĩa gì?", "ngoài phạm vi"),
                ("On HakuSpace, check my welcome popup option and whether background playback loops automatically.", "Specify"),
                ("Tùy chọn bo góc nào của Hikai cho biết độ cong hiện tại?", "ngoài phạm vi"),
            )
            with (
                patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}),
                patch.object(AgentRunner, "_require_safe_hardware", side_effect=AssertionError("unexpected hardware check")),
            ):
                for prompt, expected_substr in cases:
                    with self.subTest(prompt=prompt):
                        res = runner.run(prompt)
                        self.assertEqual(res.routed_tools, ["hakuspace_settings"])
                        self.assertEqual(res.steps_taken, 0)
                        self.assertEqual(res.tool_calls, [])
                        self.assertIn(expected_substr, res.answer)
            self.assertEqual(list(home.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

"""Holdout checks for the V7 fallback, including independently scored intent and units."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.benchmark.hakuspace_s1 import NoInference
from tensey.agent import AgentRunner, route_tools
from tensey.agent_input import process_input
from tensey.config import load_config
from tensey.hakuspace_natural import propose_route
from tensey.hakuspace_settings import resolve_intent
from tensey.safety import ExecutionPhase, build_default_registry


def proposal(prompt):
    request = process_input(prompt)
    return propose_route(request, resolve_intent(request))


class NaturalIntentTests(unittest.TestCase):
    def test_semantic_intents_and_parameters(self):
        cases = (
            ("Explain eye comfort", "EXPLAIN", None, None),
            ("Chế độ lọc ánh sáng xanh là gì?", "EXPLAIN", None, None),
            ("How can I adjust nightlight to 4100 K?", "HOW_TO", 4100, "K"),
            ("Hướng dẫn tắt ánh sáng đêm", "HOW_TO", None, None),
            ("Is night light active?", "STATUS", None, None),
            ("Trạng thái nightlight", "STATUS", None, None),
            ("Check nightlight warmth", "GET", None, None),
            ("nhiet do loc anh sang xanh hien tai", "GET", None, None),
            ("Turn on eye comfort", "ENABLE", None, None),
            ("Bật ánh sáng đêm", "ENABLE", None, None),
            ("Turn off nightlight", "DISABLE", None, None),
            ("tat nightlight", "DISABLE", None, None),
            ("Adjust night light to 3800 kelvin", "SET", 3800, "kelvin"),
            ("đặt ánh sáng đêm thành 4200K", "SET", 4200, "K"),
            ("Night Light is broken", "TROUBLESHOOT", None, None),
            ("Ánh sáng đêm không hoạt động", "TROUBLESHOOT", None, None),
            ("Tìm script Hikai chụp màn hình", "LOOKUP", None, None),
            ("Which Hikai script handles screen capture?", "LOOKUP", None, None),
        )
        for raw, intent, value, unit in cases:
            with self.subTest(prompt=raw):
                result = proposal(raw)
                self.assertIsNotNone(result)
                self.assertEqual((result.intent, result.value, result.unit), (intent, value, unit))

    def test_question_views_and_writes_are_separate(self):
        for query in ("Is night light on?", "nightlight có bật không"):
            self.assertEqual(proposal(query).intent, "STATUS")
        for query, view in (
            ("nightlight temperature default?", "default"),
            ("nightlight nhiệt độ tối đa?", "constraints"),
            ("What is the maximum temperature for night light?", "constraints"),
            ("nightlight nhiet do toi thieu", "constraints"),
        ):
            request = process_input(query)
            intent = proposal(query).read_intent(request.vietnamese)
            self.assertEqual((intent.op, intent.view), ("describe", view))
        write = proposal("Set Hikai night light to 3500K")
        self.assertEqual((write.intent, write.value, write.unit), ("SET", 3500, "K"))
        with self.assertRaises(ValueError):
            write.read_intent(False)
        self.assertEqual(proposal("How do I set HakuSpace night light temperature?").intent, "HOW_TO")

    def test_passive_set_is_scoped_to_the_whole_question(self):
        query = "Is my HakuSpace video wallpaper set to repeat?"
        for raw in (query, "Is the wallpaper currently set to loop in Hikai?"):
            route = proposal(raw)
            self.assertEqual((route.intent, route.setting), ("GET", "wallpaper.playback.loop"))
        for raw in (query + " Set volume to 20", query + " && set port to 2",
                    query.replace("?", " and turn off the dock?"), query + "\nplease reset settings",
                    "Set my HakuSpace video wallpaper to loop", "Hikai set wallpaper loop = true"):
            with self.subTest(raw=raw):
                self.assertEqual(resolve_intent(raw).status, "read_only")
                self.assertIsNone(proposal(raw))

    def test_vietnamese_have_and_size_remain_distinct(self):
        for raw in ("Hikai có chữ Việt không?", "Hikai có icon trên dock không?"):
            self.assertIsNone(proposal(raw))
            settings = resolve_intent(raw)
            self.assertFalse(settings and settings.ids)
        self.assertEqual(proposal("Cỡ chữ hiện tại của Hikai?").setting, "theme.font.size")
        self.assertEqual(proposal("Hikai cỡ icon dock bao nhiêu?").setting, "shell.dock.iconSize")

    def test_exact_v6_and_unrelated_routes(self):
        for raw in ("general.settings.nightLightTemperature", "What is nightlight_toggle.sh?",
                    "Check HakuSpace night light temperature", "Is `nightlight --on` safe?",
                    "Scan /tmp/nightlight", "man nightlight", "Write a poem about a night light.",
                    "Show the CPU temperature, not nightlight", "HakuSpace night flight",
                    "nightlight " + "x" * 2048, "Hikai font family and wallpaper filter"):
            self.assertIsNone(proposal(raw), raw)
        tools = build_default_registry().list_tools(ExecutionPhase.READ_ONLY)
        self.assertIn("evaluate_command_risk", route_tools("Is `nightlight --on` safe?", tools))
        self.assertEqual(route_tools("man nightlight", tools), ["man_lookup"])
        self.assertEqual(route_tools("Scan /tmp/nightlight", tools), ["scan"])
        self.assertEqual(route_tools("bật ánh sáng đêm", tools), ["hakuspace_settings"])
        self.assertEqual(route_tools("bật ánh sáng đêm", [], max_tools=0), [])

    def test_ambiguous_or_fuzzy_state_and_mutation_cannot_dispatch(self):
        cfg = load_config("fast", "low", env_file=Path("/nonexistent"))
        registry = build_default_registry(cfg)
        runner = AgentRunner(cfg, registry, NoInference())
        with patch.object(registry, "execute", side_effect=AssertionError("invalid read or mutation")):
            for query in ("Is Hikai agnet port enabled?", "Is nightligth enabled?", "enable nightligth",
                          "nightlight và screenshot", "Hikai night light and screenshot"):
                with self.subTest(query=query):
                    self.assertEqual(proposal(query).intent, "CLARIFY")
                    result = runner.run(query, phase=ExecutionPhase.CONFIRM_REQUIRED)
                    self.assertEqual(result.tool_calls, [])
                    self.assertNotIn("Night Light", result.answer)
            for query in ("bật ánh sáng đêm", "Set nightlight to 3800K", "tat nightlight"):
                result = runner.run(query, phase=ExecutionPhase.CONFIRM_REQUIRED)
                self.assertEqual(result.tool_calls, [])
                self.assertTrue("read-only" in result.answer or "chỉ cho phép đọc" in result.answer)

    def test_missing_provider_and_wrong_setting_response_fail_closed(self):
        with TemporaryDirectory() as tmp:
            env = {"HOME": tmp, "PATH": os.defpath, "TENSEY_HAKUSPACE_SOURCE": tmp}
            with patch.dict(os.environ, env, clear=True):
                cfg = load_config("fast", "low")
                registry = build_default_registry(cfg)
                runner = AgentRunner(cfg, registry, NoInference())
                result = runner.run("How can I turn on nightligth?")
                self.assertIn("unverified", result.answer)
                self.assertNotIn("--on", result.answer)
                wrong = {"status": "ok", "settings": [{"id": "agent.env.port"}]}
                with patch.object(registry, "execute", return_value=wrong):
                    result = runner.run("Check HakuSpace night ligth temperature")
                    self.assertIn("unverified", result.answer)
                    self.assertEqual(len(result.tool_calls), 1)
                    self.assertIsNotNone(result.tool_calls[0].error)

    @unittest.skipUnless(os.getenv("HAKUSPACE_TEST_ROOT"), "Needs a paired HakuSpace source checkout")
    def test_catalog_fallback_guide_and_fuzzy_evidence(self):
        with TemporaryDirectory() as tmp:
            env = {"HOME": tmp, "PATH": os.defpath, "TENSEY_HAKUSPACE_SOURCE": os.environ["HAKUSPACE_TEST_ROOT"]}
            with patch.dict(os.environ, env, clear=True):
                cfg = load_config("fast", "low")
                registry = build_default_registry(cfg)
                runner = AgentRunner(cfg, registry, NoInference())
                with patch.object(runner, "_settings_catalog", wraps=runner._settings_catalog) as catalog:
                    for query in ("Show Hikai setting Inference server port", "Show Hikai setting Inference server prot"):
                        result = runner.run(query)
                        self.assertEqual(result.tool_calls[0].arguments, {"op": "get", "ids": ["agent.env.port"]})
                        self.assertIn("8089", result.answer)
                    self.assertEqual(catalog.call_count, 2)
                    result = runner.run("Check HakuSpace night ligth temperature")
                    self.assertIn("4000 K", result.answer)
                    for query in ("nightlight temperature default?", "nightlight nhiệt độ tối đa?",
                                  "What is the maximum temperature for night light?"):
                        result = runner.run(query)
                        self.assertEqual(result.tool_calls[0].arguments["op"], "describe")
                        self.assertNotIn("preference", result.tool_calls[0].output["settings"][0])
                    result = runner.run("Which Hikai setting governs how dim my desktop gets?")
                    self.assertEqual(result.tool_calls, [])
                    self.assertIn("outside", result.answer)
                    prompt = "  chinh nl trong hs ntn  "
                    result = runner.run(prompt)
                    self.assertEqual(result.prompt, prompt)
                    self.assertEqual(result.tool_calls[0].arguments, {"topic": "nightlight_toggle.sh"})
                    self.assertIn("nhiệt độ", result.answer)
                    self.assertEqual(catalog.call_count, 2)
                    self.assertEqual(list(Path(tmp).iterdir()), [])

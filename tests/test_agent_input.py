"""Natural-language matching must never replace executable input."""

import os
import unicodedata
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from evals.benchmark.hakuspace_s1 import NoInference
from tensey.agent import AgentRunner, route_tools
from tensey.agent_input import MAX_INPUT_SAMPLE, process_input
from tensey.config import load_config
from tensey.hakuspace_intent import classify_mutation
from tensey.hakuspace_settings import resolve_intent
from tensey.safety import ExecutionPhase, build_default_registry


class AgentInputTests(unittest.TestCase):
    def test_matching_is_bounded_and_preserves_original(self):
        raw = unicodedata.normalize("NFD", "  CHỈNH… NL\ttrong   HS ntn?! ")
        request = process_input(raw)
        self.assertEqual(request.raw, raw)
        self.assertEqual(request.matching, "chinh night light trong hakuspace nhu the nao")
        self.assertTrue(request.vietnamese)
        oversized = "HS nightlight temperature " + " " * MAX_INPUT_SAMPLE + "đặt 3500 K"
        self.assertFalse(process_input(oversized).vietnamese)
        self.assertEqual(resolve_intent(oversized).status, "query_too_large")
        self.assertIsNone(classify_mutation(oversized))

    def test_language_evidence_and_fallback(self):
        for prompt in ("Chào bạn", "chinh nl trong hs ntn", "nhiet do nightlight bao nhieu",
                       "Xem Hikai font size", "bro dang lm j", "nightlight dang bat ko", "cach cai chrome",
                       "Cho xem Hikai agent port hiện tại"):
            with self.subTest(prompt=prompt):
                self.assertTrue(process_input(prompt).vietnamese)
        for prompt in ("", "HS nl temp?", "what does bat do?", "shell.sound.volume", "¿Cómo estás?",
                       "Quel est le réglage de shell.sound.volume ?", "Read /tmp/đặt/cài", "Explain `bật nl`"):
            with self.subTest(prompt=prompt):
                self.assertFalse(process_input(prompt).vietnamese)

    def test_commands_and_literals_do_not_expand(self):
        for prompt in ("man nl", "which nl", "nl là gì", "nl -ba hs", "printf 'hs nl temp'",
                       'echo "hs nl temp"', "ls ./hs/nl", "`hs nl temp`", "```\nhs nl temp\n```",
                       "hs_nl_temp", "$HS_NL", "--name=hs", "hs.nl", '"/tmp/hs nl temp"', "3500K"):
            with self.subTest(prompt=prompt):
                request = process_input(prompt)
                self.assertEqual(request.raw, prompt)
                self.assertNotIn("night light", request.matching)
                self.assertIsNone(resolve_intent(prompt))
        tools = build_default_registry().list_tools(ExecutionPhase.READ_ONLY)
        for prompt in ("man nl", "nl là gì"):
            self.assertEqual(route_tools(prompt, tools), ["man_lookup"])

    def test_scoped_read_shorthand_and_quoted_labels(self):
        for prompt, target in (
            ("Which HS nightlight temp is configured?", "general.settings.nightLightTemperature"),
            ("HS nl temp?", "general.settings.nightLightTemperature"),
            ('What is HakuSpace "font size"?', "theme.font.size"),
            ("Hikai 'agent port'", "agent.env.port"),
            ("Check general.settings.nightLightTemperature", "general.settings.nightLightTemperature"),
            ("HS shell sound volume?", "shell.sound.volume"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(resolve_intent(prompt).arguments, {"op": "get", "ids": [target]})
        self.assertEqual(resolve_intent("Hikai font `ignored` size").status, "ambiguous_setting")
        self.assertEqual(resolve_intent("Settings: MyCustomAlias").alias, "MyCustomAlias")

    def test_expansion_cannot_authorize_writes(self):
        self.assertIsNone(classify_mutation("Set HS sound effects volume to 35%"))
        self.assertEqual(resolve_intent("Set HS sound effects volume to 35%").status, "read_only")
        accepted = classify_mutation("Chinh am luong hieu ung Hikai xuong 35%")
        self.assertEqual((accepted.setting, accepted.target, accepted.vietnamese), ("shell.sound.volume", 35, True))
        self.assertEqual(classify_mutation("shell.sound.volume=3500K").error, "invalid_target")

    def test_runner_preserves_arguments_and_original_result(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"HOME": tmp, "PATH": os.defpath}, clear=True):
            cfg = load_config("fast", "low")
            registry = build_default_registry(cfg)
            prompt = "  Dat HS agent port thanh 8877  "
            result = AgentRunner(cfg, registry, NoInference()).run(prompt)
            self.assertEqual(result.prompt, prompt)
            self.assertEqual(result.tool_calls, [])
            self.assertIn("chỉ cho phép đọc", result.answer)
            client = Mock()
            client.chat_json.return_value = {"answer": "Ví dụ"}
            runner = AgentRunner(cfg, registry, client)
            with patch.object(runner, "_require_safe_hardware"):
                prompt = "  chinh giao dien trong hs ntn  "
                result = runner.run(prompt)
                self.assertEqual(result.tool_calls[0].arguments, {"topic": prompt})
                self.assertIn("Reply in Vietnamese", client.chat_json.call_args.args[0])
            self.assertEqual(list(Path(tmp).iterdir()), [])

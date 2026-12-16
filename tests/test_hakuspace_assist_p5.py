"""Offline checks at the Settings model, provider and CLI boundaries."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from test_hakuspace_assist_a1_3 import READ_CASES, ScriptedClient, _healthy_hw, _proposal
from tensey.agent import AgentRunner
from tensey.cli import main
from tensey.config import load_config
from tensey.deadline import AgentInterruption
from tensey.hakuspace_assist import (AssistScope, catalog_candidates, proposal_schema, request_shape,
                                      scope_assist, validate_assist_proposal)
from tensey.hakuspace_response import MESSAGES
from tensey.hakuspace_v4 import query_agent_settings
from tensey.hardware import HardwareGuardError
from tensey.llm_client import AgentContextError, LlamaServerError, ManagedServerChanged
from tensey.safety import ExecutionPhase, build_default_registry


class ProposalTests(unittest.TestCase):
    def test_selection_tracks_actual_bounded_lines_and_is_request_local(self):
        entries = [("shell.sample.option" + str(i), "Long label " * 20, "boolean") for i in range(25)]
        text, shown = catalog_candidates("sample", entries, 2048)
        self.assertLessEqual(len(text), 1400)
        self.assertGreater(len(shown), 0)
        self.assertLess(len(shown), 16)
        self.assertEqual(list(shown), [line[2:].split(": ")[0] for line in text.splitlines()])
        first = proposal_schema(AssistScope(text, shown, shown[:2], "clarify"))
        second = proposal_schema(AssistScope("", ("agent.env.port",), ("agent.env.port",), "current"))
        self.assertEqual(first["properties"]["first"]["enum"], ["A", "-"])
        self.assertEqual(first["properties"]["second"]["enum"], ["B", "-"])
        self.assertNotEqual(first, second)

    def test_malformed_and_overbroad_proposals_fail_closed(self):
        visible = tuple("shell.sample.option" + str(i) for i in range(10))
        good = {"mode": "current", "first": "A", "second": "-"}
        for proposal in (
            [], None, {}, {**good, "mode": []}, {**good, "mode": "set"}, {**good, "mode": None},
            {**good, "first": "X"}, {**good, "first": []}, {**good, "second": "A"},
            {**good, "second": "B"}, {**good, "second": "?"}, {**good, "runtime": True},
            {**good, "answer": "Forged"}, _proposal("read", "capabilities"),
        ):
            with self.subTest(proposal=proposal):
                scope = AssistScope("", visible, visible[:1], "current")
                result = validate_assist_proposal(proposal, scope, False)
                self.assertIn(result.action, ("unsupported", "clarify"))
                self.assertIsNone(result.op)

    def test_cardinality_and_non_read_actions(self):
        visible = ("theme.font.size", "theme.font.family")
        one = {"mode": "current", "first": "A", "second": "-"}
        two = {**one, "second": "B"}
        for prompt, shape in (
            ("Minimum and maximum limits?", "single"),
            ("Giá trị tối thiểu và tối đa của thanh âm lượng?", "single"),
            ("Cỡ chữ và tên phông", "pair"), ("Which of two settings?", "choice"),
            ("Font or theme?", "choice"), ("Show one and two and three", "many"),
        ):
            self.assertEqual(request_shape(prompt), shape)
            for proposal in (one, two):
                targets = visible if shape == "pair" else visible[:1]
                mode = "clarify" if shape in ("choice", "many") else "current"
                result = validate_assist_proposal(proposal, AssistScope("", visible, targets, mode), False)
                valid = shape == "pair" if proposal == two else shape == "single"
                self.assertEqual(result.action == "read", valid)
        clarify = {**two, "mode": "clarify"}
        self.assertEqual(validate_assist_proposal(clarify, AssistScope("", visible, visible, "clarify"), False).action, "clarify")


@unittest.skipUnless(os.getenv("HAKUSPACE_TEST_ROOT"), "Needs a paired HakuSpace source checkout")
class PairedAssistTests(unittest.TestCase):
    def setUp(self):
        self.source = Path(os.environ["HAKUSPACE_TEST_ROOT"])
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "HOME": str(self.home), "PATH": os.defpath,
            "TENSEY_HAKUSPACE_SOURCE": str(self.source), "TENSEY_EXPERIMENTAL_HAKUSPACE_SETTINGS_ASSIST": "1",
        }, clear=True))
        self.enterContext(patch("tensey.agent.check_hardware", return_value=_healthy_hw()))
        self.config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                              hakuspace_source=str(self.source), hakuspace_settings_llm_assist=True)
        self.registry = build_default_registry(self.config)

    def tearDown(self):
        self.assertEqual(list(self.home.iterdir()), [])

    def run_case(self, client, index=0, **options):
        return AgentRunner(self.config, self.registry, client, **options).run(READ_CASES[index][1])

    def test_attested_but_unseen_id_cannot_authorize_a_read_or_leak_in_clarification(self):
        catalog = query_agent_settings("capabilities", source_root=self.source, complete=True, include_metadata=True)
        seen = READ_CASES[0][2]["ids"][0]
        hidden = "wallpaper.playback.loop"
        self.assertIn(hidden, catalog["ids"])
        for proposal in (
            _proposal("read", "get", [hidden], "current"), _proposal("read", "get", [seen, hidden], "current"),
            _proposal("clarify", ids=[seen, hidden]),
        ):
            with self.subTest(proposal=proposal), patch.object(self.registry, "execute", wraps=self.registry.execute) as run:
                client = ScriptedClient([proposal])
                result = self.run_case(client)
                self.assertNotIn(hidden, client.calls[0]["user_prompt"])
                self.assertNotIn(hidden, result.answer)
                self.assertEqual(run.call_count, 1)
                self.assertEqual(run.call_args.kwargs["op"], "capabilities")
                self.assertFalse(result.tool_calls)
                if proposal["action"] == "clarify":
                    self.assertIn(seen, result.answer)

    def test_scope_survives_reordering_and_removes_attested_distractors(self):
        catalog = query_agent_settings("capabilities", source_root=self.source, complete=True, include_metadata=True)
        unrelated = "agent.env.level"
        self.assertIn(unrelated, catalog["ids"])
        prompts = [(*READ_CASES[i][1:3],) for i in (2, 3, 8)]
        prompts.append(("On Hikai, check whether playback loops and the welcome popup.",
                        _proposal("read", "get", ["wallpaper.playback.loop", "general.settings.welcomeMsg"], "current")))
        for prompt, answer in prompts:
            for rows in (catalog["settings"], catalog["settings"][::-1]):
                with self.subTest(prompt=prompt, first=rows[0]["id"]):
                    scope = scope_assist(prompt, {**catalog, "settings": rows}, 2048)
                    self.assertNotIn(unrelated, scope.excerpt)
                    self.assertEqual(set(scope.visible), set(answer["ids"]))
                    self.assertEqual(scope.targets, tuple(answer["ids"]))
                    self.assertEqual(scope.view, answer["view"])
                    codes = proposal_schema(scope)["properties"]
                    for key, sid in zip(("first", "second"), answer["ids"]):
                        offered = codes[key]["enum"][0]
                        self.assertEqual(scope.visible[ord(offered) - ord("A")], sid)

    def test_negative_reads_cannot_dispatch_exact_or_assisted_settings(self):
        for prompt in ("Do not read my Hikai welcome message", "Check Hikai wallpaper loop and not welcome message",
                       "Don't inspect my welcome popup on Hikai", "Đừng đọc lời chào trên Hikai",
                       "Hikai không đọc lời chào", "Hikai hãy xem mức màu nhấn nhưng không đọc lời chào"):
            with self.subTest(prompt=prompt), patch.object(
                    self.registry, "execute", side_effect=AssertionError("unexpected read")):
                client = ScriptedClient()
                result = AgentRunner(self.config, self.registry, client).run(prompt)
                self.assertFalse(result.tool_calls)
                self.assertEqual(client.ensure_calls, 0)
                self.assertTrue("Specify" in result.answer or "cài đặt" in result.answer)
                self.assertIsNone(scope_assist(prompt, {}, 2048))

    def test_wrong_view_order_ambiguity_or_missing_clause_do_not_read(self):
        from test_hakuspace_assist_a1_3 import CLARIFY_CASES
        for prompt, proposal in (
            (READ_CASES[2][1], {"mode": "current", "first": "A", "second": "-"}),
            (READ_CASES[3][1], {"mode": "default", "first": "A", "second": "-"}),
            (READ_CASES[8][1], {"mode": "current", "first": "A", "second": "K"}),
            (READ_CASES[8][1], _proposal("read", "get", READ_CASES[8][2]["ids"][::-1], "current")),
            (CLARIFY_CASES[1][1], {"mode": "current", "first": "A", "second": "B"}),
            ("On Hikai, inspect my welcome popup and unicorn.", READ_CASES[8][2]),
            ("On Hikai, check current welcome popup and default playback loop.", READ_CASES[8][2]),
        ):
            client = ScriptedClient([proposal])
            with self.subTest(prompt=prompt, proposal=proposal), patch.object(
                    self.registry, "execute", wraps=self.registry.execute) as run:
                result = AgentRunner(self.config, self.registry, client).run(prompt)
                self.assertFalse(result.tool_calls)
                self.assertEqual([call.kwargs["op"] for call in run.call_args_list], ["capabilities"])
                self.assertTrue("Specify" in result.answer or "cài đặt" in result.answer)
                if client.calls:
                    self.assertNotIn("agent.env.level", client.calls[0]["user_prompt"])

    def test_incomplete_catalog_fails_before_model_admission(self):
        for catalog in (
            None, OSError("missing"), {"status": "ok", "settings": [], "truncated": False, "ids": []},
            {"status": "ok", "settings": [{"id": "agent.env.port"}] * 2,
             "truncated": False, "ids": ["agent.env.port"] * 2},
            {"status": "ok", "settings": [{"id": "agent.env.port"}], "truncated": True, "ids": ["agent.env.port"]},
            {"status": "ok", "settings": [{"id": "agent.env.port"}], "truncated": False, "ids": ["agent.env.model"]},
        ):
            with self.subTest(catalog=catalog), patch.object(self.registry, "execute", side_effect=[catalog]):
                client = ScriptedClient()
                result = self.run_case(client)
                self.assertEqual(result.steps_taken, 0)
                self.assertEqual(client.ensure_calls, 0)
                self.assertIn("invalid_provider", result.answer)

    def test_untrusted_prose_does_not_pass_through_any_answer(self):
        forged = "Model claims that Hikai has been changed"
        for proposal in (
            {**_proposal("clarify"), "clarification": forged}, {"answer": forged},
            _proposal("clarify", ids=READ_CASES[1][2]["ids"]),
        ):
            result = self.run_case(ScriptedClient([proposal]), 1)
            self.assertNotIn(forged, result.answer)
            self.assertFalse(result.tool_calls)
            self.assertIn("cài đặt", result.answer.lower())

    def test_single_and_multi_reads_validate_fresh_response(self):
        original = self.registry.execute
        for index in (0, 8):
            def corrupt(name, phase, **args):
                if args["op"] == "capabilities":
                    return original(name, phase, **args)
                return {"status": "ok", "op": "get", "settings": [{"id": "bad.id"}] * len(args["ids"])}

            with self.subTest(index=index), patch.object(self.registry, "execute", side_effect=corrupt):
                result = self.run_case(ScriptedClient([READ_CASES[index][2]]), index)
                self.assertEqual(result.steps_taken, 1)
                self.assertEqual(result.answer, MESSAGES["unverified_data"][0])

    def test_invalid_fact_choice_preserves_all_mandatory_rows(self):
        proposal = READ_CASES[11][2]
        a, b = proposal["ids"]
        for selection in (
            {"answer": "Everything changed"}, {"ids": [a], "detail": None},
            {"ids": [a, a], "detail": None}, {"ids": [b, "agent.env.model"], "detail": None},
            {"ids": [b, a], "detail": "default"}, {"ids": [b, a], "detail": None, "value": 99},
            {"ids": [a, [b]], "detail": None}, {"first": "C", "detail": "none"},
            {"first": "B", "detail": "default"}, {"first": "B", "detail": None},
        ):
            with self.subTest(selection=selection):
                result = self.run_case(ScriptedClient([proposal, selection]), 11)
                self.assertEqual(result.steps_taken, 2)
                self.assertTrue(result.answer.startswith("Âm thanh khi rê chuột — bật (true)"))
                self.assertIn("82 °C", result.answer)
                self.assertEqual(result.answer.count("runtime chưa xác minh"), 2)
                self.assertNotIn("changed", result.answer)

    def test_order_and_optional_view_use_fresh_rows_without_changing_evidence(self):
        proposal = READ_CASES[9][2]
        client = ScriptedClient([proposal, {"first": "B", "detail": "constraints"}])
        result = self.run_case(client, 9)
        self.assertEqual(result.steps_taken, 2)
        self.assertTrue(result.answer.startswith("Inference server port — Default 8089"))
        self.assertIn("Default 12 px", result.answer)
        self.assertIn("0–24 px", result.answer)
        self.assertIn("1024–65535", result.answer)
        self.assertEqual([row["id"] for row in result.tool_calls[0].output["settings"]], proposal["ids"])
        self.assertFalse(json.loads(client.calls[1]["user_prompt"])["observations"]["truncated"])

    def test_short_budget_skips_partial_fact_prompt(self):
        client = ScriptedClient([READ_CASES[8][2]])
        result = self.run_case(client, 8, max_tool_output_chars=300)
        self.assertEqual(len(client.calls), 1)
        self.assertIn("Welcome message", result.answer)
        self.assertIn("Loop video wallpaper", result.answer)

    def test_assistance_failures_are_distinct_from_interruptions(self):
        for exc in (AgentContextError("limit"), LlamaServerError("bad JSON"), json.JSONDecodeError("JSON", "", 0)):
            with self.subTest(error=type(exc)):
                client = Mock()
                client.chat_json.side_effect = [exc]
                result = self.run_case(client, 1)
                self.assertEqual(result.answer, MESSAGES["unverified_data"][1])
                self.assertFalse(result.tool_calls)
                client = ScriptedClient([READ_CASES[11][2], exc])
                result = self.run_case(client, 11)
                self.assertIn("82 °C", result.answer)
                self.assertEqual(result.answer.count("runtime chưa xác minh"), 2)

        for exc, expected in (
            (ManagedServerChanged("service changed"), AgentInterruption),
            (HardwareGuardError("too hot"), HardwareGuardError),
            (AgentInterruption("CANCELLED", "deadline"), AgentInterruption),
        ):
            with self.subTest(error=type(exc)), self.assertRaises(expected) as raised:
                client = ScriptedClient([READ_CASES[8][2], exc])
                self.run_case(client, 8)
            self.assertEqual(len(raised.exception.details["tool_calls"]), 1)

    def test_exact_comparison_and_provider_errors_do_not_enter_generic_agent(self):
        prompt = "Compare and explain shell.sound.volume and shell.chrome.barVisibilityMode"
        for phase in ExecutionPhase:
            client = ScriptedClient()
            runner = AgentRunner(self.config, self.registry, client)
            result = runner.run(prompt, phase=phase)
            self.assertIn("70%", result.answer)
            self.assertIn('"always"', result.answer)
            wrong = {"status": "ok", "op": "get", "settings": [{"id": "agent.env.port"}]}
            with patch.object(self.registry, "execute", return_value=wrong):
                result = runner.run(prompt, phase=phase)
                self.assertEqual(result.answer, MESSAGES["unverified_data"][0])
                self.assertEqual(len(result.tool_calls), 1)
            with patch.object(self.registry, "execute", side_effect=OSError("unavailable")):
                result = runner.run(prompt, phase=phase)
                self.assertEqual(result.answer, MESSAGES["unverified_data"][0])
                self.assertEqual(len(result.tool_calls), 1)
                self.assertEqual(result.tool_calls[0].error, "unavailable")
            self.assertEqual(client.ensure_calls, 0)

    def test_cli_jsonl_and_plain_share_grounded_output(self):
        _, prompt, proposal, *_ = READ_CASES[11]
        answers = []
        for flags in (["--quiet"], ["--stream", "jsonl"]):
            client = ScriptedClient([proposal, {"answer": "forged answer"}])
            with patch("tensey.cli.LlamaServerClient", return_value=client), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(["ask", *flags, prompt]), 0)
            if "jsonl" in flags:
                events = [json.loads(line) for line in out.getvalue().splitlines()]
                self.assertTrue(all(event["api_version"] == "1" for event in events))
                self.assertEqual([event["event"] for event in events], [
                    "start", "server_starting", "server_ready", "thinking", "tool_start", "tool_end",
                    "thinking", "result",
                ])
                result = events[-1]
            else:
                result = json.loads(out.getvalue())
            self.assertEqual(result["steps_taken"], 2)
            self.assertEqual(result["phase"], "read_only")
            self.assertEqual(result["tool_calls"][0]["arguments"], {"op": "get", "ids": proposal["ids"]})
            self.assertIn("82 °C", result["answer"])
            self.assertEqual(result["answer"].count("runtime chưa xác minh"), 2)
            self.assertNotIn("forged", out.getvalue())
            answers.append(result["answer"])
        self.assertEqual(answers[0], answers[1])

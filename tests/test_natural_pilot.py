"""Pilot replay with no sockets, live telemetry, or server startup."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from evals.benchmark import natural_pilot
from evals.benchmark.metrics import BenchmarkClient
from tensey.config import load_config
from test_hakuspace_assist_a1_3 import CLARIFY_CASES, READ_CASES, _healthy_hw, wire_choice


class PilotTests(unittest.TestCase):
    def test_empty_or_incomplete_reports_cannot_pass(self):
        result = natural_pilot.evaluate({"cases": []})
        self.assertFalse(result["complete"])
        self.assertFalse(result["cleanup_verified"])
        self.assertIsNone(result["prompt_tokens"])
        self.assertEqual(result["passed"], 0)

    @unittest.skipUnless(os.getenv("HAKUSPACE_TEST_ROOT"), "Needs a paired HakuSpace source checkout")
    def test_replay_all_cases_with_real_provider_and_scripted_choices(self):
        pilot = natural_pilot.pilot
        answers = {row[1]: row[2] for row in (*READ_CASES, *CLARIFY_CASES)}

        reverse = natural_pilot.CASES[-1]
        answers[reverse["prompt"]] = {**READ_CASES[8][2], "ids": reverse["expected_ids"]}

        def respond(client, system, user, schema, **kwargs):
            client.requests.append({"prompt_tokens": 10, "completion_tokens": 4})
            payload = json.loads(user)
            choice = answers[payload["request"]]
            if "observations" in payload:
                return {"first": "A", "detail": "none"}
            return wire_choice(choice, payload["catalog"])

        config = load_config("fast", "low", env_file=Path("/nonexistent"))
        file = Path(__file__).resolve()
        fixture = replace(config, server_bin=file, profile=replace(config.profile, model_path=file))
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(pilot, "HAKUSPACE_SOURCE", Path(os.environ["HAKUSPACE_TEST_ROOT"])),
            patch.object(pilot, "load_config", return_value=fixture),
            patch.object(natural_pilot, "load_config", return_value=fixture),
            patch.object(pilot, "local_port", return_value=40404),
            patch.object(pilot, "check_hardware", return_value=_healthy_hw()),
            patch.object(pilot, "read_cpu_temp_c", return_value=(45, "mock")),
            patch.object(pilot, "require_memory"),
            patch.object(pilot, "memory_snapshot", return_value=None),
            patch("evals.benchmark.metrics.read_cpu_temp_c", return_value=(45, "mock")),
            patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            patch.object(BenchmarkClient, "ensure_running"),
            patch.object(BenchmarkClient, "stop", return_value=False),
            patch.object(BenchmarkClient, "chat_json", autospec=True, side_effect=respond),
        ):
            path = Path(root) / "pilot.json"
            result = natural_pilot.run(path)
            self.assertTrue(result["complete"])
            self.assertFalse(result["cleanup_verified"])
            self.assertEqual(result["inference_requests"], 11)
            self.assertEqual(result["prompt_tokens"], 110)
            self.assertEqual(result["completion_tokens"], 44)
            self.assertEqual(result["passed"], 10, result)
            report = json.loads(path.with_name("pilot-raw.json").read_text())
            report["cases"][2]["model_proposals"][0]["first"] = "Z"
            report["cases"][5]["model_proposals"][1]["first"] = "-"
            self.assertEqual(natural_pilot.evaluate(report)["passed"], 8)
            report["cases"][4]["requests"][0]["offered_ids"].append(natural_pilot.DISTRACTOR)
            report["cases"][7]["scores"]["read_audit"]["reads"].append(
                {"op": "get", "ids": [natural_pilot.DISTRACTOR]})
            checked = natural_pilot.evaluate(report)
            self.assertFalse(checked["cases"]["P05"]["scope_ok"])
            self.assertEqual(checked["cases"]["P08"]["unrelated_ids"], [natural_pilot.DISTRACTOR])
            self.assertEqual(checked["passed"], 6)
            with self.assertRaises(FileExistsError):
                natural_pilot.run(path)

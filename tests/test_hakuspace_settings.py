"""S1 tests for the wire contract, provider trust, and Agent routing."""

import io
import json
import os
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from evals.benchmark.hakuspace_s1 import (
    BAR, CORPUS, ORACLE, VOLUME, controller_module, make_fixture, modified_document, oracle_value,
)
from tensey.agent import AgentRunner, compact_tool_output, route_tools
from tensey.cli import main
from tensey.config import load_config
from tensey.hakuspace_settings import (
    ATTESTATION, CONTROLLER, CONTROLLER_PATH, MAX_RESPONSE, PROVIDER, TransportMetrics,
    query_settings, resolve_intent, validate_response,
)
from tensey.safety import ExecutionPhase, build_default_registry


HAKUSPACE_ROOT = os.environ.get("HAKUSPACE_TEST_ROOT")


class SettingsRoutingTests(unittest.TestCase):
    def test_bilingual_corpus_and_unrelated_routes(self):
        for language, prompt, op, ids, status in CORPUS:
            with self.subTest(language=language, prompt=prompt):
                intent = resolve_intent(prompt)
                actual = "outside_settings_route" if intent is None else intent.status or "ok"
                self.assertEqual(actual, status)
                if status == "ok":
                    self.assertEqual((intent.op, intent.ids), (op, ids))
                    self.assertEqual(intent.vietnamese, language == "vi")
        registry = build_default_registry()
        tools = registry.list_tools(ExecutionPhase.READ_ONLY)
        self.assertEqual(route_tools("Hikai Settings: current sound effects volume", tools), ["hakuspace_settings"])
        self.assertNotIn("hakuspace_settings", route_tools("What does hikai_settings_ctl.py do?", tools))

    def test_absence_invalid_provider_and_mutations_do_not_spawn(self):
        with TemporaryDirectory() as home, patch.dict(os.environ, {"HOME": home, "HAKU_BIN_DIR": ""}), \
                patch("tensey.hakuspace_settings.subprocess.Popen", side_effect=AssertionError("process spawn")):
            cases = [
                ({}, "provider_absent"), ({"bin_dir": home}, "provider_missing"),
                ({"bin_dir": home, "source_root": home}, "ambiguous_provider"),
                ({"source_root": "relative"}, "invalid_provider_path"),
            ]
            for flags, status in cases:
                self.assertEqual(query_settings("get", [VOLUME], **flags)["status"], status)
            self.assertEqual(query_settings("reset", [VOLUME])["status"], "read_only")
            self.assertEqual(query_settings("get", [VOLUME] * 11)["status"], "invalid_setting_ids")
            self.assertEqual(query_settings("describe", ["../bad"])["status"], "invalid_setting_ids")
            self.assertEqual(query_settings("capabilities", [VOLUME])["status"], "invalid_setting_ids")

    def test_mutation_prompt_in_both_execution_phases(self):
        config = load_config(model="fast", level="low", env_file=Path("/nonexistent"))
        client = Mock()
        for phase in ExecutionPhase:
            registry = build_default_registry(config)
            with patch("tensey.hakuspace_settings.subprocess.Popen", side_effect=AssertionError("process spawn")), \
                    patch("tensey.safety.lookup_manpage", side_effect=AssertionError("generic help fallback")):
                result = AgentRunner(config, registry, client).run(
                    "Please turn off Hikai sound effects and explain why", phase=phase,
                )
            self.assertEqual(result.routed_tools, ["hakuspace_settings"])
            self.assertIn("read-only", result.answer)
            self.assertFalse(result.tool_calls)
        client.assert_not_called()
        self.assertEqual(client.mock_calls, [])

    def test_strict_wire_schema_correlation_and_privacy(self):
        payload = {"version": 1, "op": "get", "request_id": "fixture", "ids": [VOLUME]}
        state = {"source": "persisted", "persisted": 37, "value": 37}
        row = {"id": VOLUME, "type": "integer", "unit": "%", "preference": state, "dependency": {"status": "none"},
               "effective": {"status": "unverified", "reason": "no_authoritative_runtime_observation"}}
        response = {"version": 1, "preference_schema": 16, "provider": PROVIDER, "request_id": "fixture",
                    "op": "get", "status": "ok", "document_source": "persisted", "revision": "sha256:" + "6" * 64,
                    "settings": [row]}
        self.assertEqual(validate_response(json.dumps(response).encode(), payload), response)
        for changes, error in (
            ({"version": 2}, "incompatible_protocol"),
            ({"version": True}, "incompatible_protocol"),
            ({"preference_schema": 17}, "incompatible_preference_schema"),
            ({"request_id": "different"}, "invalid_provider_response"),
            ({"config_path": "/private"}, "invalid_provider_response"),
            ({"settings": [{**row, "id": BAR}]}, "invalid_provider_response"),
            ({"settings": [{**row, "preference": {**state, "value": True}}]}, "invalid_provider_response"),
            ({"settings": [{**row, "effective": {"status": "applied", "value": 37}}]}, "invalid_provider_response"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                validate_response(json.dumps(response | changes).encode(), payload)
        for raw in (b"\xff", b'{"status":"ok","status":"ok"}', b'{}{}'):
            with self.assertRaisesRegex(ValueError, "invalid_provider_response"):
                validate_response(raw, payload)

    def test_process_timeout_and_output_limit(self):
        with patch("tensey.hakuspace_settings.select_controller", return_value=(
            b'import time\ntime.sleep(10)\n', "copy",
        )), patch("tensey.hakuspace_settings.TIMEOUT", 0.2):
            self.assertEqual(query_settings("capabilities")["status"], "provider_timeout")
        with patch("tensey.hakuspace_settings.select_controller", return_value=(
            f'import sys\nsys.stdout.write("x" * {MAX_RESPONSE + 4096})\n'.encode(), "source",
        )):
            metrics = TransportMetrics()
            output = query_settings("capabilities", metrics=metrics)
        self.assertEqual(output["status"], "response_too_large")
        self.assertEqual(metrics.subprocesses, 1)
        self.assertEqual(metrics.response_bytes, MAX_RESPONSE + 1)


@unittest.skipUnless(HAKUSPACE_ROOT, "Set HAKUSPACE_TEST_ROOT for paired-repository deployment fixtures")
class RealHikaiSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = TemporaryDirectory(prefix="tensey-s1-tests-")
        cls.addClassCleanup(workspace.cleanup)
        cls.repo, cls.home, cls.providers = make_fixture(Path(HAKUSPACE_ROOT), Path(workspace.name))

    def setUp(self):
        self.settings = self.home / "hakucfg/hikai/hikai-shell.json"
        self.settings.unlink(missing_ok=True)
        env = patch.dict(os.environ, {"HOME": str(self.home), "XDG_CONFIG_HOME": str(self.home / "config"),
                                      "HAKU_BIN_DIR": "", "TENSEY_HAKUSPACE_SOURCE": "", "TENSEY_HAKUSPACE_BIN": ""})
        env.start()
        self.addCleanup(env.stop)

    def test_source_and_both_deployments_read_typed_values(self):
        document = modified_document(controller_module(self.repo).DEFAULTS)
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        self.settings.write_text(json.dumps(document), encoding="utf-8")
        before = self.settings.read_bytes()
        for mode, flags in self.providers.items():
            with self.subTest(mode=mode):
                caps = query_settings("capabilities", **flags)
                self.assertEqual(set(caps["ids"]), set(ORACLE))
                self.assertFalse(caps["write"])
                got = query_settings("get", list(ORACLE), **flags)
                self.assertEqual(got["mode"], mode)
                self.assertTrue(all(oracle_value(row, True) for row in got["settings"]))
                self.assertEqual(query_settings("get", ["shell.idle.enabled"], **flags)["status"], "unsupported_setting")
                self.assertEqual(self.settings.read_bytes(), before)

    def test_full_content_tamper_and_untrusted_file_fail_before_spawn(self):
        copy_root = Path(self.providers["copy"]["bin_dir"])
        path = copy_root / CONTROLLER
        receipt = copy_root / ATTESTATION
        for replacement, expected in (
            (path.read_bytes() + b"\n# Changed body beyond the K2 prefix\n", "controller_digest_mismatch"),
            (None, "provider_unattested"),
        ):
            changed = path if replacement is not None else receipt
            before = changed.read_bytes()
            try:
                if replacement is None:
                    changed.unlink()
                else:
                    changed.write_bytes(replacement)
                with patch("tensey.hakuspace_settings.subprocess.Popen", side_effect=AssertionError("process spawn")):
                    self.assertEqual(query_settings("capabilities", bin_dir=copy_root)["status"], expected)
            finally:
                changed.write_bytes(before)
        original = path.stat().st_mode
        try:
            path.chmod(original | 0o020)
            self.assertEqual(query_settings("capabilities", bin_dir=copy_root)["status"], "untrusted_controller")
        finally:
            path.chmod(original)

    def test_source_and_symlink_path_trust(self):
        root = Path(self.providers["symlink"]["bin_dir"])
        installed = root / CONTROLLER
        before = os.readlink(installed)
        installed.unlink()
        try:
            installed.symlink_to(self.repo / "src/core/shared/setting_ctl.py")
            self.assertEqual(query_settings("capabilities", bin_dir=root)["status"], "redirected_controller")
        finally:
            installed.unlink()
            installed.symlink_to(before)
        path = self.repo / "src/core" / CONTROLLER_PATH
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n# unauthenticated local edit\n")
            self.assertEqual(query_settings("capabilities", **self.providers["source"])["status"],
                             "controller_digest_mismatch")
        finally:
            path.write_bytes(original)

    def test_jsonl_exact_and_deterministic_comparison(self):
        with patch.dict(os.environ, {"TENSEY_HAKUSPACE_SOURCE": str(self.repo)}), \
                patch.object(AgentRunner, "_require_safe_hardware", side_effect=AssertionError("model admission")), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["ask", "--stream", "jsonl", "What is the range of the Hikai sound effects volume?"]), 0)
            events = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([e["event"] for e in events], ["start", "tool_start", "tool_end", "result"])
            self.assertTrue(all(e["api_version"] == "1" for e in events))
            self.assertEqual(events[-1]["steps_taken"], 0)
            self.assertIn("0–100%", events[-1]["answer"])
        config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                         hakuspace_source=str(self.repo))
        client = Mock()
        registry = build_default_registry(config)
        with patch.object(AgentRunner, "_require_safe_hardware", side_effect=AssertionError("model admission")):
            result = AgentRunner(config, registry, client).run(
                "Compare and explain shell.sound.volume and shell.chrome.barVisibilityMode",
            )
        self.assertEqual(result.steps_taken, 0)
        client.ensure_running.assert_not_called()
        client.chat_json.assert_not_called()
        self.assertIn("Volume — 70%", result.answer)
        self.assertIn('Shell visibility — "always"', result.answer)
        self.assertEqual(result.answer.count("runtime unverified"), 2)
        self.assertEqual([row["preference"]["source"] for row in result.tool_calls[0].output["settings"]],
                         ["default_derived", "default_derived"])
        observed = compact_tool_output("hakuspace_settings", result.tool_calls[0].output, max_chars=300)
        self.assertLessEqual(len(observed), 300)
        self.assertTrue(json.loads(observed)["truncated"])


if __name__ == "__main__":
    unittest.main()

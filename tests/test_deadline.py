from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.server_fixture import SYNTHETIC_ELF, SYNTHETIC_GGUF, ServerHost

from evals.benchmark.metrics import BenchmarkClient
from evals.benchmark.runner import DATASETS, fixture_registry, load_cases, make_scan_pair
from evals.benchmark.scoring import same_json
from tensey.agent import AgentRunner
from tensey.cli import cmd_ask
from tensey.config import load_config
from tensey.deadline import ACTIVE_AGENT, AgentInterruption, Deadline
from tensey.hardware import HardwareGuardError
from tensey.llm_client import LlamaServerClient
from tensey.safety import build_default_registry, move_to_trash


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@contextmanager
def active_run(clock, seconds=1):
    run = Deadline(seconds, clock)
    token = ACTIVE_AGENT.set(run)
    try:
        yield run
    finally:
        ACTIVE_AGENT.reset(token)


class TestAgentDeadline(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = load_config("fast", "medium", env_file=self.root / "missing.env")
        model = self.root / "model"
        binary = self.root / "llama-server"
        model.write_bytes(SYNTHETIC_GGUF)
        binary.write_bytes(SYNTHETIC_ELF)
        binary.chmod(0o755)
        self.config = replace(config, state_file=self.root / "state.json", pid_file=self.root / "server.pid",
                              log_file=self.root / "server.log", server_bin=binary,
                              profile=replace(config.profile, model_path=model))
        self.clock = Clock()
        self.client = LlamaServerClient(self.config)
        self.healthy = SimpleNamespace(can_run_local=True)

    def test_deadline_before_admission(self):
        ticks = iter((0.0, 2.0, 2.0))
        client = Mock()
        with patch("tensey.agent.check_hardware") as hardware, self.assertRaises(AgentInterruption) as failure:
            AgentRunner(self.config, build_default_registry(), client).run(
                "Check CPU temperature", agent_deadline=1, clock=lambda: next(ticks, 2.0))
        self.assertEqual(failure.exception.code, "AGENT_DEADLINE_EXCEEDED")
        hardware.assert_not_called()
        client.ensure_running.assert_not_called()

    def test_template_and_tokenizer_distinguish_socket_timeout_from_deadline(self):
        for endpoint in ("/apply-template", "/tokenize", "/v1/chat/completions"):
            for expired in (False, True):
                with self.subTest(endpoint=endpoint, expired=expired):
                    self.clock.now = 0
                    requests = []

                    def respond(request, *, timeout):
                        method = "/" + request.full_url.split("/", 3)[-1]
                        requests.append(method)
                        self.assertLessEqual(timeout, 1)
                        if method == endpoint:
                            self.clock.advance(2 if expired else 0.1)
                            raise TimeoutError("socket")
                        body = {"prompt": "formatted"} if method == "/apply-template" else {"tokens": [17]}
                        return io.BytesIO(json.dumps(body).encode())

                    with active_run(self.clock), patch("tensey.llm_client.urllib.request.urlopen", side_effect=respond):
                        with self.assertRaises(AgentInterruption) as failure:
                            self.client.chat_json("s", "u", {"type": "object"}, check_context=True)
                    self.assertEqual(failure.exception.code, "AGENT_DEADLINE_EXCEEDED" if expired else "TRANSPORT_TIMEOUT")
                    self.assertEqual(requests[-1], endpoint)

    def test_continuous_stream_and_nonstream_reads_use_absolute_deadline(self):
        for streaming in (True, False):
            for interrupt in (False, True):
                with self.subTest(streaming=streaming, interrupt=interrupt):
                    self.clock.now = 0
                    line = b'data: {"choices":[{"delta":{"content":"x"}}]}\n' if streaming else b"x"
                    response = io.BytesIO()

                    def read(_size):
                        self.clock.advance(0.4)
                        if interrupt:
                            raise KeyboardInterrupt
                        return line

                    response.read1 = read
                    with (active_run(self.clock) as run,
                          patch("tensey.llm_client.urllib.request.urlopen", return_value=response),
                          patch.object(self.client, "stop") as stop):
                        error = KeyboardInterrupt if interrupt else AgentInterruption
                        with self.assertRaises(error):
                            self.client.chat_text([], on_delta=(lambda _: None) if streaming else None)
                        self.assertTrue(response.closed)
                        self.assertTrue(run.evidence["client_transport_closed"])
                        self.assertNotIn("server_inference_cancelled", run.evidence)
                        stop.assert_not_called()

    def test_json_retry_cannot_start_after_deadline(self):
        def respond(*_):
            self.clock.advance(1)
            return "{", None, 12

        with active_run(self.clock), patch.object(self.client, "_request_chat", side_effect=respond) as request:
            with self.assertRaises(AgentInterruption):
                self.client.chat_json("s", "u", {"type": "object"})
        request.assert_called_once()

    def test_startup_deadline_cleans_only_its_owned_scope(self):
        for exhausted in (False, True):
            with self.subTest(exhausted=exhausted), tempfile.TemporaryDirectory() as directory:
                self.clock.now = 0
                root = Path(directory)
                client = LlamaServerClient(replace(self.config, pid_file=root / "pid", state_file=root / "state",
                                                   log_file=root / "log"))
                host = ServerHost(self, root)
                host.ready = False

                def systemctl(command, timeout):
                    self.assertLessEqual(timeout, 10)
                    if exhausted and command[0] == "stop":
                        self.clock.advance(10)
                        raise subprocess.TimeoutExpired(command, 10)
                    return host.systemctl(command, timeout)

                with (
                    active_run(self.clock) as run,
                    patch("tensey.llm_client.systemctl", side_effect=systemctl) as system,
                    patch("tensey.llm_client.time.sleep", side_effect=self.clock.advance),
                ):
                    with self.assertRaises(AgentInterruption) as failure:
                        client.ensure_running()
                    self.assertEqual(failure.exception.code, "AGENT_DEADLINE_EXCEEDED")
                    self.assertTrue(run.evidence["scope_stop_requested"])
                    self.assertEqual(run.evidence["cleanup_verified"], not exhausted)
                    launch_scope = host.launches[0][5].removeprefix("--unit=")
                    self.assertEqual(system.call_args.args[0], ["stop", "--", launch_scope])
                    self.assertEqual(client.config.state_file.exists(), exhausted)
                    self.assertEqual(client.config.pid_file.exists(), exhausted)
                    if exhausted:
                        with self.assertRaises(TimeoutError):
                            run.cleanup_cap()

    def test_changed_scope_ownership_prevents_stop(self):
        with (active_run(self.clock) as run, patch.object(self.client, "_read_state", return_value={"run_id": "other"}),
              patch("tensey.llm_client.systemctl") as system):
            process = Mock()
            self.client._cancel_startup(process, "mine")
            self.assertFalse(run.evidence["cleanup_verified"])
        process.terminate.assert_not_called()
        system.assert_not_called()

    def test_deadline_during_switch_records_previous_stop_as_unresolved(self):
        host = ServerHost(self, self.root)
        self.client.ensure_running()
        state = self.config.state_file.read_text()
        target = LlamaServerClient(replace(self.config, profile=replace(self.config.profile, threads=1)))

        def expire(command, timeout):
            self.assertEqual(command[:2], ["stop", "--"])
            self.assertLessEqual(timeout, 1)
            raise AgentInterruption("AGENT_DEADLINE_EXCEEDED", "The Agent deadline expired.")

        with (
            active_run(self.clock) as run,
            patch("tensey.llm_client.systemctl", side_effect=expire),
            self.assertRaises(AgentInterruption),
        ):
            target.ensure_running()
        self.assertTrue(run.evidence["previous_scope_stop_requested"])
        self.assertIsNone(run.evidence["previous_scope_terminated"])
        self.assertNotIn("cleanup_verified", run.evidence)
        self.assertEqual(self.config.state_file.read_text(), state)
        self.assertEqual(len(host.launches), 1)

    def test_scan_deadline_preserves_completed_target_and_unknown_inflight_outcome(self):
        one, two = (self.root / name for name in ("one", "two"))
        one.mkdir()
        two.mkdir()
        (two / "file").touch()
        original = os.scandir

        def scandir(path):
            if path == two:
                self.clock.advance(2)
            return original(path)

        client = Mock()
        client.chat_json.side_effect = [
            {"action": "call_tool", "tool": "scan", "arguments": {"path": str(folder)}}
            for folder in (one, two)
        ]
        with (patch("tensey.agent.check_hardware", return_value=self.healthy),
              patch("tensey.scanner.os.scandir", side_effect=scandir)):
            result = AgentRunner(self.config, build_default_registry(), client).run(
                f'Scan "{one}" and "{two}"', agent_deadline=1, clock=self.clock)
        self.assertEqual(result.termination["code"], "AGENT_DEADLINE_EXCEEDED")
        self.assertEqual(result.termination["tool_outcome_unknown"], "scan")
        self.assertEqual([entry.status for entry in result.scan_coverage], ["completed", "pending"])
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(client.chat_json.call_count, 2)

    def test_confirmed_operation_audit_survives_deadline_before_execution(self):
        path = self.root / "example"
        path.touch()

        def confirm(_paths):
            self.clock.advance(2)
            return True

        with (active_run(self.clock) as run, patch("tensey.safety.shutil.which", return_value="/bin/gio"),
              patch("tensey.safety.subprocess.run") as command, self.assertRaises(AgentInterruption)):
            move_to_trash([path], confirm)
        command.assert_not_called()
        self.assertEqual(run.evidence["confirmed_operations"], [{"tool": "move_to_trash", "paths": [str(path)]}])

    def test_cli_errors_have_one_terminal_event(self):
        for error, code, status in (
            (KeyboardInterrupt(), "CANCELLED", 130),
            (HardwareGuardError("hot"), "HARDWARE_GUARD", 2),
            (AgentInterruption("TRANSPORT_TIMEOUT", "socket"), "TRANSPORT_TIMEOUT", 1),
            (AgentInterruption("AGENT_DEADLINE_EXCEEDED", "deadline"), "AGENT_DEADLINE_EXCEEDED", 1),
        ):
            with (self.subTest(code=code), patch("tensey.agent.check_hardware", return_value=self.healthy),
                  patch.object(LlamaServerClient, "ensure_running", side_effect=error),
                  redirect_stdout(io.StringIO()) as out):
                self.assertEqual(cmd_ask(self.config, "Hello", stream="jsonl"), status)
            terminal = [event for line in out.getvalue().splitlines()
                        if (event := json.loads(line))["event"] in ("error", "result")]
            self.assertEqual([(event["api_version"], event["event"], event["error"]["code"]) for event in terminal],
                             [("1", "error", code)])

    def test_cli_partial_result_has_nonzero_exit_without_error_event(self):
        folder = self.root / "one"
        folder.mkdir()
        first = {"action": "call_tool", "tool": "scan", "arguments": {"path": str(folder)}}
        with (patch("tensey.agent.check_hardware", return_value=self.healthy),
              patch.object(LlamaServerClient, "ensure_running"),
              patch.object(LlamaServerClient, "chat_json", side_effect=[first, KeyboardInterrupt]),
              redirect_stdout(io.StringIO()) as out):
            self.assertEqual(cmd_ask(self.config, f'Scan "{folder}" and "{self.root / "two"}"',
                                     stream="jsonl", agent_deadline=5), 130)
        terminal = [event for line in out.getvalue().splitlines()
                    if (event := json.loads(line))["event"] in ("error", "result")]
        event, = terminal
        self.assertEqual((event["api_version"], event["event"], event["termination"]["code"]), ("1", "result", "CANCELLED"))
        self.assertEqual(len(event["tool_calls"]), 1)

    def test_invalid_deadlines_and_chat_rejected(self):
        for value, chat in ((0, False), (-1, False), (float("inf"), False), (float("nan"), False), (1, True)):
            with self.subTest(value=value, chat=chat), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cmd_ask(self.config, "Hello", stream="jsonl", chat=chat, agent_deadline=value), 1)
            self.assertEqual(json.loads(out.getvalue())["error"]["code"], "INVALID_ARGS")

    def test_disabled_deadline_does_not_cap_timeouts(self):
        with active_run(self.clock, None):
            self.clock.advance(10000)
            response = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
            with patch("tensey.llm_client.urllib.request.urlopen", return_value=response) as transport:
                self.assertEqual(self.client.chat_text([]), "ok")
        self.assertEqual(transport.call_args.kwargs["timeout"], self.config.request_timeout_s)

    def test_frozen_scan_connects_preflight_deadline_and_grounding(self):
        case = load_cases(DATASETS["p1.1-v1"])["agent"][0]
        fixture = make_scan_pair(self.root / "scan fixture")
        prompt = case["prompt"].replace("{fixture}", fixture)
        decision = {"action": "call_tool", "tool": "scan", "arguments": {
            **case["tool_sequence"][0]["arguments"], "path": "alpha",
        }}
        client = BenchmarkClient(self.config, seed=42)
        endpoints = []

        def respond(request, *, timeout):
            path = "/" + request.full_url.split("/", 3)[-1]
            endpoints.append(path)
            self.assertLessEqual(timeout, 5)
            self.clock.advance(0.1)
            body = {
                "/apply-template": {"prompt": "rendered by model"},
                "/tokenize": {"tokens": [1, 2, 3]},
                "/v1/chat/completions": {
                    "choices": [{"message": {"content": json.dumps(decision)}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 10},
                },
            }[path]
            return io.BytesIO(json.dumps(body).encode())

        with (patch("tensey.agent.check_hardware", return_value=self.healthy),
              patch.object(client, "ensure_running"),
              patch("tensey.llm_client.urllib.request.urlopen", side_effect=respond)):
            result = AgentRunner(self.config, fixture_registry(self.config, fixture), client).run(
                prompt, agent_deadline=5, clock=self.clock)
        self.assertEqual(endpoints, ["/apply-template", "/tokenize", "/v1/chat/completions"])
        self.assertTrue(same_json(json.loads(result.answer), case["expected_json"]))
        self.assertEqual(result.scan_coverage[0].evidence_call_index, 0)
        request, = client.requests
        self.assertEqual(request["context_preflight"]["tokens"], 3)
        self.assertEqual(request["reported_minus_preflight_tokens"], 0)
        self.assertIsNotNone(request["context_preflight"]["template_ms"])
        self.assertIsNotNone(request["context_preflight"]["tokenizer_ms"])
        self.assertIsNone(request["ttft_ms"])

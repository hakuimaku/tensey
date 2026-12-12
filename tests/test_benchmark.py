from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evals.benchmark.__main__ import main
from evals.benchmark.metrics import BenchmarkClient, ResponseCapture, schema_matches
from evals.benchmark.report import distribution, generate_report, read_rows
from evals.benchmark.runner import (
    admission, clean_config, contains_fact, fixture_registry, load_cases, make_fixture,
    score_answer, theoretical_capacity, workload,
)
from tensey.config import load_config
from tensey.hardware import HardwareGuardError
from tensey.llm_client import LlamaServerClient
from tensey.safety import ExecutionPhase, SafetyViolationError


def args(**values):
    defaults = {
        "phase": "smoke", "model": None, "level": None, "seed": 42, "repetitions": 1,
        "context_8192": False, "language": None, "case": None,
    }
    return SimpleNamespace(**{**defaults, **values})


class TestBenchmark(unittest.TestCase):
    def test_datasets_and_controlled_variants(self):
        cases = load_cases()
        for group in cases.values():
            self.assertEqual(len(group) % 2, 0)
            self.assertEqual(sum(case["language"] == "en" for case in group), len(group) // 2)
        options = args(phase="agent", case=["agent-vi-short"])
        jobs = workload(options, cases)
        self.assertEqual(jobs, workload(options, cases))
        self.assertEqual({job["agent"] for job in jobs}, {320, 384, 448, 512, 1024})
        self.assertEqual({(job["ctx"], job["chat"], job["level"]) for job in jobs}, {(4096, 640, "medium")})
        with self.assertRaisesRegex(ValueError, "no benchmark tasks"):
            workload(args(case=["missing"]), cases)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(["--repetitions", "0"])

    def test_config_isolation_preserves_guards(self):
        env = {"TENSEY_CTX_SIZE": "7680", "TENSEY_MAX_TOKENS": "99", "TENSEY_CHAT_MAX_TOKENS": "77",
               "TENSEY_MAX_TEMP_C": "78", "TENSEY_MIN_AVAIL_RAM_MB": "3700"}
        with patch.dict("os.environ", env):
            production = load_config("3b", "medium")
            benchmark = clean_config("3b", "medium")
        self.assertEqual(production.profile.ctx_size, 7680)
        self.assertEqual(benchmark.profile.ctx_size, 4096)
        self.assertEqual((benchmark.profile.max_tokens, benchmark.profile.chat_max_tokens), (448, 640))
        self.assertEqual((benchmark.max_temp_c, benchmark.min_avail_ram_mb), (78, 3700))

    def test_stream_metrics_usage_and_ttft(self):
        sse = io.BytesIO(
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"A"}}]}\n\n'
            b'data: {"choices":[{"finish_reason":"stop"}],"timings":{"predicted_n":2,"predicted_ms":20}}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":31,"completion_tokens":2}}\n\n'
            b'data: [DONE]\n'
        )
        row = {"ttft_ms": None, "prefill_ms": None}
        capture = ResponseCapture(sse, row, 1, None)
        with patch("evals.benchmark.metrics.time.monotonic", return_value=1.025):
            list(capture)
        self.assertAlmostEqual(row["ttft_ms"], 25)
        self.assertEqual((row["prompt_tokens"], row["completion_tokens"]), (31, 2))
        self.assertIsNone(row["prefill_ms"])
        self.assertEqual((row["finish_reason"], row["decode_ms"]), ("stop", 20))

    def test_retry_observations_use_real_client_control_flow(self):
        config = clean_config("3b", "medium")
        client = BenchmarkClient(config, seed=24)
        payloads = []

        @contextmanager
        def respond(_client, endpoint, payload, _run_id):
            self.assertEqual(endpoint, "/v1/chat/completions")
            payloads.append(payload)
            choice = ({"message": {"content": '{"answer":'}, "finish_reason": "length"} if len(payloads) == 1
                      else {"message": {"content": '{"answer":"valid"}'}, "finish_reason": "stop"})
            body = {"choices": [choice], "usage": {"prompt_tokens": 3500, "completion_tokens": 2}}
            yield io.BytesIO(json.dumps(body).encode())

        with patch.object(LlamaServerClient, "_open_request", respond), patch.object(client, "_read_state", return_value=None):
            self.assertEqual(client.chat_json("system", "user", {"type": "object"}), {"answer": "valid"})
        self.assertEqual([req["effective_output_budget"] for req in client.requests], [448, 595])
        self.assertEqual([req["is_retry"] for req in client.requests], [False, True])
        self.assertEqual([req["json_parse_success"] for req in client.requests], [False, True])
        self.assertIs(client.requests[1]["retry_context_clamped"], True)
        self.assertEqual([payload["seed"] for payload in payloads], [24, 24])
        self.assertFalse(any(payload["cache_prompt"] for payload in payloads))

    def test_timeout_marks_request(self):
        client = BenchmarkClient(clean_config("3b", "medium"), seed=1)
        with patch("tensey.llm_client.urllib.request.urlopen", side_effect=TimeoutError("socket timeout")):
            with self.assertRaisesRegex(RuntimeError, "socket timeout"):
                client._request_chat({"messages": [], "max_tokens": 20}, None)
        self.assertTrue(client.requests[0]["timeout"])
        self.assertIsNone(client.requests[0]["prompt_tokens"])

    def test_scoring_and_percentile_boundaries(self):
        self.assertTrue(contains_fact("Có tệp sao-luu-42.tar.", "sao-luu-42.tar"))
        self.assertFalse(contains_fact("Port 84210", "8421"))
        self.assertFalse(score_answer("Port 22", {"facts": ["22"], "pattern": "^22$"})["task_success"])
        self.assertFalse(schema_matches({"answer": 7}, {"properties": {"answer": {"type": "string"}}}))
        self.assertIsNone(schema_matches(7, {"minimum": 3}))
        self.assertEqual(theoretical_capacity(4096, 640, 64, 320), 8)
        self.assertEqual(distribution([None, 5, 1, 4, 2])["p95"], 5)
        self.assertEqual(distribution([])["count"], 0)

    def test_tail_repair_preserves_complete_resume_records(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw_results.jsonl"
            raw.write_bytes(b'{"key":"existing"}\n{"key":')
            self.assertEqual(read_rows(raw, repair_tail=True), [{"key": "existing"}])
            self.assertEqual(raw.read_bytes(), b'{"key":"existing"}\n')
            raw.write_bytes(b'{"key":"complete"}')
            self.assertEqual(read_rows(raw, repair_tail=True), [{"key": "complete"}])
            self.assertTrue(raw.read_bytes().endswith(b"\n"))

    def test_reports_from_raw_saved_failures_and_language_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            row = {"key": "x", "model": "3b", "level": "medium", "ctx_size": 4096, "agent_max_tokens": 448,
                   "chat_max_tokens": 640, "kind": "chat", "track": "single", "language": "vi", "requests": [],
                   "latency_ms": 120000, "task_success": False, "timeout": True, "resource_guard": False,
                   "deterministic_route": False, "json_retry_count": 0, "memory": None, "startup_ms": None}
            (folder / "raw_results.jsonl").write_text(json.dumps(row) + "\n")
            (folder / "manifest.json").write_text(json.dumps({"run_id": "x", "phase": "chat", "workload": ["x", "y"]}))
            summary = generate_report(folder)
            self.assertEqual(summary["overall"]["failure_count"], 1)
            self.assertEqual(summary["overall"]["timeout"]["hits"], 1)
            self.assertEqual(summary["overall"]["failure_latency_ms"]["p95"], 120000)
            self.assertEqual({group["language"] for group in summary["groups"]}, {"all", "vi"})
            self.assertIn("1 of 2", (folder / "report.md").read_text())
            self.assertIn("vi", (folder / "summary.csv").read_text())

    def test_resume_passes_completed_trial_keys_to_runner(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("evals.benchmark.__main__.make_manifest") as manifest,
            patch("evals.benchmark.__main__.run_jobs") as run,
            patch("evals.benchmark.__main__.generate_report",
                  return_value={"recorded": 1, "planned": 5, "overall": {"inference_calls": 1}}),
            redirect_stdout(io.StringIO()),
        ):
            folder = Path(directory)
            manifest.return_value = {"run_id": "new-run", "phase": "smoke"}
            (folder / "manifest.json").write_text('{"run_id":"old-run","phase":"smoke"}')
            (folder / "raw_results.jsonl").write_text('{"key":"previously-recorded"}\n')
            self.assertEqual(main(["--resume", str(folder)]), 0)
            self.assertEqual(run.call_args.args[1]["run_id"], "old-run")
            self.assertEqual(run.call_args.args[-1], {"previously-recorded"})

    def test_fixture_excludes_external_paths_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = make_fixture(root / "fixture có khoảng trắng", True)
            registry = fixture_registry(clean_config("3b", "medium"), fixture)
            with self.assertRaises(SafetyViolationError):
                registry.execute("scan", ExecutionPhase.READ_ONLY, path=str(root))
            result = registry.execute("scan", ExecutionPhase.READ_ONLY, path=fixture)
            self.assertIsInstance(result, dict)
        self.assertFalse(root.exists())

    def test_admission_uses_hardware_guard(self):
        with patch("evals.benchmark.runner.check_hardware",
                   return_value=SimpleNamespace(can_run_local=False, reason="thermal guard")):
            with self.assertRaisesRegex(HardwareGuardError, "thermal guard"):
                admission(clean_config("3b", "medium"))

from __future__ import annotations

import io
import json
import signal
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evals.benchmark.__main__ import main
from evals.benchmark.journal import JOURNAL_NAME
from evals.benchmark.metrics import BenchmarkClient, ResponseCapture, monitor_temperature, schema_matches
from evals.benchmark.report import distribution, generate_report, read_rows
from evals.benchmark.runner import (
    DATASETS, admission, benchmark_config, clean_config, contains_fact, conversation, fixture_registry, load_cases,
    make_fixture, make_scan_pair, run_agent, run_jobs, run_recall_probe, score_answer, theoretical_capacity, tool_arguments_match,
    verify_no_oom, workload,
)
from evals.benchmark.scoring import recall_outcome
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

    def test_refined_smoke_and_full_corpus_cover_supported_models(self):
        dataset = "p1.1-v1"
        cases = load_cases(DATASETS[dataset])
        selected = set()
        for model in ("fast", "balanced", "power"):
            jobs = workload(args(dataset=dataset, model=model), cases)
            self.assertEqual(len(jobs), 6)
            self.assertEqual({job["model"] for job in jobs}, {model})
            self.assertEqual({job["kind"] for job in jobs}, {"agent", "chat", "conversation"})
            selected.add(tuple(sorted(job["case"]["id"] for job in jobs)))
        self.assertEqual(len(selected), 1)
        matrix = workload(args(dataset=dataset, phase="matrix"), cases)
        self.assertEqual(len(matrix), 9 * sum(map(len, cases.values())))
        self.assertIn(("chat", "translation"), {(job["kind"], job["case"]["category"]) for job in matrix})

    def test_controlled_profile_overrides_only_benchmark_settings(self):
        for model in ("fast", "balanced", "power"):
            with self.subTest(model=model):
                production = clean_config(model, "medium")
                controlled = benchmark_config(args(controlled=True), model, "medium")
                profile = controlled.profile
                self.assertEqual((profile.ctx_size, profile.max_tokens, profile.chat_max_tokens), (4096, 448, 640))
                self.assertEqual((profile.max_steps, profile.max_tool_output_chars, profile.max_history_chars), (4, 1600, 3000))
                self.assertLessEqual(profile.threads, 8)
                self.assertEqual(controlled.min_avail_ram_mb, production.min_avail_ram_mb)
                self.assertEqual(controlled.max_temp_c, production.max_temp_c)
                self.assertIs(profile.model_spec, production.profile.model_spec)

    def test_resource_workloads_keep_prompt_size_separate_from_allocated_context(self):
        dataset = "p1.1-v1"
        corpus = load_cases(DATASETS[dataset])
        scaling = workload(args(dataset=dataset, phase="scaling", model="power",
                                case=["stress-chat-vi-log", "stress-recall-vi"]), corpus)
        self.assertEqual({job["ctx"] for job in scaling}, {2048, 3072, 4096, 6144})
        self.assertEqual({job["target_input_tokens"] for job in scaling if job["kind"] == "chat"}, {256, 1024})
        self.assertEqual({job["chat"] for job in scaling}, {768})
        stability = workload(args(dataset=dataset, phase="stability", model="power", turns=100, chat_cap=96,
                                  case=["stress-recall-vi"]), corpus)
        self.assertEqual(len(stability), 1)
        self.assertEqual((stability[0]["turns"], stability[0]["chat"], stability[0]["track"]), (100, 96, "natural"))

    def test_benchmark_halts_on_cgroup_oom_events_even_without_a_kill(self):
        verify_no_oom({"memory.events": {"oom": 0, "oom_kill": 0, "max": 14}})
        with self.assertRaisesRegex(HardwareGuardError, "1 OOM, 0 killed"):
            verify_no_oom({"memory.events": {"oom": 1, "oom_kill": 0}})

    def test_profile_screening_dry_run_overrides_one_factor(self):
        base = ["--phase", "profile", "--dataset", "v5-p0-v1", "--model", "fast",
                "--case", "p0-conversation-en-handoff", "--dry-run"]
        with patch("evals.benchmark.runner.detect_physical_cores", return_value=6):
            for flag, value, field in (("--context-size", "2048", "ctx_size"), ("--agent-cap", "256", "agent_max_tokens"),
                                       ("--chat-cap", "384", "chat_max_tokens"), ("--threads", "4", "threads")):
                with self.subTest(flag=flag), redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(main([*base, flag, value]), 0)
                    plan = json.loads(stdout.getvalue())
                    config = plan["profiles"]["fast/medium"]
                    self.assertEqual(config[field], int(value))
                    self.assertEqual(plan["task_count"], 1)
                    self.assertIn("/natural/", plan["workload"][0])
                    self.assertTrue(plan["experiment"]["stop_on_resource"])
            for invalid in (["--threads", "8"], ["--chat-cap", "3072"],
                            ["--chat-cap", "384", "--threads", "4"]):
                with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main([*base, *invalid])

    def test_profile_temperature_sampling_interrupts_and_restores_handler(self):
        previous = signal.getsignal(signal.SIGALRM)
        row = {}
        events = []

        def record(name, **fields):
            events.append((name, fields))

        with patch("evals.benchmark.metrics.read_cpu_temp_c", side_effect=[(50, "cpu"), (82, "cpu")]):
            with self.assertRaisesRegex(HardwareGuardError, "reached limit"):
                with monitor_temperature(82, row, record):
                    signal.raise_signal(signal.SIGALRM)
        self.assertEqual(row, {"cpu_peak_sample_c": 82, "cpu_peak_sample_source": "cpu"})
        self.assertEqual([event for event, _ in events],
                         ["temperature_sample", "temperature_sample", "thermal_guard_activated"])
        self.assertEqual(events[-1][1]["monotonic_ns"], events[-2][1]["monotonic_ns"])
        self.assertEqual(events[-1][1]["wall_time"], events[-2][1]["wall_time"])
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0, 0))

    def test_sigint_persists_requests_recall_and_scope_timing(self):
        options = args(phase="profile", dataset="v5-p0-v1", model="fast",
                       case=["p0-conversation-en-handoff"], context_size=None, agent_cap=None, chat_cap=None,
                       threads=2, stop_on_resource=True, server_mode="fresh",
                       max_cases=None, max_seconds=None, wait_ready=1)
        jobs = workload(options, load_cases(DATASETS[options.dataset]))
        manifest = {"run_id": "mock", "phase": options.phase, "dataset": options.dataset,
                    "workload": [jobs[0]["key"]], "profiles": {"fast/medium": {"threads": 2}}}
        answers = iter(("OK", "first handoff", "second handoff", "reviewers=2", None))

        @contextmanager
        def respond(_client, endpoint, _payload, _run_id):
            self.assertEqual(endpoint, "/v1/chat/completions")
            answer = next(answers)

            def chunks():
                content = {"choices": [{"delta": {"content": answer if answer is not None else "partial"}}]}
                yield f"data: {json.dumps(content)}\n".encode()
                if answer is None:
                    signal.raise_signal(signal.SIGINT)
                yield b'data: {"choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":80,"completion_tokens":6}}\n'
                yield b"data: [DONE]\n"

            yield chunks()

        def reply(client, prompt, turns):
            messages = [{"role": "system", "content": "system"}]
            for user, assistant in turns or ():
                messages.extend(({"role": "user", "content": user}, {"role": "assistant", "content": assistant}))
            messages.append({"role": "user", "content": prompt})
            return SimpleNamespace(answer=client.chat_text(messages, on_delta=lambda _: None))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scope = root / "scope"
            scope.mkdir()
            (root / "manifest.json").write_text(json.dumps(manifest))
            memory = {"pid": 99999999, "scope": str(scope), "memory.events": {}, "memory.peak": 1024}
            with (
                patch("evals.benchmark.runner.admission"),
                patch("evals.benchmark.runner.local_port", return_value=43210),
                patch("evals.benchmark.runner.memory_snapshot", return_value=memory),
                patch("evals.benchmark.runner.chat_reply", side_effect=reply),
                patch("evals.benchmark.metrics.read_cpu_temp_c", return_value=(50, "cpu")),
                patch.object(BenchmarkClient, "ensure_running"),
                patch.object(BenchmarkClient, "chat_input_tokens", return_value=10),
                patch.object(BenchmarkClient, "read_pid", return_value=99999999),
                patch.object(BenchmarkClient, "stop", side_effect=scope.rmdir),
                patch.object(LlamaServerClient, "_open_request", respond),
                self.assertRaises(KeyboardInterrupt),
                redirect_stderr(io.StringIO()),
            ):
                run_jobs(options, manifest, jobs, root, set())
            event_rows = read_rows(root / JOURNAL_NAME, unique_keys=False)
            requests = [entry["request"] for entry in event_rows if entry["event"] == "request_ended"]
            self.assertEqual([item["status"] for item in requests], ["completed"] * 4 + ["interrupted"])
            self.assertEqual((requests[3]["prompt_tokens"], requests[3]["completion_tokens"]), (80, 6))
            self.assertIsNotNone(requests[-1]["ttft_ms"])
            self.assertIn("wall_time", requests[-1]["cancellation_observed_at"])
            probes = [row["probe"] for row in event_rows if row["event"] == "recall_probe_completed"]
            self.assertEqual([(item["answer"], item["recall_correct"]) for item in probes], [("reviewers=2", True)])
            lifecycle = {row["event"]: row for row in event_rows if row["event"].startswith(("scope_", "cleanup_"))}
            self.assertLessEqual(lifecycle["scope_stop_requested"]["monotonic_ns"],
                                 lifecycle["scope_termination_observed"]["monotonic_ns"])
            self.assertFalse(lifecycle["cleanup_verified"]["scope_remaining"])
            partial, = read_rows(root / "raw_results.jsonl")
            self.assertTrue(partial["interrupted"])
            self.assertEqual(partial["completed_turns"], 2)
            self.assertEqual(generate_report(root)["journal"]["request_statuses"], {"completed": 4, "interrupted": 1})

    def test_profile_conversation_records_generated_handoffs_and_probes(self):
        case = load_cases(DATASETS["v5-p0-v1"])["conversation"][0]
        client = SimpleNamespace(config=clean_config("fast", "medium"), requests=[])
        trace = {"generated_turns": [], "turns": []}
        job = {"case": case, "phase": "profile", "track": "natural"}

        def reply(_client, prompt, history):
            client.requests.append({"request_index": len(client.requests) + 1})
            self.assertEqual(prompt, case["introductions"][str(len(history) + 1)])
            self.assertTrue(all(answer == "handoff" for _, answer in history))
            return SimpleNamespace(answer="handoff")

        with tempfile.TemporaryDirectory() as directory, patch(
            "evals.benchmark.runner.chat_reply", side_effect=reply,
        ), patch("evals.benchmark.runner.run_recall_probe", return_value={"recall_outcome": "recalled"}) as probe:
            result = conversation(client, job, Path(directory), trace)
        self.assertEqual(result["completed_turns"], 6)
        self.assertEqual(probe.call_count, 3)
        self.assertEqual(trace["turns"], [{"recall_outcome": "recalled"}] * 3)
        self.assertEqual([turn["request_index"] for turn in trace["generated_turns"]], [1, 2, 3, 4, 5, 6])
        self.assertEqual(trace["generated_turns"][-1]["answer"], "handoff")

        partial = {"generated_turns": [], "turns": []}
        client.requests.clear()

        def interrupt(_client, prompt, history):
            if len(history) == 2:
                raise HardwareGuardError("thermal guard")
            return reply(_client, prompt, history)

        with tempfile.TemporaryDirectory() as directory, patch(
            "evals.benchmark.runner.chat_reply", side_effect=interrupt,
        ) as reply_turn, patch(
            "evals.benchmark.runner.run_recall_probe", return_value={"recall_outcome": "recalled"},
        ):
            with self.assertRaisesRegex(HardwareGuardError, "thermal guard"):
                conversation(client, job, Path(directory), partial)
        self.assertEqual(reply_turn.call_count, 3)
        self.assertEqual(len(partial["generated_turns"]), 2)
        self.assertEqual(partial["turns"], [{"recall_outcome": "recalled"}])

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

    def test_timeout_and_guard_have_distinct_request_statuses(self):
        for error, status in ((TimeoutError("socket timeout"), "timed_out"),
                              (HardwareGuardError("thermal guard"), "guard_stopped")):
            with self.subTest(status=status):
                client = BenchmarkClient(clean_config("3b", "medium"), seed=1)
                with patch("tensey.llm_client.urllib.request.urlopen", side_effect=error):
                    with self.assertRaisesRegex(RuntimeError, str(error)):
                        client._request_chat({"messages": [], "max_tokens": 20}, None)
                request, = client.requests
                self.assertEqual(request["timeout"], status == "timed_out")
                self.assertEqual(request["status"], status)
                self.assertIsNone(request["prompt_tokens"])
                self.assertIn("wall_time", request["cancellation_observed_at"])

    def test_scoring_and_percentile_boundaries(self):
        self.assertTrue(contains_fact("Có tệp sao-luu-42.tar.", "sao-luu-42.tar"))
        self.assertFalse(contains_fact("Port 84210", "8421"))
        self.assertFalse(score_answer("Port 22", {"facts": ["22"], "pattern": "^22$"})["task_success"])
        self.assertFalse(schema_matches({"answer": 7}, {"properties": {"answer": {"type": "string"}}}))
        self.assertIsNone(schema_matches(7, {"minimum": 3}))
        self.assertEqual(theoretical_capacity(4096, 640, 64, 320), 8)
        self.assertEqual(distribution([None, 5, 1, 4, 2])["p95"], 5)
        self.assertEqual(distribution([])["count"], 0)

    def test_structured_answers_reject_semantically_wrong_json(self):
        case = {"expected_json": {"enabled": False, "ports": [8421, 8422]}}
        self.assertTrue(score_answer('{"ports": [8421,8422],"enabled": false}', case)["task_success"])
        for response in (
            '{"enabled": 0, "ports": [8421,8422]}',
            '{"enabled": false, "ports": [8422,8421]}',
            '{"enabled": true, "enabled": false, "ports": [8421,8422]}',
            '```json\n{"enabled": false, "ports": [8421,8422]}\n```',
        ):
            with self.subTest(response=response):
                self.assertFalse(score_answer(response, case)["task_success"])

    def test_scan_pair_arguments_and_expected_report_match_fixture(self):
        case = next(case for case in load_cases(DATASETS["p1.1-v1"])["agent"] if case["smoke"])
        with tempfile.TemporaryDirectory() as directory:
            root = make_scan_pair(Path(directory) / "scan pair")
            registry = fixture_registry(clean_config("fast", "medium"), root)
            for step, expected in zip(case["tool_sequence"], case["expected_json"]["reports"]):
                arguments = step["arguments"].copy()
                arguments["path"] = expected["directory"]
                self.assertTrue(tool_arguments_match(arguments, step["arguments"], root))
                self.assertFalse(tool_arguments_match({**arguments, "duplicates": 1}, step["arguments"], root))
                observed = registry.execute("scan", ExecutionPhase.READ_ONLY, **arguments)
                self.assertEqual(observed["files_scanned"], expected["observed"]["files"])
                self.assertEqual(observed["total_bytes"], expected["observed"]["bytes"])
                self.assertEqual(observed["largest_files"][0]["size_bytes"], expected["largest"]["bytes"])
                self.assertEqual(observed["duplicate_groups"][0]["wasted_bytes"], expected["duplicates"]["reclaimable_bytes"])

    def test_agent_loop_accepts_two_distinct_scans(self):
        case = next(case for case in load_cases(DATASETS["p1.1-v1"])["agent"] if case["smoke"])
        with tempfile.TemporaryDirectory() as directory:
            fixture = make_scan_pair(Path(directory) / "scan pair")
            decisions = [
                {"action": "call_tool", "tool": step["tool"], "arguments": {
                    key: value.replace("{fixture}", fixture) if isinstance(value, str) else value
                    for key, value in step["arguments"].items()
                }}
                for step in case["tool_sequence"]
            ]
            decisions.append({"action": "final_answer", "answer": json.dumps(case["expected_json"])})
            client = SimpleNamespace(config=benchmark_config(args(controlled=True), "fast", "medium"),
                                     chat_json=lambda *a, **kw: decisions.pop(0), ensure_running=lambda: None)
            with patch("tensey.agent.check_hardware", return_value=SimpleNamespace(can_run_local=True)):
                result = run_agent(client, case, fixture)
            self.assertTrue(result["task_success"])
            self.assertEqual([step["output"]["files_scanned"] for step in result["tool_trace"]], [3, 3])
        self.assertEqual(result["agent_steps"], 2)
        self.assertEqual(len(decisions), 1)

    def test_recall_distinguishes_forgotten_stale_and_unavailable(self):
        self.assertEqual(recall_outcome("workers=4", "workers=9", ["workers=4"], True), "stale")
        self.assertEqual(recall_outcome("UNKNOWN", "workers=9", ["workers=4"], True), "forgotten")
        self.assertEqual(recall_outcome("UNKNOWN", "workers=9", ["workers=4"], False), "abstained")
        client = SimpleNamespace(
            selected_messages=[{"content": text} for text in ("system", "filler", "workers=9", "question")],
            requests=[{"prompt_tokens": 28, "completion_tokens": 3, "prompt_cache_tokens": 0,
                       "ttft_ms": 50, "request_index": 1}],
            chat_input_tokens=lambda _: 10,
        )
        snapshot = SimpleNamespace(revision=5, turns=[])
        probe = {"id": "latest", "introduced": 2, "after": 5, "question": "Which setting?", "value": "workers=9"}
        with patch("evals.benchmark.runner.chat_reply", return_value=SimpleNamespace(answer="workers=9")):
            result = run_recall_probe(client, {"ctx": 3072}, snapshot, probe)
        self.assertEqual(result["recall_outcome"], "unsupported")
        self.assertFalse(result["fact_present_in_context"])
        self.assertIsNone(result["recall_correct"])

        saved = []
        job = {"ctx": 3072, "record_event": lambda event, **fields: saved.append((event, fields))}
        with (
            patch("evals.benchmark.runner.chat_reply", return_value=SimpleNamespace(answer="workers=9")),
            patch.object(client, "chat_input_tokens", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            run_recall_probe(client, job, snapshot, probe)
        self.assertEqual(len(saved), 1)
        event, fields = saved[0]
        self.assertEqual(event, "recall_probe_completed")
        self.assertEqual((fields["probe"]["answer"], fields["probe"]["recall_outcome"]),
                         ("workers=9", "unsupported"))

    def test_full_recall_reaches_intermediate_and_late_probes(self):
        case = load_cases(DATASETS["p1.1-v1"])["conversation"][0]
        client = SimpleNamespace(config=clean_config("fast", "medium"))
        job = {"case": case, "phase": "matrix", "track": "fixed"}

        def probe(_client, _job, snapshot, entry):
            self.assertEqual(snapshot.revision, entry["after"])
            self.assertIn(entry["value"], snapshot.turns[entry["introduced"] - 1][0])
            return {"id": entry["id"], "recall_outcome": "recalled"}

        with tempfile.TemporaryDirectory() as directory, patch(
            "evals.benchmark.runner.run_recall_probe", side_effect=probe,
        ):
            result = conversation(client, job, Path(directory))
        self.assertEqual([item["id"] for item in result["turns"]],
                         [entry["id"] for entry in case["probes"]])
        self.assertTrue(result["task_success"])

    def test_extended_stability_records_50_and_100_turn_checkpoints(self):
        case = load_cases(DATASETS["p1.1-v1"])["conversation"][0]
        client = SimpleNamespace(config=clean_config("fast", "medium"))
        checkpoints = []
        job = {"case": case, "phase": "stability", "track": "natural", "turns": 100,
               "key": "long", "checkpoint": lambda turn, probes: checkpoints.append((turn, probes[-1]["id"]))}

        def probe(_client, _job, snapshot, entry):
            self.assertEqual(snapshot.revision, entry["after"])
            return {"id": entry["id"], "recall_outcome": "abstained"}

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("evals.benchmark.runner.run_recall_probe", side_effect=probe),
            patch("evals.benchmark.runner.chat_reply", return_value=SimpleNamespace(answer="acknowledged")),
            redirect_stderr(io.StringIO()),
        ):
            result = conversation(client, job, Path(directory))
        self.assertEqual(result["completed_turns"], 100)
        self.assertIn((50, "ticket-turn-50"), checkpoints)
        self.assertIn((100, "ticket-turn-100"), checkpoints)
        self.assertEqual(case["probes"][-1]["after"], 20)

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
            (folder / JOURNAL_NAME).write_text(
                '{"key":"partial","event":"case_started"}\n'
                '{"key":"partial","event":"request_ended"}\n{"key":'
            )
            self.assertEqual(main(["--resume", str(folder)]), 0)
            self.assertEqual(run.call_args.args[1]["run_id"], "old-run")
            self.assertEqual(run.call_args.args[-1], {"previously-recorded", "partial"})

    def test_rubric_review_updates_report_without_modifying_raw_results(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            row = {"key": "translation", "model": "fast", "level": "medium", "ctx_size": 3072,
                   "agent_max_tokens": 384, "chat_max_tokens": 512, "kind": "chat", "track": "single", "language": "vi",
                   "requests": [], "latency_ms": 10, "timeout": False, "resource_guard": False,
                   "deterministic_route": False, "json_retry_count": 0, "memory": None, "startup_ms": None,
                   **score_answer("translation", {"rubric": {"meaning": "Accurate meaning"}})}
            raw = json.dumps(row) + "\n"
            (folder / "raw_results.jsonl").write_text(raw)
            (folder / "manifest.json").write_text(json.dumps(
                {"run_id": "x", "phase": "smoke", "dataset": "p1.1-v1", "workload": ["translation"]},
            ))
            self.assertEqual(generate_report(folder)["overall"]["review_pending"], 1)
            (folder / "reviews.jsonl").write_text('{"key":"translation","checks":{"meaning":false}}\n')
            summary = generate_report(folder)
            self.assertEqual(summary["overall"]["review_pending"], 0)
            self.assertEqual(summary["overall"]["reviewed"]["count"], 1)
            self.assertEqual(summary["overall"]["failure_count"], 1)
            self.assertEqual((folder / "raw_results.jsonl").read_text(), raw)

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

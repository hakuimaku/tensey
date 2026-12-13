from __future__ import annotations

import json
import os
import tempfile
import unittest
import unicodedata
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evals.benchmark.runner import DATASETS, fixture_registry, load_cases, make_scan_pair
from evals.benchmark.scoring import same_json
from tensey.agent import AgentRunner
from tensey.config import load_config
from tensey.llm_client import AgentContextError
from tensey.safety import ExecutionPhase, build_default_registry
from tensey.scan_report import ScanReportUnavailable, render_scan_report


def call(path, *, tool="scan", **options):
    return {"action": "call_tool", "tool": tool, "arguments": {"path": str(path), **options}}


def final(answer="Answer from the model."):
    return {"action": "final_answer", "answer": answer}


class TestScanCoverage(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.alpha = self.root / "alpha"
        self.beta = self.root / "beta"
        self.unicode = self.root / unicodedata.normalize("NFD", "dữ liệu và ảnh")
        for folder in (self.alpha, self.beta, self.unicode):
            folder.mkdir()
            (folder / "one.txt").write_text("one")
            (folder / "two.txt").write_text("two")
        self.config = load_config("fast", "medium", env_file=self.root / "missing.env")

    def run_agent(self, prompt, decisions, *, registry=None, max_steps=None, cwd=None,
                  phase=ExecutionPhase.READ_ONLY, **runner_options):
        client = Mock()
        client.chat_json.side_effect = decisions
        registry = registry if registry is not None else build_default_registry()
        runner = AgentRunner(self.config, registry, client, **runner_options)
        with patch("tensey.agent.check_hardware", return_value=SimpleNamespace(can_run_local=True)):
            result = runner.run(prompt, phase=phase, max_steps=max_steps, cwd=cwd)
        self.assertEqual(client.chat_json.call_count, len(decisions))
        return result, client

    def test_single_target_matches_equivalent_paths_using_scan_working_directory(self):
        relative = os.path.relpath(self.unicode)
        prompt = f"Scan directory '{relative}' for duplicate files."
        result, _ = self.run_agent(prompt, [call(self.unicode / "."), final()], cwd=self.beta)

        coverage, = result.scan_coverage
        self.assertEqual(coverage.status, "completed")
        self.assertEqual(coverage.target.requested_paths, (relative,))
        self.assertEqual(coverage.target.normalized_path, str(self.unicode))
        self.assertEqual(coverage.target.required_tool, "scan")
        self.assertEqual(dict(coverage.target.required_arguments), {"duplicates": True})
        evidence = result.tool_calls[coverage.evidence_call_index]
        self.assertEqual(evidence.output["root"], str(self.unicode))
        self.assertEqual(result.answer, "Answer from the model.")
        self.assertNotIn("scan_coverage", result.to_dict())

    def test_frozen_bilingual_scan_lists_keep_order_and_constraints(self):
        fixture = make_scan_pair(self.root / "supported")
        for case in load_cases(DATASETS["p1.1-v1"])["agent"]:
            with self.subTest(case=case["id"]):
                expected = case["tool_sequence"]
                decisions = [
                    call(f"./{Path(entry['arguments']['path']).name}",
                         **{key: value for key, value in entry["arguments"].items() if key != "path"})
                    for entry in expected
                ]
                result, _ = self.run_agent(case["prompt"].replace("{fixture}", fixture),
                                           decisions, registry=fixture_registry(self.config, fixture), cwd=fixture)
                self.assertTrue(same_json(json.loads(result.answer), case["expected_json"]))
                self.assertEqual(result.steps_taken, len(decisions))
                self.assertEqual([target.status for target in result.scan_coverage], ["completed"] * len(expected))
                self.assertEqual([target.evidence_call_index for target in result.scan_coverage], list(range(len(expected))))
                self.assertEqual([target.target.normalized_path for target in result.scan_coverage],
                                 [entry["arguments"]["path"].replace("{fixture}", fixture) for entry in expected])
                self.assertEqual(dict(result.scan_coverage[0].target.required_arguments),
                                 {key: value for key, value in expected[0]["arguments"].items() if key != "path"})

    def test_duplicate_calls_do_not_increase_coverage(self):
        prompt = f'Scan "{self.alpha}" and "{self.beta}"'
        result, _ = self.run_agent(prompt, [call(self.alpha), call(self.alpha)])
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual([target.status for target in result.scan_coverage], ["completed", "pending"])

        alias = self.root / "alias"
        alias.symlink_to(self.alpha, target_is_directory=True)
        prompt = f'Scan "{self.alpha}" and "{alias}"'
        result, _ = self.run_agent(prompt, [call(alias), call(self.alpha), final()])
        coverage, = result.scan_coverage
        self.assertEqual(coverage.target.requested_paths, (str(self.alpha), str(alias)))
        self.assertEqual(coverage.target.normalized_path, str(self.alpha))
        self.assertEqual(coverage.evidence_call_index, 0)
        self.assertEqual([attempt.call_index for attempt in coverage.attempts], [0, 1])

    def test_requested_order_is_distinct_from_execution_order(self):
        registry = fixture_registry(self.config, str(self.root))
        result, _ = self.run_agent("Scan alpha and beta", [call("beta"), call("alpha"), final()], registry=registry)
        self.assertEqual([item.target.requested_paths for item in result.scan_coverage], [("alpha",), ("beta",)])
        self.assertEqual([item.status for item in result.scan_coverage], ["completed", "completed"])
        self.assertEqual([item.evidence_call_index for item in result.scan_coverage], [1, 0])

    def test_mismatched_arguments_do_not_satisfy_a_target(self):
        prompt = f'Scan "{self.alpha}" with max_depth=0, top_n=2.'
        result, client = self.run_agent(prompt, [call(self.alpha, max_depth="0"), final()])
        coverage, = result.scan_coverage
        attempt, = coverage.attempts
        self.assertEqual(result.tool_calls[0].arguments["max_depth"], 0)
        self.assertEqual(coverage.status, "attempted")
        self.assertTrue(attempt.tool_succeeded)
        self.assertEqual(attempt.details, ("Required scan argument did not match: top_n",))
        self.assertIsNone(coverage.evidence_call_index)
        self.assertIn('"unmet_arguments": ["top_n"]', client.chat_json.call_args.args[1])
        self.assertIn("Unmet required arguments — top_n", result.answer)

    def test_failed_and_invalid_scan_calls_never_supply_evidence(self):
        missing = self.root / "missing"
        for path, options, error in ((missing, {}, "does not exist"),
                                     (self.alpha, {"top_n": "invalid"}, "must be an integer")):
            with self.subTest(path=path):
                result, _ = self.run_agent(f'Scan "{path}"', [call(path, **options), final()])
                coverage, = result.scan_coverage
                attempt, = coverage.attempts
                self.assertEqual(coverage.status, "failed")
                self.assertFalse(attempt.tool_succeeded)
                self.assertIsNone(coverage.evidence_call_index)
                self.assertIn(error, attempt.details[0])

    def test_truncated_and_skipped_results_do_not_supply_complete_evidence(self):
        truncated, _ = self.run_agent(f'Scan "{self.alpha}" with max_files=1.',
                                      [call(self.alpha, max_files=1), final()])
        original_scandir = os.scandir

        def fail_for_target(path):
            if path == self.beta:
                raise PermissionError("Cannot read directory")
            return original_scandir(path)

        with patch("tensey.scanner.os.scandir", side_effect=fail_for_target):
            skipped, _ = self.run_agent(f'Scan "{self.beta}"', [call(self.beta), final()])

        for result, is_truncated, detail in ((truncated, True, "Scan truncated: max_files"),
                                             (skipped, False, "Scan skipped entries: 1")):
            coverage, = result.scan_coverage
            attempt, = coverage.attempts
            self.assertEqual(coverage.status, "attempted")
            self.assertTrue(attempt.tool_succeeded)
            self.assertTrue(attempt.incomplete)
            self.assertEqual(attempt.truncated, is_truncated)
            self.assertIn(detail, attempt.details)
            self.assertIsNone(coverage.evidence_call_index)
            self.assertIn("Scan truncated" if is_truncated else "Skipped entries — 1", result.answer)

    def test_wrong_root_and_malformed_results_do_not_supply_evidence(self):
        registry = build_default_registry()
        complete = registry.execute("scan", ExecutionPhase.READ_ONLY, path=self.beta)
        for output in (complete, {"root": str(self.alpha), "truncated": False}):
            with self.subTest(output=output), patch.object(registry, "execute", return_value=output):
                result, _ = self.run_agent(f'Scan "{self.alpha}" and "{self.beta}"',
                                           [call(self.alpha), final()], registry=registry)
                alpha, beta = result.scan_coverage
                self.assertEqual((alpha.status, beta.status), ("attempted", "pending"))
                self.assertTrue(alpha.attempts[0].incomplete)
                self.assertIsNone(alpha.evidence_call_index)

    def test_observation_trimming_does_not_change_coverage(self):
        prompt = f'Scan "{self.alpha}" and "{self.beta}"'
        result, client = self.run_agent(prompt, [call(self.alpha), call(self.beta), final()], max_history_chars=440)
        final_prompt = client.chat_json.call_args.args[1].split("Tool observations:\n", 1)[1]
        self.assertIn(str(self.beta), final_prompt)
        self.assertNotIn(str(self.alpha), final_prompt)
        self.assertEqual([target.status for target in result.scan_coverage], ["completed", "completed"])

    def test_premature_final_answer_and_step_limit_leave_coverage_incomplete(self):
        prompt = f'Scan "{self.alpha}" and "{self.beta}"'
        for budget in (2, 3):
            with self.subTest(budget=budget):
                decisions = [call(self.alpha)]
                if budget == 3:
                    decisions.append(final("Both scanned. Beta has 999 files."))
                result, _ = self.run_agent(prompt, decisions, max_steps=budget)
                self.assertTrue(result.answer.startswith("Scan incomplete."))
                self.assertIn(f'Pending — "{self.beta}"', result.answer)
                self.assertNotIn("999", result.answer)
                self.assertEqual(result.steps_taken, budget - 1)
                self.assertEqual([target.status for target in result.scan_coverage], ["completed", "pending"])

    def test_frozen_bilingual_early_final_recovers_within_budget(self):
        fixture = make_scan_pair(self.root / "recovery")
        for case in load_cases(DATASETS["p1.1-v1"])["agent"]:
            if len(case["tool_sequence"]) != 2:
                continue
            with self.subTest(case=case["id"]):
                decisions = []
                for expected in case["tool_sequence"]:
                    options = expected["arguments"].copy()
                    path = options.pop("path").replace("{fixture}", fixture)
                    decisions.append(call(path, **options))
                prompt = case["prompt"].replace("{fixture}", fixture)
                registry = fixture_registry(self.config, fixture)
                partial, _ = self.run_agent(prompt, [decisions[0], final('{"reports":[]}')], registry=registry)
                self.assertEqual([item.status for item in partial.scan_coverage], ["completed", "pending"])
                self.assertTrue(partial.answer.startswith("Chưa hoàn tất" if case["language"] == "vi" else "Scan incomplete."))
                beta = Path(fixture) / "beta"
                alpha = Path(fixture) / "alpha"
                self.assertIn(str(beta), partial.answer)
                self.assertEqual(len(partial.tool_calls), 1)
                result, client = self.run_agent(
                    prompt, [decisions[0], final('{"reports":[{"observed":{"files":999,"bytes":888}}]}'), decisions[1]],
                    registry=registry, max_steps=4,
                )
                self.assertEqual([item.status for item in result.scan_coverage], ["completed", "completed"])
                self.assertEqual([record.arguments for record in result.tool_calls],
                                 [decision["arguments"] for decision in decisions])
                self.assertTrue(same_json(json.loads(result.answer), case["expected_json"]))
                self.assertEqual(result.steps_taken, 3)
                recovery = client.chat_json.call_args_list[2]
                self.assertTrue(recovery.kwargs["check_context"])
                self.assertIn(prompt, recovery.args[1])
                self.assertIn(f'"path": "{beta}"', recovery.args[1])
                self.assertNotIn(f'"path": "{alpha}"', recovery.args[1].split("Remaining scan work")[1])

    def report_prompt(self, folder):
        case = load_cases(DATASETS["p1.1-v1"])["agent"][0]
        return case["prompt"].replace("{fixture}/alpha", str(folder)).replace("min_dup_size_bytes=4096",
                                                                             "min_dup_size_bytes=1")

    def scan_decision(self, folder, **changes):
        return call(folder, **{"top_n": 2, "max_depth": 0, "duplicates": True, "exclude_hidden": True,
                               "min_dup_size_bytes": 1, **changes})

    def test_report_uses_unicode_paths_aliases_and_largest_file_tiebreak(self):
        folder = self.root / "Kho tài liệu"
        folder.mkdir()
        for name in ("ảnh gốc.bin", "bản sao.bin"):
            (folder / name).write_bytes(b"actual content")
        (folder / ".hidden").write_bytes(b"ignored" * 42)
        alias = self.root / "alias"
        alias.symlink_to(folder, target_is_directory=True)
        result, _ = self.run_agent(self.report_prompt(alias), [self.scan_decision(folder)])
        report, = json.loads(result.answer)["reports"]
        self.assertEqual(report["directory"], folder.name)
        self.assertTrue(same_json(report["observed"], {"files": 2, "bytes": 28, "truncated": False}))
        self.assertEqual(report["largest"], {"name": "bản sao.bin", "bytes": 14})
        self.assertTrue(same_json(report["duplicates"], {"groups": 1, "bytes_per_copy": 14, "reclaimable_bytes": 14,
                                                        "members": ["bản sao.bin", "ảnh gốc.bin"]}))
        self.assertTrue(same_json(report["policy"], {"hidden_included": False, "changed_files": False}))

    def test_unrepresentable_groups_keep_execution_completed(self):
        for name, contents in (("empty", ()), ("unique", (b"u", b"vv")),
                               ("same size groups", (b"a", b"a", b"b", b"b")),
                               ("different size groups", (b"a", b"a", b"bb", b"bb"))):
            with self.subTest(name=name):
                folder = self.root / name
                folder.mkdir()
                for index, content in enumerate(contents):
                    (folder / str(index)).write_bytes(content)
                result, _ = self.run_agent(self.report_prompt(folder), [self.scan_decision(folder)])
                self.assertEqual(result.scan_coverage[0].status, "completed")
                self.assertTrue(result.answer.startswith("Scan execution completed. Requested report unavailable."))

    def test_invalid_evidence_is_refused(self):
        folder = self.root / "proof"
        folder.mkdir()
        for name in ("z", "a"):
            (folder / name).write_bytes(b"data")
        result, _ = self.run_agent(self.report_prompt(folder), [self.scan_decision(folder)])
        item, = result.scan_coverage
        record, = result.tool_calls
        resolve = Path.resolve
        self.assertEqual(item.status, "completed")
        with self.assertRaises(ScanReportUnavailable):
            render_scan_report([replace(item, attempts=(replace(item.attempts[0], call_index=8),))],
                               result.tool_calls, lambda p: resolve(Path(p)))
        for alternate in (
            replace(record, tool="other"),
            replace(record, arguments={**record.arguments, "top_n": 1}),
            replace(record, error="failed"),
            replace(record, output={**record.output, "root": str(self.beta)}),
            replace(record, output={**record.output, "total_bytes": True}),
            replace(record, output={**record.output, "largest_files": []}),
            replace(record, output={**record.output, "duplicate_groups": [{"files": []}]}),
            replace(record, output={**record.output, "duplicate_wasted_bytes": 8}),
            replace(record, output={**record.output, "truncated": True}),
            replace(record, output={**record.output, "skipped_entries": 1}),
        ):
            with self.subTest(alternate=alternate), self.assertRaises(ScanReportUnavailable):
                render_scan_report([item], [alternate], lambda p: resolve(Path(p)))

    def test_structured_truncation_and_skipped_entries_still_produce_partial_execution(self):
        prompt = self.report_prompt(self.alpha).replace("and min_dup_size_bytes=1.",
                                                       "min_dup_size_bytes=1, and max_files=1.")
        result, _ = self.run_agent(prompt, [self.scan_decision(self.alpha, max_files=1), final('{"reports":[]}')])
        self.assertEqual(result.scan_coverage[0].status, "attempted")
        self.assertIn("Scan truncated", result.answer)
        self.assertTrue(result.answer.startswith("Scan incomplete."))

        original_scandir = os.scandir

        def deny_target(path):
            if path == self.alpha:
                raise PermissionError("Cannot read directory")
            return original_scandir(path)

        with patch("tensey.scanner.os.scandir", side_effect=deny_target):
            result, _ = self.run_agent(self.report_prompt(self.alpha), [self.scan_decision(self.alpha), final()])
        self.assertEqual(result.scan_coverage[0].status, "attempted")
        self.assertIn("Skipped entries — 1", result.answer)

    def test_capped_duplicate_list_does_not_prove_one_group(self):
        folder = self.root / "two groups at top one"
        folder.mkdir()
        for index, content in enumerate((b"", b"", b"a", b"a")):
            (folder / str(index)).write_bytes(content)
        prompt = self.report_prompt(folder).replace("top_n=2", "top_n=1").replace("min_dup_size_bytes=1",
                                                                                 "min_dup_size_bytes=0")
        result, _ = self.run_agent(prompt, [self.scan_decision(folder, top_n=1, min_dup_size_bytes=0)])
        self.assertEqual(len(result.tool_calls[0].output["duplicate_groups"]), 1)
        self.assertEqual(result.scan_coverage[0].status, "completed")
        self.assertIn("Requested report unavailable", result.answer)

    def test_partial_schema_uses_existing_answer_path(self):
        for original, changed in (('"changed_files":<bool>', '"changed_files":<int>'),
                                  ('"bytes":<int>', '"bytes":0'),
                                  ('"groups":<int>', '"groups":<int>,"groups":<int>')):
            with self.subTest(changed=changed):
                prompt = self.report_prompt(self.alpha).replace(original, changed)
                result, _ = self.run_agent(prompt, [self.scan_decision(self.alpha), final("Existing answer.")])
                self.assertEqual(result.answer, "Existing answer.")
                self.assertEqual(result.scan_coverage[0].status, "completed")

    def test_duplicate_with_pending_target_can_recover(self):
        prompt = f'Scan "{self.alpha}" and "{self.beta}"'
        result, _ = self.run_agent(prompt, [call(self.alpha), call(self.alpha), call(self.beta), final()],
                                  max_steps=4)
        self.assertEqual([record.output["root"] for record in result.tool_calls], [str(self.alpha), str(self.beta)])
        self.assertEqual(result.steps_taken, 4)
        self.assertEqual(result.answer, "Answer from the model.")

    def test_repeated_premature_final_answers_do_not_consume_reserved_turn(self):
        result, _ = self.run_agent(f'Scan "{self.alpha}" and "{self.beta}"', [final("Done"), final("Done again")])
        self.assertEqual(result.steps_taken, 2)
        self.assertFalse(result.tool_calls)
        self.assertTrue(result.answer.startswith("Scan incomplete."))

    def test_context_guard_in_recovery_preserves_partial_result(self):
        prompt = f'Scan "{self.alpha}" and "{self.beta}"'
        result, client = self.run_agent(prompt, [call(self.alpha), AgentContextError("too long")])
        self.assertTrue(client.chat_json.call_args.kwargs["check_context"])
        self.assertEqual(result.steps_taken, 1)
        self.assertIn("context limit", result.answer)
        self.assertEqual([item.status for item in result.scan_coverage], ["completed", "pending"])

    def test_prefetch_leaves_eligible_tool_turn_for_pending_target(self):
        with patch.object(AgentRunner, "_plan_deterministic_prefetch",
                          return_value=("scan", {"path": str(self.alpha)})):
            result, client = self.run_agent(f'Scan "{self.alpha}" and "{self.beta}"', [call(self.beta), final()])
            partial, _ = self.run_agent(f'Scan "{self.alpha}" and "{self.beta}"', [], max_steps=1)
        self.assertEqual([record.step for record in result.tool_calls], [0, 1])
        self.assertIn(f'"path": "{self.beta}"', client.chat_json.call_args_list[0].args[1])
        self.assertEqual(result.answer, "Answer from the model.")
        self.assertEqual(partial.steps_taken, 0)
        self.assertEqual([item.status for item in partial.scan_coverage], ["completed", "pending"])

    def test_ambiguous_requests_continue_without_mandatory_targets(self):
        for prompt in ("Scan everything", "Scan the current directory", 'Scan "alpha" or "beta"',
                       'Scan "alpha" with unknown_option=1', 'Scan "alpha" and choose another folder',
                       'Scan "alpha" and "beta" except the backups', 'Scan "alpha"; then scan "beta"'):
            with self.subTest(prompt=prompt):
                result, _ = self.run_agent(prompt, [final()])
                self.assertEqual(result.scan_coverage, ())
                self.assertEqual(result.answer, "Answer from the model.")

    def test_unsupported_and_disallowed_tool_calls_never_supply_coverage(self):
        prompt = f'Scan "{self.alpha}"'
        for tool in ("unknown_tool", "move_to_trash", "man_lookup"):
            with self.subTest(tool=tool):
                result, _ = self.run_agent(prompt, [call(self.alpha, tool=tool), final()])
                coverage, = result.scan_coverage
                self.assertEqual(coverage.status, "pending")
                self.assertFalse(result.tool_calls)

        registry = fixture_registry(self.config, str(self.beta))
        result, _ = self.run_agent(prompt, [call(self.alpha), final()], registry=registry)
        coverage, = result.scan_coverage
        self.assertEqual(coverage.status, "failed")
        self.assertIn("limited to the temporary fixture", coverage.attempts[0].details[0])
        self.assertIsNone(coverage.evidence_call_index)

        result, _ = self.run_agent(prompt, [call(self.alpha), final()], phase=ExecutionPhase.CONFIRM_REQUIRED)
        self.assertEqual(result.scan_coverage, ())
        self.assertIsNone(result.tool_calls[0].error)

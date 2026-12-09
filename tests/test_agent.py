"""Unit tests for Phase 4 ToolRegistry extensions, router, bounded agent loop, CLI ask, and offline eval."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from evals.run_eval import DEFAULT_CASES_PATH, run_offline_eval
from tensey.agent import (
    AgentRunner,
    FINAL_ANSWER_SCHEMA,
    HardwareGuardError,
    compact_tool_output,
    route_tools,
)
from tensey.cli import _interactive_confirm_trash, main
from tensey.config import load_config
from tensey.hardware import HardwareStatus
from tensey.safety import ExecutionPhase, SafetyViolationError, build_default_registry


def _healthy_hw() -> HardwareStatus:
    return HardwareStatus(
        cpu_temp_c=52.0,
        temp_source="x86_pkg_temp",
        avail_ram_mb=8000,
        total_ram_mb=16000,
        can_run_local=True,
        reason="Hardware within safe thermal and memory limits.",
        thermal_guard_active=True,
    )


def _overheat_hw() -> HardwareStatus:
    return HardwareStatus(
        cpu_temp_c=88.0,
        temp_source="x86_pkg_temp",
        avail_ram_mb=8000,
        total_ram_mb=16000,
        can_run_local=False,
        reason="CPU temperature (88.0C via x86_pkg_temp) reached limit (82.0C).",
        thermal_guard_active=True,
    )


class TestBuiltInRegistryTools(unittest.TestCase):
    def test_phase_visibility_and_schemas(self) -> None:
        reg = build_default_registry()
        ro_tools = {t.name: t for t in reg.list_tools(ExecutionPhase.READ_ONLY)}
        self.assertEqual(
            set(ro_tools),
            {"scan", "hardware_status", "evaluate_command_risk", "man_lookup"},
        )
        self.assertIsNone(reg.get("move_to_trash", ExecutionPhase.READ_ONLY))

        confirm_tools = {t.name: t for t in reg.list_tools(ExecutionPhase.CONFIRM_REQUIRED)}
        self.assertIn("move_to_trash", confirm_tools)
        for spec in confirm_tools.values():
            self.assertEqual(spec.parameters_schema.get("type"), "object")

        with self.assertRaises(SafetyViolationError):
            reg.execute("move_to_trash", ExecutionPhase.READ_ONLY, paths=["/tmp/x"])

    def test_evaluate_command_risk_and_fail_closed_trash(self) -> None:
        reg = build_default_registry()
        risk_out = reg.execute(
            "evaluate_command_risk",
            ExecutionPhase.READ_ONLY,
            command="ls\nrm -rf ~",
        )
        self.assertTrue(risk_out["locked"])
        self.assertEqual(risk_out["risk_level"], "high")

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "temp.txt"
            f.write_text("keep")
            with mock.patch("tensey.safety.shutil.which", return_value="/usr/bin/gio"):
                out = reg.execute(
                    "move_to_trash",
                    ExecutionPhase.CONFIRM_REQUIRED,
                    paths=[str(f)],
                )
            self.assertEqual(out["trashed"], [])
            self.assertFalse(out["confirmed"])
            self.assertTrue(f.exists())


class TestRuleRouterAndCompaction(unittest.TestCase):
    def test_route_tools_respects_phase_and_bilingual_intents(self) -> None:
        reg = build_default_registry()
        ro = reg.list_tools(ExecutionPhase.READ_ONLY)
        confirm = reg.list_tools(ExecutionPhase.CONFIRM_REQUIRED)

        self.assertEqual(route_tools("Scan ./logs for duplicate files", ro), ["scan"])
        self.assertEqual(route_tools("Quét thư mục hiện tại xem dung lượng", ro), ["scan"])
        self.assertEqual(route_tools("Check CPU temperature and RAM", ro), ["hardware_status"])
        self.assertEqual(route_tools("Kiểm tra nhiệt độ CPU và bộ nhớ", ro), ["hardware_status"])
        self.assertIn("evaluate_command_risk", route_tools("Is `ls; rm -rf /` safe?", ro))
        self.assertEqual(route_tools("Check manpage for chmod flags", ro)[0], "man_lookup")

        # Mutating trash tool must never be routed in READ_ONLY.
        self.assertNotIn("move_to_trash", route_tools("Delete old.log right now", ro))
        self.assertNotIn("move_to_trash", route_tools("Xóa file old.log giúp tôi", ro))

        # In CONFIRM_REQUIRED, direct trash requests route to move_to_trash.
        self.assertEqual(route_tools("Move ./old.log to trash", confirm), ["move_to_trash"])
        self.assertEqual(route_tools("Chuyển ./old.log vào thùng rác", confirm), ["move_to_trash"])

    def test_compact_tool_output_bounds_size(self) -> None:
        huge_man = {"binary": "tar", "found": True, "excerpt": "A" * 5000}
        compacted = compact_tool_output("man_lookup", huge_man, max_chars=400)
        self.assertLessEqual(len(compacted), 400)
        self.assertIn("truncated", compacted)

        big_scan = {
            "root": "/tmp/demo",
            "files_scanned": 500,
            "dirs_scanned": 20,
            "total_bytes": 123456,
            "duplicate_wasted_bytes": 1000,
            "truncated": False,
            "truncated_reason": None,
            "largest_files": [{"path": f"/tmp/demo/f{i}.bin", "size_bytes": i * 10} for i in range(10)],
            "duplicate_groups": [],
            "cleanup_candidates": [],
        }
        compact_scan = compact_tool_output("scan", big_scan, max_chars=700)
        parsed = json.loads(compact_scan)
        self.assertEqual(len(parsed["largest_files"]), 3)
        self.assertEqual(parsed["largest_files"][0]["path"], "f0.bin")


class TestAgentRunner(unittest.TestCase):
    def _make_config(self, tmp: str):
        return load_config("fast", env_file=Path(tmp) / "missing.env")

    def test_tool_call_then_final_answer_preserves_deterministic_risk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            reg = build_default_registry(config=cfg)
            mock_client = mock.MagicMock()
            mock_client.chat_json.side_effect = [
                {
                    "action": "call_tool",
                    "tool": "evaluate_command_risk",
                    "arguments": {"command": "ls; rm -rf /", "ignored_extra": 123},
                    "answer": None,
                },
                {
                    "action": "final_answer",
                    "tool": None,
                    "arguments": {},
                    "answer": "High risk: the command chains rm -rf / after ls.",
                },
            ]
            runner = AgentRunner(cfg, reg, mock_client)
            with mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()):
                result = runner.run("Is `ls; rm -rf /` safe?", phase=ExecutionPhase.READ_ONLY, max_steps=3)

            self.assertEqual(result.phase, "read_only")
            self.assertEqual(result.steps_taken, 2)
            self.assertEqual(len(result.tool_calls), 1)
            self.assertEqual(result.tool_calls[0].tool, "evaluate_command_risk")
            self.assertIsNotNone(result.deterministic_risk)
            self.assertEqual(result.deterministic_risk["risk_level"], "high")
            self.assertTrue(result.deterministic_risk["locked"])

    def test_duplicate_tool_call_forces_final_synthesis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            reg = build_default_registry(config=cfg)
            mock_client = mock.MagicMock()
            mock_client.chat_json.side_effect = [
                {"action": "call_tool", "tool": "hardware_status", "arguments": {}, "answer": None},
                {"action": "call_tool", "tool": "hardware_status", "arguments": {}, "answer": None},
                {"answer": "CPU is 52C and RAM is healthy."},
            ]
            runner = AgentRunner(cfg, reg, mock_client)
            with (
                mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                mock.patch("tensey.hardware.check_hardware", return_value=_healthy_hw()),
            ):
                result = runner.run("Check CPU temp", max_steps=4)

            self.assertEqual(len(result.tool_calls), 1)
            self.assertEqual(result.steps_taken, 3)
            self.assertEqual(mock_client.chat_json.call_args_list[2].args[2], FINAL_ANSWER_SCHEMA)
            self.assertIn("52C", result.answer)

    def test_hardware_guard_checked_before_every_llm_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            reg = build_default_registry(config=cfg)
            mock_client = mock.MagicMock()
            mock_client.chat_json.return_value = {
                "action": "call_tool",
                "tool": "hardware_status",
                "arguments": {},
                "answer": None,
            }
            runner = AgentRunner(cfg, reg, mock_client)
            # Pre-start OK, step 1 OK, step 2 overheated -> must abort before 2nd chat_json.
            with (
                mock.patch(
                    "tensey.agent.check_hardware",
                    side_effect=[_healthy_hw(), _healthy_hw(), _overheat_hw()],
                ),
                mock.patch("tensey.hardware.check_hardware", return_value=_healthy_hw()),
            ):
                with self.assertRaises(HardwareGuardError):
                    runner.run("Check CPU temp", max_steps=3)
            self.assertEqual(mock_client.chat_json.call_count, 1)


class TestCliAskAndOfflineEval(unittest.TestCase):
    def test_cli_ask_defaults_read_only_and_handles_guard_exit_2(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.hardware.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.cli.LlamaServerClient") as mock_cls,
            redirect_stdout(stdout),
        ):
            mock_cls.return_value.chat_json.side_effect = [
                {"action": "call_tool", "tool": "hardware_status", "arguments": {}, "answer": None},
                {"action": "final_answer", "tool": None, "arguments": {}, "answer": "CPU temp is 52C."},
            ]
            rc = main(["ask", "Check CPU temperature"])

        self.assertEqual(rc, 0)
        data = json.loads(stdout.getvalue())
        self.assertEqual(data["phase"], "read_only")
        self.assertEqual(data["tool_calls"][0]["tool"], "hardware_status")

        stderr = io.StringIO()
        with (
            mock.patch("tensey.agent.check_hardware", return_value=_overheat_hw()),
            redirect_stderr(stderr),
        ):
            rc_blocked = main(["ask", "Check CPU temperature"])
        self.assertEqual(rc_blocked, 2)
        self.assertIn("Blocked by hardware guard", stderr.getvalue())

    def test_interactive_confirm_trash_prompts_on_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "old.log"
            p.write_text("bye")
            stderr = io.StringIO()
            with mock.patch("sys.stdin", io.StringIO("y\n")), redirect_stderr(stderr):
                self.assertTrue(_interactive_confirm_trash([p]))
            self.assertIn(str(p), stderr.getvalue())

            stderr2 = io.StringIO()
            with mock.patch("sys.stdin", io.StringIO("n\n")), redirect_stderr(stderr2):
                self.assertFalse(_interactive_confirm_trash([p]))

    def test_cli_ask_allow_confirm_trash_respects_user_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = (Path(tmp) / "old.log").resolve()
            target.write_text("trash me")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                mock.patch("tensey.safety.shutil.which", return_value="/usr/bin/gio"),
                mock.patch("tensey.safety.subprocess.run") as mock_gio,
                mock.patch("tensey.cli.LlamaServerClient") as mock_cls,
                mock.patch("sys.stdin", io.StringIO("y\n")),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                mock_cls.return_value.chat_json.side_effect = [
                    {
                        "action": "call_tool",
                        "tool": "move_to_trash",
                        "arguments": {"paths": [str(target)]},
                        "answer": None,
                    },
                    {
                        "action": "final_answer",
                        "tool": None,
                        "arguments": {},
                        "answer": f"Moved {target.name} to Trash.",
                    },
                ]
                rc = main(["ask", f"Move {target} to trash", "--allow-confirm"])

            self.assertEqual(rc, 0)
            data = json.loads(stdout.getvalue())
            self.assertEqual(data["phase"], "confirm_required")
            self.assertTrue(data["tool_calls"][0]["output"]["confirmed"])
            mock_gio.assert_called_once_with(
                ["gio", "trash", "--", str(target)],
                check=True,
                capture_output=True,
                text=True,
            )

    def test_offline_eval_passes_all_cases(self) -> None:
        cases = json.loads(DEFAULT_CASES_PATH.read_text(encoding="utf-8"))
        summary = run_offline_eval(cases)
        self.assertEqual(summary["total_cases"], 28)
        self.assertEqual(summary["passed_cases"], 28, msg=f"Offline failures: {summary['failures']}")


if __name__ == "__main__":
    unittest.main()

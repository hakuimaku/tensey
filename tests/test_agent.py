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
        self.assertNotIn("command_info", risk_out)

        with mock.patch(
            "tensey.safety.lookup_manpage",
            return_value={
                "binary": "lut",
                "installed": True,
                "binary_path": "/usr/local/bin/lut",
                "source": "--help",
                "tried": ["man", "--help"],
                "found": True,
                "excerpt": "Linux Utility Toolkit",
            },
        ):
            risk_with_info = reg.execute(
                "evaluate_command_risk",
                ExecutionPhase.READ_ONLY,
                command="lut",
                include_info=True,
            )
        self.assertEqual(risk_with_info["command_info"]["source"], "--help")
        self.assertTrue(risk_with_info["command_info"]["found"])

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

    def test_man_lookup_fallback_chain_man_help_h_whatis(self) -> None:
        import subprocess
        from tensey.safety import lookup_manpage

        def _cp(cmd: list[str], rc: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(args=cmd, returncode=rc, stdout=stdout, stderr=stderr)

        with mock.patch("tensey.safety.shutil.which", return_value="/home/user/.local/bin/lut"):
            # Case 1: man fails, --help succeeds
            with mock.patch(
                "tensey.safety.subprocess.run",
                side_effect=[
                    _cp(["man"], 16, stderr="No manual entry for lut"),
                    _cp(["lut", "--help"], 0, stdout="usage: lut [-h] COMMAND\nLinux Utility Toolkit"),
                ],
            ):
                res = lookup_manpage("lut")
            self.assertTrue(res["found"])
            self.assertTrue(res["installed"])
            self.assertEqual(res["source"], "--help")
            self.assertEqual(res["tried"], ["man", "--help"])
            self.assertIn("Linux Utility Toolkit", res["excerpt"])

            # Case 2: man fails, --help rejected as unrecognized option, -h succeeds
            with mock.patch(
                "tensey.safety.subprocess.run",
                side_effect=[
                    _cp(["man"], 16),
                    _cp(["lut", "--help"], 2, stderr="lut: unrecognized option '--help'"),
                    _cp(["lut", "-h"], 0, stdout="lut - short help"),
                ],
            ):
                res_h = lookup_manpage("lut")
            self.assertTrue(res_h["found"])
            self.assertEqual(res_h["source"], "-h")
            self.assertEqual(res_h["tried"], ["man", "--help", "-h"])

            # Case 3: man, --help, -h fail, whatis succeeds
            with mock.patch(
                "tensey.safety.subprocess.run",
                side_effect=[
                    _cp(["man"], 16),
                    _cp(["lut", "--help"], 1),
                    _cp(["lut", "-h"], 1),
                    _cp(["whatis"], 0, stdout="lut (1) - utility toolkit"),
                ],
            ):
                res_whatis = lookup_manpage("lut")
            self.assertTrue(res_whatis["found"])
            self.assertEqual(res_whatis["source"], "whatis")
            self.assertEqual(res_whatis["tried"], ["man", "--help", "-h", "whatis"])

            # Case 4: include_help=False only tries man
            with mock.patch(
                "tensey.safety.subprocess.run",
                side_effect=[_cp(["man"], 16)],
            ):
                res_man_only = lookup_manpage("lut", include_help=False)
            self.assertFalse(res_man_only["found"])
            self.assertEqual(res_man_only["tried"], ["man"])

            # Case 5: --help timeout skips -h and falls back to whatis
            with mock.patch(
                "tensey.safety.subprocess.run",
                side_effect=[
                    _cp(["man"], 16),
                    subprocess.TimeoutExpired(cmd=["lut", "--help"], timeout=6.0),
                    _cp(["whatis"], 0, stdout="lut (1) - fallback after timeout"),
                ],
            ):
                res_timeout = lookup_manpage("lut")
            self.assertTrue(res_timeout["found"])
            self.assertEqual(res_timeout["source"], "whatis")
            self.assertEqual(res_timeout["tried"], ["man", "--help", "whatis"])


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
        self.assertEqual(route_tools("what is lut command", ro)[0], "man_lookup")
        self.assertEqual(route_tools("what does lut do", ro)[0], "man_lookup")
        self.assertEqual(route_tools("lệnh lut làm gì", ro)[0], "man_lookup")
        self.assertEqual(route_tools("Compare lut, markitdown, and wallpaper_set.sh", ro)[0], "man_lookup")
        self.assertEqual(route_tools("So sánh lut và markitdown", ro)[0], "man_lookup")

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
        return load_config("1.5b", "medium", env_file=Path(tmp) / "missing.env")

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

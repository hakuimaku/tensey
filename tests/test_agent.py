"""Unit tests for Phase 4 ToolRegistry extensions, router, bounded agent loop, CLI ask, and offline eval."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest import mock

from evals.run_eval import DEFAULT_CASES_PATH, run_offline_eval
from tensey.agent import (
    AgentRunner,
    FINAL_ANSWER_SCHEMA,
    HardwareGuardError,
    _sanitize_tool_arguments,
    compact_tool_output,
    route_tools,
)
from tensey.cli import _interactive_confirm_trash, main
from tensey.config import load_config
from tensey.hardware import HardwareStatus
from tensey.llm_client import AgentContextError, LlamaServerClient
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
            {
                "scan",
                "hardware_status",
                "evaluate_command_risk",
                "man_lookup",
                "get_datetime",
                "system_hardware",
                "system_software",
                "hakuspace_info",
                "hakuspace_settings",
                "process_top",
                "service_status",
            },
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
        self.assertEqual(route_tools("what is lut command", ro), ["man_lookup"])
        self.assertEqual(route_tools("what does lut do", ro), ["man_lookup"])
        self.assertEqual(route_tools("what lut and markitdown command do", ro), ["man_lookup"])
        self.assertEqual(route_tools("lệnh lut làm gì", ro), ["man_lookup"])
        self.assertEqual(route_tools("cái tool lut là làm j", ro), ["man_lookup"])
        self.assertEqual(route_tools("lut lam j", ro), ["man_lookup"])
        self.assertEqual(route_tools("cái tool git là làm j", ro), ["man_lookup"])
        self.assertEqual(route_tools("Compare lut, markitdown, and wallpaper_set.sh", ro)[0], "man_lookup")
        self.assertEqual(route_tools("So sánh lut và markitdown", ro)[0], "man_lookup")

        # Mutating trash tool must never be routed in READ_ONLY.
        self.assertNotIn("move_to_trash", route_tools("Delete old.log right now", ro))
        self.assertNotIn("move_to_trash", route_tools("Xóa file old.log giúp tôi", ro))

        # In CONFIRM_REQUIRED, direct trash requests route to move_to_trash.
        self.assertEqual(route_tools("Move ./old.log to trash", confirm), ["move_to_trash"])
        self.assertEqual(route_tools("Chuyển ./old.log vào thùng rác", confirm), ["move_to_trash"])

    def test_conversation_bypasses_command_lookup_without_hiding_technical_requests(self) -> None:
        tools = build_default_registry().list_tools(ExecutionPhase.READ_ONLY)

        for prompt in (
            "What are you?", "Hey Tensey, what are you up to today?", "What is Tensey?",
            "Bạn là gì?", "Chào Tensey, bạn có thể làm gì?",
            "Bạn nhớ biệt danh mình kể hôm qua là gì không?",
            "btw what are u, gng?", "bro who r u?", "ê bro, ban la j?",
            "ê bro đang lm j", "bro có thể làm việc j", "btw what can u do?",
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(route_tools(prompt, tools), [])

        self.assertEqual(route_tools("Hi, can you check my RAM?", tools), ["hardware_status"])
        self.assertEqual(route_tools("ê bro, kiểm tra RAM hộ", tools), ["hardware_status"])
        self.assertIn("man_lookup", route_tools("What are you? Also explain the ls command.", tools))
        self.assertIn("man_lookup", route_tools("Bạn có nhớ lệnh lut làm gì không?", tools))

    def test_compact_tool_output_bounds_size(self) -> None:
        huge_man = {"binary": "tar", "found": True, "excerpt": "A" * 5000}
        compacted = compact_tool_output("man_lookup", huge_man, max_chars=400)
        self.assertLessEqual(len(compacted), 400)
        self.assertIn("truncated", compacted)

    def test_detailed_man_compaction_keeps_option_descriptions_intact(self) -> None:
        output = {
            "binary": "markitdown",
            "found": True,
            "excerpt": (
                "usage: markitdown FILE\nConvert files to Markdown.\n"
                "options:\n  -h, --help  Show help and exit.\n"
                "  -o FILE   Save the result.\n"
                "            Defaults to stdout if omitted.\n"
                "  --use-cu  Use Azure Content Understanding.\n"
                "            Requires --cu-endpoint or its environment variable.\n"
            ),
        }
        request = "What does markitdown do in detail?"
        full = compact_tool_output("man_lookup", output, detail_request=request)
        requested_help = compact_tool_output("man_lookup", output, detail_request="Explain the --help option.")
        cutoff = full.index("\n--use-cu")
        budget = cutoff + len("\n... [truncated]\n--use-cu")

        compact = compact_tool_output("man_lookup", output, max_chars=budget, detail_request=request)

        self.assertEqual(compact, full[:cutoff] + "\n... [truncated]")
        self.assertLessEqual(len(compact), budget)
        self.assertNotIn("--help", full)
        self.assertIn("--help", requested_help)

    def test_command_overview_keeps_purpose_and_documented_subcommands(self) -> None:
        compacted = compact_tool_output(
            "man_lookup",
            {
                "binary": "lut",
                "found": True,
                "excerpt": (
                    "usage: lut COMMAND\nLinux Utility Toolkit\noptions:\n  --version   Show version\n"
                    "subcommands:\n  COMMAND\n    help     Show command help\n"
                    "    wifi     Manage Wi-Fi connections. [help only; not\n"
                    "             implemented]\n    search   Search file contents\n"
                    "    file     Inspect files\n    archive  Inspect archives\n"
                    "Exit codes:\n  0   success\n"
                ),
            },
            command_overview=True,
        )

        self.assertIn("Linux Utility Toolkit", compacted)
        self.assertIn("search: Search file contents", compacted)
        self.assertIn("file: Inspect files", compacted)
        self.assertNotIn("wifi", compacted)
        self.assertNotIn("--version", compacted)
        self.assertNotIn("Exit codes", compacted)

        padded_man = {
            "binary": "hyprctl",
            "installed": True,
            "binary_path": "/usr/sbin/hyprctl",
            "source": "man",
            "found": True,
            "excerpt": (
                "hyprctl(1)                  hyprctl User Manual                  hyprctl(1)\n\n"
                "     dispatch\n"
                "            Call a dispatcher.\n\n"
                "     INFO COMMANDS\n"
                "            monitors\n"
            ),
        }
        compressed = compact_tool_output("man_lookup", padded_man, max_chars=400)
        self.assertNotIn("    ", compressed)
        self.assertNotIn("\n\n", compressed)
        self.assertIn("INFO COMMANDS", compressed)
        self.assertIn("monitors", compressed)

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

    def test_oversized_unicode_tool_result_stops_before_follow_up_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            client = mock.MagicMock()
            client.chat_json.return_value = {
                "action": "call_tool", "tool": "scan", "arguments": {"path": tmp}, "answer": None,
            }
            registry = build_default_registry(config=cfg)
            events = []

            def record(event, payload):
                events.append((event, payload))

            runner = AgentRunner(cfg, registry, client, max_tool_output_chars=320, event_fn=record)
            path = f"{tmp}/{'đường dẫn có dấu ' * 40}"
            with (
                mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                mock.patch.object(registry, "execute", return_value={"root": path}) as execute,
                self.assertRaisesRegex(AgentContextError, "scan tool ran.+observation limit"),
            ):
                runner.run(f'Scan "{tmp}" for duplicate files')

        client.chat_json.assert_called_once()
        self.assertTrue(client.chat_json.call_args.kwargs["check_context"])
        execute.assert_called_once_with("scan", ExecutionPhase.READ_ONLY, path=tmp)
        self.assertEqual([(payload["ok"], payload["error"]) for event, payload in events if event == "tool_end"],
                         [(True, None)])

    def test_sanitize_tool_arguments_coerces_and_validates_types(self) -> None:
        reg = build_default_registry()
        scan_spec = reg.get("scan", ExecutionPhase.READ_ONLY)
        self.assertIsNotNone(scan_spec)
        assert scan_spec is not None

        cleaned = _sanitize_tool_arguments(
            scan_spec,
            {
                "path": "/tmp/demo",
                "top_n": "10",
                "max_depth": "1",
                "duplicates": "true",
                "exclude_hidden": "false",
                "min_dup_size_bytes": "1048576",
                "max_files": "null",
                "timeout_s": "2.5",
            },
        )
        self.assertEqual(
            cleaned,
            {
                "path": "/tmp/demo",
                "top_n": 10,
                "max_depth": 1,
                "duplicates": True,
                "exclude_hidden": False,
                "min_dup_size_bytes": 1048576,
                "max_files": None,
                "timeout_s": 2.5,
            },
        )
        self.assertIs(type(cleaned["max_depth"]), int)
        self.assertIs(type(cleaned["duplicates"]), bool)

        for bad_args in (
            {"path": "/tmp/demo", "max_depth": "deep"},
            {"path": "/tmp/demo", "top_n": True},
            {"path": "/tmp/demo", "timeout_s": "nan"},
            {"path": "/tmp/demo", "duplicates": "maybe"},
            {"path": 123},
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_args}"):
                _sanitize_tool_arguments(scan_spec, bad_args)

        trash_spec = reg.get("move_to_trash", ExecutionPhase.CONFIRM_REQUIRED)
        self.assertIsNotNone(trash_spec)
        assert trash_spec is not None
        self.assertEqual(
            _sanitize_tool_arguments(trash_spec, {"paths": "/tmp/a.txt"}),
            {"paths": ["/tmp/a.txt"]},
        )
        with self.assertRaises(ValueError):
            _sanitize_tool_arguments(trash_spec, {"paths": [123]})

    def test_scan_with_stringified_max_depth_succeeds_without_type_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "hello.txt").write_text("hello", encoding="utf-8")
            cfg = self._make_config(tmp)
            reg = build_default_registry(config=cfg)
            mock_client = mock.MagicMock()
            mock_client.chat_json.side_effect = [
                {
                    "action": "call_tool",
                    "tool": "scan",
                    "arguments": {
                        "path": tmp,
                        "top_n": 10,
                        "max_depth": "1",
                        "duplicates": True,
                        "exclude_hidden": True,
                        "min_dup_size_bytes": 1048576,
                        "max_files": 50,
                        "timeout_s": 60,
                    },
                    "answer": None,
                },
                {
                    "action": "final_answer",
                    "tool": None,
                    "arguments": {},
                    "answer": "Scanned directory successfully: 1 file found.",
                },
            ]
            runner = AgentRunner(cfg, reg, mock_client)
            with mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()):
                result = runner.run(f"scan check this folder: {tmp}", max_steps=4)

            self.assertEqual(len(result.tool_calls), 1)
            self.assertIsNone(result.tool_calls[0].error)
            self.assertEqual(result.tool_calls[0].arguments["max_depth"], 1)
            self.assertEqual(result.tool_calls[0].output["files_scanned"], 1)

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

            meta = result.to_dict()["meta"]
            self.assertEqual(meta["model"], "fast")
            self.assertEqual(meta["level"], "medium")
            self.assertEqual(meta["profile"], "fast/medium")
            self.assertEqual(len(meta["llm_turn_timings_s"]), 2)
            self.assertGreaterEqual(meta["inference_time_s"], 0.0)
            self.assertGreaterEqual(meta["total_time_s"], meta["inference_time_s"])

    def test_agent_runner_emits_working_logs_and_tracks_timings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            reg = build_default_registry(config=cfg)
            mock_client = mock.MagicMock()
            mock_client.chat_json.side_effect = [
                {"action": "call_tool", "tool": "hardware_status", "arguments": {}, "answer": None},
                {"action": "final_answer", "tool": None, "arguments": {}, "answer": "CPU is 52C."},
            ]
            logs: list[str] = []
            runner = AgentRunner(cfg, reg, mock_client, log_fn=logs.append, prefetch=False)
            # Monotonic timestamps: run_start, t_server, server_done, llm1_start, llm1_end,
            # tool1_start, tool1_end, llm2_start, llm2_end, finish
            ticks = iter([100.0, 100.1, 100.6, 101.0, 103.5, 103.6, 103.8, 104.0, 105.25, 105.5])
            with (
                mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                mock.patch("tensey.hardware.check_hardware", return_value=_healthy_hw()),
                mock.patch("tensey.agent.time.monotonic", side_effect=lambda: next(ticks)),
            ):
                result = runner.run("Check CPU temp", max_steps=3)

            meta = result.to_dict()["meta"]
            self.assertEqual(meta["model"], "fast")
            self.assertEqual(meta["level"], "medium")
            self.assertEqual(meta["profile"], "fast/medium")
            self.assertEqual(meta["llm_turn_timings_s"], [2.5, 1.25])
            self.assertEqual(meta["inference_time_s"], 3.75)
            self.assertEqual(meta["total_time_s"], 5.5)

            joined = "\n".join(logs)
            self.assertIn("profile=fast/medium", joined)
            self.assertIn("llama-server ready", joined)
            self.assertIn("step 1/3: call_tool hardware_status", joined)
            self.assertIn("step 1/3: hardware_status ok", joined)
            self.assertIn("compacted=", joined)
            self.assertIn("step 2/3: final_answer", joined)
            self.assertIn("done: steps=2 inference=3.750s total=5.500s", joined)

    def test_deterministic_prefetch_skips_tool_decision_turn_for_single_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            reg = build_default_registry(config=cfg)
            mock_client = mock.MagicMock()
            mock_client.chat_json.return_value = {"answer": "hyprctl controls Hyprland."}
            logs: list[str] = []
            runner = AgentRunner(cfg, reg, mock_client, log_fn=logs.append)
            with (
                mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                mock.patch(
                    "tensey.safety.lookup_manpage",
                    return_value={
                        "binary": "hyprctl",
                        "installed": True,
                        "binary_path": "/usr/sbin/hyprctl",
                        "source": "man",
                        "tried": ["man"],
                        "found": True,
                        "excerpt": "hyprctl - controls Hyprland",
                    },
                ),
            ):
                result = runner.run("what does hyprctl do", max_steps=3)

            self.assertEqual(result.steps_taken, 1)
            self.assertEqual(mock_client.chat_json.call_count, 1)
            self.assertEqual(mock_client.chat_json.call_args.args[2], FINAL_ANSWER_SCHEMA)
            self.assertEqual(len(result.tool_calls), 1)
            self.assertEqual(result.tool_calls[0].step, 0)
            self.assertEqual(result.tool_calls[0].tool, "man_lookup")
            self.assertEqual(result.tool_calls[0].arguments, {"command": "hyprctl"})
            self.assertEqual(len(result.meta.llm_turn_timings_s), 1)
            self.assertIn("prefetch: man_lookup ok", "\n".join(logs))

            # Multi-command comparison must NOT trigger single-target prefetch.
            self.assertIsNone(
                runner._plan_deterministic_prefetch("Compare lut, markitdown, and wallpaper_set.sh", ["man_lookup"])
            )
            self.assertIsNone(
                runner._plan_deterministic_prefetch("So sánh lut và markitdown", ["man_lookup"])
            )

    def test_missing_man_target_in_draft_answer_forces_final_synthesis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            mock_client = mock.MagicMock()
            mock_client.chat_json.side_effect = [
                {"action": "call_tool", "tool": "man_lookup", "arguments": {"command": "lut"}, "answer": None},
                {"action": "call_tool", "tool": "man_lookup", "arguments": {"command": "markitdown"}, "answer": None},
                {
                    "action": "final_answer",
                    "tool": None,
                    "arguments": {},
                    "answer": "lut is the Linux Utility Toolkit.",
                },
                {
                    "lut": "Linux Utility Toolkit for simplified Linux CLI operations.",
                    "markitdown": "Converts various file formats to Markdown.",
                },
            ]
            logs: list[str] = []
            with (
                mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                mock.patch(
                    "tensey.safety.lookup_manpage",
                    side_effect=[
                        {
                            "binary": "lut",
                            "installed": True,
                            "binary_path": "/home/u/.local/bin/lut",
                            "source": "--help",
                            "tried": ["man", "--help"],
                            "found": True,
                            "excerpt": "Linux Utility Toolkit",
                        },
                        {
                            "binary": "markitdown",
                            "installed": True,
                            "binary_path": "/usr/sbin/markitdown",
                            "source": "--help",
                            "tried": ["man", "--help"],
                            "found": True,
                            "excerpt": "Convert various file formats to markdown.",
                        },
                    ],
                ),
            ):
                reg = build_default_registry(config=cfg)
                runner = AgentRunner(cfg, reg, mock_client, log_fn=logs.append)
                result = runner.run("what lut and markitdown command do", max_steps=4)

            self.assertEqual(result.steps_taken, 4)
            self.assertEqual(mock_client.chat_json.call_count, 4)
            final_sys_prompt = mock_client.chat_json.call_args_list[3].args[0]
            final_schema = mock_client.chat_json.call_args_list[3].args[2]
            self.assertIn("lut, markitdown", final_sys_prompt)
            self.assertEqual(final_schema["required"], ["lut", "markitdown"])
            self.assertIn("lut", result.answer)
            self.assertIn("markitdown", result.answer)
            self.assertIn("omitted ['markitdown']", "\n".join(logs))

    def test_colloquial_vietnamese_command_lookup_uses_one_model_turn(self) -> None:
        for prompt, command in (
            ("cái tool lut là làm j", "lut"),
            ("cai tool LUT la lam j", "LUT"),
        ):
            with self.subTest(prompt=prompt), tempfile.TemporaryDirectory() as tmp:
                cfg = self._make_config(tmp)
                client = mock.MagicMock()
                client.chat_json.return_value = {"answer": f"{command} là một bộ công cụ Linux."}
                with (
                    mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                    mock.patch(
                        "tensey.safety.lookup_manpage",
                        return_value={"binary": command, "found": True, "excerpt": "Linux toolkit"},
                    ) as lookup,
                ):
                    runner = AgentRunner(cfg, build_default_registry(config=cfg), client)
                    result = runner.run(prompt)

                lookup.assert_called_once_with(command=command)
                client.chat_json.assert_called_once()
                self.assertEqual(result.steps_taken, 1)
                self.assertEqual(result.tool_calls[0].step, 0)
                self.assertIn("bằng tiếng Việt", client.chat_json.call_args.args[0])
                self.assertIn(prompt, client.chat_json.call_args.args[1])

    def test_lookup_detail_controls_the_answer_without_an_extra_lookup_turn(self) -> None:
        excerpt = (
            "usage: markitdown filename\nConvert files to Markdown.\n"
            "EXAMPLE:\n    markitdown example.pdf\n    OR\n    markitdown example.pdf -o example.md\n"
            "options:\n  --output FILE   Save Markdown to a file.\n"
            "  --use-cu       Use Azure Content Understanding.\n"
            "                 Requires --cu-endpoint.\n"
            "  --cu-analyzer ID  Optional analyzer. Defaults to auto-selection.\n"
        )
        for prompt, name, detail, expected_instruction in (
            ("cái lệnh markitdown là làm gì", "markitdown", False, "Trong một hoặc hai câu"),
            ("cái lệnh markitdown là làm gì chi tiết", "markitdown", True, "một dòng lệnh ví dụ"),
            ("cái lệnh markitdown là làm gì, chi tiết", "markitdown", True, "một dòng lệnh ví dụ"),
            ("Giải thích kỹ lệnh MarkItDown", "MarkItDown", True, "một dòng lệnh ví dụ"),
            ("What does markitdown do in detail?", "markitdown", True, "one documented command example"),
            ("Explain in detail what markitdown does.", "markitdown", True, "one documented command example"),
        ):
            with self.subTest(prompt=prompt), tempfile.TemporaryDirectory() as tmp:
                cfg = self._make_config(tmp)
                client = mock.MagicMock()
                command_excerpt = excerpt.replace("markitdown", name)
                client.chat_json.return_value = (
                    {
                        "purpose": "Convert files to Markdown.",
                        "usage": f"{name} example.pdf -o example.md",
                        "options": ["--use-cu requires --cu-endpoint."],
                    }
                    if detail else {"answer": "Generated response."}
                )
                with (
                    mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                    mock.patch(
                        "tensey.safety.lookup_manpage",
                        return_value={"binary": name, "found": True, "excerpt": command_excerpt},
                    ) as lookup,
                ):
                    runner = AgentRunner(
                        cfg, build_default_registry(config=cfg), client,
                        max_tool_output_chars=190, max_history_chars=450,
                    )
                    result = runner.run(prompt)

                lookup.assert_called_once_with(command=name)
                client.chat_json.assert_called_once()
                self.assertEqual(result.steps_taken, 1)
                self.assertEqual(result.tool_calls[0].step, 0)
                self.assertEqual(result.tool_calls[0].output["excerpt"], command_excerpt)
                system_prompt, user_prompt, schema = client.chat_json.call_args.args
                self.assertIn(prompt, user_prompt)
                self.assertIn(expected_instruction, system_prompt)
                if detail:
                    self.assertIn("Requires --cu-endpoint.", user_prompt)
                    self.assertIn("--cu-analyzer ID", user_prompt)
                    self.assertEqual(schema["required"], ["purpose", "usage", "options"])
                    self.assertEqual(schema["properties"]["usage"]["enum"], [f"{name} example.pdf -o example.md"])
                    self.assertIn(f"{name} example.pdf -o example.md", result.answer)
                    self.assertIn("- --use-cu requires --cu-endpoint.", result.answer)
                else:
                    self.assertNotIn("--cu-analyzer ID", user_prompt)
                    self.assertEqual(schema, FINAL_ANSWER_SCHEMA)

    def test_detail_modifier_does_not_hide_a_multi_target_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            registry = build_default_registry(config=cfg)
            runner = AgentRunner(cfg, registry, mock.MagicMock())
            for prompt in (
                "So sánh markitdown và pandoc, chi tiết",
                "Compare markitdown, pandoc in detail",
            ):
                with self.subTest(prompt=prompt):
                    self.assertIsNone(runner._plan_deterministic_prefetch(prompt, ["man_lookup"]))

    def test_man_lookup_alias_uses_the_same_duplicate_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            client = mock.MagicMock()
            client.chat_json.side_effect = [
                {"action": "call_tool", "tool": "man_lookup", "arguments": {"command": "lut"}, "answer": None},
                {"action": "call_tool", "tool": "man_lookup", "arguments": {"command": "lut help"}, "answer": None},
                {"answer": "LUT is a Linux toolkit."},
            ]
            with (
                mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                mock.patch(
                    "tensey.safety.lookup_manpage",
                    return_value={"binary": "lut", "found": True, "excerpt": "Linux toolkit"},
                ) as lookup,
            ):
                runner = AgentRunner(cfg, build_default_registry(config=cfg), client, prefetch=False)
                result = runner.run("Explain the lut command", max_steps=4)

            lookup.assert_called_once_with(command="lut")
            self.assertEqual(len(result.tool_calls), 1)
            self.assertEqual(result.steps_taken, 3)

    def test_capability_context_only_describes_tools_allowed_in_the_phase(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_config(tmp)
            registry = build_default_registry(config=cfg)
            client = mock.MagicMock()
            client.chat_json.return_value = {"basis": "known", "answer": "Generated overview."}
            runner = AgentRunner(cfg, registry, client)
            with mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()):
                read_only = runner.run("bro có thể làm việc j")
                confirm = runner.run("btw what can u do?", phase=ExecutionPhase.CONFIRM_REQUIRED)

            first_system, second_system = (call.args[0] for call in client.chat_json.call_args_list)
            for spec in registry.list_tools(ExecutionPhase.READ_ONLY):
                self.assertIn(spec.description_vi or spec.description, first_system)
                self.assertIn(spec.description, second_system)
            trash = registry.get("move_to_trash", ExecutionPhase.CONFIRM_REQUIRED)
            assert trash is not None
            self.assertNotIn(trash.description_vi or trash.description, first_system)
            self.assertIn(trash.description, second_system)
            self.assertEqual(read_only.tool_calls, [])
            self.assertEqual(confirm.tool_calls, [])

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
            runner = AgentRunner(cfg, reg, mock_client, prefetch=False)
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
            runner = AgentRunner(cfg, reg, mock_client, prefetch=False)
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
    def test_agent_context_boundary_uses_the_sent_template_and_unicode_prompt(self) -> None:
        config = load_config("fast", "medium")
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = root / "fast.gguf"
        model.write_bytes(b"GGUF")
        config = replace(config, profile=replace(config.profile, model_path=model))
        boundary = config.profile.ctx_size - config.profile.max_tokens - 1
        path = "/tmp/Tài liệu/ảnh mới"
        prompt = f'Scan "{path}" for duplicate files'
        for count, error_code in ((boundary, None), (boundary + 1, "INVALID_ARGS"), (None, "SERVER_UNAVAILABLE")):
            with self.subTest(count=count):
                requests = []

                def respond(request, **_):
                    endpoint = request.full_url.split("/", 3)[-1]
                    payload = json.loads(request.data)
                    requests.append((endpoint, payload))
                    if endpoint == "apply-template":
                        return io.BytesIO(json.dumps({"prompt": f"<user>{path}</user>"}).encode("utf-8"))
                    if endpoint == "tokenize":
                        tokens = [23] * count if count is not None else [False]
                        return io.BytesIO(json.dumps({"tokens": tokens}).encode("utf-8"))
                    choice = {"message": {"content": '{"action":"final_answer","answer":"Finished."}'}}
                    return io.BytesIO(json.dumps({"choices": [choice]}).encode("utf-8"))

                with (
                    mock.patch("tensey.cli.load_config", return_value=config),
                    mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                    mock.patch.object(LlamaServerClient, "ensure_running") as ensure,
                    mock.patch.object(LlamaServerClient, "_read_state", return_value=None),
                    mock.patch("tensey.safety.ToolRegistry.execute") as execute,
                    mock.patch("tensey.llm_client.urllib.request.urlopen", side_effect=respond),
                    redirect_stdout(io.StringIO()) as stdout,
                ):
                    rc = main(["ask", "--stream", "jsonl", "--max-steps", "2", prompt])

                event = json.loads(stdout.getvalue().splitlines()[-1])
                self.assertEqual(event["api_version"], "1")
                ensure.assert_called_once()
                execute.assert_not_called()
                self.assertEqual([endpoint for endpoint, _ in requests[:2]], ["apply-template", "tokenize"])
                self.assertIn(prompt, requests[0][1]["messages"][-1]["content"])
                self.assertEqual(requests[1][1], {"content": f"<user>{path}</user>",
                                                   "add_special": True, "parse_special": True})
                if error_code is None:
                    self.assertEqual(rc, 0)
                    self.assertEqual(event["event"], "result")
                    self.assertTrue(event["answer"].startswith("Scan incomplete."))
                    self.assertEqual([endpoint for endpoint, _ in requests[2:]], ["v1/chat/completions"])
                    self.assertEqual(requests[2][1]["messages"], requests[0][1]["messages"])
                    self.assertEqual(requests[2][1]["response_format"], requests[0][1]["response_format"])
                    self.assertEqual(requests[2][1]["max_tokens"], config.profile.max_tokens)
                else:
                    self.assertEqual(rc, 1)
                    self.assertEqual(event["event"], "error")
                    self.assertEqual(event["error"]["code"], error_code)
                    self.assertEqual(len(requests), 2)

    def test_agent_retry_reuses_preflight_and_respects_reported_usage(self) -> None:
        config = load_config("balanced", "medium")
        cap = config.profile.max_tokens
        context = config.profile.ctx_size
        truncated = '{"answer":'
        for reported, retries in ((None, True), (context - cap - 1, False)):
            with (
                self.subTest(reported=reported),
                mock.patch.object(LlamaServerClient, "_read_state", return_value=None),
                mock.patch.object(LlamaServerClient, "chat_input_tokens", return_value=context - cap - 101) as tokens,
                mock.patch.object(LlamaServerClient, "_request_chat",
                                  side_effect=[(truncated, "length", reported), ('{"answer":"ok"}', "stop", None)]) as request,
            ):
                client = LlamaServerClient(config)
                if retries:
                    self.assertEqual(client.chat_json("system", "user", FINAL_ANSWER_SCHEMA, check_context=True),
                                     {"answer": "ok"})
                    self.assertEqual([call.args[0]["max_tokens"] for call in request.call_args_list], [cap, cap + 100])
                else:
                    with self.assertRaisesRegex(RuntimeError, "truncated"):
                        client.chat_json("system", "user", FINAL_ANSWER_SCHEMA, check_context=True)
                    request.assert_called_once()
                tokens.assert_called_once()

    def test_cli_chat_sends_one_text_request_without_creating_a_tool_registry(self) -> None:
        prompt = "Máy mình đang bao nhiêu độ?\nContext: lần đo hôm qua là 45°C."
        parts = ["Mình có số đo hôm qua,", " còn nhiệt độ hiện tại thì chưa biết."]
        answer = "".join(parts)
        chunks = [
            {"choices": [{"delta": {"role": "assistant", "content": None}}]},
            {"choices": [{"delta": {"reasoning_content": "Private reasoning"}}]},
            {"choices": [{"delta": {"content": parts[0]}}], "timings": {"predicted_n": 9, "predicted_ms": 100}},
            {"choices": [{"delta": {"content": parts[1]}}]},
            {"choices": [{"finish_reason": "stop", "delta": {}}], "timings": {"predicted_n": 30, "predicted_ms": 1500}},
        ]
        body = "".join(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks)
        body += "data: [DONE]\n\n"
        with (
            mock.patch.dict("os.environ", {"TENSEY_PERSONA": "on", "TENSEY_OPEN_TOOLS": "on"}),
            mock.patch("tensey.cli.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.cli.build_default_registry") as registry,
            mock.patch("tensey.cli.AgentRunner") as runner,
            mock.patch("tensey.llm_client.LlamaServerClient.ensure_running") as ensure_running,
            mock.patch("tensey.llm_client.LlamaServerClient.chat_input_tokens", return_value=200) as count_tokens,
            mock.patch("tensey.llm_client.LlamaServerClient._read_state", return_value=None),
            mock.patch(
                "tensey.llm_client.urllib.request.urlopen",
                return_value=io.BytesIO(body.encode("utf-8")),
            ) as request,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            rc = main(["--model", "3b", "--level", "high", "ask", "--chat", "--stream", "jsonl", prompt])

        self.assertEqual(rc, 0)
        registry.assert_not_called()
        runner.assert_not_called()
        ensure_running.assert_called_once()
        request.assert_called_once()
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["max_tokens"], 896)
        count_tokens.assert_called_once_with(payload["messages"])
        self.assertIs(payload["stream"], True)
        self.assertNotIn("tools", payload)
        self.assertNotIn("response_format", payload)
        self.assertIn("23/12/2024", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][1:], [{"role": "user", "content": prompt}])

        events = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(
            [event["event"] for event in events],
            ["start", "server_starting", "server_ready", "thinking", "answer_delta", "answer_delta", "result"],
        )
        self.assertEqual([event["text"] for event in events if event["event"] == "answer_delta"], parts)
        self.assertEqual(events[-1]["answer"], answer)
        self.assertEqual(events[-1]["phase"], "chat")
        self.assertEqual(events[-1]["routed_tools"], [])
        self.assertEqual(events[-1]["tool_calls"], [])
        self.assertEqual(events[-1]["meta"]["profile"], "balanced/high")
        self.assertEqual(events[-1]["meta"]["decode"], {"tokens": 30, "time_s": 1.5, "tokens_per_s": 20.0})

    def test_cli_agent_sums_decode_time_and_tokens_across_requests_without_streaming(self) -> None:
        chunks = [
            {"choices": [{"finish_reason": "length", "message": {"content": '{"answer": "cut'}}],
             "usage": {"prompt_tokens": 100},
             "timings": {"predicted_n": 10, "predicted_ms": 1000}},
            {"choices": [{"finish_reason": "stop", "message": {"content": '{"answer": "Tool-backed reply."}'}}],
             "timings": {"predicted_n": 50, "predicted_ms": 2000}},
        ]
        with (
            mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.hardware.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.llm_client.LlamaServerClient.ensure_running"),
            mock.patch("tensey.llm_client.LlamaServerClient._read_state", return_value=None),
            mock.patch("tensey.llm_client.LlamaServerClient.chat_input_tokens", return_value=100) as count_tokens,
            mock.patch(
                "tensey.llm_client.urllib.request.urlopen",
                side_effect=[io.BytesIO(json.dumps(chunk).encode("utf-8")) for chunk in chunks],
            ) as request,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            rc = main(["ask", "--stream", "jsonl", "Check CPU temperature"])

        self.assertEqual(rc, 0)
        count_tokens.assert_called_once()
        self.assertEqual(request.call_count, 2)
        self.assertEqual([json.loads(call.args[0].data)["max_tokens"] for call in request.call_args_list],
                         [448, 896])
        for call in request.call_args_list:
            self.assertNotIn("stream", json.loads(call.args[0].data))
        events = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertNotIn("answer_delta", [event["event"] for event in events])
        self.assertEqual(events[-1]["answer"], "Tool-backed reply.")
        self.assertEqual(events[-1]["meta"]["decode"], {"tokens": 60, "time_s": 3.0, "tokens_per_s": 20.0})

    def test_cli_agent_does_not_execute_tool_from_incomplete_json(self) -> None:
        response = {
            "choices": [{"finish_reason": "length", "message": {
                "content": '{"action":"call_tool","tool":"scan","arguments":{"path":"/tmp"}',
            }}],
            "usage": {"prompt_tokens": 3647},
        }
        with (
            mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.llm_client.LlamaServerClient.ensure_running"),
            mock.patch("tensey.llm_client.LlamaServerClient._read_state", return_value=None),
            mock.patch("tensey.safety.ToolRegistry.execute") as execute,
            mock.patch("tensey.llm_client.LlamaServerClient.chat_input_tokens", return_value=3000),
            mock.patch("tensey.llm_client.urllib.request.urlopen",
                       return_value=io.BytesIO(json.dumps(response).encode())) as request,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            rc = main(["--model", "3b", "--level", "medium", "ask", "--stream", "jsonl",
                       "Scan /tmp for duplicate files"])
        self.assertEqual(rc, 1)
        request.assert_called_once()
        execute.assert_not_called()
        payload = json.loads(request.call_args.args[0].data)
        self.assertIn("scan", payload["response_format"]["json_schema"]["schema"]["properties"]["tool"]["enum"])
        event = json.loads(stdout.getvalue().splitlines()[-1])
        self.assertEqual(event["event"], "error")
        self.assertIn("truncated", event["error"]["message"])

    def test_cli_chat_rejects_agent_flags_without_running_inference(self) -> None:
        for flag in (["--allow-confirm"], ["--max-steps", "1"], ["--cwd", "."]):
            with (
                self.subTest(flag=flag),
                mock.patch("tensey.cli.build_default_registry") as registry,
                mock.patch("tensey.llm_client.LlamaServerClient.ensure_running") as ensure_running,
                redirect_stdout(io.StringIO()) as stdout,
            ):
                rc = main(["ask", "--chat", "--stream", "jsonl", *flag, "hello"])

                self.assertEqual(rc, 1)
                self.assertEqual(json.loads(stdout.getvalue())["error"]["code"], "INVALID_ARGS")
                registry.assert_not_called()
                ensure_running.assert_not_called()

    def test_package_install_questions_use_grounded_guidance_in_the_users_language(self) -> None:
        for prompt, language, evidence in (
            ("cách cài gg chrome trên arch", "bằng tiếng Việt", "chưa xác minh"),
            ("cach cai google chrome tren arch", "bằng tiếng Việt", "chưa xác minh"),
            ("ê bro, cách cài gg chrome trên arch", "bằng tiếng Việt", "chưa xác minh"),
            ("How do I install Google Chrome on Arch?", "in English", "are unverified"),
        ):
            with self.subTest(prompt=prompt):
                with (
                    mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                    mock.patch("tensey.cli.LlamaServerClient") as mock_cls,
                    redirect_stdout(io.StringIO()) as stdout,
                ):
                    client = mock_cls.return_value
                    client.chat_json.return_value = {"answer": "Generated package guidance."}
                    rc = main(["ask", prompt, "--quiet"])

                self.assertEqual(rc, 0)
                result = json.loads(stdout.getvalue())
                self.assertEqual(result["prompt"], prompt)
                self.assertEqual(result["tool_calls"], [])
                client.chat_json.assert_called_once()
                call = client.chat_json.call_args
                self.assertIn(language, call.args[0])
                self.assertNotIn("gng", call.args[0])
                self.assertIn(evidence, call.args[1])
                self.assertNotIn("chrome", call.args[1].lower())
                self.assertEqual(call.args[2], FINAL_ANSWER_SCHEMA)
                self.assertEqual(call.kwargs["temperature"], 0.1)

    def test_cli_small_talk_uses_generated_answer_without_tools(self) -> None:
        for prompt, slang in (
            ("btw what are u, bro?", "gonna"),
            ("ê bro, bạn là j?", "toang"),
            ("hom nay ban sao roi?", "toang"),
            ("e bro, dang lm j?", "toang"),
        ):
            with self.subTest(prompt=prompt):
                with (
                    mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                    mock.patch("tensey.cli.LlamaServerClient") as mock_cls,
                    redirect_stdout(io.StringIO()) as stdout,
                ):
                    client = mock_cls.return_value
                    client.chat_json.return_value = {"basis": "known", "answer": "Model-generated reply."}
                    rc = main(["ask", prompt, "--quiet"])

                self.assertEqual(rc, 0)
                data = json.loads(stdout.getvalue())
                self.assertEqual(data["answer"], client.chat_json.return_value["answer"])
                self.assertNotIn("basis", data)
                self.assertEqual(data["tool_calls"], [])
                client.ensure_running.assert_called_once()
                client.chat_json.assert_called_once()
                call = client.chat_json.call_args
                self.assertIn(slang, call.args[0])
                self.assertEqual(call.args[1], prompt)
                self.assertEqual(call.args[2]["required"], ["basis", "answer"])
                self.assertGreater(call.kwargs["temperature"], 0.1)

    def test_unshared_thought_requests_get_an_abstention_instruction(self) -> None:
        for prompt, wording in (
            ("Ê, bạn bt mình vừa nghĩ ra biệt danh j ko?", "nói rõ bạn ko biết"),
            ("e ban bt minh vua nghi ra biet danh j ko?", "nói rõ bạn ko biết"),
            ("What nickname did I just make up in my head?", "saying you don't know"),
        ):
            with self.subTest(prompt=prompt):
                with (
                    mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                    mock.patch("tensey.cli.LlamaServerClient") as mock_cls,
                    redirect_stdout(io.StringIO()) as stdout,
                ):
                    client = mock_cls.return_value
                    client.chat_json.return_value = {"basis": "unknown", "answer": "Generated abstention."}
                    rc = main(["ask", prompt, "--quiet"])

                self.assertEqual(rc, 0)
                data = json.loads(stdout.getvalue())
                self.assertEqual(data["prompt"], prompt)
                self.assertEqual(data["tool_calls"], [])
                client.chat_json.assert_called_once()
                self.assertIn(wording, client.chat_json.call_args.args[1])

    def test_cli_ask_defaults_read_only_and_handles_guard_exit_2(self) -> None:
        stdout = io.StringIO()
        stderr_logs = io.StringIO()
        with (
            mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.hardware.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.cli.LlamaServerClient") as mock_cls,
            redirect_stdout(stdout),
            redirect_stderr(stderr_logs),
        ):
            mock_cls.return_value.chat_json.side_effect = [
                {"answer": "CPU temp is 52C."},
            ]
            rc = main(["--model", "3b", "--level", "high", "ask", "Check CPU temperature"])

        self.assertEqual(rc, 0)
        data = json.loads(stdout.getvalue())
        self.assertEqual(data["phase"], "read_only")
        self.assertEqual(data["steps_taken"], 1)
        self.assertEqual(data["tool_calls"][0]["tool"], "hardware_status")
        self.assertEqual(mock_cls.return_value.chat_json.call_args.kwargs["temperature"], 0.1)
        self.assertEqual(data["meta"]["model"], "balanced")
        self.assertEqual(data["meta"]["level"], "high")
        self.assertEqual(data["meta"]["profile"], "balanced/high")
        self.assertEqual(len(data["meta"]["llm_turn_timings_s"]), 1)
        self.assertIn("[tensey] profile=balanced/high", stderr_logs.getvalue())
        self.assertIn("[tensey] prefetch: hardware_status ok", stderr_logs.getvalue())
        self.assertIn("[tensey] done:", stderr_logs.getvalue())

        stdout_q = io.StringIO()
        stderr_q = io.StringIO()
        with (
            mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.hardware.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.cli.LlamaServerClient") as mock_cls,
            redirect_stdout(stdout_q),
            redirect_stderr(stderr_q),
        ):
            mock_cls.return_value.chat_json.side_effect = [
                {"answer": "CPU temp is 52C."},
            ]
            rc_q = main(["ask", "Check CPU temperature", "--quiet"])

        self.assertEqual(rc_q, 0)
        self.assertEqual(stderr_q.getvalue(), "")
        data_q = json.loads(stdout_q.getvalue())
        self.assertIn("meta", data_q)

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

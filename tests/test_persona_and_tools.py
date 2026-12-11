"""Unit tests for repo-managed persona/trends/HakuSpace context and new read-only system tools."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

from tensey.agent import AgentRunner, route_tools
from tensey.config import load_config
from tensey.context_loader import (
    build_persona_block,
    load_persona_text,
    load_trends_text,
    query_hakuspace_info,
    resolve_persona_policy,
)
from tensey.hardware import HardwareStatus
from tensey.safety import ExecutionPhase, build_default_registry
from tensey.system_tools import (
    TENSEY_BIRTHDATE,
    compute_age,
    get_datetime_info,
    get_process_top_info,
    get_service_status_info,
    get_system_hardware_info,
    get_system_software_info,
)


def _healthy_hw() -> HardwareStatus:
    return HardwareStatus(
        cpu_temp_c=48.0,
        temp_source="x86_pkg_temp",
        avail_ram_mb=8000,
        total_ram_mb=16000,
        can_run_local=True,
        reason="Hardware within safe thermal and memory limits.",
        thermal_guard_active=True,
    )


class TestPersonaAndContextLoader(unittest.TestCase):
    def test_persona_policy_matrix(self) -> None:
        for level in ("low", "medium", "high"):
            self.assertEqual(resolve_persona_policy("7b", level, "auto"), "always")
            self.assertEqual(resolve_persona_policy("1.5b", level, "auto"), "chat_only")
        self.assertEqual(resolve_persona_policy("3b", "high", "auto"), "always")
        self.assertEqual(resolve_persona_policy("3b", "medium", "auto"), "chat_only")
        self.assertEqual(resolve_persona_policy("3b", "low", "auto"), "chat_only")

        self.assertEqual(resolve_persona_policy("1.5b", "low", "on"), "always")
        self.assertEqual(resolve_persona_policy("7b", "high", "off"), "off")

    def test_repo_persona_and_empty_trends_omitted(self) -> None:
        persona = load_persona_text()
        self.assertIn("tensey", persona.lower())
        self.assertIn("23/12/2024", persona)

        # Default repo trends.md has only comments -> omitted (empty string).
        self.assertEqual(load_trends_text(), "")
        block = build_persona_block()
        self.assertIn("Persona & style:", block)
        self.assertNotIn("Trends/jokes", block)

        with tempfile.TemporaryDirectory() as tmp:
            t_file = Path(tmp) / "trends.md"
            t_file.write_text("# comment\n\n- hay đùa kiểu 'skill issue'\n", encoding="utf-8")
            self.assertIn("skill issue", load_trends_text(trends_file=t_file))
            block_with_trends = build_persona_block(trends_file=t_file)
            self.assertIn("Trends/jokes", block_with_trends)
            self.assertIn("skill issue", block_with_trends)

    def test_hakuspace_info_lookup_sections(self) -> None:
        overview = query_hakuspace_info("hakuspace là gì")
        self.assertTrue(overview["found"])
        self.assertIn("overview", overview["matched_topics"])
        self.assertIn("Hikai", overview["content"])

        scripts = query_hakuspace_info("core scripts")
        self.assertIn("scripts", scripts["matched_topics"])
        self.assertIn("facade/", scripts["content"])

        configs = query_hakuspace_info("cấu hình quản lý file nào")
        self.assertIn("configs", configs["matched_topics"])
        self.assertIn("hakucfg", configs["content"])


class TestSystemTools(unittest.TestCase):
    def test_datetime_and_age_math(self) -> None:
        # Before 2nd birthday
        age1 = compute_age(TENSEY_BIRTHDATE, date(2026, 12, 11))
        self.assertEqual((age1["years"], age1["months"], age1["days"]), (1, 11, 18))

        # Exact 2nd birthday
        age2 = compute_age(TENSEY_BIRTHDATE, date(2026, 12, 23))
        self.assertEqual((age2["years"], age2["months"], age2["days"]), (2, 0, 0))

        # Clock before birthdate
        age_neg = compute_age(TENSEY_BIRTHDATE, date(2024, 1, 1))
        self.assertEqual(age_neg["years"], 0)
        self.assertLess(age_neg["total_days"], 0)

        dt = get_datetime_info(datetime(2026, 12, 11, 10, 30, 0, tzinfo=timezone.utc))
        self.assertEqual(dt["date"], "2026-12-11")
        self.assertEqual(dt["time"], "10:30:00")
        self.assertEqual(dt["tensey_age"]["years"], 1)

    def test_system_hardware_info(self) -> None:
        lspci_out = (
            "00:02.0 VGA compatible controller: Intel Corporation Iris Xe Graphics\n"
            "00:14.3 Network controller: Intel Corporation Wi-Fi 6E AX211\n"
        )
        with (
            mock.patch("tensey.system_tools.read_memory_mb", return_value=(8192, 16384)),
            mock.patch("tensey.system_tools.read_cpu_temp_c", return_value=(51.2, "x86_pkg_temp")),
            mock.patch("tensey.system_tools.detect_physical_cores", return_value=8),
            mock.patch("tensey.system_tools._read_cpu_model", return_value="Intel Core i7-13700H"),
            mock.patch("tensey.system_tools.shutil.which", return_value="/usr/bin/lspci"),
            mock.patch(
                "tensey.system_tools.subprocess.run",
                return_value=subprocess.CompletedProcess(["lspci"], 0, stdout=lspci_out, stderr=""),
            ),
            mock.patch(
                "tensey.system_tools._list_net_interfaces",
                return_value=[{"name": "wlan0", "kind": "wifi", "state": "up"}],
            ),
        ):
            info = get_system_hardware_info()

        self.assertEqual(info["cpu"]["model"], "Intel Core i7-13700H")
        self.assertEqual(info["cpu"]["physical_cores"], 8)
        self.assertEqual(info["ram"]["total_mb"], 16384)
        self.assertIn("Intel Corporation Iris Xe Graphics", info["gpus"])
        self.assertIn("Intel Corporation Wi-Fi 6E AX211", info["network_controllers"])

    def test_system_software_info_and_package_query(self) -> None:
        pacman_out = "neovim 0.10.2-1\nneovide 0.13.3-1\nfish 3.7.1-1\n"
        with (
            mock.patch(
                "tensey.system_tools._read_os_release",
                return_value={"PRETTY_NAME": "Arch Linux", "ID": "arch"},
            ),
            mock.patch(
                "tensey.system_tools.shutil.which",
                side_effect=lambda name: f"/usr/bin/{name}" if name in ("yay", "pacman", "neovim") else None,
            ),
            mock.patch(
                "tensey.system_tools.subprocess.run",
                return_value=subprocess.CompletedProcess(["pacman", "-Q"], 0, stdout=pacman_out, stderr=""),
            ),
        ):
            info = get_system_software_info(query="neovim")

        self.assertEqual(info["distro"], "Arch Linux")
        self.assertIn("yay", info["package_managers"])
        self.assertIn("pacman", info["package_managers"])
        self.assertTrue(info["package_check"]["installed"])
        self.assertEqual(info["package_check"]["exact_package_match"], "neovim 0.10.2-1")

    def test_process_top_and_service_status(self) -> None:
        ps_out = "  123 firefox 24.5 12.1\n  456 python3 5.0 2.0\n"
        with (
            mock.patch("tensey.system_tools._read_uptime_seconds", return_value=3600.0),
            mock.patch("tensey.system_tools.shutil.which", return_value="/usr/bin/ps"),
            mock.patch(
                "tensey.system_tools.subprocess.run",
                return_value=subprocess.CompletedProcess(["ps"], 0, stdout=ps_out, stderr=""),
            ),
        ):
            top = get_process_top_info(limit=2, sort_by="ram")
        self.assertEqual(top["sort_by"], "mem")
        self.assertEqual(len(top["processes"]), 2)
        self.assertEqual(top["processes"][0]["name"], "firefox")

        with self.assertRaises(ValueError):
            get_service_status_info("--bad-flag")

        with (
            mock.patch("tensey.system_tools.shutil.which", return_value="/usr/bin/systemctl"),
            mock.patch(
                "tensey.system_tools.subprocess.run",
                side_effect=[
                    subprocess.CompletedProcess(["systemctl"], 0, stdout="active\n", stderr=""),
                    subprocess.CompletedProcess(["systemctl"], 0, stdout="enabled\n", stderr=""),
                ],
            ),
        ):
            svc = get_service_status_info("pipewire", scope="user")
        self.assertTrue(svc["is_active"])
        self.assertEqual(svc["scope"], "user")


class TestTieredPersonaAndRouting(unittest.TestCase):
    def test_route_tools_new_intents(self) -> None:
        reg = build_default_registry()
        ro = reg.list_tools(ExecutionPhase.READ_ONLY)
        self.assertEqual(route_tools("tensey mấy tuổi rồi?", ro), ["get_datetime"])
        self.assertEqual(route_tools("máy này dùng GPU gì và card wifi nào?", ro), ["system_hardware"])
        self.assertEqual(route_tools("máy dùng distro gì, đã cài neovim chưa?", ro), ["system_software"])
        self.assertEqual(route_tools("hakuspace là gì và quản lý file config nào?", ro), ["hakuspace_info"])
        self.assertEqual(route_tools("máy lag quá app nào đang ngốn RAM?", ro)[0], "process_top")
        self.assertEqual(route_tools("kiểm tra trạng thái service pipewire", ro), ["service_status"])
        self.assertEqual(route_tools("hakuspace là j v bro", ro), ["hakuspace_info"])
        self.assertEqual(route_tools("m dùng gpu gì vậy", ro), ["system_hardware"])
        self.assertEqual(route_tools("bạn là ai", ro), [])
        self.assertEqual(route_tools("sao bạn ngu v", ro), [])

    def test_1_5b_chat_has_persona_but_tool_call_stays_neutral(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config("1.5b", "medium", env_file=Path(tmp) / "missing.env")
            reg = build_default_registry(config=cfg)
            mock_client = mock.MagicMock()
            mock_client.chat_json.return_value = {"answer": "chào bro :p"}
            runner = AgentRunner(cfg, reg, mock_client)
            with mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()):
                res_chat = runner.run("chào mày, nay khỏe không?")

            self.assertEqual(res_chat.steps_taken, 1)
            chat_sys_prompt = mock_client.chat_json.call_args.args[0]
            self.assertIn("Persona & style:", chat_sys_prompt)

            # Now run a tool query on 1.5b -> persona must NOT be injected.
            mock_client.reset_mock()
            mock_client.chat_json.return_value = {"answer": "CPU is 48C."}
            with (
                mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                mock.patch("tensey.hardware.check_hardware", return_value=_healthy_hw()),
            ):
                runner.run("Check CPU temperature")
            tool_sys_prompt = mock_client.chat_json.call_args.args[0]
            self.assertNotIn("Persona & style:", tool_sys_prompt)

    def test_7b_and_3b_high_personalized_and_opt_in_open_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for model, level in (("3b", "high"), ("7b", "low")):
                with mock.patch.dict(os.environ, {"TENSEY_OPEN_TOOLS": "on"}, clear=False):
                    cfg = load_config(model, level, env_file=Path(tmp) / "missing.env")
                reg = build_default_registry(config=cfg)
                mock_client = mock.MagicMock()
                mock_client.chat_json.return_value = {
                    "action": "final_answer",
                    "tool": None,
                    "arguments": {},
                    "answer": "chào bro :)",
                }
                runner = AgentRunner(cfg, reg, mock_client)
                with mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()):
                    runner.run("chào mày")

                sys_prompt = mock_client.chat_json.call_args.args[0]
                step_schema = mock_client.chat_json.call_args.args[2]
                self.assertIn("Persona & style:", sys_prompt)
                # Open tool selection exposes all read-only tools to the LLM.
                self.assertIn("get_datetime", step_schema["properties"]["tool"]["enum"])
                self.assertIn("hakuspace_info", step_schema["properties"]["tool"]["enum"])
                self.assertIn("system_software", step_schema["properties"]["tool"]["enum"])

    def test_env_persona_off_disables_persona_even_on_7b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"TENSEY_PERSONA": "off"}, clear=False):
                cfg = load_config("7b", "high", env_file=Path(tmp) / "missing.env")
            reg = build_default_registry(config=cfg)
            mock_client = mock.MagicMock()
            mock_client.chat_json.return_value = {
                "action": "final_answer",
                "tool": None,
                "arguments": {},
                "answer": "Hello.",
            }
            runner = AgentRunner(cfg, reg, mock_client)
            with mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()):
                runner.run("hello")
            sys_prompt = mock_client.chat_json.call_args.args[0]
            self.assertNotIn("Persona & style:", sys_prompt)


if __name__ == "__main__":
    unittest.main()

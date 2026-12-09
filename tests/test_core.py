"""Unit tests for tensey core modules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tensey.config import load_config
from tensey.hardware import check_hardware, read_cpu_temp_c, read_memory_mb
from tensey.llm_client import LlamaServerClient
from tensey.rules import evaluate_command_risk
from tensey.safety import (
    ExecutionPhase,
    SafetyViolationError,
    ToolRegistry,
    ToolSpec,
    move_to_trash,
)


class TestConfig(unittest.TestCase):
    def test_profiles(self) -> None:
        fast = load_config("fast")
        balanced = load_config("balanced")
        self.assertIn("1.5b", fast.profile.model_path.name)
        self.assertIn("3b", balanced.profile.model_path.name)
        self.assertEqual(fast.profile.threads, 6)

    def test_invalid_profile(self) -> None:
        with self.assertRaises(ValueError):
            load_config("huge-70b")


class TestHardware(unittest.TestCase):
    def test_read_memory_and_temp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meminfo = root / "meminfo"
            meminfo.write_text("MemTotal:       16000000 kB\nMemAvailable:    8000000 kB\n")
            avail, total = read_memory_mb(meminfo)
            self.assertEqual(total, 16000000 // 1024)
            self.assertEqual(avail, 8000000 // 1024)

            z0 = root / "thermal_zone0"
            z0.mkdir()
            (z0 / "type").write_text("x86_pkg_temp\n")
            (z0 / "temp").write_text("68500\n")
            temp_c, source = read_cpu_temp_c(root)
            self.assertAlmostEqual(temp_c or 0.0, 68.5)
            self.assertEqual(source, "x86_pkg_temp")

    def test_hardware_guard_blocks_overheat(self) -> None:
        with (
            mock.patch("tensey.hardware.read_memory_mb", return_value=(8000, 16000)),
            mock.patch("tensey.hardware.read_cpu_temp_c", return_value=(85.0, "x86_pkg_temp")),
        ):
            status = check_hardware(max_temp_c=82.0, min_avail_ram_mb=3072)
            self.assertFalse(status.can_run_local)
            self.assertIn("temperature", status.reason)


class TestSafety(unittest.TestCase):
    def test_read_only_blocks_mutating_tool(self) -> None:
        reg = ToolRegistry()
        reg.register(ToolSpec("scan", "read-only scan", mutating=False, handler=lambda: "ok"))
        reg.register(ToolSpec("trash", "move to trash", mutating=True, handler=lambda: "trashed"))

        ro_names = [t.name for t in reg.list_tools(ExecutionPhase.READ_ONLY)]
        self.assertEqual(ro_names, ["scan"])
        self.assertEqual(reg.execute("scan", ExecutionPhase.READ_ONLY), "ok")

        with self.assertRaises(SafetyViolationError):
            reg.execute("trash", ExecutionPhase.READ_ONLY)

        self.assertEqual(reg.execute("trash", ExecutionPhase.CONFIRM_REQUIRED), "trashed")

    def test_move_to_trash_respects_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "dummy.txt"
            target.write_text("hi")
            trashed = move_to_trash([target], confirm_fn=lambda _: False)
            self.assertEqual(trashed, [])
            self.assertTrue(target.exists())


class TestRules(unittest.TestCase):
    def test_root_rm_locked_null_alternative(self) -> None:
        res = evaluate_command_risk("sudo rm -rf / --no-preserve-root")
        self.assertTrue(res.locked)
        self.assertEqual(res.risk_level, "high")
        self.assertIsNone(res.safer_alternative)

    def test_regular_rm_suggests_gio_trash(self) -> None:
        res = evaluate_command_risk("rm -rf ./build")
        self.assertTrue(res.locked)
        self.assertEqual(res.risk_level, "high")
        self.assertIn("gio trash", res.safer_alternative or "")

    def test_chmod_777_var_locked_null_alternative(self) -> None:
        res = evaluate_command_risk("chmod -R 777 /var")
        self.assertTrue(res.locked)
        self.assertEqual(res.risk_level, "high")
        self.assertIsNone(res.safer_alternative)

    def test_dd_block_device_locked(self) -> None:
        res = evaluate_command_risk("sudo dd if=iso.img of=/dev/sda bs=4M")
        self.assertTrue(res.locked)
        self.assertEqual(res.risk_level, "high")
        self.assertIsNone(res.safer_alternative)

    def test_safe_ls_locked_low(self) -> None:
        res = evaluate_command_risk("ls -la")
        self.assertTrue(res.locked)
        self.assertEqual(res.risk_level, "low")
        self.assertIsNone(res.safer_alternative)

    def test_chained_or_redirected_ls_not_locked_low(self) -> None:
        self.assertFalse(evaluate_command_risk("ls > /tmp/out").locked)
        self.assertFalse(evaluate_command_risk("ls && rm -rf /tmp/x").locked)
        self.assertFalse(evaluate_command_risk("sudo cat /etc/shadow").locked)


class TestClientProfileSwitch(unittest.TestCase):
    def test_restarts_on_profile_mismatch(self) -> None:
        mock_proc = mock.MagicMock()
        mock_proc.pid = 99999
        mock_proc.poll.return_value = None
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            fake_bin = p / "llama-server"
            fake_bin.write_text("#!/bin/sh\n")
            fake_model = p / "model.gguf"
            fake_model.write_text("gguf")
            base_cfg = load_config("balanced")
            fake_profile = base_cfg.profile.__class__(
                **{**base_cfg.profile.__dict__, "model_path": fake_model}
            )
            cfg = base_cfg.__class__(
                **{
                    **base_cfg.__dict__,
                    "server_bin": fake_bin,
                    "profile": fake_profile,
                    "pid_file": p / "pid",
                    "state_file": p / "state.json",
                    "log_file": p / "log",
                }
            )
            client = LlamaServerClient(cfg)
            with (
                mock.patch.object(client, "health", side_effect=[True, True]),
                mock.patch.object(client, "read_active_profile", return_value="fast"),
                mock.patch.object(client, "stop") as mock_stop,
                mock.patch("tensey.llm_client.subprocess.Popen", return_value=mock_proc),
            ):
                client.ensure_running()
                mock_stop.assert_called_once()
                self.assertIn("balanced", cfg.state_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

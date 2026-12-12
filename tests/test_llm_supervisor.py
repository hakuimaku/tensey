"""Regression tests for runtime memory enforcement."""

import json
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tensey.llm_supervisor import memory_budget_mb, supervise


class TestLlamaSupervisor(unittest.TestCase):
    def test_budget_accounts_for_weights_and_context_for_each_model(self) -> None:
        for model in ("fast", "balanced", "power"):
            with self.subTest(model=model):
                base = memory_budget_mb(model, 0, 2048)
                self.assertEqual(memory_budget_mb(model, 1024**2, 2048), base + 1)
                self.assertGreater(memory_budget_mb(model, 0, 6144), base)

    def test_low_system_ram_kills_running_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "pid"
            failure_file = Path(tmp) / "failure.json"
            with (
                mock.patch("tensey.llm_supervisor.memory_cgroup"),
                mock.patch("tensey.llm_supervisor._oom_kills", return_value=0),
                mock.patch("tensey.llm_supervisor.read_memory_mb", side_effect=[(9000, 16000), (2900, 16000)]),
            ):
                code = supervise(
                    "test.scope", pid_file, failure_file, "run", 4096, 3072,
                    [sys.executable, "-c", "import time; time.sleep(10)"],
                )
            self.assertEqual(code, 2)
            self.assertFalse(Path("/proc", pid_file.read_text()).exists())
            failure = json.loads(failure_file.read_text())
            self.assertEqual(failure["run_id"], "run")
            self.assertIn("2900 MiB", failure["message"])

    def test_local_oom_is_reported_as_a_memory_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                mock.patch("tensey.llm_supervisor.memory_cgroup"),
                mock.patch("tensey.llm_supervisor._oom_kills", side_effect=[0, 1]),
                mock.patch("tensey.llm_supervisor.read_memory_mb", return_value=(9000, 16000)),
            ):
                code = supervise(
                    "test.scope", root / "pid", root / "failure.json", "run", 4096, 3072,
                    [sys.executable, "-c", f"import os; os.kill(os.getpid(), {signal.SIGKILL})"],
                )
            self.assertEqual(code, 2)
            failure = json.loads((root / "failure.json").read_text())
            self.assertIn("4096 MiB RAM limit", failure["message"])

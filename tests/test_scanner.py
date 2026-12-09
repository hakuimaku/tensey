"""Unit tests for deterministic file scanner, ToolRegistry integration, and CLI scan."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from tensey import scanner
from tensey.cli import _build_scan_prompt, _format_bytes, main
from tensey.hardware import HardwareStatus
from tensey.safety import ExecutionPhase, build_default_registry


class TestScanner(unittest.TestCase):
    def test_scan_stats_and_multi_stage_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "sub"
            sub.mkdir()

            # Small duplicates (<= 8KB)
            (root / "a.txt").write_bytes(b"hello world")
            (sub / "b.txt").write_bytes(b"hello world")

            # Empty files should be ignored by duplicate detector
            (root / "empty1.txt").write_bytes(b"")
            (sub / "empty2.txt").write_bytes(b"")

            # Large files (> 8KB):
            # - dup1 & dup2: identical
            # - diff_mid: same head/tail as dup1, different middle (tests Stage 3)
            # - diff_head: same size, different head (eliminated at Stage 2)
            head = b"A" * 4096
            tail = b"Z" * 4096
            mid_1 = b"M" * 4096
            mid_2 = b"N" * 4096

            (root / "dup1.bin").write_bytes(head + mid_1 + tail)
            (sub / "dup2.bin").write_bytes(head + mid_1 + tail)
            (root / "diff_mid.bin").write_bytes(head + mid_2 + tail)
            (root / "diff_head.bin").write_bytes((b"B" * 4096) + mid_1 + tail)

            report = scanner.scan_directory(root, top_n=10)

            self.assertEqual(report.files_scanned, 8)
            self.assertEqual(report.dirs_scanned, 1)
            self.assertEqual(report.skipped_entries, 0)
            self.assertEqual(len(report.duplicate_groups), 2)

            # Largest duplicate group should come first by wasted_bytes
            large_group = report.duplicate_groups[0]
            self.assertEqual(large_group.size_bytes, 12288)
            self.assertEqual(large_group.wasted_bytes, 12288)
            self.assertEqual(
                [Path(p).name for p in large_group.files],
                ["dup1.bin", "dup2.bin"],
            )

            small_group = report.duplicate_groups[1]
            self.assertEqual(small_group.size_bytes, 11)
            self.assertEqual(small_group.wasted_bytes, 11)
            self.assertEqual(report.duplicate_wasted_bytes, 12288 + 11)

            self.assertEqual(report.top_extensions[".txt"], 4)
            self.assertEqual(report.top_extensions[".bin"], 4)
            self.assertEqual(len(report.cleanup_candidates), 2)
            self.assertTrue(all(c.reason == "duplicate_files" for c in report.cleanup_candidates))

    def test_cleanup_candidates_include_python_cache_and_empty_when_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.py").write_text("print('ok')\n")
            clean_report = scanner.scan_directory(root)
            self.assertEqual(clean_report.cleanup_candidates, [])

            cache_dir = root / "__pycache__"
            cache_dir.mkdir()
            (cache_dir / "main.cpython-314.pyc").write_bytes(b"12345")
            cached_report = scanner.scan_directory(root)
            self.assertEqual(len(cached_report.cleanup_candidates), 1)
            self.assertEqual(cached_report.cleanup_candidates[0].reason, "python_bytecode_cache")
            self.assertEqual(cached_report.cleanup_candidates[0].reclaimable_bytes, 5)

    def test_stage2_eliminates_without_full_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Same size > 8KB, different first byte -> Stage 2 must filter both out
            (root / "f1.bin").write_bytes(b"X" + b"0" * 10000)
            (root / "f2.bin").write_bytes(b"Y" + b"0" * 10000)

            with mock.patch("tensey.scanner._full_hash", wraps=scanner._full_hash) as spy_full:
                report = scanner.scan_directory(root)
                spy_full.assert_not_called()
                self.assertEqual(report.duplicate_groups, [])

    def test_max_depth_exclude_hidden_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "top.txt").write_text("top")
            (root / ".hidden.txt").write_text("secret")
            hidden_dir = root / ".git"
            hidden_dir.mkdir()
            (hidden_dir / "config").write_text("cfg")

            d1 = root / "d1"
            d1.mkdir()
            (d1 / "mid.txt").write_text("mid")
            d2 = d1 / "d2"
            d2.mkdir()
            (d2 / "deep.txt").write_text("deep")

            os.symlink(root / "top.txt", root / "link.txt")

            report = scanner.scan_directory(
                root,
                max_depth=1,
                exclude_hidden=True,
                duplicates=False,
            )
            self.assertEqual(report.files_scanned, 2)
            names = {Path(e.path).name for e in report.largest_files}
            self.assertEqual(names, {"top.txt", "mid.txt"})

    def test_invalid_paths_and_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "file.txt"
            f.write_text("x")

            with self.assertRaises(FileNotFoundError):
                scanner.scan_directory(root / "missing")
            with self.assertRaises(NotADirectoryError):
                scanner.scan_directory(f)
            with self.assertRaises(ValueError):
                scanner.scan_directory(root, top_n=-1)
            with self.assertRaises(ValueError):
                scanner.scan_directory(root, min_dup_size_bytes=-1)
            with self.assertRaises(ValueError):
                scanner.scan_directory(root, max_files=0)
            with self.assertRaises(ValueError):
                scanner.scan_directory(root, timeout_s=0)

    def test_hardlinks_deduplicated_in_duplicates_and_total_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a.bin"
            b = root / "b.bin"
            payload = b"H" * 20000
            a.write_bytes(payload)
            os.link(a, b)

            report = scanner.scan_directory(root)
            self.assertEqual(report.files_scanned, 2)
            self.assertEqual(report.total_bytes, 20000)
            self.assertEqual(report.duplicate_groups, [])
            self.assertEqual(report.duplicate_wasted_bytes, 0)

            # Adding an independent copy with the same content yields exactly 1 wasted copy.
            c = root / "c.bin"
            c.write_bytes(payload)
            report2 = scanner.scan_directory(root)
            self.assertEqual(report2.files_scanned, 3)
            self.assertEqual(report2.total_bytes, 40000)
            self.assertEqual(len(report2.duplicate_groups), 1)
            self.assertEqual(report2.duplicate_groups[0].wasted_bytes, 20000)
            self.assertEqual(
                [Path(p).name for p in report2.duplicate_groups[0].files],
                ["a.bin", "c.bin"],
            )

    def test_scan_min_dup_size_and_max_files_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "small1.txt").write_bytes(b"hello")
            (root / "small2.txt").write_bytes(b"hello")
            (root / "big1.bin").write_bytes(b"X" * 1024)
            (root / "big2.bin").write_bytes(b"X" * 1024)

            filtered = scanner.scan_directory(root, min_dup_size_bytes=100)
            self.assertEqual(len(filtered.duplicate_groups), 1)
            self.assertEqual(filtered.duplicate_groups[0].size_bytes, 1024)
            self.assertFalse(filtered.truncated)

            capped = scanner.scan_directory(root, max_files=2)
            self.assertEqual(capped.files_scanned, 2)
            self.assertTrue(capped.truncated)
            self.assertEqual(capped.truncated_reason, "max_files")


class TestScanIntegration(unittest.TestCase):
    def test_tool_registry_exposes_scan_in_read_only(self) -> None:
        registry = build_default_registry()
        tools = registry.list_tools(ExecutionPhase.READ_ONLY)
        self.assertIn("scan", [t.name for t in tools])

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.txt").write_text("abc")
            out = registry.execute("scan", ExecutionPhase.READ_ONLY, path=tmp)
            self.assertEqual(out["files_scanned"], 1)

    def test_cli_scan_deterministic_does_not_touch_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sample.py").write_text("print('hi')\n")
            stdout = io.StringIO()
            with (
                mock.patch("tensey.cli.check_hardware") as mock_hw,
                mock.patch("tensey.cli.LlamaServerClient") as mock_client,
                redirect_stdout(stdout),
            ):
                rc = main(["scan", tmp])

            self.assertEqual(rc, 0)
            mock_hw.assert_not_called()
            mock_client.assert_not_called()
            data = json.loads(stdout.getvalue())
            self.assertEqual(data["files_scanned"], 1)
            self.assertNotIn("llm_summary", data)

    def test_cli_scan_passes_limit_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.txt").write_bytes(b"abc")
            (Path(tmp) / "b.txt").write_bytes(b"abc")
            (Path(tmp) / "c.txt").write_bytes(b"def")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                rc = main(["scan", tmp, "--min-dup-size", "100", "--max-files", "2"])

            self.assertEqual(rc, 0)
            data = json.loads(stdout.getvalue())
            self.assertEqual(data["files_scanned"], 2)
            self.assertEqual(data["duplicate_groups"], [])
            self.assertTrue(data["truncated"])
            self.assertEqual(data["truncated_reason"], "max_files")

    def test_cli_scan_summarize_blocked_by_hardware_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            blocked = HardwareStatus(
                cpu_temp_c=90.0,
                temp_source="x86_pkg_temp",
                avail_ram_mb=8000,
                total_ram_mb=16000,
                can_run_local=False,
                reason="CPU temperature reached limit.",
            )
            with (
                mock.patch("tensey.cli.check_hardware", return_value=blocked),
                redirect_stderr(stderr),
            ):
                rc = main(["scan", tmp, "--summarize"])

            self.assertEqual(rc, 2)
            self.assertIn("Blocked by hardware guard", stderr.getvalue())

    def test_cli_scan_summarize_calls_llm_when_healthy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.log").write_text("log line\n")
            (Path(tmp) / "b.log").write_text("log line\n")
            healthy = HardwareStatus(
                cpu_temp_c=55.0,
                temp_source="x86_pkg_temp",
                avail_ram_mb=8000,
                total_ram_mb=16000,
                can_run_local=True,
                reason="ok",
            )
            fake_llm_out = {
                "summary": "Found 2 identical log files.",
                "highlights": ["2 files scanned", "1 duplicate group"],
            }
            stdout = io.StringIO()
            with (
                mock.patch("tensey.cli.check_hardware", return_value=healthy),
                mock.patch("tensey.cli.LlamaServerClient") as mock_cls,
                redirect_stdout(stdout),
            ):
                mock_instance = mock_cls.return_value
                mock_instance.chat_json.return_value = fake_llm_out
                rc = main(["scan", tmp, "--summarize"])

            self.assertEqual(rc, 0)
            mock_instance.ensure_running.assert_called_once()
            mock_instance.chat_json.assert_called_once()
            data = json.loads(stdout.getvalue())
            self.assertEqual(data["llm_summary"]["summary"], fake_llm_out["summary"])
            self.assertEqual(data["llm_summary"]["highlights"], fake_llm_out["highlights"])
            self.assertEqual(len(data["llm_summary"]["cleanup_suggestions"]), 1)
            self.assertIn("duplicate files", data["llm_summary"]["cleanup_suggestions"][0])

    def test_cli_scan_summarize_empty_suggestions_without_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "README.md").write_text("# docs\n")
            healthy = HardwareStatus(
                cpu_temp_c=55.0,
                temp_source="x86_pkg_temp",
                avail_ram_mb=8000,
                total_ram_mb=16000,
                can_run_local=True,
                reason="ok",
            )
            fake_llm_out = {
                "summary": "1 file scanned.",
                "highlights": ["README.md present"],
            }
            stdout = io.StringIO()
            with (
                mock.patch("tensey.cli.check_hardware", return_value=healthy),
                mock.patch("tensey.cli.LlamaServerClient") as mock_cls,
                redirect_stdout(stdout),
            ):
                mock_cls.return_value.chat_json.return_value = fake_llm_out
                rc = main(["scan", tmp, "--summarize"])

            self.assertEqual(rc, 0)
            data = json.loads(stdout.getvalue())
            self.assertEqual(data["cleanup_candidates"], [])
            self.assertEqual(data["llm_summary"]["cleanup_suggestions"], [])

    def test_format_bytes_and_prompt_units(self) -> None:
        self.assertEqual(_format_bytes(512), "512 B")
        self.assertEqual(_format_bytes(175803), "171.68 KiB")
        self.assertEqual(_format_bytes(47375698), "45.18 MiB")

        prompt = _build_scan_prompt(
            {
                "root": "/tmp/demo",
                "files_scanned": 5,
                "dirs_scanned": 1,
                "total_bytes": 175803,
                "duplicate_wasted_bytes": 0,
                "top_extensions": {".pyc": 5},
                "largest_files": [{"path": "/tmp/demo/a.pyc", "size_bytes": 175803}],
                "duplicate_groups": [],
                "cleanup_candidates": [
                    {
                        "reason": "python_bytecode_cache",
                        "paths": ["/tmp/demo/a.pyc"],
                        "reclaimable_bytes": 175803,
                    }
                ],
            }
        )
        self.assertIn("171.68 KiB", prompt)
        self.assertNotIn("175803", prompt)


if __name__ == "__main__":
    unittest.main()

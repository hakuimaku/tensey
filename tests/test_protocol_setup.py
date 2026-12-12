"""Unit tests for v1 protocol helpers, doctor, setup, and streaming CLI outputs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest import mock

from tensey.cli import main
from tensey.config import MODEL_FILES, load_config
from tensey.hardware import HardwareStatus
from tensey.llm_client import LlamaServerError
from tensey.models import MODELS
from tensey.protocol import (
    API_VERSION,
    ERR_HARDWARE_GUARD,
    ERR_MISSING_MODEL,
    ERR_SERVER_UNAVAILABLE,
)
from tensey.setup import run_doctor, run_setup


def _healthy_hw() -> HardwareStatus:
    return HardwareStatus(
        cpu_temp_c=50.0,
        temp_source="x86_pkg_temp",
        avail_ram_mb=8192,
        total_ram_mb=16384,
        can_run_local=True,
        reason="Hardware within safe thermal and memory limits.",
        thermal_guard_active=True,
    )


def _overheat_hw() -> HardwareStatus:
    return HardwareStatus(
        cpu_temp_c=88.0,
        temp_source="x86_pkg_temp",
        avail_ram_mb=8192,
        total_ram_mb=16384,
        can_run_local=False,
        reason="CPU temperature (88.0C via x86_pkg_temp) reached limit (82.0C).",
        thermal_guard_active=True,
    )


class _FakeDownloadResponse:
    def __init__(self, chunks: list[bytes], total_len: int | None = None) -> None:
        self.status = 200
        self._chunks = list(chunks)
        self.headers = {}
        if total_len is not None:
            self.headers["Content-Length"] = str(total_len)

    def read(self, _size: int = -1) -> bytes:
        if not self._chunks:
            return b""
        return self._chunks.pop(0)

    def __enter__(self) -> _FakeDownloadResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class TestDoctorAndSetup(unittest.TestCase):
    MODEL_BYTES = b"GGUFexample"

    def setUp(self) -> None:
        fake = replace(MODELS["fast"], size_bytes=len(self.MODEL_BYTES),
                       sha256=hashlib.sha256(self.MODEL_BYTES).hexdigest())
        model_patch = mock.patch.dict(MODELS, {"fast": fake})
        model_patch.start()
        self.addCleanup(model_patch.stop)


    def test_run_doctor_reports_missing_and_installed_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage_dir = root / "storage"
            models_dir = storage_dir / "models"
            models_dir.mkdir(parents=True)
            (models_dir / MODEL_FILES["fast"]).write_bytes(self.MODEL_BYTES)

            server_bin = root / "llama-server"
            server_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            env_file = root / "missing.env"

            with mock.patch.dict(
                os.environ,
                {
                    "TENSEY_STORAGE_DIR": str(storage_dir),
                    "TENSEY_LLAMA_SERVER": str(server_bin),
                    "TENSEY_MODEL": "3b",
                    "TENSEY_LEVEL": "medium",
                },
                clear=False,
            ):
                cfg = load_config(env_file=env_file)
                with (
                    mock.patch("tensey.setup.check_hardware", return_value=_healthy_hw()),
                    mock.patch("tensey.setup.LlamaServerClient.health", return_value=False),
                    mock.patch("tensey.setup.LlamaServerClient.read_pid", return_value=None),
                    mock.patch("tensey.setup.LlamaServerClient.read_active_profile", return_value=None),
                ):
                    doc = run_doctor(cfg, env_file=env_file)

            self.assertTrue(doc["ready"])
            self.assertFalse(doc["env_exists"])
            self.assertEqual(doc["defaults"]["model"], "balanced")
            self.assertEqual(doc["defaults"]["level"], "medium")
            self.assertEqual([m["id"] for m in doc["models"]], ["fast", "balanced", "power"])
            by_id = {m["id"]: m for m in doc["models"]}
            self.assertTrue(by_id["fast"]["installed"])
            self.assertFalse(by_id["balanced"]["installed"])
            self.assertTrue(by_id["balanced"]["active"])
            issue_codes = {item["code"] for item in doc["issues"]}
            self.assertIn("MISSING_ENV_FILE", issue_codes)
            self.assertIn("ACTIVE_MODEL_MISSING", issue_codes)

    def test_run_setup_creates_env_updates_selectively_and_downloads_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage_dir = root / "llm"
            env_file = root / "config" / ".env"
            server_bin = root / "llama-server"
            server_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            with mock.patch.dict(
                os.environ,
                {
                    "TENSEY_STORAGE_DIR": str(storage_dir),
                    "TENSEY_LLAMA_SERVER": str(server_bin),
                },
                clear=False,
            ):
                cfg = load_config(env_file=env_file)

            events: list[tuple[str, dict]] = []
            payload_bytes = [self.MODEL_BYTES[:4], self.MODEL_BYTES[4:]]

            with (
                mock.patch(
                    "tensey.setup.urllib.request.urlopen",
                    return_value=_FakeDownloadResponse(payload_bytes, total_len=len(self.MODEL_BYTES)),
                ),
                mock.patch("tensey.setup.check_hardware", return_value=_healthy_hw()),
                mock.patch("tensey.setup.LlamaServerClient.health", return_value=False),
                mock.patch("tensey.setup.LlamaServerClient.read_pid", return_value=None),
                mock.patch("tensey.setup.LlamaServerClient.read_active_profile", return_value=None),
            ):
                res = run_setup(
                    cfg,
                    env_file=env_file,
                    storage_dir=storage_dir,
                    server_bin=server_bin,
                    model="fast",
                    level="low",
                    download_models=["fast", "1.5b"],
                    event_fn=lambda ev, data: events.append((ev, data)),
                )

            self.assertTrue(env_file.is_file())
            self.assertTrue((storage_dir / "models" / MODEL_FILES["fast"]).is_file())
            self.assertEqual((storage_dir / "models" / MODEL_FILES["fast"]).read_bytes(), self.MODEL_BYTES)
            self.assertTrue(res["doctor"]["ready"])
            self.assertTrue(any(ev == "setup_progress" and data["model"] == "fast" for ev, data in events))

            # Append a custom comment and verify idempotent selective update preserves it.
            env_text = env_file.read_text(encoding="utf-8") + "# keep my comment\n"
            env_file.write_text(env_text, encoding="utf-8")
            with (
                mock.patch("tensey.setup.check_hardware", return_value=_healthy_hw()),
                mock.patch("tensey.setup.LlamaServerClient.health", return_value=False),
                mock.patch("tensey.setup.LlamaServerClient.read_pid", return_value=None),
                mock.patch("tensey.setup.LlamaServerClient.read_active_profile", return_value=None),
            ):
                res2 = run_setup(
                    cfg,
                    env_file=env_file,
                    level="high",
                    download_models=["1.5b"],
                )
            updated_text = env_file.read_text(encoding="utf-8")
            self.assertIn("# keep my comment", updated_text)
            self.assertIn("TENSEY_LEVEL=high", updated_text)
            self.assertIn("model_exists:fast", res2["actions"])

    def test_run_setup_cleans_part_file_on_download_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage_dir = root / "llm"
            env_file = root / "config" / ".env"
            server_bin = root / "llama-server"
            server_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            with mock.patch.dict(
                os.environ,
                {
                    "TENSEY_STORAGE_DIR": str(storage_dir),
                    "TENSEY_LLAMA_SERVER": str(server_bin),
                },
                clear=False,
            ):
                cfg = load_config(env_file=env_file)

            with mock.patch("tensey.setup.urllib.request.urlopen", side_effect=OSError("network down")):
                with self.assertRaises(OSError):
                    run_setup(
                        cfg,
                        env_file=env_file,
                        storage_dir=storage_dir,
                        download_models=["3b"],
                    )

            part_path = storage_dir / "models" / f"{MODEL_FILES['balanced']}.part"
            final_path = storage_dir / "models" / MODEL_FILES["balanced"]
            self.assertFalse(part_path.exists())
            self.assertFalse(final_path.exists())


    def test_resume_uses_range_and_verifies_digest_before_publish(self) -> None:
        from tensey.setup import _download_file_atomic

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / MODEL_FILES["fast"]
            part = target.with_name(f"{target.name}.part")
            part.write_bytes(self.MODEL_BYTES[:4])
            response = _FakeDownloadResponse([self.MODEL_BYTES[4:]])
            response.status = 206
            response.headers["Content-Range"] = f"bytes 4-{len(self.MODEL_BYTES) - 1}/{len(self.MODEL_BYTES)}"
            with mock.patch("tensey.setup.urllib.request.urlopen", return_value=response) as request:
                _download_file_atomic("https://example.com/model", target, model_id="fast", emit=mock.Mock())
            self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=4-")
            self.assertFalse(part.exists())
            self.assertEqual(target.read_bytes(), self.MODEL_BYTES)

            target.write_bytes(b"GGUF" + b"x" * (len(self.MODEL_BYTES) - 4))
            response = _FakeDownloadResponse([target.read_bytes()])
            with mock.patch("tensey.setup.urllib.request.urlopen", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "integrity check failed"):
                    _download_file_atomic("https://example.com/model", target, model_id="fast", emit=mock.Mock())
            self.assertFalse(part.exists())
            self.assertNotEqual(target.read_bytes(), self.MODEL_BYTES)

class TestCliProtocolV1(unittest.TestCase):
    def test_cli_doctor_and_setup_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage_dir = root / "llm"
            env_file = root / "tensey.env"
            server_bin = root / "llama-server"
            server_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            with (
                mock.patch("tensey.config.get_default_env_file", return_value=env_file),
                mock.patch("tensey.setup.get_default_env_file", return_value=env_file),
                mock.patch.dict(
                    os.environ,
                    {
                        "TENSEY_STORAGE_DIR": str(storage_dir),
                        "TENSEY_LLAMA_SERVER": str(server_bin),
                    },
                    clear=False,
                ),
                mock.patch("tensey.setup.check_hardware", return_value=_healthy_hw()),
                mock.patch("tensey.setup.LlamaServerClient.health", return_value=False),
                mock.patch("tensey.setup.LlamaServerClient.read_pid", return_value=None),
                mock.patch("tensey.setup.LlamaServerClient.read_active_profile", return_value=None),
            ):
                out_setup = io.StringIO()
                with redirect_stdout(out_setup):
                    rc_setup = main(["setup", "--stream", "jsonl"])
                self.assertEqual(rc_setup, 0)
                setup_events = [json.loads(line) for line in out_setup.getvalue().splitlines() if line.strip()]
                self.assertEqual(setup_events[-1]["event"], "result")
                self.assertTrue(setup_events[-1]["ok"])
                self.assertEqual(setup_events[-1]["api_version"], API_VERSION)

                out_doc = io.StringIO()
                with redirect_stdout(out_doc):
                    rc_doc = main(["doctor"])
                self.assertEqual(rc_doc, 0)
                doc_payload = json.loads(out_doc.getvalue())
                self.assertEqual(doc_payload["api_version"], API_VERSION)
                self.assertTrue(doc_payload["ok"])
                self.assertEqual(doc_payload["command"], "doctor")

    def test_cli_ask_stream_jsonl_events_and_errors(self) -> None:
        with (
            mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.llm_client.LlamaServerClient.ensure_running", return_value=None),
            mock.patch(
                "tensey.llm_client.LlamaServerClient.chat_json",
                return_value={"answer": "CPU temp is 50.0C and 8192 MiB RAM is free."},
            ),
        ):
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["ask", "--stream", "jsonl", "Check CPU temp and available RAM"])
            self.assertEqual(rc, 0)
            records = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
            event_names = [r["event"] for r in records]
            self.assertEqual(event_names[0], "start")
            self.assertIn("tool_start", event_names)
            self.assertIn("tool_end", event_names)
            self.assertIn("server_starting", event_names)
            self.assertIn("server_ready", event_names)
            self.assertIn("thinking", event_names)
            self.assertEqual(event_names[-1], "result")
            self.assertTrue(records[-1]["ok"])
            self.assertEqual(records[-1]["command"], "ask")

        # Hardware guard error emits JSONL error event + exit code 2
        with mock.patch("tensey.agent.check_hardware", return_value=_overheat_hw()):
            out_hw = io.StringIO()
            with redirect_stdout(out_hw):
                rc_hw = main(["ask", "--stream", "jsonl", "Check CPU temp and available RAM"])
            self.assertEqual(rc_hw, 2)
            hw_records = [json.loads(line) for line in out_hw.getvalue().splitlines() if line.strip()]
            self.assertEqual(hw_records[-1]["event"], "error")
            self.assertFalse(hw_records[-1]["ok"])
            self.assertEqual(hw_records[-1]["error"]["code"], ERR_HARDWARE_GUARD)

        # Missing model / server error emits JSONL error event + exit code 1
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.dict(os.environ, {"TENSEY_STORAGE_DIR": tmp}, clear=False),
                mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
                mock.patch(
                    "tensey.llm_client.LlamaServerClient.ensure_running",
                    side_effect=LlamaServerError("Model file not found"),
                ),
            ):
                out_srv = io.StringIO()
                with redirect_stdout(out_srv):
                    rc_srv = main(["ask", "--stream", "jsonl", "what is ls command"])
                self.assertEqual(rc_srv, 1)
                srv_records = [json.loads(line) for line in out_srv.getvalue().splitlines() if line.strip()]
                self.assertEqual(srv_records[-1]["event"], "error")
                self.assertEqual(srv_records[-1]["error"]["code"], ERR_MISSING_MODEL)

        with (
            mock.patch("tensey.agent.check_hardware", return_value=_healthy_hw()),
            mock.patch("tensey.llm_client.LlamaServerClient.ensure_running", side_effect=LlamaServerError("boom")),
            mock.patch("pathlib.Path.exists", return_value=True),
        ):
            out_srv2 = io.StringIO()
            with redirect_stdout(out_srv2):
                rc_srv2 = main(["ask", "--stream", "jsonl", "what is ls command"])
            self.assertEqual(rc_srv2, 1)
            srv_records2 = [json.loads(line) for line in out_srv2.getvalue().splitlines() if line.strip()]
            self.assertEqual(srv_records2[-1]["event"], "error")
            self.assertEqual(srv_records2[-1]["error"]["code"], ERR_SERVER_UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()

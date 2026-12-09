"""On-demand llama-server lifecycle and structured HTTP client."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from tensey.config import TenseyConfig


class LlamaServerError(RuntimeError):
    """Raised when llama-server fails to start, respond, or return valid JSON."""


class LlamaServerClient:
    """Manages local llama-server and performs schema-constrained chat completions."""

    def __init__(self, config: TenseyConfig) -> None:
        self.config = config

    def health(self) -> bool:
        """Return True if llama-server responds OK on /health."""
        req = urllib.request.Request(f"{self.config.base_url}/health", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def read_pid(self) -> int | None:
        """Return tracked PID if the process is still alive."""
        if not self.config.pid_file.exists():
            return None
        try:
            pid = int(self.config.pid_file.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
            return pid
        except (ValueError, OSError):
            self.config.pid_file.unlink(missing_ok=True)
            self.config.state_file.unlink(missing_ok=True)
            return None

    def read_active_profile(self) -> str | None:
        """Return the profile name of the tracked running server, if any."""
        if self.read_pid() is None or not self.config.state_file.exists():
            return None
        try:
            data = json.loads(self.config.state_file.read_text(encoding="utf-8"))
            profile = data.get("profile")
            return profile if isinstance(profile, str) else None
        except (OSError, json.JSONDecodeError):
            return None

    def ensure_running(self, startup_timeout_s: float = 30.0) -> None:
        """Start llama-server if not already healthy, restarting on profile mismatch."""
        active_profile = self.read_active_profile()
        if self.health():
            if active_profile is not None and active_profile != self.config.profile.name:
                self.stop()
            else:
                return

        if not self.config.server_bin.exists():
            raise LlamaServerError(f"llama-server binary not found: {self.config.server_bin}")
        if not self.config.profile.model_path.exists():
            raise LlamaServerError(f"Model file not found: {self.config.profile.model_path}")

        self.config.pid_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.config.server_bin),
            "-m", str(self.config.profile.model_path),
            "--host", self.config.host,
            "--port", str(self.config.port),
            "-t", str(self.config.profile.threads),
            "-c", str(self.config.profile.ctx_size),
        ]
        log_fh = self.config.log_file.open("ab")
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_fh.close()

        self.config.pid_file.write_text(str(proc.pid), encoding="utf-8")
        self.config.state_file.write_text(
            json.dumps({"pid": proc.pid, "profile": self.config.profile.name}),
            encoding="utf-8",
        )

        deadline = time.monotonic() + startup_timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise LlamaServerError(
                    f"llama-server exited early (code {proc.returncode}). Check {self.config.log_file}"
                )
            if self.health():
                return
            time.sleep(0.25)

        raise LlamaServerError(f"Timed out waiting for llama-server at {self.config.base_url}")

    def stop(self) -> bool:
        """Stop the tracked llama-server process if running."""
        pid = self.read_pid()
        if pid is None:
            return False
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
                time.sleep(0.1)
            except OSError:
                break
        self.config.pid_file.unlink(missing_ok=True)
        self.config.state_file.unlink(missing_ok=True)
        return True

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Send a single-turn completion constrained by JSON Schema."""
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": max_tokens or self.config.profile.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "tensey_response",
                    "strict": True,
                    "schema": json_schema,
                },
            },
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.config.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LlamaServerError(f"llama-server request failed: {exc}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
            return json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LlamaServerError(f"Unexpected response payload from llama-server: {body}") from exc

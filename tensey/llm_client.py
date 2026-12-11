"""On-demand llama-server lifecycle and structured HTTP client."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from tensey.config import TenseyConfig


class LlamaServerError(RuntimeError):
    """Raised when llama-server fails to start, respond, or return valid JSON."""


class LlamaServerClient:
    """Manages local llama-server and performs schema-constrained chat completions."""

    def __init__(self, config: TenseyConfig) -> None:
        self.config = config

    def health(self) -> bool:
        """Return True if llama-server responds with a valid OK payload on /health."""
        req = urllib.request.Request(f"{self.config.base_url}/health", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status != 200:
                    return False
                body = resp.read().decode("utf-8", errors="replace")
                data = json.loads(body)
                return isinstance(data, dict) and data.get("status") == "ok"
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return False

    def _is_pid_alive(self, pid: int) -> bool:
        """Return True if pid exists and is not a reaped or zombie process."""
        try:
            waited_pid, _ = os.waitpid(pid, os.WNOHANG)
            if waited_pid == pid:
                return False
        except ChildProcessError:
            pass

        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

        # On Linux, os.kill(pid, 0) still succeeds on zombie (<defunct>) processes.
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            rparen = stat_text.rfind(")")
            if rparen != -1 and stat_text[rparen + 2 : rparen + 3] == "Z":
                return False
        except OSError:
            pass

        return True

    def read_pid(self) -> int | None:
        """Return tracked PID if the process is still alive."""
        if not self.config.pid_file.exists():
            return None
        try:
            pid = int(self.config.pid_file.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            self.config.pid_file.unlink(missing_ok=True)
            self.config.state_file.unlink(missing_ok=True)
            return None

        if self._is_pid_alive(pid):
            return pid

        self.config.pid_file.unlink(missing_ok=True)
        self.config.state_file.unlink(missing_ok=True)
        return None

    def read_active_state(self) -> dict[str, Any] | None:
        """Return tracked server state dict if the process is alive and readable."""
        if self.read_pid() is None or not self.config.state_file.exists():
            return None
        try:
            data = json.loads(self.config.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def read_active_profile(self) -> str | None:
        """Return the profile name of the tracked running server, if any."""
        data = self.read_active_state()
        if data is None:
            return None
        profile = data.get("profile")
        return profile if isinstance(profile, str) else None

    def _matches_active_server(self, state: dict[str, Any] | None) -> bool:
        """Check whether the running server matches required model/ctx/threads."""
        if state is None:
            return True
        sig = self.config.profile.server_signature
        if all(key in state for key in sig):
            return all(state.get(key) == val for key, val in sig.items())
        active_profile = state.get("profile")
        return active_profile is None or active_profile == self.config.profile.name

    def ensure_running(self, startup_timeout_s: float | None = None) -> None:
        """Start llama-server if not already healthy, restarting on server config mismatch."""
        timeout_s = startup_timeout_s if startup_timeout_s is not None else self.config.startup_timeout_s
        active_state = self.read_active_state()
        if self.health():
            if not self._matches_active_server(active_state):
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
            json.dumps(
                {
                    "pid": proc.pid,
                    "profile": self.config.profile.name,
                    **self.config.profile.server_signature,
                }
            ),
            encoding="utf-8",
        )

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self.config.pid_file.unlink(missing_ok=True)
                self.config.state_file.unlink(missing_ok=True)
                raise LlamaServerError(
                    f"llama-server exited early (code {proc.returncode}). Check {self.config.log_file}"
                )
            if self.health():
                return
            time.sleep(0.25)

        try:
            self.stop()
        except LlamaServerError:
            pass
        raise LlamaServerError(
            f"Timed out waiting for llama-server at {self.config.base_url} after {timeout_s:.1f}s"
        )

    def stop(self, timeout_s: float = 5.0, kill_timeout_s: float = 2.0) -> bool:
        """Stop the tracked llama-server process with SIGKILL fallback if needed."""
        pid = self.read_pid()
        if pid is None:
            return False

        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            self.config.pid_file.unlink(missing_ok=True)
            self.config.state_file.unlink(missing_ok=True)
            return True

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self._is_pid_alive(pid):
                self.config.pid_file.unlink(missing_ok=True)
                self.config.state_file.unlink(missing_ok=True)
                return True
            time.sleep(0.1)

        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            self.config.pid_file.unlink(missing_ok=True)
            self.config.state_file.unlink(missing_ok=True)
            return True

        kill_deadline = time.monotonic() + kill_timeout_s
        while time.monotonic() < kill_deadline:
            if not self._is_pid_alive(pid):
                self.config.pid_file.unlink(missing_ok=True)
                self.config.state_file.unlink(missing_ok=True)
                return True
            time.sleep(0.1)

        raise LlamaServerError(
            f"llama-server (pid {pid}) did not exit after SIGTERM and SIGKILL; keeping PID file."
        )

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        max_tokens: int | None = None,
        max_retries: int = 1,
        *,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        """Send a single-turn completion constrained by JSON Schema with bounded retry."""
        effective_max_tokens = max_tokens or self.config.profile.max_tokens
        token_cap = max(effective_max_tokens, min(1024, self.config.profile.ctx_size // 2))

        for attempt in range(max_retries + 1):
            payload = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": effective_max_tokens,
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
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace").strip()[:200]
                except OSError:
                    pass
                msg = f"llama-server HTTP {exc.code}: {detail or exc.reason}"
                raise LlamaServerError(msg) from exc
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                raise LlamaServerError(f"llama-server request failed: {exc}") from exc

            try:
                choice = body["choices"][0]
                finish_reason = choice.get("finish_reason")
                content = choice["message"]["content"]
                if not isinstance(content, str):
                    raise TypeError("message content is not a string")
            except (KeyError, IndexError, TypeError) as exc:
                raise LlamaServerError(f"Unexpected response structure from llama-server: {exc}") from exc

            try:
                parsed = json.loads(content)
                if not isinstance(parsed, dict):
                    raise LlamaServerError("llama-server returned non-object JSON payload.")
                return parsed
            except json.JSONDecodeError as exc:
                if attempt < max_retries:
                    if finish_reason == "length":
                        effective_max_tokens = min(effective_max_tokens * 2, token_cap)
                    continue
                if finish_reason == "length":
                    raise LlamaServerError(
                        f"llama-server response truncated at max_tokens={effective_max_tokens} "
                        "(finish_reason='length')."
                    ) from exc
                raise LlamaServerError(
                    f"llama-server returned invalid JSON (finish_reason={finish_reason!r}): {exc}"
                ) from exc

        raise LlamaServerError("llama-server chat_json failed after retries.")

"""On-demand llama-server lifecycle and chat completion client."""

from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tensey.config import CONTEXT_RESERVE_TOKENS, TenseyConfig
from tensey.hardware import HardwareGuardError
from tensey.llm_supervisor import MIB, memory_budget_mb, memory_cgroup, require_memory, write_runtime_file


class LlamaServerError(RuntimeError):
    """Raised when llama-server fails to start, respond, or return valid JSON."""


class LlamaServerClient:
    """Manages local llama-server and performs chat completions."""

    def __init__(
        self,
        config: TenseyConfig,
        *,
        on_decode: Callable[[tuple[int, float] | None], None] | None = None,
    ) -> None:
        self.config = config
        self._on_decode = on_decode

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
        """Return the tracked server PID only while the executable matches."""
        try:
            pid = int(self.config.pid_file.read_text(encoding="utf-8").strip())
            if pid > 0 and os.path.samefile(f"/proc/{pid}/exe", self.config.server_bin):
                return pid if self._is_pid_alive(pid) else None
        except (ValueError, OSError):
            pass
        return None

    def _read_state(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.config.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def read_active_state(self) -> dict[str, Any] | None:
        """Return tracked server state if the process is alive and readable."""
        return self._read_state() if self.read_pid() is not None else None

    def read_active_profile(self) -> str | None:
        """Return the profile name of the tracked running server, if any."""
        data = self.read_active_state()
        if data is None:
            return None
        profile = data.get("profile")
        return profile if isinstance(profile, str) else None

    def _matches_active_server(self, state: dict[str, Any]) -> bool:
        """Require all startup settings so older state without a slot count is replaced."""
        return all(state.get(key) == value for key, value in self.config.profile.server_signature.items())

    @property
    def _scope_name(self) -> str:
        key = hashlib.sha256(os.fsencode(self.config.pid_file.resolve())).hexdigest()[:16]
        return f"tensey-llama-{key}.scope"

    @property
    def _failure_file(self) -> Path:
        return self.config.state_file.with_suffix(".failure.json")

    def _failure_message(self, run_id: str) -> str | None:
        try:
            failure = json.loads(self._failure_file.read_text(encoding="utf-8"))
            if isinstance(failure, dict) and failure.get("run_id") == run_id:
                return str(failure["message"])
        except (OSError, ValueError, KeyError):
            pass
        return None

    def ensure_running(self, startup_timeout_s: float | None = None) -> None:
        """Start a supervised llama-server or reuse a matching instance."""
        self.config.pid_file.parent.mkdir(parents=True, exist_ok=True)
        with self.config.pid_file.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._ensure_running(startup_timeout_s)

    def _ensure_running(self, startup_timeout_s: float | None) -> None:
        timeout_s = startup_timeout_s if startup_timeout_s is not None else self.config.startup_timeout_s
        if not self.config.server_bin.exists():
            raise LlamaServerError(f"llama-server binary not found: {self.config.server_bin}")
        profile = self.config.profile
        if not profile.model_path.exists():
            raise LlamaServerError(f"Model file not found: {profile.model_path}")

        reserve_mb = self.config.min_avail_ram_mb
        budget_mb = memory_budget_mb(profile.model, profile.model_path.stat().st_size, profile.ctx_size)
        state = self._read_state() or {}
        managed = bool(state.get("run_id"))
        pid = self.read_pid()
        if self.health():
            if (
                managed and pid is not None and self._matches_active_server(state)
                and state.get("memory_max_mb") == budget_mb and state.get("reserve_mb") == reserve_mb
            ):
                try:
                    memory_cgroup(self._scope_name, budget_mb, pid)
                except (OSError, HardwareGuardError):
                    pass
                else:
                    return
            if not managed and pid is None:
                raise LlamaServerError(f"An untracked server is already listening at {self.config.base_url}.")

        self._stop()
        require_memory(reserve_mb, budget_mb)
        run_id = uuid.uuid4().hex
        signature = profile.server_signature
        write_runtime_file(
            self.config.state_file,
            json.dumps({
                "run_id": run_id,
                "profile": profile.name,
                "memory_max_mb": budget_mb,
                "reserve_mb": reserve_mb,
                **signature,
            }),
        )
        launcher = [
            "systemd-run", "--user", "--scope", "--quiet", "--expand-environment=no",
            f"--unit={self._scope_name}", f"--property=MemoryMax={budget_mb * MIB}",
            "--property=MemorySwapMax=0", "--property=OOMPolicy=continue",
            "--property=TimeoutStopSec=2s",
            sys.executable, "-m", "tensey.llm_supervisor", self._scope_name,
            str(self.config.pid_file), str(self._failure_file), run_id, str(budget_mb), str(reserve_mb),
            str(self.config.server_bin.resolve()), "-m", str(profile.model_path.resolve()),
            "--host", self.config.host, "--port", str(self.config.port),
            "-t", str(profile.threads), "-c", str(profile.ctx_size),
            "--parallel", str(signature["parallel"]),
            *profile.model_spec.server_args,
        ]
        try:
            with self.config.log_file.open("ab") as log:
                proc = subprocess.Popen(
                    launcher, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as exc:
            self.config.state_file.unlink(missing_ok=True)
            raise LlamaServerError(f"Cannot start a memory-limited llama-server: {exc}") from exc

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            returncode = proc.poll()
            if message := self._failure_message(run_id):
                raise HardwareGuardError(message)
            if returncode is not None:
                self.config.pid_file.unlink(missing_ok=True)
                self.config.state_file.unlink(missing_ok=True)
                raise LlamaServerError(
                    f"Memory-limited llama-server exited early (code {returncode}). "
                    f"Check the systemd user scope and {self.config.log_file}."
                )
            if self.read_pid() is not None and self.health():
                return
            time.sleep(0.25)

        self._stop()
        raise LlamaServerError(
            f"Timed out waiting for llama-server at {self.config.base_url} after {timeout_s:.1f}s"
        )

    def stop(self, timeout_s: float = 5.0, kill_timeout_s: float = 2.0) -> bool:
        """Stop the managed scope or the tracked server from an older version."""
        if not self.config.pid_file.parent.is_dir():
            return False
        with self.config.pid_file.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._stop(timeout_s, kill_timeout_s)

    def _stop(self, timeout_s: float = 5.0, kill_timeout_s: float = 2.0) -> bool:
        state = self._read_state()
        if state and state.get("run_id"):
            try:
                result = subprocess.run(
                    ["systemctl", "--user", "stop", self._scope_name],
                    capture_output=True, text=True, timeout=timeout_s + kill_timeout_s,
                    env={**os.environ, "LC_ALL": "C"},
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise LlamaServerError(f"Cannot stop the llama-server scope: {exc}") from exc
            if result.returncode == 0 or (self.read_pid() is None and "not loaded" in result.stderr):
                self.config.pid_file.unlink(missing_ok=True)
                self.config.state_file.unlink(missing_ok=True)
                return result.returncode == 0
            raise LlamaServerError(f"Cannot stop the llama-server scope: {result.stderr.strip()}")

        pid = self.read_pid()
        if pid is None:
            self.config.pid_file.unlink(missing_ok=True)
            self.config.state_file.unlink(missing_ok=True)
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

    @contextmanager
    def _open_request(
        self, endpoint: str, payload: dict[str, Any], run_id: str | None,
    ) -> Iterator[http.client.HTTPResponse]:
        if isinstance(run_id, str) and (message := self._failure_message(run_id)):
            raise HardwareGuardError(message)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.config.base_url}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:
                yield resp
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()[:200]
            except OSError:
                pass
            msg = f"llama-server HTTP {exc.code}: {detail or exc.reason}"
            raise LlamaServerError(msg) from exc
        except (OSError, http.client.HTTPException, EOFError, json.JSONDecodeError, UnicodeError) as exc:
            if isinstance(run_id, str):
                # The connection may close before the supervisor records a cgroup OOM.
                for _ in range(3):
                    if message := self._failure_message(run_id):
                        raise HardwareGuardError(message) from exc
                    time.sleep(0.1)
            raise LlamaServerError(f"llama-server request failed: {exc}") from exc

    def _report_decode(self, timings: Any) -> None:
        if self._on_decode is None:
            return
        if isinstance(timings, dict):
            tokens = timings.get("predicted_n")
            elapsed_ms = timings.get("predicted_ms")
            if (
                type(tokens) is int and tokens >= 0
                and type(elapsed_ms) in (int, float) and math.isfinite(elapsed_ms) and elapsed_ms >= 0
            ):
                self._on_decode((tokens, elapsed_ms))
                return
        self._on_decode(None)

    def _request_chat(
        self, payload: dict[str, Any], run_id: str | None,
    ) -> tuple[str, str | None, int | None]:
        with self._open_request("/v1/chat/completions", payload, run_id) as resp:
            body = json.loads(resp.read())

        try:
            choice = body["choices"][0]
            message = choice["message"]["content"]
            if not isinstance(message, str):
                raise TypeError("message content is not a string")
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise LlamaServerError(f"Unexpected response structure from llama-server: {exc}") from exc
        self._report_decode(body.get("timings"))
        usage = body.get("usage")
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        if type(prompt_tokens) is not int or prompt_tokens <= 0:
            prompt_tokens = None
        return message, finish_reason, prompt_tokens

    def _stream_chat(
        self,
        payload: dict[str, Any],
        run_id: str | None,
        on_delta: Callable[[str], None],
    ) -> str:
        parts: list[str] = []
        timings = None
        with self._open_request("/v1/chat/completions", {**payload, "stream": True}, run_id) as resp:
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if not isinstance(chunk, dict):
                    raise LlamaServerError("Unexpected llama-server chat stream chunk.")
                if error := chunk.get("error"):
                    detail = error.get("message", error) if isinstance(error, dict) else error
                    raise LlamaServerError(f"llama-server chat stream failed: {str(detail)[:200]}")
                timings = chunk.get("timings", timings)
                choices = chunk.get("choices") or []
                try:
                    content = choices[0].get("delta", {}).get("content") if choices else None
                except (AttributeError, KeyError, TypeError) as exc:
                    raise LlamaServerError("Unexpected llama-server chat stream delta.") from exc
                if isinstance(content, str) and content:
                    parts.append(content)
                    on_delta(content)
            else:
                raise EOFError("chat stream ended before [DONE]")
        self._report_decode(timings)
        return "".join(parts)

    def chat_input_tokens(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: dict[str, Any] | None = None,
    ) -> int:
        """Count the model's formatted chat prompt, including special tokens."""
        run_id = (self._read_state() or {}).get("run_id")
        template_params: dict[str, Any] = {"messages": messages}
        if response_format is not None:
            template_params["response_format"] = response_format
        with self._open_request("/apply-template", template_params, run_id) as resp:
            body = json.loads(resp.read())
        prompt = body.get("prompt") if isinstance(body, dict) else None
        if not isinstance(prompt, str):
            raise LlamaServerError("llama-server did not return a formatted chat prompt.")
        payload = {"content": prompt, "add_special": True, "parse_special": True}
        with self._open_request("/tokenize", payload, run_id) as resp:
            body = json.loads(resp.read())
        tokens = body.get("tokens") if isinstance(body, dict) else None
        if not isinstance(tokens, list) or not tokens or any(type(token) is not int for token in tokens):
            raise LlamaServerError("llama-server did not return chat prompt tokens.")
        return len(tokens)

    def chat_text(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        on_delta: Callable[[str], None] | None = None,
        grammar: str | None = None,
    ) -> str:
        """Send a chat completion that returns plain text."""
        state = self._read_state()
        run_id = state.get("run_id") if state else None
        spec = self.config.profile.model_spec
        payload = {
            **spec.sampling,
            "messages": messages,
            "temperature": spec.chat_temperature if temperature is None else temperature,
            "max_tokens": self.config.profile.chat_max_tokens,
        }
        if grammar is not None:
            payload["grammar"] = grammar
        if on_delta is None:
            content, _, _ = self._request_chat(payload, run_id)
        else:
            content = self._stream_chat(payload, run_id, on_delta)
        if not content.strip():
            raise LlamaServerError("llama-server returned an empty chat response.")
        return content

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
        profile = self.config.profile
        effective_max_tokens = max_tokens or profile.max_tokens
        state = self._read_state()
        run_id = state.get("run_id") if state else None
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "tensey_response",
                "strict": True,
                "schema": json_schema,
            },
        }
        input_tokens = None

        for attempt in range(max_retries + 1):
            content, finish_reason, reported_input_tokens = self._request_chat({
                **profile.model_spec.sampling,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": effective_max_tokens,
                "response_format": response_format,
            }, run_id)

            try:
                parsed = json.loads(content)
                if not isinstance(parsed, dict):
                    raise LlamaServerError("llama-server returned non-object JSON payload.")
                return parsed
            except json.JSONDecodeError as exc:
                truncated = finish_reason == "length"
                minimum_retry_tokens = effective_max_tokens + 1 if truncated else effective_max_tokens
                retry_max_tokens = (
                    min(effective_max_tokens * 2, 1024, profile.ctx_size // 2)
                    if truncated else effective_max_tokens
                )
                if attempt < max_retries and retry_max_tokens >= minimum_retry_tokens:
                    if input_tokens is None:
                        # Only max_tokens changes between attempts, so the formatted input count can be reused.
                        input_tokens = reported_input_tokens or self.chat_input_tokens(
                            messages, response_format=response_format,
                        )
                    remaining = profile.ctx_size - input_tokens - CONTEXT_RESERVE_TOKENS
                    retry_max_tokens = min(retry_max_tokens, remaining)
                    if retry_max_tokens > 0 and retry_max_tokens >= minimum_retry_tokens:
                        effective_max_tokens = retry_max_tokens
                        continue
                if truncated:
                    raise LlamaServerError(
                        f"llama-server response truncated at max_tokens={effective_max_tokens} "
                        "(finish_reason='length')."
                    ) from exc
                raise LlamaServerError(
                    f"llama-server returned invalid JSON (finish_reason={finish_reason!r}): {exc}"
                ) from exc

        raise LlamaServerError("llama-server chat_json failed after retries.")

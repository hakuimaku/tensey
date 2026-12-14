"""On-demand llama-server lifecycle and chat completion client."""

from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import math
import os
import re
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
from tensey.deadline import ACTIVE_AGENT, AgentInterruption, cap_timeout, check_deadline
from tensey.hardware import HardwareGuardError
from tensey.llm_supervisor import MIB, memory_cgroup, require_memory, write_runtime_file
from tensey.server_runtime import (
    PROC_ROOT, STATE_VERSION, Process, Scope, StartupSettings, boot_id, endpoint_at, file_identity,
    has_supervisor, inspect_scope, observed_gpu_layers, process_group, read_process, systemctl,
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_DIRECT_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _valid_run_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


class LlamaServerError(RuntimeError):
    """Raised when llama-server fails to start, respond, or return valid JSON."""


class ManagedServerChanged(LlamaServerError):
    """The pinned server was replaced before the next HTTP exchange."""


class AgentContextError(ValueError):
    """The Agent request cannot fit without losing required input."""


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
        self._server_run_id: str | None = None
        self._server_settings: StartupSettings | None = None

    def health(self, managed_endpoint: str | None = None) -> bool:
        """Return True if llama-server responds with a valid OK payload on /health."""
        check = _DIRECT_HTTP.open if managed_endpoint is not None else urllib.request.urlopen
        req = urllib.request.Request(f"{managed_endpoint or self.config.base_url}/health", method="GET")
        try:
            with check(req, timeout=cap_timeout(2.0)) as resp:
                if resp.status != 200:
                    return False
                body = self._read_body(resp, timeout=2.0).decode("utf-8", errors="replace")
                data = json.loads(body)
                return isinstance(data, dict) and data.get("status") == "ok"
        except urllib.error.HTTPError as exc:
            exc.close()
            check_deadline()
            return False
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            check_deadline()
            return False

    def _read_state(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.config.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    @property
    def _scope_prefix(self) -> str:
        key = hashlib.sha256(os.fsencode(self.config.pid_file.resolve())).hexdigest()[:16]
        return f"tensey-llama-{key}"

    def _scope_for_run(self, run_id: str) -> str:
        return f"{self._scope_prefix}-{run_id}.scope"

    @property
    def _failure_file(self) -> Path:
        return self.config.state_file.with_suffix(".failure.json")

    def _read_pid_file(self) -> int | None:
        try:
            pid = int(self.config.pid_file.read_text(encoding="utf-8").strip())
        except FileNotFoundError:
            return None
        if pid < 1:
            raise ValueError("Invalid llama-server PID file.")
        return pid

    def _ready_process(self, state: dict[str, Any]) -> Process | None:
        if state.get("state_version") != STATE_VERSION or not _valid_run_id(state.get("run_id")):
            return None
        pid = self._read_pid_file()
        if pid is None or pid != state.get("pid") or state.get("boot_id") != boot_id():
            return None
        process = read_process(pid)
        if process is None or process.start_ticks != state.get("pid_start_ticks"):
            return None
        group = process_group(pid)
        name = self._scope_for_run(state["run_id"])
        if group is None or group.name != name or state.get("scope") != name or str(group) != state.get("scope_cgroup"):
            return None
        group_stat = group.stat()
        if [group_stat.st_dev, group_stat.st_ino] != state.get("scope_inode"):
            return None
        exe_stat = (PROC_ROOT / str(pid) / "exe").stat()
        executable = state.get("executable_identity")
        if not isinstance(executable, list) or [exe_stat.st_dev, exe_stat.st_ino] != executable[:2]:
            return None
        return process

    def read_pid(self) -> int | None:
        """Read the PID of a verified, tracked server."""
        try:
            process = self._ready_process(self._read_state() or {})
            return process.pid if process is not None else None
        except (OSError, ValueError, IndexError):
            return None

    def read_active_state(self) -> dict[str, Any] | None:
        """Return verified tracked server state."""
        state = self._read_state()
        try:
            return state if state is not None and self._ready_process(state) is not None else None
        except (OSError, ValueError, IndexError):
            return None

    def read_active_profile(self) -> str | None:
        state = self.read_active_state()
        profile = state.get("profile") if state is not None else None
        return profile if isinstance(profile, str) else None

    def _matches_active_server(self, state: dict[str, Any], settings: StartupSettings) -> bool:
        offloaded = state.get("offloaded_gpu_layers")
        if settings.gpu_layers and (type(offloaded) is not int or not 0 < offloaded <= settings.gpu_layers):
            return False
        return all(type(state.get(key)) is type(value) and state[key] == value
                   for key, value in settings.identity.items())

    def read_server_failure(self, run_id: str | None = None) -> dict[str, Any] | None:
        if run_id is None:
            run_id = (self._read_state() or {}).get("run_id")
        if not isinstance(run_id, str):
            return None
        try:
            failure = json.loads(self._failure_file.read_text(encoding="utf-8"))
            if isinstance(failure, dict) and failure.get("run_id") == run_id and isinstance(failure.get("message"), str):
                return failure
        except (OSError, ValueError):
            pass
        return None

    def _failure_message(self, run_id: str) -> str | None:
        failure = self.read_server_failure(run_id)
        return failure["message"] if failure else None

    @contextmanager
    def _server_lock(self, mode: int) -> Iterator[None]:
        with self.config.pid_file.with_suffix(".lock").open("a") as lock:
            run = ACTIVE_AGENT.get()
            if run is not None and run.expires_at is not None:
                while True:
                    check_deadline()
                    try:
                        fcntl.flock(lock, mode | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(cap_timeout(0.05))
            else:
                fcntl.flock(lock, mode)
            yield

    def _supervisor(self, scope: Scope, run_id: str) -> Process | None:
        for pid in scope.members():
            try:
                process = read_process(pid)
                if process and has_supervisor(process, scope.name, self.config.pid_file, self._failure_file, run_id):
                    if process_group(pid) == scope.group and read_process(pid) == process:
                        return process
            except (FileNotFoundError, ProcessLookupError):
                continue
        return None

    def _owned_scope(self, state: dict[str, Any] | None, cap: Callable[[float], float]) -> tuple[Scope | None, Process | None]:
        pid = self._read_pid_file()
        child = read_process(pid) if pid is not None else None
        if state is None:
            if self.config.state_file.exists() or child is not None:
                raise LlamaServerError("Cannot establish ownership from the llama-server tracking files.")
            names = [f"{self._scope_prefix}.scope", f"{self._scope_prefix}-*.scope"]
            result = systemctl(["list-units", "--all", "--type=scope", "--plain", "--no-legend", "--", *names], cap(2.0))
            if result.returncode != 0 or any(
                inspect_scope(line.split()[0], cap(2.0)) is not None for line in result.stdout.splitlines() if line.strip()
            ):
                raise LlamaServerError("Cannot rule out an untracked llama-server scope.")
            return None, None

        run_id = state.get("run_id")
        version = state.get("state_version")
        if not _valid_run_id(run_id) or (version is not None and version != STATE_VERSION):
            raise LlamaServerError("Cannot establish ownership from the llama-server state.")
        name = self._scope_for_run(run_id) if version == STATE_VERSION else f"{self._scope_prefix}.scope"
        if version == STATE_VERSION and state.get("scope") != name:
            raise LlamaServerError("The llama-server scope does not match its launch ID.")
        if pid is None and type(state.get("pid")) is int and state["pid"] > 0:
            recorded = read_process(state["pid"])
            if recorded and recorded.start_ticks == state.get("pid_start_ticks") and state.get("boot_id") == boot_id():
                raise LlamaServerError("The PID file is missing for a live tracked server.")
        scope = inspect_scope(name, cap(2.0))
        if scope is None:
            if child is not None:
                raise LlamaServerError("A live tracked PID remains without its llama-server scope.")
            return None, None

        if child is not None and process_group(child.pid) != scope.group:
            raise LlamaServerError("The tracked PID is outside the llama-server scope.")
        if "pid" in state and child is not None and self._ready_process(state) != child:
            raise LlamaServerError("The tracked llama-server PID identity changed.")
        if version == STATE_VERSION and child is not None and "pid" in state:
            if state.get("scope_invocation_id") != scope.invocation_id:
                raise LlamaServerError("The tracked llama-server scope invocation changed.")
            return scope, child
        supervisor = self._supervisor(scope, run_id)
        if supervisor is None or (child is not None and child.parent != supervisor.pid):
            raise LlamaServerError("Cannot verify the supervisor for the tracked llama-server scope.")
        return scope, child

    def ensure_running(self, startup_timeout_s: float | None = None) -> None:
        """Reuse a verified server or switch under the startup lock."""
        self.config.pid_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._server_lock(fcntl.LOCK_EX):
                self._ensure_running(startup_timeout_s)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            check_deadline()
            raise LlamaServerError(f"Cannot verify or start llama-server: {exc}") from exc

    def _ensure_running(self, startup_timeout_s: float | None) -> None:
        timeout_s = cap_timeout(startup_timeout_s if startup_timeout_s is not None else self.config.startup_timeout_s)
        settings = StartupSettings.from_config(self.config)
        check_deadline()
        state = self._read_state()
        scope, child = self._owned_scope(state, cap_timeout)
        endpoint, conflict = endpoint_at(settings.addresses, settings.port, child.pid if child else None)
        if conflict:
            raise LlamaServerError(f"An untracked listener conflicts with {self.config.base_url}.")
        if scope and child and endpoint and state and self._matches_active_server(state, settings):
            try:
                memory_cgroup(scope.name, settings.memory_max_mb, child.pid)
            except (OSError, HardwareGuardError):
                pass
            else:
                if (self.health(endpoint) and settings.files_match() and read_process(child.pid) == child
                        and endpoint_at(settings.addresses, settings.port, child.pid) == (endpoint, False)):
                    check_deadline()
                    self._server_run_id, self._server_settings = state["run_id"], settings
                    return

        if not settings.files_match():
            raise LlamaServerError("The target executable or checkpoint changed before switch.")
        if scope is not None:
            if run := ACTIVE_AGENT.get():
                run.evidence["target_profile"] = self.config.profile.name
            self._stop_scope(scope, child, state["run_id"], self._stop_cap(7.0), "previous_")
        self._clear_tracking()
        self._server_run_id, self._server_settings = None, None
        try:
            self._admit_and_launch(settings, timeout_s)
        except (HardwareGuardError, LlamaServerError, OSError, ValueError, subprocess.SubprocessError) as exc:
            if scope is None:
                raise
            error = HardwareGuardError if isinstance(exc, HardwareGuardError) else LlamaServerError
            raise error(f"Previous llama-server stopped. Target {self.config.profile.name} failed: {exc}") from exc

    def _admit_and_launch(self, settings: StartupSettings, timeout_s: float) -> None:
        check_deadline()
        require_memory(settings.reserve_mb, settings.memory_max_mb)
        check_deadline()
        if not settings.files_match():
            raise LlamaServerError("The target executable or checkpoint changed during startup preparation.")
        if endpoint_at(settings.addresses, settings.port, None)[1]:
            raise LlamaServerError(f"An untracked listener conflicts with {self.config.base_url}.")
        self._launch(settings, timeout_s)

    def _launch(self, settings: StartupSettings, timeout_s: float) -> None:
        run_id = uuid.uuid4().hex
        name = self._scope_for_run(run_id)
        state = {"run_id": run_id, "profile": self.config.profile.name, "scope": name, **settings.identity}
        write_runtime_file(self.config.state_file, json.dumps(state))
        launcher = [
            "systemd-run", "--user", "--scope", "--quiet", "--expand-environment=no",
            f"--unit={name}", f"--property=MemoryMax={settings.memory_max_mb * MIB}",
            "--property=MemorySwapMax=0", "--property=OOMPolicy=continue", "--property=TimeoutStopSec=2s",
            sys.executable, "-m", "tensey.llm_supervisor", name, str(self.config.pid_file),
            str(self._failure_file), run_id, str(settings.memory_max_mb), str(settings.reserve_mb), *settings.argv,
        ]
        try:
            log = self.config.log_file.open("a+b" if settings.gpu_layers else "ab")
        except OSError as exc:
            self._clear_tracking()
            raise LlamaServerError(f"Cannot open the llama-server log: {exc}") from exc

        with log:
            try:
                log_offset = os.fstat(log.fileno()).st_size if settings.gpu_layers else 0
                proc = subprocess.Popen(
                    launcher, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            except OSError as exc:
                self._clear_tracking()
                raise LlamaServerError(f"Cannot start a memory-limited llama-server: {exc}") from exc

            deadline = time.monotonic() + timeout_s
            gpu_log_deadline = None
            try:
                while time.monotonic() < deadline:
                    check_deadline()
                    if message := self._failure_message(run_id):
                        raise HardwareGuardError(message)
                    if (status := proc.poll()) is not None:
                        raise LlamaServerError(
                            f"Memory-limited llama-server exited early (code {status}). "
                            f"Check the systemd user scope and {self.config.log_file}."
                        )
                    if self._read_pid_file() is not None:
                        scope, child = self._owned_scope(state, cap_timeout)
                        if scope is not None and child is not None and self._verify_target(settings, scope, child):
                            offloaded = (
                                observed_gpu_layers(log.fileno(), log_offset, settings.gpu_layers)
                                if settings.gpu_layers else 0
                            )
                            if offloaded is None:
                                # llama.cpp can flush its log after its health endpoint becomes ready.
                                now = time.monotonic()
                                if gpu_log_deadline is None:
                                    gpu_log_deadline = min(deadline, now + 1.0)
                                if now >= gpu_log_deadline:
                                    break
                                time.sleep(cap_timeout(min(0.1, gpu_log_deadline - now)))
                                continue
                            check_deadline()
                            state.update(
                                pid=child.pid, pid_start_ticks=child.start_ticks, boot_id=boot_id(),
                                scope_cgroup=str(scope.group), scope_invocation_id=scope.invocation_id,
                                scope_inode=list(scope.inode), offloaded_gpu_layers=offloaded,
                            )
                            write_runtime_file(self.config.state_file, json.dumps(state))
                            self._server_run_id, self._server_settings = run_id, settings
                            return
                    time.sleep(cap_timeout(0.25))
                check_deadline()
                if gpu_log_deadline is not None:
                    raise LlamaServerError(
                        "llama-server did not report a positive GPU layer offload with a GPU model buffer for this launch. "
                        f"Check GPU support and {self.config.log_file}."
                    )
                raise LlamaServerError(
                    f"Timed out waiting for llama-server at {self.config.base_url} after {timeout_s:.1f}s"
                )
            except (AgentInterruption, KeyboardInterrupt, HardwareGuardError, LlamaServerError,
                    OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
                verified = self._cancel_startup(proc, run_id)
                if not verified and isinstance(exc, (LlamaServerError, OSError, ValueError)):
                    raise LlamaServerError(f"{exc} Startup cleanup could not be verified.") from exc
                raise

    def _verify_target(self, settings: StartupSettings, scope: Scope, child: Process) -> bool:
        exe = (PROC_ROOT / str(child.pid) / "exe").stat()
        if file_identity(exe) != settings.executable_identity or not settings.files_match():
            raise LlamaServerError("The launched executable or checkpoint does not match the target.")
        if memory_cgroup(scope.name, settings.memory_max_mb, child.pid) != scope.group:
            raise HardwareGuardError("The launched llama-server is outside its verified memory scope.")
        endpoint, conflict = endpoint_at(settings.addresses, settings.port, child.pid)
        if conflict:
            raise LlamaServerError(f"An untracked listener conflicts with {self.config.base_url}.")
        return (
            endpoint is not None and self.health(endpoint) and read_process(child.pid) == child
            and endpoint_at(settings.addresses, settings.port, child.pid) == (endpoint, False)
        )

    def _clear_tracking(self) -> None:
        self.config.pid_file.unlink(missing_ok=True)
        self.config.state_file.unlink(missing_ok=True)

    @staticmethod
    def _stop_cap(seconds: float) -> Callable[[float], float]:
        deadline = time.monotonic() + seconds

        def cap(limit: float) -> float:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("llama-server stop time budget exhausted")
            return cap_timeout(min(limit, remaining))

        return cap

    def _stop_scope(
        self, scope: Scope, child: Process | None, run_id: str, cap: Callable[[float], float], evidence_prefix: str | None = None,
    ) -> None:
        if (self._read_state() or {}).get("run_id") != run_id or inspect_scope(scope.name, cap(2.0)) != scope:
            raise LlamaServerError("The llama-server scope changed before stop.")
        run = ACTIVE_AGENT.get()
        timeout = cap(7.0)
        if run is not None and evidence_prefix is not None:
            run.evidence[f"{evidence_prefix}scope_stop_requested"] = True
            run.evidence[f"{evidence_prefix}scope_stop_requested_monotonic_s"] = run.clock()
            run.evidence[f"{evidence_prefix}scope_terminated"] = None
        result = systemctl(["stop", "--", scope.name], timeout)
        if result.returncode != 0:
            raise LlamaServerError(f"Cannot stop the llama-server scope: {result.stderr.strip()}")
        while True:
            current = inspect_scope(scope.name, cap(2.0))
            if current is not None and current != scope:
                raise LlamaServerError("The llama-server scope changed while verifying stop.")
            remaining = read_process(child.pid) if child is not None else None
            child_exited = remaining is None or remaining.start_ticks != child.start_ticks
            if current is None and scope.group_removed() and child_exited:
                if (self._read_state() or {}).get("run_id") != run_id:
                    raise LlamaServerError("The llama-server tracking state changed while verifying stop.")
                if run is not None and evidence_prefix is not None:
                    run.evidence[f"{evidence_prefix}scope_terminated"] = True
                    run.evidence[f"{evidence_prefix}scope_terminated_monotonic_s"] = run.clock()
                return
            time.sleep(cap(0.05))

    def _cancel_startup(self, proc, run_id: str) -> bool:
        run = ACTIVE_AGENT.get()
        evidence = run.evidence if run is not None else None
        cap = run.cleanup_cap if run is not None else self._stop_cap(7.0)
        if evidence is not None:
            evidence["cleanup_verified"] = False
        try:
            cap(1.0)
            state = self._read_state()
            if state is None or state.get("run_id") != run_id:
                return False
            try:
                scope, child = self._owned_scope(state, cap)
            except (LlamaServerError, OSError, ValueError, IndexError, subprocess.SubprocessError):
                scope = child = None
            try:
                if scope is not None:
                    self._stop_scope(scope, child, run_id, cap, "")
            finally:
                if (self._read_state() or {}).get("run_id") == run_id and proc.poll() is None:
                    self._terminate_launcher(proc, cap)
            if (self._read_state() or {}).get("run_id") != run_id:
                return False
            scope, child = self._owned_scope(state, cap)
            if scope is not None:
                self._stop_scope(scope, child, run_id, cap, "")
            self._clear_tracking()
            if evidence is not None:
                evidence["cleanup_verified"] = True
                evidence["cleanup_verified_monotonic_s"] = run.clock()
            return True
        except (AgentInterruption, HardwareGuardError, LlamaServerError, OSError, ValueError, IndexError,
                subprocess.SubprocessError, KeyboardInterrupt):
            return False

    @staticmethod
    def _terminate_launcher(proc, cap: Callable[[float], float]) -> None:
        timeout = cap(1.0)
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timeout = cap(1.0)
            proc.kill()
            proc.wait(timeout=timeout)

    def stop(self, timeout_s: float = 5.0, kill_timeout_s: float = 2.0) -> bool:
        """Stop only an independently verified owned scope."""
        if not self.config.pid_file.parent.is_dir():
            return False
        try:
            with self._server_lock(fcntl.LOCK_EX):
                state = self._read_state()
                cap = self._stop_cap(timeout_s + kill_timeout_s)
                scope, child = self._owned_scope(state, cap)
                if scope is not None:
                    self._stop_scope(scope, child, state["run_id"], cap)
                self._clear_tracking()
                return scope is not None
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            check_deadline()
            raise LlamaServerError(f"Cannot verify or stop the llama-server scope: {exc}") from exc

    @property
    def _request_run_id(self) -> str | None:
        return self._server_run_id or (self._read_state() or {}).get("run_id")

    @contextmanager
    def _request_url(self, endpoint: str) -> Iterator[str]:
        settings = self._server_settings
        if settings is None:
            if _valid_run_id((self._read_state() or {}).get("run_id")):
                raise LlamaServerError("Verify the managed llama-server before sending a request.")
            yield f"{self.config.base_url}{endpoint}"
            return
        with self._server_lock(fcntl.LOCK_SH):
            state = self._read_state() or {}
            if state.get("run_id") != self._server_run_id:
                raise ManagedServerChanged("The managed llama-server changed during the request.")
            try:
                child = self._ready_process(state)
                base_url = None
                if child is not None:
                    memory_cgroup(state["scope"], settings.memory_max_mb, child.pid)
                    base_url, conflict = endpoint_at(settings.addresses, settings.port, child.pid)
                    if conflict:
                        base_url = None
            except (ValueError, IndexError) as exc:
                raise LlamaServerError("Cannot verify the managed llama-server endpoint.") from exc
            if base_url is not None:
                yield f"{base_url}{endpoint}"
                return
            if self._server_run_id and (message := self._failure_message(self._server_run_id)):
                raise HardwareGuardError(message)
            raise LlamaServerError("Cannot verify the managed llama-server endpoint.")

    @contextmanager
    def _open_request(
        self, endpoint: str, payload: dict[str, Any], run_id: str | None,
    ) -> Iterator[http.client.HTTPResponse]:
        if isinstance(run_id, str) and (message := self._failure_message(run_id)):
            raise HardwareGuardError(message)
        data = json.dumps(payload).encode("utf-8")
        run = ACTIVE_AGENT.get()
        if run is not None:
            run.evidence.pop("client_transport_closed", None)
            run.evidence.pop("client_transport_closed_monotonic_s", None)
        try:
            open_response = _DIRECT_HTTP.open if self._server_settings is not None else urllib.request.urlopen
            with self._request_url(endpoint) as url:
                request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
                try:
                    with open_response(request, timeout=cap_timeout(self.config.request_timeout_s)) as resp:
                        try:
                            check_deadline()
                            yield resp
                            check_deadline()
                        except (AgentInterruption, KeyboardInterrupt, HardwareGuardError, OSError):
                            if run is not None:
                                if run.cleanup_until is None:
                                    run.cleanup_cap()
                                try:
                                    resp.close()
                                except OSError:
                                    run.evidence["client_transport_closed"] = False
                                else:
                                    run.evidence["client_transport_closed"] = True
                                    run.evidence["client_transport_closed_monotonic_s"] = run.clock()
                            raise
                except urllib.error.HTTPError as exc:
                    detail = ""
                    try:
                        detail = self._read_body(exc).decode("utf-8", errors="replace").strip()[:200]
                    except OSError:
                        pass
                    finally:
                        exc.close()
                    raise LlamaServerError(f"llama-server HTTP {exc.code}: {detail or exc.reason}") from exc
        except (OSError, http.client.HTTPException, EOFError, json.JSONDecodeError, UnicodeError) as exc:
            if isinstance(run_id, str):
                # The connection may close before the supervisor records a cgroup OOM.
                for _ in range(3):
                    if message := self._failure_message(run_id):
                        raise HardwareGuardError(message) from exc
                    check_deadline()
                    time.sleep(cap_timeout(0.1))
            check_deadline()
            if ACTIVE_AGENT.get() is not None and isinstance(getattr(exc, "reason", exc), TimeoutError):
                raise AgentInterruption("TRANSPORT_TIMEOUT", "The inference transport timed out.") from exc
            raise LlamaServerError(f"llama-server request failed: {exc}") from exc

    def _body_chunks(self, response, timeout: float):
        while True:
            limit = cap_timeout(timeout)
            # urllib's HTTPResponse keeps the socket alive through its buffered reader.
            sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
            if sock is not None:
                sock.settimeout(limit)
            chunk = response.read1(65536)
            check_deadline()
            if not chunk:
                return
            yield chunk

    def _read_body(self, response, *, timeout: float | None = None) -> bytes:
        run = ACTIVE_AGENT.get()
        if run is None or run.expires_at is None:
            return response.read()
        return b"".join(self._body_chunks(response, self.config.request_timeout_s if timeout is None else timeout))

    def _response_lines(self, response):
        run = ACTIVE_AGENT.get()
        if run is None or run.expires_at is None:
            yield from response
            return
        pending = bytearray()
        for chunk in self._body_chunks(response, self.config.request_timeout_s):
            parts = chunk.split(b"\n")
            pending.extend(parts[0])
            if len(parts) > 1:
                yield bytes(pending)
                for line in parts[1:-1]:
                    check_deadline()
                    yield line
                pending = bytearray(parts[-1])
        if pending:
            yield bytes(pending)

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
            body = json.loads(self._read_body(resp))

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
            for line in self._response_lines(resp):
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
        run_id = self._request_run_id
        template_params: dict[str, Any] = {"messages": messages}
        if response_format is not None:
            template_params["response_format"] = response_format
        with self._open_request("/apply-template", template_params, run_id) as resp:
            body = json.loads(self._read_body(resp))
        prompt = body.get("prompt") if isinstance(body, dict) else None
        if not isinstance(prompt, str):
            raise LlamaServerError("llama-server did not return a formatted chat prompt.")
        payload = {"content": prompt, "add_special": True, "parse_special": True}
        with self._open_request("/tokenize", payload, run_id) as resp:
            body = json.loads(self._read_body(resp))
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
        run_id = self._request_run_id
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
        check_context: bool = False,
    ) -> dict[str, Any]:
        """Send a single-turn completion constrained by JSON Schema with bounded retry."""
        profile = self.config.profile
        effective_max_tokens = max_tokens or profile.max_tokens
        run_id = self._request_run_id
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
        checked_input_tokens = None
        if check_context:
            checked_input_tokens = self.chat_input_tokens(messages, response_format=response_format)
            if checked_input_tokens + effective_max_tokens + CONTEXT_RESERVE_TOKENS > profile.ctx_size:
                raise AgentContextError(
                    f"Agent request exceeds context: {checked_input_tokens} input tokens plus "
                    f"{effective_max_tokens} output tokens and {CONTEXT_RESERVE_TOKENS} reserved. "
                    f"This profile allows {profile.ctx_size} tokens. Shorten the request or choose a larger context."
                )
        input_tokens = None

        for attempt in range(max_retries + 1):
            check_deadline()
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
                        input_tokens = reported_input_tokens or checked_input_tokens or self.chat_input_tokens(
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

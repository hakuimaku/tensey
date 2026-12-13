"""Run and monitor llama-server inside a verified systemd memory scope."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from tensey.hardware import HardwareGuardError, read_memory_mb
from tensey.models import MODELS, resolve_model_id

MIB = 1024 * 1024
POLL_INTERVAL_S = 0.25

def memory_budget_mb(model: str, model_bytes: int, ctx_size: int) -> int:
    spec = MODELS[resolve_model_id(model)]
    overhead_mib = spec.overhead_mib
    context_kib_per_token = spec.context_kib_per_token
    weights_mib = (model_bytes + MIB - 1) // MIB
    # Context allowances include both KV storage and context-dependent working memory.
    context_mib = (ctx_size * context_kib_per_token + 1023) // 1024
    return weights_mib + overhead_mib + context_mib


def require_memory(reserve_mb: int, budget_mb: int = 0) -> None:
    available_mb, total_mb = read_memory_mb()
    if not total_mb:
        raise HardwareGuardError("Cannot verify available system RAM.")
    required_mb = reserve_mb + budget_mb
    if available_mb <= required_mb:
        if budget_mb:
            raise HardwareGuardError(
                f"Available RAM is {available_mb} MiB. The selected model and context need more than "
                f"{required_mb} MiB available ({budget_mb} MiB for llama-server plus "
                f"{reserve_mb} MiB reserved for the desktop)."
            )
        raise HardwareGuardError(
            f"Stopped llama-server because available RAM fell to {available_mb} MiB "
            f"(desktop reserve: {reserve_mb} MiB)."
        )


def memory_cgroup(scope: str, limit_mb: int, pid: int | str = "self") -> Path:
    for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
        if line.startswith("0::/"):
            group = Path("/sys/fs/cgroup") / line.removeprefix("0::/")
            if (
                group.name == scope
                and (group / "memory.max").read_text().strip() == str(limit_mb * MIB)
                and (group / "memory.swap.max").read_text().strip() == "0"
                and (group / "memory.oom.group").read_text().strip() == "0"
            ):
                return group
            break
    raise HardwareGuardError("Cannot verify the dedicated llama-server RAM and swap limits.")


def _oom_kills(group: Path) -> int:
    return int(dict(line.split() for line in (group / "memory.events").read_text().splitlines())["oom_kill"])


def cgroup_memory_snapshot(group: Path) -> dict:
    result = {}
    for name in ("memory.current", "memory.peak", "memory.swap.current", "memory.swap.max", "memory.events", "memory.stat"):
        try:
            raw = (group / name).read_text().strip()
            result[name] = int(raw) if raw.isdecimal() else {
                key: int(value) for key, value in map(str.split, raw.splitlines())
            }
        except (ValueError, OSError):
            result[name] = None
    return result


def write_runtime_file(path: Path, data: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(data, encoding="utf-8")
    temporary.replace(path)


def supervise(
    scope: str, pid_path: Path, failure_path: Path, run_id: str, limit_mb: int,
    reserve_mb: int, command: list[str],
) -> int:
    server = None
    diagnostic = {}
    try:
        group = memory_cgroup(scope, limit_mb)
        oom_kills = _oom_kills(group)
        require_memory(reserve_mb, limit_mb)
        server = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        write_runtime_file(pid_path, str(server.pid))
        while True:
            try:
                status = server.wait(timeout=POLL_INTERVAL_S)
            except subprocess.TimeoutExpired:
                require_memory(reserve_mb)
            else:
                if status == -signal.SIGKILL:
                    oom_delta = _oom_kills(group) - oom_kills
                    if oom_delta > 0:
                        diagnostic = {
                            "kind": "cgroup_oom_kill", "oom_kill_delta": oom_delta,
                            "memory": {
                                "pid": server.pid, "limit_bytes": limit_mb * MIB, "peak_scope": "server_lifetime",
                                **cgroup_memory_snapshot(group),
                            },
                        }
                        raise HardwareGuardError(
                            f"llama-server reached its {limit_mb} MiB RAM limit. Select a smaller model or context."
                        )
                return status if status >= 0 else 128 - status
    except (HardwareGuardError, OSError, KeyError, ValueError) as exc:
        message = str(exc) if isinstance(exc, HardwareGuardError) else f"llama-server supervisor failed: {exc}"
        write_runtime_file(failure_path, json.dumps({"run_id": run_id, "message": message, **diagnostic}))
        print(message, file=sys.stderr, flush=True)
        return 2
    finally:
        if server is not None:
            server.kill()
            server.wait()


if __name__ == "__main__":
    scope, pid_path, failure_path, run_id, limit_mb, reserve_mb, *command = sys.argv[1:]
    sys.exit(supervise(scope, Path(pid_path), Path(failure_path), run_id, int(limit_mb), int(reserve_mb), command))

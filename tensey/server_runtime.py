"""Effective llama-server settings and Linux process observations."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from tensey.deadline import check_deadline
from tensey.llm_supervisor import memory_budget_mb

if TYPE_CHECKING:
    from tensey.config import TenseyConfig


PARALLEL_SLOTS = 1
STATE_VERSION = 2
CGROUP_ROOT = Path("/sys/fs/cgroup")
PROC_ROOT = Path("/proc")
Address = ipaddress.IPv4Address | ipaddress.IPv6Address
STARTUP_LOG_LIMIT = 1024 * 1024
_TENSOR_LOAD = re.compile(rb"(?:load_tensors|llm_load_tensors): loading model tensors")
_OFFLOAD_SUMMARY = re.compile(rb"(?:load_tensors|llm_load_tensors): offloaded ([0-9]{1,10})/([0-9]{1,10}) layers to GPU")
_ALLOCATION_MODE = re.compile(rb"print_info: no_alloc\s*=\s*([01])")
_MODEL_BUFFER = re.compile(
    rb"(?:load_tensors|llm_load_tensors):[ \t]+([A-Za-z0-9_]+)[ \t]+model buffer size[ \t]*=[ \t]*([0-9]+\.[0-9]+) MiB",
)
_GPU_BACKEND = re.compile(r"(Vulkan|SYCL|CUDA|ROCm|HIP|Metal|MUSA|OpenCL|Kompute|WebGPU)[0-9]*", re.IGNORECASE)


def http_url(host: str, port: int) -> str:
    authority = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"http://{authority}:{port}"


def profile_signature(
    path: Path, context: int, threads: int, slots: int, args: tuple[str, ...], gpu_layers: int,
) -> dict[str, object]:
    return {
        "model_path": str(path), "ctx_size": context, "threads": threads, "parallel": slots,
        "model_args": list(args), "gpu_layers": gpu_layers,
    }


def file_identity(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@dataclass(frozen=True)
class StartupSettings:
    executable: Path
    model_path: Path
    host: str
    port: int
    context: int
    threads: int
    slots: int
    model_args: tuple[str, ...]
    gpu_layers: int
    executable_identity: tuple[int, ...]
    model_identity: tuple[int, ...]
    memory_max_mb: int
    reserve_mb: int
    addresses: tuple[Address, ...]

    @classmethod
    def from_config(cls, config: TenseyConfig) -> StartupSettings:
        profile = config.profile
        if not 0 < config.port <= 65535 or profile.threads < 1 or profile.ctx_size < 1 or config.min_avail_ram_mb < 0:
            raise ValueError("Invalid llama-server port, thread count, context or desktop RAM reserve.")
        binary = config.server_bin.resolve()
        try:
            if not binary.is_file() or not os.access(binary, os.X_OK):
                raise ValueError(f"llama-server binary is not an executable file: {binary}")
            with os.fdopen(os.open(binary, os.O_RDONLY | os.O_NONBLOCK), "rb") as executable:
                executable_stat = os.fstat(executable.fileno())
                if (not stat.S_ISREG(executable_stat.st_mode) or executable_stat.st_size < 52
                        or executable.read(4) != b"\x7fELF"):
                    raise ValueError(f"Invalid llama-server ELF executable: {binary}")
        except OSError as exc:
            raise ValueError(f"Cannot access llama-server binary {binary}: {exc}") from exc
        model = profile.model_path.resolve()
        try:
            if not model.is_file():
                raise ValueError(f"Model file not found or not a regular file: {model}")
            with os.fdopen(os.open(model, os.O_RDONLY | os.O_NONBLOCK), "rb") as checkpoint:
                model_stat = os.fstat(checkpoint.fileno())
                header = checkpoint.read(24) if stat.S_ISREG(model_stat.st_mode) else b""
                if not _gguf_header(header) or model_stat.st_size <= len(header):
                    raise ValueError(f"Invalid GGUF checkpoint: {model}")
        except OSError as exc:
            raise ValueError(f"Cannot access model file {model}: {exc}") from exc
        addresses = tuple(dict.fromkeys(
            _address(result[4][0]) for result in socket.getaddrinfo(config.host, config.port, type=socket.SOCK_STREAM)
        ))
        if not addresses:
            raise ValueError(f"No TCP address for llama-server host {config.host!r}")
        return cls(
            binary, model, config.host, config.port, profile.ctx_size, profile.threads, PARALLEL_SLOTS,
            profile.model_spec.server_args, profile.gpu_layers, file_identity(executable_stat), file_identity(model_stat),
            memory_budget_mb(profile.model, model_stat.st_size, profile.ctx_size), config.min_avail_ram_mb, addresses,
        )

    @property
    def argv(self) -> list[str]:
        # b12005 emits model tensor allocation details at trace verbosity.
        offload_args = ["--log-verbosity", "4"] if self.gpu_layers else ["--device", "none"]
        return [
            str(self.executable), "-m", str(self.model_path), "--host", self.host, "--port", str(self.port),
            "-t", str(self.threads), "-c", str(self.context), "--parallel", str(self.slots),
            "--n-gpu-layers", str(self.gpu_layers), *offload_args, *self.model_args,
        ]

    @property
    def identity(self) -> dict[str, object]:
        return {
            **profile_signature(self.model_path, self.context, self.threads, self.slots, self.model_args, self.gpu_layers),
            "state_version": STATE_VERSION, "server_bin": str(self.executable), "host": self.host, "port": self.port,
            "executable_identity": list(self.executable_identity), "model_identity": list(self.model_identity),
            "memory_max_mb": self.memory_max_mb, "reserve_mb": self.reserve_mb,
        }

    def files_match(self) -> bool:
        return (file_identity(self.executable.stat()) == self.executable_identity
                and file_identity(self.model_path.stat()) == self.model_identity)


def observed_gpu_layers(log_fd: int, offset: int, requested: int) -> int | None:
    # pread leaves the append offset shared with the launcher untouched.
    log = os.pread(log_fd, STARTUP_LOG_LIMIT + 1, offset)
    if len(log) > STARTUP_LOG_LIMIT:
        return None
    # llama.cpp can log a dry-run count while fitting. Require evidence from the last tensor load.
    loads = _TENSOR_LOAD.split(log)
    if len(loads) < 2 or not (counts := _OFFLOAD_SUMMARY.findall(loads[-1])):
        return None
    if _ALLOCATION_MODE.findall(loads[-2])[-1:] == [b"1"]:
        return None
    # Some builds log the requested layer count even when all model buffers are on the CPU.
    if not any(
        _GPU_BACKEND.fullmatch(name.decode("ascii").removesuffix("_Private").removesuffix("_Mapped"))
        and float(size) > 0
        for name, size in _MODEL_BUFFER.findall(loads[-1])
    ):
        return None
    loaded, total = map(int, counts[-1])
    return loaded if 0 < loaded <= min(total, requested) else None


def gpu_diagnostics(
    executable: Path, gpu_layers: int, active_state: dict[str, object] | None,
) -> dict[str, object]:
    availability = "unknown"
    devices = []
    try:
        result = subprocess.run(
            [executable.resolve(), "--list-devices"], capture_output=True, text=True, errors="replace",
            timeout=3, check=True,
        )
    except (OSError, RuntimeError, subprocess.SubprocessError):
        pass
    else:
        # llama.cpp lists non-CPU accelerators too. Only identify backends with known GPU device names.
        _, marker, rows = result.stdout.partition("Available devices:")
        if marker:
            for row in rows.splitlines():
                name, sep, description = row.strip().partition(":")
                if sep and (backend := _GPU_BACKEND.fullmatch(name)):
                    devices.append({"backend": backend[1], "name": name, "description": description.strip()})
            if devices:
                availability = "available"
            elif not rows.strip() or rows.strip() == "(none)":
                availability = "unavailable"

    warnings = []
    if gpu_layers and availability == "unavailable":
        warnings.append("The selected llama-server reports no offload devices. GPU startup may fail.")
    elif gpu_layers and availability == "unknown":
        warnings.append("GPU device availability could not be verified for the selected llama-server.")

    active = active_state or {}
    active_layers = active.get("gpu_layers")
    offloaded = active.get("offloaded_gpu_layers")
    if type(active_layers) is not int or type(offloaded) is not int or not 0 <= offloaded <= active_layers:
        offloaded = None
    return {
        "configured_layers": gpu_layers,
        "requested_mode": "gpu_offload" if gpu_layers else "cpu_only",
        "device_availability": availability,
        "devices": devices,
        "active_server_bin": active.get("server_bin"),
        "active_requested_layers": active_layers,
        "offloaded_layers": offloaded,
        "warnings": warnings,
    }


def _gguf_header(header: bytes) -> bool:
    if len(header) != 24 or header[:4] != b"GGUF":
        return False
    endian = "big" if header[4:8] == b"\0\0\0\x03" else "little"
    return int.from_bytes(header[4:8], endian) in (2, 3) and int.from_bytes(header[8:16], endian) > 0


@dataclass(frozen=True)
class Process:
    pid: int
    parent: int
    start_ticks: int


def read_process(pid: int) -> Process | None:
    try:
        fields = (PROC_ROOT / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] in ("Z", "X"):
        return None
    return Process(pid, int(fields[1]), int(fields[19]))


def boot_id() -> str:
    return (PROC_ROOT / "sys/kernel/random/boot_id").read_text().strip()


def process_group(pid: int) -> Path | None:
    for line in (PROC_ROOT / str(pid) / "cgroup").read_text().splitlines():
        if line.startswith("0::/"):
            return CGROUP_ROOT / line.removeprefix("0::/")
    return None


def has_supervisor(process: Process, scope: str, pid_file: Path, failure_file: Path, run_id: str) -> bool:
    args = (PROC_ROOT / str(process.pid) / "cmdline").read_bytes().split(b"\0")
    expected = ["-m", "tensey.llm_supervisor", scope, str(pid_file), str(failure_file), run_id]
    return args[1:7] == list(map(os.fsencode, expected)) and os.path.samefile(
        PROC_ROOT / str(process.pid) / "exe", sys.executable,
    )


@dataclass(frozen=True)
class Scope:
    name: str
    group: Path
    invocation_id: str
    inode: tuple[int, int]

    def members(self) -> list[int]:
        return [int(pid) for pid in (self.group / "cgroup.procs").read_text().split()]

    def group_removed(self) -> bool:
        try:
            self.group.stat()
        except FileNotFoundError:
            return True
        return False


def systemctl(args: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["systemctl", "--user", *args], capture_output=True, text=True, timeout=timeout,
        env={**os.environ, "LC_ALL": "C"},
    )


def inspect_scope(name: str, timeout: float) -> Scope | None:
    result = systemctl(["show", "-p", "LoadState,ActiveState,ControlGroup,InvocationID", "--", name], timeout)
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if fields.get("LoadState") == "not-found":
        return None
    if result.returncode != 0 or fields.get("LoadState") != "loaded":
        raise OSError(f"Cannot inspect systemd scope {name}: {result.stderr.strip()}")
    group_name = fields.get("ControlGroup")
    inactive = fields.get("ActiveState") in ("failed", "inactive")
    if inactive and not group_name:
        return None
    group = CGROUP_ROOT / (group_name or "").lstrip("/")
    invocation = fields.get("InvocationID")
    if not group_name or not group_name.startswith("/") or group.name != name or ".." in group.parts or not invocation:
        raise OSError(f"Cannot verify systemd scope identity for {name}.")
    try:
        info = group.stat()
    except FileNotFoundError:
        if inactive:
            return None
        raise
    return Scope(name, group, invocation, (info.st_dev, info.st_ino))


def _address(ip: str | bytes) -> Address:
    address = ipaddress.ip_address(ip)
    return getattr(address, "ipv4_mapped", None) or address


def _overlaps(left: Address, right: Address) -> bool:
    return left == right or (
        (left.is_unspecified or right.is_unspecified)
        and (left.version == right.version or str(left) == "::" or str(right) == "::")
    )


def endpoint_at(addresses: tuple[Address, ...], port: int, owner: int | None) -> tuple[str | None, bool]:
    """Find a directly usable owned listener and detect overlapping listeners."""
    owned = set()
    if owner is not None:
        for fd in (PROC_ROOT / str(owner) / "fd").iterdir():
            try:
                link = os.readlink(fd)
            except FileNotFoundError:
                continue
            if link.startswith("socket:["):
                owned.add(link[8:-1])
    bound = []
    for name in ("tcp", "tcp6"):
        try:
            data = (PROC_ROOT / "net" / name).read_text()
        except FileNotFoundError:
            if name == "tcp6":
                continue
            raise
        for line in data.splitlines()[1:]:
            fields = line.split()
            raw_ip, raw_port = fields[1].split(":")
            if fields[3] != "0A" or int(raw_port, 16) != port:
                continue
            packed = b"".join(int(raw_ip[i:i + 8], 16).to_bytes(4, sys.byteorder) for i in range(0, len(raw_ip), 8))
            listen = _address(packed)
            for target in addresses:
                if not _overlaps(listen, target):
                    continue
                if fields[9] not in owned:
                    return None, True
                if not target.is_unspecified:
                    bound.append(target)
                elif not listen.is_unspecified:
                    bound.append(listen)
                else:
                    bound.append(_address("127.0.0.1" if listen.version == 4 else "::1"))
    check_deadline()
    return (http_url(str(bound[0]), port) if bound else None), False

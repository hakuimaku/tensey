"""Deterministic read-only Linux system, datetime, software, process, and service tools."""

from __future__ import annotations

import calendar
import os
import platform
import re
import shutil
import subprocess
from datetime import date, datetime
from pathlib import Path
from typing import Any

from tensey.deadline import cap_timeout
from tensey.hardware import (
    CPUINFO_PATH,
    detect_physical_cores,
    read_cpu_temp_c,
    read_memory_mb,
)


TENSEY_BIRTHDATE = date(2024, 12, 23)

_WEEKDAY_VI = (
    "Thứ Hai",
    "Thứ Ba",
    "Thứ Tư",
    "Thứ Năm",
    "Thứ Sáu",
    "Thứ Bảy",
    "Chủ Nhật",
)

_PACKAGE_MANAGERS = (
    "yay",
    "paru",
    "pacman",
    "apt",
    "dnf",
    "zypper",
    "nix",
    "flatpak",
    "snap",
)

_SAFE_SERVICE_RE = re.compile(r"^[A-Za-z0-9@_.:-]+$")


def compute_age(birth: date, today: date) -> dict[str, Any]:
    """Compute exact calendar age (years, months, days) between birth and today."""
    total_days = (today - birth).days
    if total_days < 0:
        return {
            "birthdate": birth.isoformat(),
            "years": 0,
            "months": 0,
            "days": 0,
            "total_days": total_days,
            "summary_vi": "chưa sinh nữa (đồng hồ hệ thống đang bị chỉnh về quá khứ)",
        }

    years = today.year - birth.year
    months = today.month - birth.month
    days = today.day - birth.day

    if days < 0:
        months -= 1
        prev_month = today.month - 1 if today.month > 1 else 12
        prev_year = today.year if today.month > 1 else today.year - 1
        days += calendar.monthrange(prev_year, prev_month)[1]
    if months < 0:
        years -= 1
        months += 12

    parts: list[str] = []
    if years > 0:
        parts.append(f"{years} tuổi")
    if months > 0:
        parts.append(f"{months} tháng")
    if days > 0 or not parts:
        parts.append(f"{days} ngày")

    return {
        "birthdate": birth.isoformat(),
        "years": years,
        "months": months,
        "days": days,
        "total_days": total_days,
        "summary_vi": " ".join(parts),
    }


def get_datetime_info(now: datetime | None = None) -> dict[str, Any]:
    """Return current local date/time and Tensey's deterministically computed age."""
    current = now if now is not None else datetime.now().astimezone()
    today = current.date()
    weekday_idx = current.weekday()
    return {
        "iso": current.isoformat(timespec="seconds"),
        "date": today.isoformat(),
        "time": current.strftime("%H:%M:%S"),
        "weekday": current.strftime("%A"),
        "weekday_vi": _WEEKDAY_VI[weekday_idx],
        "timezone": current.tzname() or "local",
        "tensey_age": compute_age(TENSEY_BIRTHDATE, today),
    }


def _read_cpu_model(cpuinfo_path: Path = CPUINFO_PATH) -> str | None:
    if not cpuinfo_path.is_file():
        return None
    try:
        for line in cpuinfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def _probe_pci_devices() -> tuple[list[str], list[str]]:
    """Return (gpus, network_controllers) parsed safely from lspci."""
    if shutil.which("lspci") is None:
        return [], []
    try:
        proc = subprocess.run(
            ["lspci"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=cap_timeout(2.0),
        )
    except (OSError, subprocess.SubprocessError):
        return [], []
    if proc.returncode != 0:
        return [], []

    gpus: list[str] = []
    networks: list[str] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Format: "00:02.0 VGA compatible controller: Intel Corporation ..."
        parts = line.split(" ", 1)
        desc = parts[1].strip() if len(parts) > 1 else line
        lower = desc.lower()
        if any(tag in lower for tag in ("vga compatible controller", "3d controller", "display controller")):
            gpus.append(desc.split(":", 1)[1].strip() if ":" in desc else desc)
        elif any(tag in lower for tag in ("network controller", "ethernet controller", "wi-fi", "wireless")):
            networks.append(desc.split(":", 1)[1].strip() if ":" in desc else desc)
    return gpus[:4], networks[:4]


def _list_net_interfaces(net_root: Path = Path("/sys/class/net")) -> list[dict[str, str]]:
    if not net_root.is_dir():
        return []
    interfaces: list[dict[str, str]] = []
    for entry in sorted(net_root.iterdir()):
        name = entry.name
        if name == "lo":
            continue
        operstate = "unknown"
        state_file = entry / "operstate"
        if state_file.is_file():
            try:
                operstate = state_file.read_text(encoding="utf-8").strip() or "unknown"
            except OSError:
                pass
        kind = "wifi" if (entry / "wireless").is_dir() else "net"
        interfaces.append({"name": name, "kind": kind, "state": operstate})
    return interfaces[:8]


def get_system_hardware_info() -> dict[str, Any]:
    """Collect detailed read-only hardware inventory (CPU, RAM, GPU, Wi-Fi/net, disk, temp)."""
    avail_mb, total_mb = read_memory_mb()
    used_mb = max(0, total_mb - avail_mb)
    temp_c, temp_source = read_cpu_temp_c()
    gpus, net_controllers = _probe_pci_devices()
    interfaces = _list_net_interfaces()

    disk_root: dict[str, float] | None = None
    try:
        usage = shutil.disk_usage("/")
        gib = 1024.0 ** 3
        disk_root = {
            "total_gib": round(usage.total / gib, 1),
            "used_gib": round(usage.used / gib, 1),
            "free_gib": round(usage.free / gib, 1),
        }
    except OSError:
        disk_root = None

    return {
        "cpu": {
            "model": _read_cpu_model(),
            "physical_cores": detect_physical_cores(),
            "logical_threads": os.cpu_count() or 1,
            "temp_c": round(temp_c, 1) if temp_c is not None else None,
            "temp_source": temp_source,
        },
        "ram": {
            "total_mb": total_mb,
            "used_mb": used_mb,
            "avail_mb": avail_mb,
            "total_gib": round(total_mb / 1024.0, 1),
            "avail_gib": round(avail_mb / 1024.0, 1),
        },
        "gpus": gpus,
        "network_controllers": net_controllers,
        "network_interfaces": interfaces,
        "disk_root": disk_root,
    }


def _read_os_release(path: Path = Path("/etc/os-release")) -> dict[str, str]:
    if not path.is_file():
        return {}
    data: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            data[key.strip()] = val
    except OSError:
        return {}
    return data


def _query_installed_packages(query: str, max_matches: int = 15) -> dict[str, Any]:
    """Check whether `query` is installed via package manager DB and/or PATH."""
    needle = query.strip()
    needle_lower = needle.lower()
    binary_path = shutil.which(needle) if needle and "/" not in needle else None

    backend: str | None = None
    cmd: list[str] | None = None
    if shutil.which("pacman"):
        # `pacman -Q` includes both official repo and AUR packages installed via yay/paru.
        backend = "pacman"
        cmd = ["pacman", "-Q"]
    elif shutil.which("dpkg-query"):
        backend = "dpkg-query"
        cmd = ["dpkg-query", "-W", "-f=${Package} ${Version}\n"]
    elif shutil.which("rpm"):
        backend = "rpm"
        cmd = ["rpm", "-qa", "--qf", "%{NAME} %{VERSION}\n"]

    exact_match: str | None = None
    matches: list[str] = []
    total_matches = 0

    if cmd is not None:
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=cap_timeout(3.0),
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    entry = line.strip()
                    if not entry:
                        continue
                    pkg_name = entry.split()[0].lower()
                    if pkg_name == needle_lower:
                        exact_match = entry
                    if needle_lower in pkg_name:
                        total_matches += 1
                        if len(matches) < max_matches:
                            matches.append(entry)
        except (OSError, subprocess.SubprocessError):
            pass

    if exact_match and exact_match not in matches:
        matches = [exact_match, *matches[: max(0, max_matches - 1)]]

    return {
        "query": needle,
        "installed": bool(exact_match or binary_path or matches),
        "exact_package_match": exact_match,
        "binary_path": binary_path,
        "package_backend": backend,
        "match_count": total_matches,
        "matched_packages": matches,
    }


def get_system_software_info(query: str | None = None) -> dict[str, Any]:
    """Inspect OS distro, kernel, desktop session, package managers, and optional package lookup."""
    os_rel = _read_os_release()
    detected_pms = [pm for pm in _PACKAGE_MANAGERS if shutil.which(pm) is not None]

    result: dict[str, Any] = {
        "distro": os_rel.get("PRETTY_NAME") or os_rel.get("NAME") or platform.system(),
        "distro_id": os_rel.get("ID"),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "desktop": os.environ.get("XDG_CURRENT_DESKTOP") or os.environ.get("XDG_SESSION_DESKTOP"),
        "session_type": os.environ.get("XDG_SESSION_TYPE"),
        "shell": Path(os.environ.get("SHELL", "")).name or None,
        "package_managers": detected_pms,
    }
    if query is not None and query.strip():
        result["package_check"] = _query_installed_packages(query)
    return result


def _read_uptime_seconds(path: Path = Path("/proc/uptime")) -> float | None:
    if not path.is_file():
        return None
    try:
        return float(path.read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return None


def get_process_top_info(limit: int = 6, sort_by: str = "cpu") -> dict[str, Any]:
    """Return system uptime, load averages, and top CPU or RAM processes."""
    clamped = max(1, min(int(limit), 15))
    sort_key = "mem" if str(sort_by).strip().lower() in ("mem", "ram", "memory") else "cpu"
    ps_sort = "-pmem" if sort_key == "mem" else "-pcpu"

    uptime_s = _read_uptime_seconds()
    try:
        load_1, load_5, load_15 = os.getloadavg()
        load_avg = [round(load_1, 2), round(load_5, 2), round(load_15, 2)]
    except OSError:
        load_avg = []

    processes: list[dict[str, Any]] = []
    if shutil.which("ps"):
        try:
            proc = subprocess.run(
                ["ps", "-eo", "pid=,comm=,pcpu=,pmem=", f"--sort={ps_sort}"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=cap_timeout(2.0),
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = line.strip().split(None, 3)
                    if len(parts) < 4:
                        continue
                    try:
                        processes.append(
                            {
                                "pid": int(parts[0]),
                                "name": parts[1],
                                "cpu_pct": float(parts[2]),
                                "mem_pct": float(parts[3]),
                            }
                        )
                    except ValueError:
                        continue
                    if len(processes) >= clamped:
                        break
        except (OSError, subprocess.SubprocessError):
            pass

    return {
        "sort_by": sort_key,
        "uptime_minutes": round(uptime_s / 60.0, 1) if uptime_s is not None else None,
        "load_avg": load_avg,
        "processes": processes,
    }


def _probe_systemd_unit(service: str, user_scope: bool) -> dict[str, Any]:
    base = ["systemctl", "--user"] if user_scope else ["systemctl"]
    try:
        active = subprocess.run(
            [*base, "is-active", "--", service],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=cap_timeout(2.0),
        )
        enabled = subprocess.run(
            [*base, "is-enabled", "--", service],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=cap_timeout(2.0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"scope": "user" if user_scope else "system", "error": str(exc)}

    active_state = (active.stdout.strip() or active.stderr.strip() or "unknown").splitlines()[0]
    enabled_state = (enabled.stdout.strip() or enabled.stderr.strip() or "unknown").splitlines()[0]
    return {
        "scope": "user" if user_scope else "system",
        "active_state": active_state,
        "enabled_state": enabled_state,
        "is_active": active.returncode == 0 and active_state == "active",
    }


def get_service_status_info(service: str, scope: str = "auto") -> dict[str, Any]:
    """Read-only systemd unit status check (`systemctl is-active` / `is-enabled`)."""
    unit = service.strip()
    if not unit or not _SAFE_SERVICE_RE.match(unit) or unit.startswith("-"):
        raise ValueError(f"Invalid systemd unit name: {service!r}")

    if shutil.which("systemctl") is None:
        return {
            "service": unit,
            "available": False,
            "error": "systemctl not found on PATH",
        }

    norm_scope = (scope or "auto").strip().lower()
    if norm_scope == "user":
        probe = _probe_systemd_unit(unit, user_scope=True)
        return {"service": unit, "available": True, **probe}
    if norm_scope == "system":
        probe = _probe_systemd_unit(unit, user_scope=False)
        return {"service": unit, "available": True, **probe}

    user_probe = _probe_systemd_unit(unit, user_scope=True)
    if user_probe.get("is_active") or user_probe.get("enabled_state") not in ("not-found", "unknown"):
        return {"service": unit, "available": True, **user_probe}

    sys_probe = _probe_systemd_unit(unit, user_scope=False)
    return {"service": unit, "available": True, **sys_probe}

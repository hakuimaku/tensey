"""Deterministic Linux hardware and thermal probes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


THERMAL_ROOT = Path("/sys/class/thermal")
HWMON_ROOT = Path("/sys/class/hwmon")
MEMINFO_PATH = Path("/proc/meminfo")
CPU_ROOT = Path("/sys/devices/system/cpu")
CPUINFO_PATH = Path("/proc/cpuinfo")

PREFERRED_ZONES = ("x86_pkg_temp", "TCPU", "acpitz")
_DIRECT_CPU_ZONES = ("x86_pkg_temp", "TCPU")
_FALLBACK_CPU_ZONES = ("acpitz",)
PREFERRED_HWMON_DRIVERS = ("k10temp", "zenpower", "coretemp", "cpu_thermal", "acpitz")
_PREFERRED_HWMON_LABEL_TOKENS = ("tdie", "tctl", "package id 0", "package", "cpu")


class HardwareGuardError(RuntimeError):
    """Local inference was blocked or stopped to protect the system."""


@dataclass(frozen=True)
class HardwareStatus:
    """Snapshot of CPU thermal and memory headroom."""

    cpu_temp_c: float | None
    temp_source: str | None
    avail_ram_mb: int
    total_ram_mb: int
    can_run_local: bool
    reason: str
    thermal_guard_active: bool = True


def read_memory_mb(meminfo_path: Path = MEMINFO_PATH) -> tuple[int, int]:
    """Return (avail_ram_mb, total_ram_mb) parsed from /proc/meminfo."""
    total_kb = 0
    avail_kb = 0
    for line in meminfo_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            total_kb = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            avail_kb = int(line.split()[1])
    return avail_kb // 1024, total_kb // 1024


def _read_thermal_zones(thermal_root: Path) -> dict[str, float]:
    """Read /sys/class/thermal zones, keeping the hottest reading per zone type."""
    if not thermal_root.exists():
        return {}

    readings: dict[str, float] = {}
    for zone in sorted(thermal_root.glob("thermal_zone*")):
        type_file = zone / "type"
        temp_file = zone / "temp"
        if not (type_file.exists() and temp_file.exists()):
            continue
        try:
            zone_type = type_file.read_text(encoding="utf-8").strip()
            temp_c = int(temp_file.read_text(encoding="utf-8").strip()) / 1000.0
        except (OSError, ValueError):
            continue
        if not zone_type or temp_c <= 0.0 or temp_c > 150.0:
            continue
        prev = readings.get(zone_type)
        if prev is None or temp_c > prev:
            readings[zone_type] = temp_c
    return readings


def _read_hwmon_cpu_temp(hwmon_root: Path) -> tuple[float | None, str | None]:
    """Read CPU temperature from /sys/class/hwmon for AMD (k10temp/zenpower) and Intel (coretemp)."""
    if not hwmon_root.exists():
        return None, None

    driver_readings: dict[str, list[tuple[float, str | None]]] = {}
    for hwmon in sorted(hwmon_root.glob("hwmon*")):
        name_file = hwmon / "name"
        if not name_file.exists():
            continue
        try:
            driver = name_file.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if driver not in PREFERRED_HWMON_DRIVERS:
            continue

        for temp_file in sorted(hwmon.glob("temp*_input")):
            try:
                temp_c = int(temp_file.read_text(encoding="utf-8").strip()) / 1000.0
            except (OSError, ValueError):
                continue
            if temp_c <= 0.0 or temp_c > 150.0:
                continue

            label_file = hwmon / temp_file.name.replace("_input", "_label")
            label: str | None = None
            if label_file.exists():
                try:
                    raw_label = label_file.read_text(encoding="utf-8").strip()
                    label = raw_label or None
                except OSError:
                    label = None

            driver_readings.setdefault(driver, []).append((temp_c, label))

    for driver in PREFERRED_HWMON_DRIVERS:
        entries = driver_readings.get(driver)
        if not entries:
            continue
        for token in _PREFERRED_HWMON_LABEL_TOKENS:
            matched = [
                (temp_c, label)
                for temp_c, label in entries
                if label is not None and token in label.lower()
            ]
            if matched:
                hottest_temp, hottest_label = max(matched, key=lambda item: item[0])
                return hottest_temp, f"hwmon:{driver}:{hottest_label}"

        hottest_temp, hottest_label = max(entries, key=lambda item: item[0])
        source = f"hwmon:{driver}:{hottest_label}" if hottest_label else f"hwmon:{driver}"
        return hottest_temp, source

    return None, None


def read_cpu_temp_c(
    thermal_root: Path = THERMAL_ROOT,
    hwmon_root: Path | None = None,
) -> tuple[float | None, str | None]:
    """Return (temperature_celsius, source) preferring direct CPU package/die sensors."""
    # Avoid leaking host /sys/class/hwmon into tests that override only thermal_root.
    effective_hwmon = hwmon_root if hwmon_root is not None else (HWMON_ROOT if thermal_root == THERMAL_ROOT else None)

    readings = _read_thermal_zones(thermal_root)

    for preferred in _DIRECT_CPU_ZONES:
        if preferred in readings:
            return readings[preferred], preferred

    if effective_hwmon is not None:
        hwmon_temp, hwmon_source = _read_hwmon_cpu_temp(effective_hwmon)
        if hwmon_temp is not None:
            return hwmon_temp, hwmon_source

    for fallback in _FALLBACK_CPU_ZONES:
        if fallback in readings:
            return readings[fallback], fallback

    if readings:
        hottest_zone = max(readings, key=lambda k: readings[k])
        return readings[hottest_zone], hottest_zone

    return None, None


def detect_physical_cores(
    cpu_root: Path = CPU_ROOT,
    cpuinfo_path: Path = CPUINFO_PATH,
) -> int:
    """Detect physical CPU core count on Linux, falling back safely to logical/2."""
    if cpu_root.exists():
        cores: set[tuple[str, str]] = set()
        for cpu_dir in cpu_root.glob("cpu[0-9]*"):
            core_id_file = cpu_dir / "topology" / "core_id"
            pkg_id_file = cpu_dir / "topology" / "physical_package_id"
            if not core_id_file.exists():
                continue
            try:
                core_id = core_id_file.read_text(encoding="utf-8").strip()
                pkg_id = pkg_id_file.read_text(encoding="utf-8").strip() if pkg_id_file.exists() else "0"
                if core_id:
                    cores.add((pkg_id, core_id))
            except OSError:
                continue
        if cores:
            return len(cores)

    if cpuinfo_path.exists():
        try:
            text = cpuinfo_path.read_text(encoding="utf-8")
            cores_info: set[tuple[str, str]] = set()
            phys_id: str | None = None
            core_id: str | None = None
            for line in text.splitlines():
                if not line.strip():
                    if core_id is not None:
                        cores_info.add((phys_id or "0", core_id))
                    phys_id = None
                    core_id = None
                    continue
                if line.startswith("physical id") and ":" in line:
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id") and ":" in line:
                    core_id = line.split(":", 1)[1].strip()
            if core_id is not None:
                cores_info.add((phys_id or "0", core_id))
            if cores_info:
                return len(cores_info)
        except OSError:
            pass

    logical = os.cpu_count() or 4
    return max(1, logical // 2)


def check_hardware(max_temp_c: float, min_avail_ram_mb: int) -> HardwareStatus:
    """Evaluate whether local LLM inference is safe under current thermal/RAM limits."""
    avail_mb, total_mb = read_memory_mb()
    temp_c, temp_source = read_cpu_temp_c()
    thermal_active = temp_c is not None

    if avail_mb < min_avail_ram_mb:
        return HardwareStatus(
            cpu_temp_c=temp_c,
            temp_source=temp_source,
            avail_ram_mb=avail_mb,
            total_ram_mb=total_mb,
            can_run_local=False,
            reason=f"Available RAM ({avail_mb} MiB) is below threshold ({min_avail_ram_mb} MiB).",
            thermal_guard_active=thermal_active,
        )

    if temp_c is not None and temp_c >= max_temp_c:
        return HardwareStatus(
            cpu_temp_c=temp_c,
            temp_source=temp_source,
            avail_ram_mb=avail_mb,
            total_ram_mb=total_mb,
            can_run_local=False,
            reason=f"CPU temperature ({temp_c:.1f}C via {temp_source}) reached limit ({max_temp_c:.1f}C).",
            thermal_guard_active=True,
        )

    if not thermal_active:
        return HardwareStatus(
            cpu_temp_c=None,
            temp_source=None,
            avail_ram_mb=avail_mb,
            total_ram_mb=total_mb,
            can_run_local=True,
            reason="Available RAM is within limits, but CPU temperature sensor could not be read (thermal guard inactive).",
            thermal_guard_active=False,
        )

    return HardwareStatus(
        cpu_temp_c=temp_c,
        temp_source=temp_source,
        avail_ram_mb=avail_mb,
        total_ram_mb=total_mb,
        can_run_local=True,
        reason="Hardware within safe thermal and memory limits.",
        thermal_guard_active=True,
    )

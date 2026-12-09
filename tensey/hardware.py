"""Deterministic Linux hardware and thermal probes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


THERMAL_ROOT = Path("/sys/class/thermal")
MEMINFO_PATH = Path("/proc/meminfo")
PREFERRED_ZONES = ("x86_pkg_temp", "TCPU", "acpitz")


@dataclass(frozen=True)
class HardwareStatus:
    """Snapshot of CPU thermal and memory headroom."""

    cpu_temp_c: float | None
    temp_source: str | None
    avail_ram_mb: int
    total_ram_mb: int
    can_run_local: bool
    reason: str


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


def read_cpu_temp_c(thermal_root: Path = THERMAL_ROOT) -> tuple[float | None, str | None]:
    """Return (temperature_celsius, zone_type) preferring package/CPU thermal zones."""
    if not thermal_root.exists():
        return None, None

    readings: dict[str, float] = {}
    for zone in sorted(thermal_root.glob("thermal_zone*")):
        type_file = zone / "type"
        temp_file = zone / "temp"
        if not (type_file.exists() and temp_file.exists()):
            continue
        try:
            zone_type = type_file.read_text(encoding="utf-8").strip()
            temp_c = int(temp_file.read_text(encoding="utf-8").strip()) / 1000.0
            readings[zone_type] = temp_c
        except (OSError, ValueError):
            continue

    if not readings:
        return None, None

    for preferred in PREFERRED_ZONES:
        if preferred in readings:
            return readings[preferred], preferred

    hottest_zone = max(readings, key=lambda k: readings[k])
    return readings[hottest_zone], hottest_zone


def check_hardware(max_temp_c: float, min_avail_ram_mb: int) -> HardwareStatus:
    """Evaluate whether local LLM inference is safe under current thermal/RAM limits."""
    avail_mb, total_mb = read_memory_mb()
    temp_c, temp_source = read_cpu_temp_c()

    if avail_mb < min_avail_ram_mb:
        return HardwareStatus(
            cpu_temp_c=temp_c,
            temp_source=temp_source,
            avail_ram_mb=avail_mb,
            total_ram_mb=total_mb,
            can_run_local=False,
            reason=f"Available RAM ({avail_mb} MiB) is below threshold ({min_avail_ram_mb} MiB).",
        )

    if temp_c is not None and temp_c >= max_temp_c:
        return HardwareStatus(
            cpu_temp_c=temp_c,
            temp_source=temp_source,
            avail_ram_mb=avail_mb,
            total_ram_mb=total_mb,
            can_run_local=False,
            reason=f"CPU temperature ({temp_c:.1f}C via {temp_source}) reached limit ({max_temp_c:.1f}C).",
        )

    return HardwareStatus(
        cpu_temp_c=temp_c,
        temp_source=temp_source,
        avail_ram_mb=avail_mb,
        total_ram_mb=total_mb,
        can_run_local=True,
        reason="Hardware within safe thermal and memory limits.",
    )

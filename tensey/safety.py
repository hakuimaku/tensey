"""Two-phase safety boundary and typed tool registry for tensey."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from tensey.rules import SYSTEM_ROOT_PATHS, evaluate_command_risk, extract_primary_binary
from tensey.deadline import ACTIVE_AGENT, cap_timeout, check_deadline
from tensey.hakuspace_knowledge import HakuSpaceKnowledge, SCRIPT
from tensey.hakuspace_settings import MAX_IDS, OPERATIONS
from tensey.hakuspace_v4 import query_agent_settings

if TYPE_CHECKING:
    from tensey.config import TenseyConfig


class ExecutionPhase(str, Enum):
    """Execution phase enforced in code, independent of LLM prompts."""

    READ_ONLY = "read_only"
    CONFIRM_REQUIRED = "confirm_required"


class SafetyViolationError(PermissionError):
    """Raised when an operation violates the active execution phase."""


def _default_parameters_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class ToolSpec:
    """Typed tool definition registered in the harness."""

    name: str
    description: str
    mutating: bool
    handler: Callable[..., Any]
    parameters_schema: dict[str, Any] = field(default_factory=_default_parameters_schema)
    description_vi: str | None = None
    resolve_path: Callable[[str], Path] | None = None
    scan_report_evidence: bool = False


class ToolRegistry:
    """Registry that physically hides and blocks mutating tools in READ_ONLY phase."""

    def __init__(self, knowledge: HakuSpaceKnowledge | None = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.knowledge = knowledge

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self, phase: ExecutionPhase) -> list[ToolSpec]:
        if phase == ExecutionPhase.READ_ONLY:
            return [t for t in self._tools.values() if not t.mutating]
        return list(self._tools.values())

    def get(self, name: str, phase: ExecutionPhase) -> ToolSpec | None:
        spec = self._tools.get(name)
        if spec is None:
            return None
        if spec.mutating and phase == ExecutionPhase.READ_ONLY:
            return None
        return spec

    def execute(self, name: str, phase: ExecutionPhase, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        spec = self._tools[name]
        if spec.mutating and phase == ExecutionPhase.READ_ONLY:
            raise SafetyViolationError(
                f"Tool {name!r} is mutating and blocked in READ_ONLY phase."
            )
        return spec.handler(**kwargs)


def _normalize_trash_path(path: Path) -> Path:
    """Normalize a path while preserving the final entry if it is a symlink."""
    abs_path = Path(os.path.abspath(str(path.expanduser())))
    if abs_path.parent != abs_path:
        return abs_path.parent.resolve() / abs_path.name
    return abs_path


def _is_protected_trash_target(target: Path) -> bool:
    """Return True if trashing target would remove root, home, or a system root path."""
    protected: set[Path] = set()
    for raw in SYSTEM_ROOT_PATHS:
        if "*" in raw:
            continue
        p = Path(raw)
        protected.add(p)
        try:
            protected.add(p.resolve())
        except OSError:
            pass

    home = Path.home().resolve()
    home_abs = Path(os.path.abspath(str(Path.home())))
    protected.add(home)
    protected.add(home_abs)

    if target in protected or target in home.parents:
        return True

    # Only resolve non-symlink targets; trashing a symlink itself does not remove its target.
    if not target.is_symlink():
        try:
            resolved = target.resolve()
        except OSError:
            return False
        if resolved in protected or resolved in home.parents:
            return True

    return False


def move_to_trash(
    paths: list[Path],
    confirm_fn: Callable[[list[Path]], bool],
) -> list[Path]:
    """Move paths to XDG Trash via `gio trash` after explicit confirmation."""
    targets = [_normalize_trash_path(p) for p in paths]
    if not targets:
        return []

    protected = [p for p in targets if _is_protected_trash_target(p)]
    if protected:
        raise SafetyViolationError(f"Refusing to trash protected path(s): {protected}")

    missing = [p for p in targets if not os.path.lexists(p)]
    if missing:
        raise FileNotFoundError(f"Cannot trash missing path(s): {missing}")

    if shutil.which("gio") is None:
        raise RuntimeError("`gio` CLI is required for safe XDG Trash operations.")

    if not confirm_fn(targets):
        return []

    if run := ACTIVE_AGENT.get():
        run.evidence.setdefault("confirmed_operations", []).append(
            {"tool": "move_to_trash", "paths": [str(path) for path in targets]}
        )
    check_deadline()
    subprocess.run(
        ["gio", "trash", "--", *[str(p) for p in targets]],
        check=True,
        capture_output=True,
        text=True,
    )
    return targets


def _extract_help_lines(
    proc: subprocess.CompletedProcess[str],
    max_lines: int,
) -> list[str]:
    """Extract non-empty help lines from a subprocess, rejecting flag-error messages."""
    raw = proc.stdout.strip() or proc.stderr.strip()
    if not raw:
        return []
    if proc.returncode != 0:
        lower = raw.lower()
        error_markers = (
            "unrecognized option",
            "invalid option",
            "unknown option",
            "illegal option",
            "no such option",
            "unknown flag",
            "unrecognized flag",
        )
        if any(marker in lower for marker in error_markers):
            return []
    return [ln for ln in raw.splitlines() if ln.strip()][:max_lines]


def lookup_manpage(
    command: str,
    max_lines: int = 60,
    include_help: bool = True,
    *,
    knowledge: HakuSpaceKnowledge | None = None,
) -> dict[str, Any]:
    """Best-effort deterministic lookup of a command via man, --help, -h, and whatis."""
    binary = extract_primary_binary(command)
    if not binary:
        return {
            "binary": None,
            "installed": False,
            "binary_path": None,
            "source": None,
            "tried": [],
            "found": False,
            "excerpt": "",
        }

    capped_lines = max(1, min(int(max_lines), 100))
    binary_path = shutil.which(binary)
    installed = binary_path is not None
    if SCRIPT.fullmatch(binary):
        reader = knowledge if knowledge is not None else HakuSpaceKnowledge()
        if reader.blocks_help(binary, binary_path):
            return {"binary": binary, "installed": installed, "binary_path": None,
                    "source": "hakuspace_metadata", "tried": [], "found": False,
                    "excerpt": "Use HakuSpace metadata for this script."}
    tried: list[str] = []
    clean_env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb"}

    tried.append("man")
    try:
        proc = subprocess.run(
            ["man", "--pager=cat", "--", binary],
            capture_output=True,
            text=True,
            timeout=cap_timeout(2.0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()][:capped_lines]
            return {
                "binary": binary,
                "installed": installed,
                "binary_path": binary_path,
                "source": "man",
                "tried": tried,
                "found": True,
                "excerpt": "\n".join(lines),
            }
    except (OSError, subprocess.SubprocessError):
        pass

    if include_help:
        if binary_path is not None:
            for flag in ("--help", "-h"):
                tried.append(flag)
                try:
                    proc = subprocess.run(
                        [binary_path, flag],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=cap_timeout(6.0),
                        env=clean_env,
                    )
                    lines = _extract_help_lines(proc, capped_lines)
                    if lines:
                        return {
                            "binary": binary,
                            "installed": installed,
                            "binary_path": binary_path,
                            "source": flag,
                            "tried": tried,
                            "found": True,
                            "excerpt": "\n".join(lines),
                        }
                except subprocess.TimeoutExpired:
                    break
                except (OSError, subprocess.SubprocessError):
                    pass

        tried.append("whatis")
        try:
            proc = subprocess.run(
                ["whatis", "--", binary],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=cap_timeout(2.0),
                env=clean_env,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                lines = [ln for ln in proc.stdout.splitlines() if ln.strip()][:capped_lines]
                return {
                    "binary": binary,
                    "installed": installed,
                    "binary_path": binary_path,
                    "source": "whatis",
                    "tried": tried,
                    "found": True,
                    "excerpt": "\n".join(lines),
                }
        except (OSError, subprocess.SubprocessError):
            pass

    return {
        "binary": binary,
        "installed": installed,
        "binary_path": binary_path,
        "source": None,
        "tried": tried,
        "found": False,
        "excerpt": "",
    }


def _assess_command_tool(command: str, include_info: bool = False, *, knowledge=None) -> dict[str, Any]:
    assessment = evaluate_command_risk(command)
    result: dict[str, Any] = {
        "command": command,
        "primary_binary": extract_primary_binary(command),
        "locked": assessment.locked,
        "risk_level": assessment.risk_level,
        "min_risk_level": assessment.min_risk_level,
        "safer_alternative": assessment.safer_alternative,
        "reason": assessment.reason,
    }
    if include_info:
        result["command_info"] = lookup_manpage(command, include_help=True, knowledge=knowledge)
    return result


def build_default_registry(
    config: TenseyConfig | None = None,
    confirm_fn: Callable[[list[Path]], bool] | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry populated with deterministic built-in tensey tools."""
    from tensey.context_loader import query_hakuspace_info
    from tensey.hardware import check_hardware
    from tensey.scanner import resolve_scan_path, scan_directory
    from tensey.system_tools import (
        get_datetime_info,
        get_process_top_info,
        get_service_status_info,
        get_system_hardware_info,
        get_system_software_info,
    )

    max_temp_c = config.max_temp_c if config is not None else 82.0
    min_avail_ram_mb = config.min_avail_ram_mb if config is not None else 3072
    effective_confirm = confirm_fn if confirm_fn is not None else (lambda _: False)

    def _scan_handler(**kwargs: Any) -> dict[str, Any]:
        target_path = kwargs.pop("path", ".") or "."
        return scan_directory(path=target_path, **kwargs).to_dict()

    def _hardware_handler() -> dict[str, Any]:
        return asdict(check_hardware(max_temp_c=max_temp_c, min_avail_ram_mb=min_avail_ram_mb))

    def _trash_handler(paths: list[str]) -> dict[str, Any]:
        path_objs = [Path(p) for p in paths]
        trashed = move_to_trash(path_objs, confirm_fn=effective_confirm)
        return {
            "requested": [str(p) for p in path_objs],
            "trashed": [str(p) for p in trashed],
            "confirmed": len(trashed) > 0,
        }

    knowledge = HakuSpaceKnowledge(config.hakuspace_source, config.hakuspace_bin) if config else HakuSpaceKnowledge()

    def _lookup_handler(**kwargs):
        binary = extract_primary_binary(kwargs["command"]) or ""
        if SCRIPT.fullmatch(binary):
            kwargs["knowledge"] = knowledge
        return lookup_manpage(**kwargs)

    registry = ToolRegistry(knowledge)
    registry.register(
        ToolSpec(
            name="scan",
            description="Deterministically scan a directory for file sizes, extensions, and duplicate files.",
            description_vi="Quét thư mục để xem kích thước, loại tệp và tìm tệp trùng.",
            mutating=False,
            handler=_scan_handler,
            resolve_path=resolve_scan_path,
            scan_report_evidence=True,
            parameters_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to scan (default '.')."},
                    "top_n": {"type": "integer", "minimum": 0},
                    "max_depth": {"type": ["integer", "null"], "minimum": 0},
                    "duplicates": {"type": "boolean"},
                    "exclude_hidden": {"type": "boolean"},
                    "min_dup_size_bytes": {"type": "integer", "minimum": 0},
                    "max_files": {"type": ["integer", "null"], "minimum": 1},
                    "timeout_s": {"type": ["number", "null"], "exclusiveMinimum": 0},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        )
    )
    registry.register(
        ToolSpec(
            name="hardware_status",
            description="Check current CPU temperature, thermal guard status, and available/total RAM.",
            description_vi="Xem nhiệt độ CPU, trạng thái bảo vệ nhiệt và dung lượng RAM.",
            mutating=False,
            handler=_hardware_handler,
            parameters_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        )
    )
    registry.register(
        ToolSpec(
            name="evaluate_command_risk",
            description="Deterministically evaluate whether a Linux shell command is high risk, low risk, or requires caution.",
            description_vi="Đánh giá mức rủi ro của lệnh shell.",
            mutating=False,
            handler=partial(_assess_command_tool, knowledge=knowledge),
            parameters_schema={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Linux shell command string to evaluate."},
                    "include_info": {
                        "type": "boolean",
                        "description": "When true, also inspect binary path and man/--help/-h/whatis summary.",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        )
    )
    registry.register(
        ToolSpec(
            name="man_lookup",
            description="Look up what a Linux command or script (including local .sh scripts on PATH) does via man, --help, -h, and whatis.",
            description_vi="Tra tài liệu về công dụng của lệnh Linux và script cục bộ.",
            mutating=False,
            handler=_lookup_handler,
            parameters_schema={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command name or shell command string."},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        )
    )
    def _ro_tool(name, description, description_vi, handler, properties=None, required=None):
        schema: dict[str, Any] = {
            "type": "object",
            "properties": properties or {},
            "additionalProperties": False,
        }
        if required:
            schema["required"] = required
        registry.register(
            ToolSpec(
                name=name,
                description=description,
                description_vi=description_vi,
                mutating=False,
                handler=handler,
                parameters_schema=schema,
            )
        )

    _ro_tool(
        "get_datetime",
        "Get current local date, time, weekday, timezone, and Tensey's exact age since 2024-12-23.",
        "Xem ngày giờ hiện tại và tuổi chính xác của Tensey.",
        get_datetime_info,
    )
    _ro_tool(
        "system_hardware",
        "Inspect detailed hardware: CPU model/cores/temp, RAM, GPU, Wi-Fi/network cards, and root disk usage.",
        "Xem phần cứng máy: CPU, RAM, GPU, card Wi-Fi/mạng và ổ đĩa.",
        get_system_hardware_info,
    )
    _ro_tool(
        "system_software",
        "Inspect OS distro, kernel, WM/desktop, package managers, and optionally check if a package/app is installed.",
        "Xem distro, kernel, môi trường desktop, trình quản lý gói và kiểm tra một phần mềm đã cài chưa.",
        get_system_software_info,
        {
            "query": {
                "type": ["string", "null"],
                "description": "Optional package or binary name to check whether it is installed.",
            },
        },
    )
    _ro_tool(
        "hakuspace_info",
        "Look up HakuSpace script metadata or curated topics (overview, modes, core scripts, configs, management, keybindings, troubleshooting).",
        "Tra cứu kiến thức về HakuSpace: chế độ shell, script core, config được quản lý, phím tắt.",
        partial(query_hakuspace_info, knowledge=knowledge),
        {
            "topic": {
                "type": ["string", "null"],
                "description": "Topic or keyword: overview, modes, scripts, configs, management, keybindings, troubleshooting.",
            },
        },
    )
    _ro_tool(
        "hakuspace_settings", "Read qualified Hikai Settings capabilities, definitions, or preferences.",
        "Đọc danh sách, định nghĩa hoặc giá trị Cài đặt Hikai đã xác minh.",
        partial(query_agent_settings, pinned_metadata=True, source_root=config.hakuspace_source if config else None,
                bin_dir=config.hakuspace_bin if config else None),
        {"op": {"type": "string", "enum": list(OPERATIONS)},
         "ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_IDS}},
        ["op"],
    )
    _ro_tool(
        "process_top",
        "Show system uptime, load average, and top processes by CPU or memory usage.",
        "Xem uptime, tải hệ thống và các tiến trình ngốn CPU/RAM nhất.",
        get_process_top_info,
        {
            "limit": {"type": "integer", "minimum": 1, "maximum": 15},
            "sort_by": {"type": "string", "enum": ["cpu", "mem"]},
        },
    )
    _ro_tool(
        "service_status",
        "Check read-only systemd service status (active/enabled) for user or system units.",
        "Kiểm tra trạng thái dịch vụ systemd (chỉ đọc).",
        get_service_status_info,
        {
            "service": {"type": "string", "description": "Systemd unit name (e.g. pipewire, NetworkManager, bluetooth)."},
            "scope": {"type": "string", "enum": ["auto", "user", "system"]},
        },
        ["service"],
    )
    registry.register(
        ToolSpec(
            name="move_to_trash",
            description="Safely move files or symlinks to XDG Trash via gio trash after explicit user confirmation.",
            description_vi="Chuyển tệp hoặc liên kết vào thùng rác sau khi người dùng xác nhận.",
            mutating=True,
            handler=_trash_handler,
            parameters_schema={
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "List of file or symlink paths to move to Trash.",
                    },
                },
                "required": ["paths"],
                "additionalProperties": False,
            },
        )
    )
    return registry

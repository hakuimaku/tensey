"""Two-phase safety boundary and typed tool registry for tensey."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable


class ExecutionPhase(str, Enum):
    """Execution phase enforced in code, independent of LLM prompts."""

    READ_ONLY = "read_only"
    CONFIRM_REQUIRED = "confirm_required"


class SafetyViolationError(PermissionError):
    """Raised when an operation violates the active execution phase."""


@dataclass(frozen=True)
class ToolSpec:
    """Typed tool definition registered in the harness."""

    name: str
    description: str
    mutating: bool
    handler: Callable[..., Any]


class ToolRegistry:
    """Registry that physically hides and blocks mutating tools in READ_ONLY phase."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self, phase: ExecutionPhase) -> list[ToolSpec]:
        if phase == ExecutionPhase.READ_ONLY:
            return [t for t in self._tools.values() if not t.mutating]
        return list(self._tools.values())

    def execute(self, name: str, phase: ExecutionPhase, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        spec = self._tools[name]
        if spec.mutating and phase == ExecutionPhase.READ_ONLY:
            raise SafetyViolationError(
                f"Tool {name!r} is mutating and blocked in READ_ONLY phase."
            )
        return spec.handler(**kwargs)


def move_to_trash(
    paths: list[Path],
    confirm_fn: Callable[[list[Path]], bool],
) -> list[Path]:
    """Move paths to XDG Trash via `gio trash` after explicit confirmation."""
    resolved = [p.expanduser().resolve() for p in paths]
    missing = [p for p in resolved if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Cannot trash missing path(s): {missing}")

    if not resolved:
        return []

    if shutil.which("gio") is None:
        raise RuntimeError("`gio` CLI is required for safe XDG Trash operations.")

    if not confirm_fn(resolved):
        return []

    subprocess.run(
        ["gio", "trash", *[str(p) for p in resolved]],
        check=True,
        capture_output=True,
        text=True,
    )
    return resolved


def build_default_registry() -> ToolRegistry:
    """Create a ToolRegistry populated with built-in tensey tools."""
    from tensey.scanner import scan_directory

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="scan",
            description="Deterministically scan a directory for sizes, extensions, and duplicate files.",
            mutating=False,
            handler=lambda **kwargs: scan_directory(**kwargs).to_dict(),
        )
    )
    return registry

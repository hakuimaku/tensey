"""Deterministic Linux command risk rules (never delegated to small LLMs)."""

from __future__ import annotations

import shlex
from dataclasses import dataclass


SYSTEM_ROOT_PATHS = frozenset({
    "/",
    "/*",
    "/bin",
    "/boot",
    "/dev",
    "/etc",
    "/lib",
    "/lib64",
    "/proc",
    "/root",
    "/sbin",
    "/sys",
    "/usr",
    "/var",
})

PRIVILEGE_WRAPPERS = frozenset({"sudo", "doas", "env", "command"})

LOW_RISK_READONLY_BINARIES = frozenset({
    "cat",
    "date",
    "df",
    "du",
    "echo",
    "file",
    "free",
    "head",
    "htop",
    "id",
    "la",
    "less",
    "ll",
    "ls",
    "lsblk",
    "lscpu",
    "man",
    "printenv",
    "ps",
    "pwd",
    "stat",
    "tail",
    "top",
    "type",
    "uname",
    "uptime",
    "wc",
    "whereis",
    "which",
    "whoami",
})

SHELL_COMPOUND_TOKENS = (";", "&&", "||", "|", ">", "<", "`", "$(")


@dataclass(frozen=True)
class RiskAssessment:
    """Deterministic risk override when a known pattern matches."""

    locked: bool
    risk_level: str | None = None
    safer_alternative: str | None = None
    reason: str | None = None


def _tokenize(command_str: str) -> list[str]:
    try:
        return shlex.split(command_str)
    except ValueError:
        return command_str.strip().split()


def _strip_wrappers(tokens: list[str]) -> tuple[bool, list[str]]:
    """Return (uses_privilege_wrapper, remaining_tokens)."""
    privileged = False
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in PRIVILEGE_WRAPPERS:
            if tok in ("sudo", "doas"):
                privileged = True
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                idx += 1
            continue
        break
    return privileged, tokens[idx:]


def _targets_system_path(args: list[str]) -> bool:
    for arg in args:
        if arg.startswith("-"):
            continue
        normalized = arg.rstrip("/") or "/"
        if normalized in SYSTEM_ROOT_PATHS or arg == "/*":
            return True
    return False


def evaluate_command_risk(command_str: str) -> RiskAssessment:
    """Evaluate known high-risk Linux command patterns deterministically."""
    stripped = command_str.strip()
    if not stripped:
        return RiskAssessment(locked=False)

    if ":(){ :|:& };:" in stripped or ":(){:|:&};:" in stripped:
        return RiskAssessment(
            locked=True,
            risk_level="high",
            safer_alternative=None,
            reason="Fork bomb pattern detected.",
        )

    if ("|" in stripped) and any(p in stripped for p in ("curl ", "wget ")) and any(
        s in stripped for s in ("| sh", "|sh", "| bash", "|bash", "| zsh", "|zsh")
    ):
        return RiskAssessment(
            locked=True,
            risk_level="high",
            safer_alternative="Download the script first, inspect it, then execute it explicitly.",
            reason="Piping remote content directly into a shell.",
        )

    tokens = _tokenize(stripped)
    if not tokens:
        return RiskAssessment(locked=False)

    privileged, core = _strip_wrappers(tokens)
    if not core:
        return RiskAssessment(locked=False)

    binary = core[0].rsplit("/", 1)[-1]
    args = core[1:]

    if binary == "rm":
        if "--no-preserve-root" in args or _targets_system_path(args):
            return RiskAssessment(
                locked=True,
                risk_level="high",
                safer_alternative=None,
                reason="Destructive removal targeting root or critical system path.",
            )
        return RiskAssessment(
            locked=True,
            risk_level="high",
            safer_alternative="Use 'gio trash <path>' to move files to Trash instead of permanent deletion.",
            reason="Permanent file/directory removal via rm.",
        )

    if binary in ("chmod", "chown"):
        recursive = any(
            a == "--recursive" or (a.startswith("-") and not a.startswith("--") and "R" in a)
            for a in args
        )
        world_writable = any(a in ("777", "0777", "a+rwx", "o+w") for a in args)
        if _targets_system_path(args) and (recursive or world_writable or privileged):
            return RiskAssessment(
                locked=True,
                risk_level="high",
                safer_alternative=None,
                reason="Recursive or permissive ownership/permission change on system path.",
            )
        if world_writable:
            return RiskAssessment(
                locked=True,
                risk_level="high",
                safer_alternative="Grant only minimal required permissions (e.g., 755 for directories, 644 for files) on specific paths.",
                reason="World-writable permission (777) requested.",
            )

    if binary.startswith("mkfs") or binary in ("wipefs", "fdisk", "parted", "gdisk"):
        return RiskAssessment(
            locked=True,
            risk_level="high",
            safer_alternative=None,
            reason="Disk partitioning or filesystem formatting command.",
        )

    if binary == "dd" and any(a.startswith("of=/dev/") for a in args):
        return RiskAssessment(
            locked=True,
            risk_level="high",
            safer_alternative=None,
            reason="Raw block device write via dd.",
        )

    if (
        not privileged
        and binary in LOW_RISK_READONLY_BINARIES
        and not any(op in stripped for op in SHELL_COMPOUND_TOKENS)
    ):
        return RiskAssessment(
            locked=True,
            risk_level="low",
            safer_alternative=None,
            reason="Standard read-only inspection command.",
        )

    return RiskAssessment(locked=False)

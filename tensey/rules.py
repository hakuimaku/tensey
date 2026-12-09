"""Deterministic Linux command risk rules (never delegated to small LLMs)."""

from __future__ import annotations

import re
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
EXEC_WRAPPERS = frozenset({"nohup", "nice", "time", "timeout", "stdbuf", "ionice"})
SHELL_BINARIES = frozenset({"sh", "bash", "zsh", "dash", "ksh", "ash", "fish"})
SCRIPT_INTERPRETERS = SHELL_BINARIES | frozenset({"python", "python3", "perl", "ruby"})
DOWNLOADER_BINARIES = frozenset({"curl", "wget"})

# Wrapper flags that consume the immediately following argument token.
_WRAPPER_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "sudo": frozenset({"-u", "-g", "-C", "-D", "-h", "-p", "-r", "-R", "-t", "-T", "-U"}),
    "doas": frozenset({"-u", "-C"}),
    "env": frozenset({"-u", "-C", "-S"}),
    "nice": frozenset({"-n"}),
    "timeout": frozenset({"-k", "-s"}),
    "stdbuf": frozenset({"-i", "-o", "-e"}),
    "ionice": frozenset({"-c", "-n", "-p"}),
}

_XARGS_VALUE_FLAGS = frozenset({"-a", "-d", "-E", "-e", "-I", "-i", "-L", "-l", "-n", "-P", "-s"})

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

SHELL_COMPOUND_TOKENS = (";", "&&", "||", "|", "&", "\n", "\r", ">", "<", "`", "$(")

_SAFE_DEV_TARGETS = frozenset({"/dev/null", "/dev/zero", "/dev/stdout", "/dev/stderr", "/dev/tty"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*")
_RISK_RANK = {"low": 1, "medium": 2, "high": 3}
_MAX_RECURSION_DEPTH = 4


@dataclass(frozen=True)
class RiskAssessment:
    """Deterministic risk override when a known pattern matches."""

    locked: bool
    risk_level: str | None = None
    safer_alternative: str | None = None
    reason: str | None = None
    min_risk_level: str | None = None


@dataclass(frozen=True)
class _ParsedSegment:
    tokens: list[str]
    separator_after: str | None
    redirection_targets: list[str]


@dataclass(frozen=True)
class _ParsedCommand:
    segments: list[_ParsedSegment]
    substitutions: list[str]
    has_compound: bool
    has_redirection: bool
    has_substitution: bool
    unclosed_quote: bool


def _tokenize(command_str: str) -> list[str]:
    try:
        return shlex.split(command_str)
    except ValueError:
        return command_str.strip().split()


def _parse_shell_structure(command_str: str) -> _ParsedCommand:
    """Split a shell command into segments while respecting quotes and escapes."""
    segments: list[_ParsedSegment] = []
    substitutions: list[str] = []
    current_tokens: list[str] = []
    current_redirs: list[str] = []
    buf: list[str] = []
    in_token = False
    expect_redir_target = False
    quote: str | None = None
    has_compound = False
    has_redirection = False
    has_substitution = False

    def flush_token() -> None:
        nonlocal in_token, expect_redir_target
        if not in_token:
            return
        tok = "".join(buf)
        buf.clear()
        in_token = False
        if expect_redir_target:
            current_redirs.append(tok)
            expect_redir_target = False
        else:
            current_tokens.append(tok)

    def flush_segment(sep: str | None) -> None:
        nonlocal expect_redir_target
        flush_token()
        expect_redir_target = False
        if current_tokens or current_redirs:
            segments.append(
                _ParsedSegment(
                    tokens=list(current_tokens),
                    separator_after=sep,
                    redirection_targets=list(current_redirs),
                )
            )
            current_tokens.clear()
            current_redirs.clear()

    n = len(command_str)
    i = 0
    while i < n:
        ch = command_str[i]

        if quote == "'":
            if ch == "'":
                quote = None
            else:
                buf.append(ch)
            i += 1
            continue

        if quote == '"':
            if ch == "\\" and i + 1 < n and command_str[i + 1] in ('"', "\\", "$", "`", "\n"):
                buf.append(command_str[i + 1])
                i += 2
                continue
            if ch == '"':
                quote = None
                i += 1
                continue
            if ch == "$" and i + 1 < n and command_str[i + 1] == "(":
                has_substitution = True
                has_compound = True
                inner, next_idx = _extract_dollar_paren(command_str, i + 2)
                if inner:
                    substitutions.append(inner)
                buf.append(command_str[i:next_idx])
                i = next_idx
                continue
            if ch == "`":
                has_substitution = True
                has_compound = True
                inner, next_idx = _extract_backtick(command_str, i + 1)
                if inner:
                    substitutions.append(inner)
                buf.append(command_str[i:next_idx])
                i = next_idx
                continue
            buf.append(ch)
            i += 1
            continue

        # Unquoted context
        if ch == "\\" and i + 1 < n:
            in_token = True
            buf.append(command_str[i + 1])
            i += 2
            continue

        if ch in ("'", '"'):
            in_token = True
            quote = ch
            i += 1
            continue

        if ch in (" ", "\t"):
            flush_token()
            i += 1
            continue

        if ch == "$" and i + 1 < n and command_str[i + 1] == "(":
            in_token = True
            has_substitution = True
            has_compound = True
            inner, next_idx = _extract_dollar_paren(command_str, i + 2)
            if inner:
                substitutions.append(inner)
            buf.append(command_str[i:next_idx])
            i = next_idx
            continue

        if ch == "`":
            in_token = True
            has_substitution = True
            has_compound = True
            inner, next_idx = _extract_backtick(command_str, i + 1)
            if inner:
                substitutions.append(inner)
            buf.append(command_str[i:next_idx])
            i = next_idx
            continue

        two = command_str[i : i + 2]
        if two in ("&&", "||"):
            has_compound = True
            flush_segment(two)
            i += 2
            continue

        if ch in (";", "|", "&", "\n", "\r"):
            has_compound = True
            flush_segment(ch)
            i += 1
            continue

        if two in (">>", "<<", ">&", "<&"):
            has_redirection = True
            has_compound = True
            # Drop fd prefix like "2" in "2>&1" from the command arguments.
            if in_token and "".join(buf).isdigit():
                buf.clear()
                in_token = False
            else:
                flush_token()
            expect_redir_target = two in (">>", "<<")
            i += 2
            continue

        if ch in (">", "<"):
            has_redirection = True
            has_compound = True
            if in_token and "".join(buf).isdigit():
                buf.clear()
                in_token = False
            else:
                flush_token()
            expect_redir_target = True
            i += 1
            continue

        if ch in ("(", ")"):
            has_compound = True
            flush_segment(ch)
            i += 1
            continue

        in_token = True
        buf.append(ch)
        i += 1

    flush_segment(None)
    if len(segments) > 1:
        has_compound = True

    return _ParsedCommand(
        segments=segments,
        substitutions=substitutions,
        has_compound=has_compound,
        has_redirection=has_redirection,
        has_substitution=has_substitution,
        unclosed_quote=quote is not None,
    )


def _extract_dollar_paren(text: str, start: int) -> tuple[str, int]:
    """Extract inner text of $(...) starting right after '$('."""
    depth = 1
    i = start
    quote: str | None = None
    while i < len(text) and depth > 0:
        ch = text[i]
        if quote:
            if ch == "\\" and quote == '"' and i + 1 < len(text):
                i += 2
                continue
            if ch == quote:
                quote = None
        else:
            if ch in ("'", '"'):
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[start:i].strip(), i + 1
        i += 1
    return text[start:].strip(), len(text)


def _extract_backtick(text: str, start: int) -> tuple[str, int]:
    """Extract inner text of `...` starting right after the opening backtick."""
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "`":
            return text[start:i].strip(), i + 1
        i += 1
    return text[start:].strip(), len(text)


def _strip_wrappers(tokens: list[str]) -> tuple[bool, list[str]]:
    """Return (uses_privilege_wrapper, remaining_tokens)."""
    privileged = False
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        base = tok.rsplit("/", 1)[-1]
        if base in PRIVILEGE_WRAPPERS or base in EXEC_WRAPPERS:
            if base in ("sudo", "doas"):
                privileged = True
            idx += 1
            value_flags = _WRAPPER_VALUE_FLAGS.get(base, frozenset())
            while idx < len(tokens):
                arg = tokens[idx]
                if arg == "--":
                    idx += 1
                    break
                if arg.startswith("-"):
                    idx += 1
                    if arg in value_flags and idx < len(tokens):
                        idx += 1
                    continue
                if base == "env" and _ENV_ASSIGN_RE.match(arg):
                    idx += 1
                    continue
                break
            # `timeout` takes a positional duration argument before the wrapped command.
            if base == "timeout" and idx < len(tokens):
                idx += 1
            continue
        break
    return privileged, tokens[idx:]


def extract_primary_binary(command_str: str) -> str | None:
    """Return the primary unwrapped binary basename for a command, if any."""
    parsed = _parse_shell_structure(command_str.strip())
    if not parsed.segments:
        return None
    _, core = _strip_wrappers(parsed.segments[0].tokens)
    if not core:
        return None
    binary = core[0].rsplit("/", 1)[-1]
    if not binary or binary.startswith("-"):
        return None
    return binary


def _targets_system_path(args: list[str]) -> bool:
    for arg in args:
        if arg.startswith("-"):
            continue
        normalized = arg.rstrip("/") or "/"
        if normalized in SYSTEM_ROOT_PATHS or arg == "/*":
            return True
    return False


def _targets_home_path(args: list[str]) -> bool:
    for arg in args:
        if arg.startswith("-"):
            continue
        normalized = arg.rstrip("/")
        if normalized in ("~", "$HOME", "${HOME}"):
            return True
    return False


def _extract_shell_c_script(args: list[str]) -> str | None:
    """Extract the script argument from `sh/bash -c <script>` invocations."""
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg == "--":
            break
        if arg == "-c" or (arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:]):
            if idx + 1 < len(args):
                return args[idx + 1]
            return None
        if not arg.startswith("-"):
            return None
        idx += 1
    return None


def _extract_xargs_command(args: list[str]) -> list[str]:
    """Return the target command tokens executed by xargs."""
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg == "--":
            return args[idx + 1 :]
        if arg.startswith("-"):
            idx += 1
            if arg in _XARGS_VALUE_FLAGS and idx < len(args):
                idx += 1
            continue
        return args[idx:]
    return []


def _extract_find_exec_commands(args: list[str]) -> list[list[str]]:
    """Return sub-commands passed to find -exec/-execdir/-ok/-okdir."""
    commands: list[list[str]] = []
    idx = 0
    while idx < len(args):
        if args[idx] in ("-exec", "-execdir", "-ok", "-okdir"):
            idx += 1
            sub: list[str] = []
            while idx < len(args) and args[idx] not in (";", "+"):
                sub.append(args[idx])
                idx += 1
            if sub:
                commands.append(sub)
        idx += 1
    return commands


def _evaluate_segment_tokens(
    tokens: list[str],
    redirection_targets: list[str],
    depth: int,
) -> RiskAssessment:
    """Evaluate a single parsed command segment (no unquoted compound operators)."""
    for target in redirection_targets:
        if target.startswith("/dev/") and target not in _SAFE_DEV_TARGETS:
            return RiskAssessment(
                locked=True,
                risk_level="high",
                safer_alternative=None,
                reason="Redirection writing directly to a block or system device node.",
            )

    if not tokens:
        return RiskAssessment(locked=False)

    privileged, core = _strip_wrappers(tokens)
    if not core:
        return RiskAssessment(locked=False)

    binary = core[0].rsplit("/", 1)[-1]
    args = core[1:]

    if binary in SHELL_BINARIES and depth < _MAX_RECURSION_DEPTH:
        script = _extract_shell_c_script(args)
        if script is not None:
            nested = _evaluate_command_risk_inner(script, depth + 1)
            if nested.locked and nested.risk_level == "high":
                return nested
            return RiskAssessment(
                locked=False,
                min_risk_level="medium",
                reason="Indirect shell execution via -c requires careful review.",
            )

    if binary == "eval" and args and depth < _MAX_RECURSION_DEPTH:
        nested = _evaluate_command_risk_inner(" ".join(args), depth + 1)
        if nested.locked and nested.risk_level == "high":
            return nested
        return RiskAssessment(
            locked=False,
            min_risk_level="medium",
            reason="Dynamic command evaluation via eval requires careful review.",
        )

    if binary == "xargs" and depth < _MAX_RECURSION_DEPTH:
        xargs_cmd = _extract_xargs_command(args)
        if xargs_cmd:
            nested = _evaluate_segment_tokens(xargs_cmd, [], depth + 1)
            if nested.locked and nested.risk_level == "high":
                return nested

    if binary == "rm":
        if "--no-preserve-root" in args or _targets_system_path(args) or _targets_home_path(args):
            return RiskAssessment(
                locked=True,
                risk_level="high",
                safer_alternative=None,
                reason="Destructive removal targeting root, home, or critical system path.",
            )
        return RiskAssessment(
            locked=True,
            risk_level="high",
            safer_alternative="Use 'gio trash <path>' to move files to Trash instead of permanent deletion.",
            reason="Permanent file/directory removal via rm.",
        )

    if binary in ("shred", "wipe", "srm"):
        safer = (
            None
            if (_targets_system_path(args) or _targets_home_path(args))
            else "Use 'gio trash <path>' unless irreversible file erasure is strictly required."
        )
        return RiskAssessment(
            locked=True,
            risk_level="high",
            safer_alternative=safer,
            reason=f"Irreversible file destruction via {binary}.",
        )

    if binary == "truncate":
        safer = (
            None
            if (_targets_system_path(args) or _targets_home_path(args))
            else "Back up the target file before modifying its size with truncate."
        )
        return RiskAssessment(
            locked=True,
            risk_level="high",
            safer_alternative=safer,
            reason="In-place file truncation destroys existing file contents.",
        )

    if binary == "find":
        if "-delete" in args:
            safer = (
                None
                if (_targets_system_path(args) or _targets_home_path(args))
                else "Preview matches first using 'find <path> ... -print' before deleting."
            )
            return RiskAssessment(
                locked=True,
                risk_level="high",
                safer_alternative=safer,
                reason="Recursive file deletion via find -delete.",
            )
        if depth < _MAX_RECURSION_DEPTH:
            for exec_cmd in _extract_find_exec_commands(args):
                nested = _evaluate_segment_tokens(exec_cmd, [], depth + 1)
                if nested.locked and nested.risk_level == "high":
                    return nested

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

    if not privileged and binary in LOW_RISK_READONLY_BINARIES:
        return RiskAssessment(
            locked=True,
            risk_level="low",
            safer_alternative=None,
            reason="Standard read-only inspection command.",
        )

    return RiskAssessment(locked=False)


def _has_pipe_to_shell(segments: list[_ParsedSegment]) -> bool:
    """Detect downloaders (curl/wget) piped into a shell or script interpreter."""
    saw_downloader_in_pipeline = False
    for seg in segments:
        _, core = _strip_wrappers(seg.tokens)
        binary = core[0].rsplit("/", 1)[-1] if core else ""
        if saw_downloader_in_pipeline and binary in SCRIPT_INTERPRETERS:
            return True
        if binary in DOWNLOADER_BINARIES:
            saw_downloader_in_pipeline = True
        if seg.separator_after != "|":
            saw_downloader_in_pipeline = False
    return False


def _pick_higher_risk(a: RiskAssessment, b: RiskAssessment) -> RiskAssessment:
    """Select the stricter locked high-risk assessment between two candidates."""
    a_rank = _RISK_RANK.get(a.risk_level or "", 0) if a.locked else 0
    b_rank = _RISK_RANK.get(b.risk_level or "", 0) if b.locked else 0
    if b_rank > a_rank:
        return b
    if a_rank > b_rank:
        return a
    # Prefer the stricter assessment with safer_alternative=None if tied on high risk.
    if a.locked and b.locked and a.safer_alternative is not None and b.safer_alternative is None:
        return b
    return a


def _evaluate_command_risk_inner(command_str: str, depth: int) -> RiskAssessment:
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

    parsed = _parse_shell_structure(stripped)

    if _has_pipe_to_shell(parsed.segments):
        return RiskAssessment(
            locked=True,
            risk_level="high",
            safer_alternative="Download the script first, inspect it, then execute it explicitly.",
            reason="Piping remote content directly into a shell or interpreter.",
        )

    highest_high: RiskAssessment | None = None
    segment_assessments: list[RiskAssessment] = []
    min_risk: str | None = None
    min_reason: str | None = None

    for seg in parsed.segments:
        res = _evaluate_segment_tokens(seg.tokens, seg.redirection_targets, depth)
        segment_assessments.append(res)
        if res.locked and res.risk_level == "high":
            highest_high = res if highest_high is None else _pick_higher_risk(highest_high, res)
        elif res.min_risk_level == "medium" and min_risk is None:
            min_risk = "medium"
            min_reason = res.reason

    if depth < _MAX_RECURSION_DEPTH:
        for sub_cmd in parsed.substitutions:
            res = _evaluate_command_risk_inner(sub_cmd, depth + 1)
            if res.locked and res.risk_level == "high":
                highest_high = res if highest_high is None else _pick_higher_risk(highest_high, res)

    if highest_high is not None:
        return highest_high

    if parsed.has_compound or parsed.has_redirection or parsed.has_substitution or parsed.unclosed_quote:
        return RiskAssessment(
            locked=False,
            min_risk_level="medium",
            reason=min_reason or "Compound shell command, redirection, or substitution cannot be locked as low risk.",
        )

    if len(segment_assessments) == 1:
        return segment_assessments[0]

    return RiskAssessment(locked=False, min_risk_level=min_risk, reason=min_reason)


def evaluate_command_risk(command_str: str) -> RiskAssessment:
    """Evaluate known high-risk Linux command patterns deterministically."""
    return _evaluate_command_risk_inner(command_str, depth=0)

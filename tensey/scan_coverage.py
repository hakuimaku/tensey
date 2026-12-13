"""Execution coverage for explicit directory scans."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tensey.scanner import scan_directory

if TYPE_CHECKING:
    from tensey.agent import ToolCallRecord


_PREFIX = re.compile(
    r"(?:(?:run separate read-only directory scans in this order|quét tệp ở từng thư mục theo thứ tự sau)\s*:\s*"
    r"|(?:scan|quét)(?:\s+(?:the\s+)?(?:directories|directory|paths|path|thư mục))?(?:\s*:\s*|\s+))",
    re.IGNORECASE,
)
_PATH = re.compile(r'''"([^"\r\n\x00]+)"|'([^'\r\n\x00]+)'|([\w./~@+-]+)''')
_SEPARATOR = re.compile(r"\s*,\s*(?:(?:and|và)\s+)?|\s+(?:and|và)\s+", re.IGNORECASE)
_DUPLICATES = re.compile(r"for (?:duplicate files|duplicates)\b", re.IGNORECASE)
_OPTIONS = re.compile(r"(?:with|for each scan use|mỗi lần quét đặt)\s+", re.IGNORECASE)
_OPTION = re.compile(r"([a-z_]+)\s*=\s*(-?\d+(?:\.\d+)?|true|false|null)(?!\w|\.\d)", re.IGNORECASE)
_OPTION_SEPARATOR = re.compile(r",\s*(?:(?:and|và)\s+)?", re.IGNORECASE)
_READ_ONLY_NOTE = re.compile(r"(?:do not change files|chỉ đọc và giữ nguyên tệp)\.", re.IGNORECASE)
_AMBIGUOUS_NAMES = {
    "all", "all-files", "another", "anything", "current", "directories", "directory", "disk", "duplicate",
    "duplicates", "everything", "files", "folder", "folders", "for", "here", "it", "my", "or", "our",
    "some", "storage", "that", "them", "this", "those", "your", "gì", "hết", "và", "đây", "đó",
}
_REPORT_NOTES = (
    ("Use the actual tool observations. Return only one JSON object with this schema (placeholders indicate types):",
     "Include one report per scan in scan order. Sort duplicate member basenames alphabetically."),
    ("Dùng kết quả thực tế của công cụ. Chỉ trả về một object JSON dạng sau, trong đó placeholder chỉ kiểu:",
     "Mỗi lần quét có một báo cáo theo đúng thứ tự. Sắp xếp tên tệp trùng theo thứ tự chữ cái."),
)

# The scanner owns the effective defaults, including options omitted from a validated call.
_SCAN_DEFAULTS = {
    key: parameter.default for key, parameter in inspect.signature(scan_directory).parameters.items()
    if parameter.default is not inspect.Parameter.empty
}

ScanOption = int | float | bool | None
AttemptStatus = Literal["attempted", "completed", "failed"]


@dataclass(frozen=True)
class ScanTarget:
    requested_paths: tuple[str, ...]
    normalized_path: str
    required_arguments: tuple[tuple[str, ScanOption], ...]
    required_tool: str = "scan"
    structured_report: bool = False


@dataclass(frozen=True)
class ScanAttempt:
    call_index: int
    status: AttemptStatus
    tool_succeeded: bool
    truncated: bool = False
    incomplete: bool = False
    details: tuple[str, ...] = ()
    mismatched_arguments: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScanTargetCoverage:
    target: ScanTarget
    attempts: tuple[ScanAttempt, ...]

    @property
    def evidence_call_index(self) -> int | None:
        return next((attempt.call_index for attempt in self.attempts if attempt.status == "completed"), None)

    @property
    def status(self) -> Literal["pending", "attempted", "completed", "failed"]:
        if self.evidence_call_index is not None:
            return "completed"
        return self.attempts[-1].status if self.attempts else "pending"


_INT, _BOOL = object(), object()
_REPORT_SHAPE = {"reports": [{
    "directory": "<directory basename>",
    "observed": {"files": _INT, "bytes": _INT, "truncated": _BOOL},
    "largest": {"name": "<basename>", "bytes": _INT},
    "duplicates": {"groups": _INT, "bytes_per_copy": _INT, "reclaimable_bytes": _INT,
                   "members": ["<basename>", "..."]},
    "policy": {"hidden_included": _BOOL, "changed_files": _BOOL},
}]}
_TEMPLATE_TOKENS = re.compile(r'"(?:\\.|[^"\\])*"|<(?:int|bool)>|-?Infinity|NaN')


def _supported_template(template: str) -> bool:
    def substitute(match: re.Match[str]) -> str:
        token = match[0]
        if token.startswith('"'):
            return token
        if token == "<int>":
            return "NaN"
        if token == "<bool>":
            return "Infinity"
        raise ValueError("Literal non-JSON constant in report template.")

    def unique_object(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate report fields.")
        return fields

    try:
        parsed = json.loads(_TEMPLATE_TOKENS.sub(substitute, template),
                            parse_constant={"NaN": _INT, "Infinity": _BOOL}.__getitem__,
                            object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return False
    return parsed == _REPORT_SHAPE


def _output_only_note(text: str) -> tuple[bool, bool]:
    for prefix, suffix in _REPORT_NOTES:
        if text.startswith(prefix) and text.endswith(suffix):
            template = text[len(prefix):-len(suffix)].strip()
            try:
                parsed = json.loads(re.sub(r"<(?:int|bool)>", "0", template))
            except (ValueError, RecursionError):
                return False, False
            accepted = isinstance(parsed, dict) and isinstance(parsed.get("reports"), list)
            return accepted, accepted and _supported_template(template)
    return False, False


def _parse_options(tail: str) -> tuple[dict[str, ScanOption], bool] | None:
    options: dict[str, ScanOption] = {}
    if duplicates := _DUPLICATES.match(tail):
        options["duplicates"] = True
        tail = tail[duplicates.end():].lstrip()
    clause_text = tail.removeprefix(".").lstrip()
    if clause := _OPTIONS.match(clause_text):
        tail = clause_text[clause.end():]
        while True:
            match = _OPTION.match(tail)
            if not match:
                return None
            key, value = match.group(1).lower(), match.group(2).lower()
            if key not in _SCAN_DEFAULTS or key in options:
                return None
            options[key] = json.loads(value)
            tail = tail[match.end():].lstrip()
            separator = _OPTION_SEPARATOR.match(tail)
            if not separator:
                break
            tail = tail[separator.end():]
    if tail.startswith("."):
        tail = tail[1:].lstrip()
    if note := _READ_ONLY_NOTE.match(tail):
        tail = tail[note.end():].lstrip()
    if not tail:
        return options, False
    accepted, supported = _output_only_note(tail)
    return (options, supported) if accepted else None


def _resolved_path(path: str, resolve_path: Callable[[str], Path]) -> str | None:
    try:
        return str(resolve_path(path))
    except (OSError, ValueError, RuntimeError):
        return None


def extract_scan_targets(
    prompt: str,
    resolve_path: Callable[[str], Path],
    validate_arguments: Callable[[dict[str, Any]], dict[str, Any]],
) -> tuple[ScanTarget, ...]:
    """Recognize a complete explicit path list or leave the request untracked."""
    prompt = prompt.strip()
    prefix = _PREFIX.match(prompt)
    if not prefix:
        return ()
    paths = []
    position = prefix.end()
    while True:
        match = _PATH.match(prompt, position)
        if not match:
            return ()
        double, single, bare = match.groups()
        if bare and (bare.lower() in _AMBIGUOUS_NAMES or bare.startswith("-")
                     or (bare.endswith(".") and bare not in (".", "..") and not bare.endswith(("/.", "/..")))):
            return ()
        paths.append(double or single or bare)
        position = match.end()
        separator = _SEPARATOR.match(prompt, position)
        if not separator:
            break
        position = separator.end()

    try:
        parsed = _parse_options(prompt[position:].strip())
        if parsed is None:
            return ()
        options, structured_report = parsed
        validated = validate_arguments({"path": paths[0], **options})
    except ValueError:
        return ()
    if not options.keys() <= validated.keys():
        return ()
    required = tuple((key, validated[key]) for key in options)
    by_identity: dict[str, list[str]] = {}
    for path in paths:
        identity = _resolved_path(path, resolve_path)
        if identity is None:
            return ()
        by_identity.setdefault(identity, []).append(path)
    return tuple(ScanTarget(tuple(spellings), identity, required, structured_report=structured_report)
                 for identity, spellings in by_identity.items())


def effective_scan_option(call: ToolCallRecord, key: str) -> ScanOption:
    return call.arguments.get(key, _SCAN_DEFAULTS[key])


def _attempt(target: ScanTarget, call: ToolCallRecord, index: int) -> ScanAttempt:
    if call.error is not None:
        return ScanAttempt(index, "failed", False, details=(call.error,))
    report = call.output if isinstance(call.output, dict) else {}
    mismatches = tuple(
        key
        for key, value in target.required_arguments
        if effective_scan_option(call, key) != value
    )
    details = [f"Required scan argument did not match: {key}" for key in mismatches]
    missing_result = (
        report.get("root") != target.normalized_path
        or type(report.get("truncated")) is not bool
        or any(type(report.get(key)) is not int or report[key] < 0
               for key in ("files_scanned", "dirs_scanned", "total_bytes", "skipped_entries", "duplicate_wasted_bytes"))
        or any(not isinstance(report.get(key), list)
               for key in ("largest_files", "duplicate_groups", "cleanup_candidates"))
        or not isinstance(report.get("top_extensions"), dict)
    )
    truncated = report.get("truncated") is True
    skipped = type(report.get("skipped_entries")) is int and report["skipped_entries"] > 0
    if missing_result:
        details.append("Result did not contain a scan report for the resolved target")
    if truncated:
        details.append(f"Scan truncated: {report.get('truncated_reason') or 'reason unavailable'}")
    if skipped:
        details.append(f"Scan skipped entries: {report['skipped_entries']}")
    return ScanAttempt(index, "attempted" if details else "completed", True,
                       truncated=truncated, incomplete=missing_result or truncated or skipped, details=tuple(details),
                       mismatched_arguments=mismatches)


def derive_scan_coverage(
    targets: Sequence[ScanTarget],
    calls: Sequence[ToolCallRecord],
    resolve_path: Callable[[str], Path],
) -> tuple[ScanTargetCoverage, ...]:
    by_identity = {target.normalized_path: target for target in targets}
    attempts: dict[str, list[ScanAttempt]] = {identity: [] for identity in by_identity}
    for index, call in enumerate(calls):
        path = call.arguments.get("path")
        if call.tool != "scan" or not isinstance(path, str) or not path:
            continue
        identity = _resolved_path(path, resolve_path)
        if identity is not None and identity in by_identity:
            attempts[identity].append(_attempt(by_identity[identity], call, index))
    return tuple(ScanTargetCoverage(target, tuple(attempts[target.normalized_path])) for target in targets)


def scan_recovery_feedback(pending: Sequence[ScanTargetCoverage]) -> str:
    remaining = []
    for item in pending:
        entry = {"path": item.target.requested_paths[0], "status": item.status,
                 "required_arguments": dict(item.target.required_arguments)}
        if item.attempts:
            attempt = item.attempts[-1]
            entry["unmet_arguments"] = attempt.mismatched_arguments
            entry["incomplete_result"] = attempt.incomplete
        remaining.append(entry)
    return ("\nRemaining scan work (structured status):\n" + json.dumps(remaining, ensure_ascii=False)
            + "\nUse an allowed scan call for remaining work. Preserve the exact paths and required arguments. "
              "Do not repeat an identical call or claim completion without qualifying results.\n")


def format_partial_scan(
    coverage: Sequence[ScanTargetCoverage], calls: Sequence[ToolCallRecord], reason: str, *, vietnamese: bool,
) -> str:
    labels = ({"completed": "Đã hoàn tất", "failed": "Thất bại", "attempted": "Đã thử, chưa hoàn tất",
               "pending": "Chưa quét"} if vietnamese else
              {"completed": "Completed", "failed": "Failed", "attempted": "Attempted, incomplete",
               "pending": "Pending"})
    heading = ("Chưa hoàn tất yêu cầu quét. Chưa thể cung cấp đầy đủ kết quả theo yêu cầu." if vietnamese else
               "Scan incomplete. The full requested result could not be produced.")
    lines = [heading, reason]
    for item in coverage:
        paths = ", ".join(json.dumps(path, ensure_ascii=False) for path in item.target.requested_paths)
        lines.append(f"- {labels[item.status]} — {paths}")
        if item.status == "completed":
            continue
        for attempt in item.attempts:
            call = calls[attempt.call_index]
            report = call.output if isinstance(call.output, dict) else {}
            if call.error is not None:
                lines.append(f"  - {call.error}")
            if attempt.mismatched_arguments:
                keys = ", ".join(attempt.mismatched_arguments)
                label = "Tham số chưa đúng theo yêu cầu" if vietnamese else "Unmet required arguments"
                lines.append(f"  - {label} — {keys}")
            if attempt.truncated:
                cause = report.get("truncated_reason")
                if cause == "timeout":
                    detail = "do hết thời gian" if vietnamese else "due to the timeout"
                elif cause == "max_files":
                    detail = "do giới hạn số tệp" if vietnamese else "due to the file limit"
                else:
                    detail = ""
                label = "Kết quả quét bị giới hạn" if vietnamese else "Scan truncated"
                lines.append(f"  - {label} {detail}".rstrip())
            skipped = report.get("skipped_entries")
            if type(skipped) is int and skipped > 0:
                label = "Số mục bị bỏ qua" if vietnamese else "Skipped entries"
                lines.append(f"  - {label} — {skipped}")
            elif attempt.incomplete and not attempt.truncated:
                lines.append("  - Chưa có báo cáo quét hợp lệ." if vietnamese else "No qualifying scan report.")
    return "\n".join(lines)

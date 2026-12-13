"""Render the supported structured scan report from qualifying evidence."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tensey.scan_coverage import ScanTargetCoverage, derive_scan_coverage, effective_scan_option

if TYPE_CHECKING:
    from tensey.agent import ToolCallRecord


class ScanReportUnavailable(ValueError):
    """Scan evidence cannot support the requested report."""


def _file_path(value: object, root: Path) -> Path:
    if isinstance(value, str) and value and "\x00" not in value:
        path = Path(value)
        if path.is_absolute() and path != root and path.is_relative_to(root) and ".." not in path.parts:
            return path
    raise ScanReportUnavailable("Invalid file path in scan evidence.")


def _render_target(call: ToolCallRecord, root: Path) -> dict[str, Any]:
    raw = call.output
    hidden = effective_scan_option(call, "exclude_hidden")
    top_n = effective_scan_option(call, "top_n")
    if type(hidden) is not bool or type(top_n) is not int or not root.name:
        raise ScanReportUnavailable("The directory name or scan policy cannot be represented.")
    groups = raw["duplicate_groups"]
    if effective_scan_option(call, "duplicates") is not True or len(groups) != 1 or top_n < 2:
        raise ScanReportUnavailable("The schema needs exactly one qualifying duplicate group with a known group count.")
    group = groups[0]
    if not isinstance(group, dict) or not isinstance(group.get("files"), list):
        raise ScanReportUnavailable("Malformed duplicate-group evidence.")
    files = [_file_path(value, root) for value in group["files"]]
    size = group.get("size_bytes")
    wasted = group.get("wasted_bytes")
    if (not 2 <= len(files) <= raw["files_scanned"] or len(set(files)) != len(files)
            or type(size) is not int or size < 0 or type(wasted) is not int
            or wasted != size * (len(files) - 1) or wasted != raw["duplicate_wasted_bytes"]
            or size * len(files) > raw["total_bytes"]):
        raise ScanReportUnavailable("Conflicting duplicate-group measurements.")

    largest = []
    for entry in raw["largest_files"]:
        if not isinstance(entry, dict) or type(entry.get("size_bytes")) is not int:
            raise ScanReportUnavailable("Malformed largest-file evidence.")
        path = _file_path(entry.get("path"), root)
        if not 0 <= entry["size_bytes"] <= raw["total_bytes"]:
            raise ScanReportUnavailable("Conflicting largest-file measurements.")
        largest.append((entry["size_bytes"], path))
    if not largest or len(largest) != min(top_n, raw["files_scanned"]):
        raise ScanReportUnavailable("The scan does not identify a largest file.")
    biggest_size, biggest_path = min(largest, key=lambda entry: (-entry[0], str(entry[1])))
    if biggest_size < size or len({path for _, path in largest}) != len(largest):
        raise ScanReportUnavailable("Conflicting largest-file measurements.")
    if any(path in files and file_size != size for file_size, path in largest):
        raise ScanReportUnavailable("The duplicate group conflicts with the largest-file evidence.")

    return {
        "directory": root.name,
        "observed": {"files": raw["files_scanned"], "bytes": raw["total_bytes"], "truncated": raw["truncated"]},
        "largest": {"name": biggest_path.name, "bytes": biggest_size},
        "duplicates": {"groups": 1, "bytes_per_copy": size, "reclaimable_bytes": wasted,
                       "members": sorted(path.name for path in files)},
        "policy": {"hidden_included": not hidden, "changed_files": False},
    }


def render_scan_report(
    coverage: Sequence[ScanTargetCoverage],
    calls: Sequence[ToolCallRecord],
    resolve_path: Callable[[str], Path],
) -> str:
    if not coverage:
        raise ScanReportUnavailable("No qualifying scan coverage.")
    reports = []
    for item in coverage:
        index = item.evidence_call_index
        if type(index) is not int or not 0 <= index < len(calls):
            raise ScanReportUnavailable("Missing qualifying scan evidence index.")
        call = calls[index]
        verified, = derive_scan_coverage((item.target,), (call,), resolve_path)
        if verified.evidence_call_index != 0:
            raise ScanReportUnavailable("The scan evidence no longer qualifies for its requested directory.")
        reports.append(_render_target(call, Path(item.target.normalized_path)))
    return json.dumps({"reports": reports}, ensure_ascii=False)

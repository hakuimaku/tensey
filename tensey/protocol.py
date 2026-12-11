"""Versioned JSON / JSONL CLI protocol helpers for tensey."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO


API_VERSION = "1"

ERR_HARDWARE_GUARD = "HARDWARE_GUARD"
ERR_SERVER_UNAVAILABLE = "SERVER_UNAVAILABLE"
ERR_MISSING_MODEL = "MISSING_MODEL"
ERR_SAFETY_VIOLATION = "SAFETY_VIOLATION"
ERR_INVALID_ARGS = "INVALID_ARGS"
ERR_CONVERSATION_CONFLICT = "CONVERSATION_CONFLICT"
ERR_SETUP_FAILED = "SETUP_FAILED"
ERR_INTERNAL = "INTERNAL_ERROR"


def make_ok(command: str, data: dict[str, Any]) -> dict[str, Any]:
    """Build a standard v1 success payload."""
    return {
        "api_version": API_VERSION,
        "ok": True,
        "command": command,
        **data,
    }


def make_error(
    command: str,
    code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standard v1 error payload."""
    return {
        "api_version": API_VERSION,
        "ok": False,
        "command": command,
        "error": {
            "code": code,
            "message": message,
            "details": details or {},
        },
    }


def emit_jsonl(
    event: str,
    payload: dict[str, Any],
    *,
    stream: TextIO | None = None,
) -> None:
    """Write a single JSONL event line and flush immediately for streaming consumers."""
    target = stream if stream is not None else sys.stdout
    record = {
        "api_version": API_VERSION,
        "event": event,
        **payload,
    }
    target.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    target.flush()

"""Run-local Agent deadline and interruption evidence."""

from __future__ import annotations

import math
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Any


class AgentInterruption(Exception):
    def __init__(self, code: str, message: str, exit_status: int = 1):
        super().__init__(message)
        self.code = code
        self.exit_status = exit_status
        self.details: dict[str, Any] = {}


@dataclass
class Deadline:
    seconds: float | None
    clock: Callable[[], float]
    expires_at: float | None = field(init=False)
    cleanup_until: float | None = field(default=None, init=False)
    evidence: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.seconds is not None and (not math.isfinite(self.seconds) or self.seconds <= 0):
            raise ValueError("--agent-deadline must be positive and finite")
        self.expires_at = None if self.seconds is None else self.clock() + self.seconds

    def cap(self, timeout: float) -> float:
        if self.expires_at is None:
            return timeout
        remaining = self.expires_at - self.clock()
        if remaining <= 0:
            raise AgentInterruption("AGENT_DEADLINE_EXCEEDED", "The Agent deadline expired.")
        return min(timeout, remaining)

    def cleanup_cap(self, timeout: float = 10.0) -> float:
        if self.cleanup_until is None:
            now = self.clock()
            self.cleanup_until = now + 10.0
            self.evidence["cleanup_started_monotonic_s"] = now
        remaining = self.cleanup_until - self.clock()
        if remaining <= 0:
            raise TimeoutError("Agent cleanup allowance exhausted")
        return min(timeout, remaining)


ACTIVE_AGENT: ContextVar[Deadline | None] = ContextVar("tensey_agent_deadline", default=None)


def check_deadline() -> None:
    if run := ACTIVE_AGENT.get():
        run.cap(math.inf)


def cap_timeout(timeout: float) -> float:
    run = ACTIVE_AGENT.get()
    return run.cap(timeout) if run else timeout

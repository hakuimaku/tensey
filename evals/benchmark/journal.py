"""Benchmark event timestamps and durable JSONL records."""

import json
import os
import time
from datetime import datetime, timezone


JOURNAL_NAME = "events.jsonl"


def timestamp():
    return {"monotonic_ns": time.monotonic_ns(), "wall_time": datetime.now(timezone.utc).isoformat()}


def write_record(stream, record, *, durable=True):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    if durable:
        stream.flush()
        os.fsync(stream.fileno())

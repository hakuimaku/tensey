"""Benchmark-only observations of the production client's requests."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager

from tensey.hardware import HardwareGuardError
from tensey.llm_client import LlamaServerClient
from tensey.llm_supervisor import memory_cgroup


def number(value):
    return value if type(value) in (int, float) and value >= 0 else None


def rate(count, milliseconds):
    return 1000 * count / milliseconds if count is not None and milliseconds else None


def schema_matches(value, schema):
    """Check the JSON Schema keywords used by the benchmarked Agent prompts."""
    if set(schema) - {
        "type", "description", "properties", "required", "additionalProperties",
        "enum", "const", "items",
    }:
        return None
    types = {
        "object": lambda: isinstance(value, dict),
        "array": lambda: isinstance(value, list),
        "string": lambda: isinstance(value, str),
        "null": lambda: value is None,
        "integer": lambda: type(value) is int,
        "number": lambda: type(value) in (int, float),
        "boolean": lambda: type(value) is bool,
    }
    declared = schema.get("type")
    if isinstance(declared, str):
        declared = [declared]
    if declared and not any(name in types and types[name]() for name in declared):
        return False
    if ("enum" in schema and value not in schema["enum"]) or ("const" in schema and value != schema["const"]):
        return False
    children = []
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if set(schema.get("required", ())) - value.keys():
            return False
        extra = schema.get("additionalProperties", True)
        for name, item in value.items():
            rule = properties.get(name, extra)
            children.append(schema_matches(item, rule) if isinstance(rule, dict) else rule)
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        children.extend(schema_matches(item, schema["items"]) for item in value)
    return False if False in children else None if None in children else True


class ResponseCapture:
    def __init__(self, response, row, started, schema):
        self.response = response
        self.row = row
        self.started = started
        self.schema = schema

    def observe(self, body, *, streaming=False):
        if not isinstance(body, dict):
            return
        usage = body.get("usage") or {}
        timings = body.get("timings") or {}
        if not isinstance(usage, dict):
            usage = {}
        if not isinstance(timings, dict):
            timings = {}
        details = usage.get("prompt_tokens_details") or {}
        cache = details.get("cached_tokens") if isinstance(details, dict) else None
        for field, value in {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "prefill_tokens": timings.get("prompt_n"),
            "decode_tokens": timings.get("predicted_n"),
            "prefill_ms": timings.get("prompt_ms"),
            "decode_ms": timings.get("predicted_ms"),
            "prompt_cache_tokens": cache if cache is not None else timings.get("cache_n"),
        }.items():
            if (parsed := number(value)) is not None:
                self.row[field] = parsed
        choices = body.get("choices")
        if not choices or not isinstance(choices, list) or not isinstance(choices[0], dict):
            return
        choice = choices[0]
        if isinstance(choice.get("finish_reason"), str):
            self.row["finish_reason"] = choice["finish_reason"]
        message = choice.get("delta" if streaming else "message")
        content = message.get("content") if isinstance(message, dict) else None
        if streaming and isinstance(content, str) and content and self.row["ttft_ms"] is None:
            self.row["ttft_ms"] = (time.monotonic() - self.started) * 1000
        if self.schema is not None and not streaming:
            try:
                parsed = json.loads(content)
            except (TypeError, ValueError):
                self.row["json_parse_success"] = False
            else:
                self.row["json_parse_success"] = True
                self.row["schema_validation_success"] = schema_matches(parsed, self.schema)

    def read(self):
        raw = self.response.read()
        try:
            self.observe(json.loads(raw))
        except (ValueError, UnicodeError):
            pass
        return raw

    def __iter__(self):
        for line in self.response:
            if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                try:
                    self.observe(json.loads(line[5:]), streaming=True)
                except (ValueError, UnicodeError):
                    pass
            yield line


class BenchmarkClient(LlamaServerClient):
    def __init__(self, config, *, seed):
        super().__init__(config)
        self.seed = seed
        self.cache_prompt = False
        self.reset_observations()

    def reset_observations(self):
        self.requests = []
        self.startups = []
        self.step = None
        self.attempt = 0
        self.selected_messages = None
        self.counts = {}

    def ensure_running(self, startup_timeout_s=None):
        pid = self.read_pid()
        start = time.monotonic()
        super().ensure_running(startup_timeout_s)
        if self.read_pid() != pid:
            self.startups.append((time.monotonic() - start) * 1000)

    def chat_json(self, *args, **kwargs):
        self.attempt = 0
        return super().chat_json(*args, **kwargs)

    def chat_text(self, *args, **kwargs):
        self.attempt = 0
        return super().chat_text(*args, **kwargs)

    def chat_input_tokens(self, messages, **kwargs):
        count = super().chat_input_tokens(messages, **kwargs)
        if not kwargs:
            self.counts[json.dumps(messages)] = count
        return count

    @contextmanager
    def _open_request(self, endpoint, payload, run_id):
        if endpoint != "/v1/chat/completions":
            with super()._open_request(endpoint, payload, run_id) as response:
                yield response
            return
        options = {**payload, "seed": self.seed, "cache_prompt": self.cache_prompt}
        if options.get("stream"):
            options["stream_options"] = {"include_usage": True}
        schema = options.get("response_format", {}).get("json_schema", {}).get("schema")
        self.selected_messages = options["messages"]
        row = dict.fromkeys((
            "prompt_tokens", "completion_tokens", "prefill_tokens", "decode_tokens", "prefill_ms",
            "decode_ms", "prompt_cache_tokens", "ttft_ms", "finish_reason", "json_parse_success",
            "schema_validation_success", "error_type", "retry_context_clamped",
            "initial_context_overflow", "server_context_shift", "server_context_rejection",
        ))
        row.update(
            request_index=len(self.requests) + 1, step_index=self.step, is_retry=self.attempt > 0,
            effective_output_budget=options["max_tokens"], json_request=schema is not None,
            configured_output_budget=(self.config.profile.max_tokens if schema is not None
                                      else self.config.profile.chat_max_tokens),
            cache_requested=self.cache_prompt, temperature=options.get("temperature"),
        )
        previous = self.requests[-1] if self.requests and self.attempt else None
        if previous and previous["finish_reason"] == "length":
            cap = min(previous["effective_output_budget"] * 2, 1024, self.config.profile.ctx_size // 2)
            row["retry_context_clamped"] = options["max_tokens"] < cap
        self.requests.append(row)
        self.attempt += 1
        started = time.monotonic()
        try:
            with super()._open_request(endpoint, options, run_id) as response:
                yield ResponseCapture(response, row, started, schema)
        except RuntimeError as exc:
            row["error_type"] = type(exc).__name__
            cause = exc.__cause__
            row["timeout"] = isinstance(cause, TimeoutError) or isinstance(getattr(cause, "reason", None), TimeoutError)
            message = str(exc).lower()
            if "exceeds the available context size" in message or "is larger than the max context size" in message:
                row["server_context_rejection"] = True
                if not row["is_retry"]:
                    row["initial_context_overflow"] = True
            raise
        finally:
            row["request_latency_ms"] = (time.monotonic() - started) * 1000
            row["prefill_tokens_per_second"] = rate(row["prefill_tokens"], row["prefill_ms"])
            row["decode_tokens_per_second"] = rate(row["decode_tokens"], row["decode_ms"])
            row["prompt_token_source"] = "server" if row["prompt_tokens"] is not None else None
            if row["prompt_tokens"] is None:
                row["prompt_tokens"] = self.counts.get(json.dumps(self.selected_messages))
                if row["prompt_tokens"] is not None:
                    row["prompt_token_source"] = "tokenizer"


def memory_snapshot(client):
    pid = client.read_pid()
    state = client.read_active_state()
    if pid is None or state is None:
        return None
    try:
        limit = state["memory_max_mb"]
        group = memory_cgroup(client._scope_name, limit, pid)
    except (OSError, KeyError, HardwareGuardError):
        return None
    result = {"pid": pid, "limit_bytes": limit * 1024**2, "peak_scope": "server_lifetime"}
    for name in ("memory.current", "memory.peak", "memory.swap.current", "memory.events", "memory.stat"):
        try:
            raw = (group / name).read_text().strip()
            result[name] = (int(raw) if "\n" not in raw and raw.isdecimal() else
                            {key: int(value) for key, value in map(str.split, raw.splitlines())})
        except (ValueError, OSError):
            result[name] = None
    return result

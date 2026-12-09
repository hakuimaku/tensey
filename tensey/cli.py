"""Command-line interface for tensey."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from tensey.config import TenseyConfig, load_config
from tensey.hardware import check_hardware
from tensey.llm_client import LlamaServerClient, LlamaServerError


EXPLAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "safer_alternative": {"type": "string"},
    },
    "required": ["summary", "risk_level", "safer_alternative"],
    "additionalProperties": False,
}


def _collect_man_snippet(command_str: str, max_lines: int = 35) -> str:
    """Best-effort deterministic lookup of the base command's --help or manpage."""
    parts = command_str.strip().split()
    if not parts:
        return ""
    binary = parts[0]
    try:
        proc = subprocess.run(
            ["man", "--pager=cat", binary],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()][:max_lines]
            return "\n".join(lines)
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def cmd_status(config: TenseyConfig) -> int:
    hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    client = LlamaServerClient(config)
    info = {
        "profile": config.profile.name,
        "model_path": str(config.profile.model_path),
        "model_exists": config.profile.model_path.exists(),
        "server_bin_exists": config.server_bin.exists(),
        "server_healthy": client.health(),
        "server_pid": client.read_pid(),
        "cpu_temp_c": hw.cpu_temp_c,
        "temp_source": hw.temp_source,
        "avail_ram_mb": hw.avail_ram_mb,
        "total_ram_mb": hw.total_ram_mb,
        "can_run_local": hw.can_run_local,
        "reason": hw.reason,
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def cmd_server(config: TenseyConfig, action: str) -> int:
    client = LlamaServerClient(config)
    if action == "status":
        print(json.dumps({"healthy": client.health(), "pid": client.read_pid(), "url": config.base_url}))
        return 0
    if action == "start":
        hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
        if not hw.can_run_local:
            print(f"Blocked by hardware guard: {hw.reason}", file=sys.stderr)
            return 2
        client.ensure_running()
        print(f"llama-server ready at {config.base_url} (profile={config.profile.name})")
        return 0
    if action == "stop":
        stopped = client.stop()
        print("stopped" if stopped else "not running")
        return 0
    return 1


def cmd_explain(config: TenseyConfig, command_str: str) -> int:
    hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    if not hw.can_run_local:
        print(f"Blocked by hardware guard: {hw.reason}", file=sys.stderr)
        return 2

    man_snippet = _collect_man_snippet(command_str)
    cwd = os.getcwd()
    user_prompt = f"CWD: {cwd}\nCommand: {command_str}\n"
    if man_snippet:
        user_prompt += f"\nManpage excerpt:\n{man_snippet}\n"

    system_prompt = (
        "You are tensey, a concise Linux shell advisor in READ-ONLY mode. "
        "Explain what the command does, rate risk_level (low/medium/high), and give a safer_alternative if risky. "
        "Never invent flags."
    )

    client = LlamaServerClient(config)
    client.ensure_running()
    result = client.chat_json(system_prompt, user_prompt, EXPLAIN_SCHEMA)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tensey", description="tensey local Linux agent harness")
    parser.add_argument(
        "--profile",
        choices=("fast", "balanced"),
        default="fast",
        help="Model profile (fast=1.5B, balanced=3B)",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("status", help="Show hardware, thermal, and server status")

    srv = sub.add_parser("server", help="Manage local llama-server lifecycle")
    srv.add_argument("action", choices=("start", "stop", "status"))

    exp = sub.add_parser("explain", help="Explain a Linux command and assess risk (read-only)")
    exp.add_argument("command", help="Command string to explain")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.profile)

    try:
        if args.subcommand == "status":
            return cmd_status(config)
        if args.subcommand == "server":
            return cmd_server(config, args.action)
        if args.subcommand == "explain":
            return cmd_explain(config, args.command)
    except LlamaServerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 1

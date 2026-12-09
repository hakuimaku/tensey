# tensey

Lightweight, deterministic-first local Linux agent harness backed by `llama-server`.
Designed to run standalone via CLI and later integrate as an optional agent inside `hakuspace`.

## Architecture Principles

1. **Deterministic-first:** System inspection (RAM, thermals, manpages, file scanning/hashing with hardlink deduplication) runs in pure Python before any LLM call.
2. **Hardware-aware:** Checks CPU temperature (`/sys/class/thermal` and `/sys/class/hwmon`) and available RAM before starting or calling local inference (threads scaled to physical cores up to 6, capped `ctx_size`).
3. **Strict 2-phase safety:**
   - `READ_ONLY`: Mutating tools are never exposed or executed.
   - `CONFIRM_REQUIRED`: Destructive actions default to XDG Trash (`gio trash`, never `rm`), preserve symlinks, block protected system/home paths, and require explicit user confirmation on normalized paths.

## Configuration

`tensey` automatically loads `~/.config/tensey/.env` (or `$XDG_CONFIG_HOME/tensey/.env`) if present, while process environment variables always take precedence. It intentionally does **not** load `.env` from the current working directory.

See [.env.example](.env.example) for supported variables, or export them for one shell session:

```bash
set -a
source .env.example
set +a
```

## Quick Start

```bash
python3 -m tensey status
python3 -m tensey server status
python3 -m tensey explain "chmod -R 777 /var"
python3 -m tensey scan . --min-dup-size 4096 --max-files 10000
python3 -m tensey ask "Check CPU temperature and available RAM"
python3 -m tensey ask "Move ./old.log to trash" --allow-confirm
```

## Evaluation (1.5B vs 3B)

```bash
# Deterministic offline check (rules, routing, READ_ONLY safety boundary)
python3 -m evals.run_eval --offline

# Live model comparison on local llama-server
python3 -m evals.run_eval --profiles fast balanced
```

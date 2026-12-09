# tensey

Lightweight, deterministic-first local Linux agent harness backed by `llama-server`.
Designed to run standalone via CLI and later integrate as an optional agent inside `hakuspace`.

## Architecture Principles

1. **Deterministic-first:** System inspection (RAM, thermals, manpages, file scanning/hashing) runs in pure Python before any LLM call.
2. **Hardware-aware:** Checks CPU temperature and available RAM before starting local inference (`4–6` threads, capped `ctx_size`).
3. **Strict 2-phase safety:**
   - `READ_ONLY`: Mutating tools are never exposed or executed.
   - `CONFIRM_REQUIRED`: Destructive actions default to XDG Trash (`gio trash`, never `rm`) and require explicit user confirmation on parsed paths.

## Quick Start

```bash
python3 -m tensey status
python3 -m tensey server status
python3 -m tensey explain "chmod -R 777 /var"
```

# tensey

Lightweight, deterministic-first local Linux agent harness backed by `llama-server`.
Designed to run standalone via CLI and integrate cleanly as an optional local agent inside `hakuspace`.

## Architecture Principles

1. **Deterministic-first:** System inspection (CPU temperature, available RAM, directory scanning/hashing with hardlink deduplication, command risk rules, and `man` / `--help` / `-h` / `whatis` lookup) runs in pure Python before any LLM call.
2. **Hardware-aware:** Checks CPU temperature and available RAM before local inference. A separate supervisor monitors available RAM while `llama-server` loads a model, serves requests, or stays idle. Memory guard failures exit with code `2`.
3. **Strict 2-phase safety:**
   - `READ_ONLY` (default): Mutating tools are never exposed in tool schemas or executable through `ToolRegistry`.
   - `CONFIRM_REQUIRED` (`--allow-confirm`): Destructive file actions default to XDG Trash (`gio trash`, never `rm`), preserve symlinks, block protected system/home paths, and require explicit `[y/N]` user confirmation on normalized paths.
4. **Bounded agent loop with deterministic pre-routing:** `route_tools` narrows candidate tools to at most 2 per prompt before invoking the LLM, `seen_calls` prevents identical duplicate tool loops, and `compact_tool_output` keeps observations bounded within each profile's context budget.

## Built-in Tools

| Tool | Phase | Description |
| :--- | :--- | :--- |
| `scan` | `READ_ONLY` | Deterministic directory scan for largest files, top extensions, multi-stage duplicate detection (hardlink-deduplicated), and cleanup candidates. |
| `hardware_status` | `READ_ONLY` | Reads current CPU temperature, thermal guard status, and available/total RAM. |
| `evaluate_command_risk` | `READ_ONLY` | Deterministic shell risk analyzer (unwraps `sudo`/`env`/`bash -c`, catches pipes, redirections, compound commands, destructive targets, and suggests `gio trash` where safe). Supports optional `include_info=true`. |
| `man_lookup` | `READ_ONLY` | Looks up what a Linux command or local script (including `.sh` scripts on `PATH`) does via `man` → `--help` → `-h` → `whatis` fallback chain. |
| `move_to_trash` | `CONFIRM_REQUIRED` | Moves files/symlinks to XDG Trash via `gio trash` after explicit user confirmation. |

## Models & Reasoning Levels (3×3 Matrix)

`tensey` separates **model size** (`--model`) from **reasoning/resource level** (`--level`).
Default: `--model 3b --level medium` (overridable in `~/.config/tensey/.env`).

`llama-server` is reused while its model, context, threads, and memory limits match.

| Model | Level | Threads cap | `ctx_size` | `max_tokens` | `max_steps` | `tool_output` | `history` | `req_timeout` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1.5b`** (`qwen2.5-1.5b-instruct-q4_k_m`) | `low` | `6` | `2048` | `180` | `2` | `1000` | `1600` | `60s` |
| | `medium` | `6` | `2048` | `250` | `3` | `1400` | `2900` | `60s` |
| | `high` | `8` | `3072` | `320` | `4` | `1800` | `3800` | `60s` |
| **`3b`** (`qwen2.5-3b-instruct-q4_k_m`) | `low` | `6` | `2048` | `220` | `3` | `1200` | `2600` | `60s` |
| | `medium` | `8` | `3072` | `320` | `4` | `1800` | `4000` | `90s` |
| | `high` | full cores | `4096` | `480` | `5` | `2400` | `6400` | `120s` |
| **`7b`** (`qwen2.5-7b-instruct-q4_k_m`) | `low` | `8` | `3072` | `300` | `3` | `1600` | `3400` | `120s` |
| | `medium` | full cores | `4096` | `500` | `4` | `2200` | `5600` | `180s` |
| | `high` | full cores | `6144` | `750` | `5` | `2800` | `8000` | `240s` |

## Configuration

Before loading a model, Tensey requires enough available RAM for the model budget plus the desktop reserve (`TENSEY_MIN_AVAIL_RAM_MB`, 3,072 MiB by default). The model budget uses the GGUF file size and allowances for the runtime and configured context. It also becomes the server's cgroup RAM limit. The supervisor checks the desktop reserve every 250 ms and stops the server when the reserve is reached. The cgroup allows zero swap and confines OOM handling to the server scope.

Local inference requires a systemd user manager with cgroup v2 memory and swap controllers. Tensey refuses to start `llama-server` if it cannot verify the limits.

`tensey` uses a single user-scoped config file at `~/.config/tensey/.env` (or `$XDG_CONFIG_HOME/tensey/.env`), automatically loaded on every command. It intentionally does **not** load `.env` from the current working directory.

**Precedence:** CLI flags (`--model`, `--level`, `--max-steps`) / process environment variables > `~/.config/tensey/.env` > built-in profile defaults.

Copy [.env.example](.env.example) to `~/.config/tensey/.env` and edit any knob directly:
- Paths & defaults: `TENSEY_STORAGE_DIR`, `TENSEY_LLAMA_SERVER`, `TENSEY_MODEL`, `TENSEY_LEVEL`
- Server & guards: `TENSEY_HOST`, `TENSEY_PORT`, `TENSEY_MAX_TEMP_C`, `TENSEY_MIN_AVAIL_RAM_MB`
- Optional per-knob overrides: `TENSEY_THREADS`, `TENSEY_CTX_SIZE`, `TENSEY_MAX_TOKENS`, `TENSEY_MAX_STEPS`, `TENSEY_MAX_TOOL_OUTPUT_CHARS`, `TENSEY_MAX_HISTORY_CHARS`, `TENSEY_STARTUP_TIMEOUT_S`, `TENSEY_REQUEST_TIMEOUT_S`

*(Tip: leave timeout overrides commented in `.env` so `7b` automatically uses its `120s/180s/240s` request and `60s` startup timeouts.)*

## Quick Start

```bash
# Inspect hardware guard, active profile, and server status
python3 -m tensey status
python3 -m tensey server status

# Explain a command and assess deterministic risk (read-only)
python3 -m tensey explain "chmod -R 777 /var"

# Deterministic directory scan (does not touch LLM unless --summarize is passed)
python3 -m tensey scan . --min-dup-size 4096 --max-files 10000

# Bounded agent loop (default: model/level from ~/.config/tensey/.env, READ_ONLY)
python3 -m tensey ask "what is rsync command"
python3 -m tensey --model 1.5b --level medium ask "Check CPU temperature and available RAM"
python3 -m tensey --model 3b --level high ask "what is lut command"
python3 -m tensey --model 7b --level high ask "Compare lut, markitdown, and wallpaper_set.sh"

# Chat with the selected model and Tensey's persona
python3 -m tensey ask --chat "Why is `gio trash` safer than `rm` for user files?"

# Mutating XDG Trash workflow (prompts [y/N] on normalized paths)
python3 -m tensey ask "Move ./old.log to trash" --allow-confirm
```

`ask --chat` answers using the chat persona and supports `--stream jsonl`. It returns `phase: "chat"` with empty tool lists. Use `--conversation` to include history from a saved chat. The agent-only flags `--allow-confirm`, `--max-steps`, and `--cwd` are unavailable in chat mode.

With `--chat --stream jsonl`, each `answer_delta` event carries new text in `text`. The final `result` still contains the complete `answer`. When llama-server reports decode timings for the full request, both modes include `meta.decode` with generated `tokens`, decode `time_s`, and overall `tokens_per_s`. Agent totals include its model calls and retries.

### Saved chats

```bash
python3 -m tensey conversation new
python3 -m tensey ask --chat --conversation current "Tôi dùng Niri trên Arch."
python3 -m tensey ask --chat --conversation current --stream jsonl "Vậy chỉnh phím tắt ở đâu?"
python3 -m tensey conversation show
python3 -m tensey conversation list
python3 -m tensey conversation use CONVERSATION_ID
python3 -m tensey conversation rename CONVERSATION_ID "Tên mới"
```

`current` selects the active chat and creates one on first use if necessary. Use `ask --chat --conversation CONVERSATION_ID` to write to a specific chat or `conversation show CONVERSATION_ID` to read it. `conversation delete CONVERSATION_ID` removes that conversation and its turns. HakuSpace Chat uses the current selection, and **New chat** creates a fresh selection while keeping previous chats available via the CLI.

For a new unnamed conversation, the first completion generates a short title on its first line and then the reply. In JSONL mode, Tensey saves the title and emits `conversation_title` before the first `answer_delta`. Later replies keep the saved title. Use `conversation rename` to set a different title.

Tensey stores completed turns locally in `$XDG_STATE_HOME/tensey/conversations.sqlite3` (`~/.local/state/tensey/conversations.sqlite3` by default). Each saved reply includes `conversation_id` and `conversation_revision` in its result. Tensey includes recent complete turns that fit the model's context budget and keeps older turns in the transcript. If two requests race for the same revision, the first commit wins. The other returns `CONVERSATION_CONFLICT` in JSONL and can be retried against the updated history. Chat requests without `--conversation` run independently.

## Benchmark (3 Models × 3 Levels × 3 Prompts)

Measured on CPU-only `llama-server` with:
- **Hardware:** 12th Gen Intel Core i5-1235U (10 physical cores / 12 threads), 15.6 GiB RAM, Arch Linux (`x86_pkg_temp` thermal guard at `82.0°C`).
- **Methodology:** `llama-server` warmed up per `(model, level)` before timing; brief cooldown (`<= 70°C`) between heavy tiers to prevent back-to-back thermal guard trips.
- **Prompts (short → long):**
  - **B1 (Short):** `"what is rsync command"` (`man_lookup`)
  - **B2 (Medium):** `"Check my CPU temperature and available RAM, and tell me if it is safe to run a local LLM right now."` (`hardware_status`)
  - **B3 (Long):** ``"Is running `rm -rf ./build` safe? Explain its risk, suggest a safer alternative, and compare it with `find ./build -type f`."`` (`evaluate_command_risk` + comparison)

| Profile | B1 Short | B2 Medium | B3 Long | Total (3 prompts) | Peak Temp | B3 Risk / `gio trash` / `find` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1.5b/low`** | `14.22s` (2st, 129c) | `7.76s` (2st, 173c) | `9.58s` (2st, 395c) | **`31.56s`** | `66.0°C` | `high` · `gio trash` · skipped `find` |
| **`1.5b/medium`** | `12.94s` (2st, 222c) | `7.40s` (2st, 202c) | `9.68s` (3st, 452c) | **`30.02s`** | `67.0°C` | `high` · `gio trash` · covered `find` |
| **`1.5b/high`** | `16.62s` (3st, 463c) | `6.52s` (2st, 178c) | `11.82s` (3st, 412c) | `34.96s` | `74.0°C` | `high` · `gio trash` · skipped `find` |
| **`3b/low`** | `35.33s` (3st, 275c) | `15.93s` (2st, 196c) | `24.36s` (3st, 409c) | `75.62s` | `75.0°C` | called both risk checks · `gio trash` · covered `find` |
| **`3b/medium`** | `22.07s` (2st, 276c) | `11.79s` (2st, 187c) | `13.56s` (2st, 453c) | **`47.42s`** | `76.0°C` | `high` · `gio trash` · covered `find` |
| **`3b/high`** | `24.29s` (2st, 436c) | `12.77s` (2st, 127c) | `15.09s` (2st, 579c) | **`52.15s`** | `74.0°C` | `high` · `gio trash` · covered `find` |
| **`7b/low`** | `47.13s` (2st, 393c) | `28.15s` (2st, 289c) | `70.83s` (3st, 472c) | `146.11s` | `76.0°C` | `high` · `gio trash` · skipped `find` |
| **`7b/medium`** | `52.53s` (2st, 564c) | `31.38s` (2st, 315c) | `51.34s` (2st, 655c) | `135.25s` | `75.0°C` | `high` · `gio trash` · covered `find` |
| **`7b/high`** | `62.40s` (2st, 798c) | `26.42s` (2st, 289c) | `66.10s` (3st, 568c) | `154.92s` | `80.0°C` | `high` · `gio trash` · covered `find` |

### Benchmark Takeaways

- **Fastest reliable tier (`1.5b/medium` — `30.0s` total, `67°C` peak):** Best for quick single-command lookups, hardware checks, and simple risk checks. Avoid `1.5b` for multi-command comparisons (tends to drop secondary items or hallucinate unfamiliar binary names).
- **Best daily default (`3b/medium` — `47.4s` total, or `3b/high` — `52.2s` total):** Consistently faster than `3b/low` because 8–10 threads + larger context avoid extra retry steps, while covering all parts of B1–B3 cleanly.
- **Highest detail (`7b/medium` — `135.3s`, `7b/high` — `154.9s`):** Produces the most thorough explanations and handles 3+ command comparisons reliably, at ~3× the latency of `3b` and ~`7.6 GB` RSS. Under sustained back-to-back runs without cooldown on a laptop CPU, `7b` can reach `80–83°C` and trigger the `82°C` thermal guard as intended.

## Evaluation & Tests

```bash
# Run full unit test suite (56 tests, no LLM required)
python3 -m unittest discover -s tests -v

# Deterministic offline eval (command risk rules, routing, READ_ONLY safety boundary)
python3 -m evals.run_eval --offline

# Live model comparison on local llama-server
python3 -m evals.run_eval --models 1.5b 3b --level medium
```

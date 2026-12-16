# Tensey

Tensey is a local Linux CLI with two modes. **Agent** can inspect your machine, scan files and answer questions about HakuSpace. **Chat** is a tool-free conversation with a local model. Both support English and Vietnamese.

## Quick start

Run from the checkout with Python 3.12 or newer. Tensey has no third-party Python runtime dependencies. These commands work without a model.

```sh
python3 -m tensey status
python3 -m tensey scan . --min-dup-size 4096 --max-files 10000
```

For local inference, install a compatible [llama.cpp server](https://github.com/ggml-org/llama.cpp/releases/tag/b12005). Managed inference uses a systemd user manager with cgroup v2 memory and swap controls. Replace the example path with your executable. The setup command downloads and verifies the Fast model and saves the selected defaults.

```sh
python3 -m tensey --model fast --level low setup --server-bin /absolute/path/to/llama-server --download fast
python3 -m tensey doctor
python3 -m tensey ask 'Check CPU temperature and available RAM.'
python3 -m tensey ask --chat 'Giải thích ngắn gọn cách Linux quản lý bộ nhớ.'
```

For the shorter `tensey` command, install the checkout with `python3 -m pip install .` in an active virtual environment.

## Agent harness

`ask` starts in **read-only** mode. The [Agent](tensey/agent.py) routes the request, checks which tools are available and validates arguments before execution. It can answer supported requests directly from tool results. When it needs inference, the model works within a step limit and a context budget. Generated explanations can contain mistakes.

| Task | Example |
|---|---|
| Inspect the system | `tensey ask 'Which Linux distribution am I running?'` |
| Look up a command | `tensey ask 'Lệnh rsync dùng để làm gì?'` |
| Check command risk | `tensey explain 'chmod -R 777 /var'` |
| Find large files and duplicates | `tensey scan ~/Downloads --top 10` |

Use `ask --stream jsonl` for JSONL v1 events and a final result with tool records. `--agent-deadline 30` sets a cooperative 30-second budget. A partial scan identifies unfinished work. Check the terminal event before assuming a task completed.

Mutating tools are hidden by default. `ask --allow-confirm` permits the separate file workflow to propose moving files to XDG Trash through `gio trash`. Review the normalized paths before confirming. This flag grants no HakuSpace Settings write access.

## Personalization and chat

Set `TENSEY_PERSONA=auto`, `on` or `off` in your user configuration. In automatic mode Chat uses its own persona. Agent keeps tool selection neutral on smaller profiles and can include persona guidance in model-generated replies. Deterministic reports still follow their evidence format.

For a custom voice, edit [Agent style](tensey/context/persona.md), [Chat style](tensey/context/chat_persona.md) or [optional trends](tensey/context/trends.md) in the source checkout. Blank lines and lines starting with `#` are ignored. Run from source to try edits immediately, or reinstall to refresh an installed copy. Keep private information out of these packaged files.

```sh
tensey ask --chat --conversation current 'Tôi dùng Niri trên Arch.'
tensey ask --chat --conversation current --stream jsonl 'Vậy chỉnh phím tắt ở đâu?'
tensey conversation list
tensey conversation show
```

Without `--conversation`, chats are independent. `current` selects or creates a local conversation. Tensey saves completed turns in `$XDG_STATE_HOME/tensey/conversations.sqlite3` (usually under `~/.local/state`) and sends the most recent turns that fit the model's context.

## Optional HakuSpace integration

Agent uses the HakuSpace manifest in `$HAKU_BIN_DIR` (default `~/.local/bin`). To select another installation, set `TENSEY_HAKUSPACE_BIN`. To use a source checkout, set `TENSEY_HAKUSPACE_SOURCE` instead. Use one absolute path. Without a manifest, [packaged topics](tensey/context/hakuspace.md) remain available.

```sh
tensey ask 'What is the role of wallpaper_set.sh?'
tensey ask 'How do I get a full screen capture on HakuSpace?'
tensey ask 'Trên Hikai, ngưỡng nhiệt độ của trợ lý là bao nhiêu vậy?'
tensey ask --stream jsonl 'What is the current value of shell.sound.volume?'
```

The [V7 read-only release candidate](docs/integration/v7/release-candidate.md) covers deterministic lookups against a paired catalog of 134 scripts and 84 settings from six providers. Available settings depend on your build. Use an exact setting ID to resolve ambiguity. Preferences and defaults are distinct from live state. For instance, a stored Night Light temperature cannot establish whether the filter is active.

The [latest qualification](docs/integration/v7/p6-r3-report.md) answered all 48 prompts without inference. 45 passed every check. All ten write requests were blocked without tool calls. Settings Assist remains experimental, off by default and outside this candidate.

## Configuration and checks

Tensey reads `~/.config/tensey/.env` or `$XDG_CONFIG_HOME/tensey/.env`. CLI flags and process environment variables override the file. See [.env.example](.env.example) for paths, budgets and optional GPU settings.

- Choose `--model fast|balanced|power` and `--level low|medium|high` before the command. The built-in default is `balanced/medium`. The [model registry](tensey/models.py) lists checkpoints, licenses and profile limits.
- CPU inference is the default. Admission reserves 3,072 MiB for the desktop in addition to the model budget. The default thermal limit is 82 °C. Use `tensey server status` and `tensey server stop` to manage the local server.
- From the source checkout, run `python3 -m evals.run_eval --offline` for routing and safety checks. See [paired verification](docs/integration/v7/p6-r3-report.md#verification-and-reproduction) for the HakuSpace suite.

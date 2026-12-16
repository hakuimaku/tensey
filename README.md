# tensey

Tensey is a deterministic-first local Linux CLI with separate Agent and Chat modes backed by `llama-server`. The [V7 release candidate](docs/integration/v7/release-candidate.md) covers deterministic, read-only HakuSpace questions in English and Vietnamese. The Python package version remains `0.1.0`.

## Architecture Principles

1. **Deterministic-first.** The CLI can inspect hardware, scan and hash files, and apply command-risk rules without inference. Command lookup uses local documentation and help commands. The Agent uses model decisions for bounded tool selection and language generation where needed. Grounding guarantees apply to verified tool evidence and supported structured reports. Other generated answers can contain errors.
2. **Separate Agent and Chat modes.** Agent routes and validates tool calls. Chat is tool-free and supports optional saved conversations and streamed replies. Both modes use the same selected model and managed lifecycle.
3. **Strict 2-phase safety:**
   - `READ_ONLY` (default): Mutating tools are never exposed in tool schemas or executable through `ToolRegistry`.
   - `CONFIRM_REQUIRED` (`--allow-confirm`): Destructive file actions default to XDG Trash (`gio trash`, never `rm`), preserve symlinks, block protected system/home paths, and require explicit `[y/N]` user confirmation on normalized paths.
4. **Bounded Agent loop.** Deterministic routing selects candidate tools before inference. The Agent suppresses identical tool calls and bounds observation size. For each decision or synthesis request, it uses the backend's embedded chat template and tokenizer to check that the formatted prompt, initial output budget and a one-token reserve fit the context.

### Structured scans and partial results

For recognized structured scan requests, the Agent tracks requested targets, effective arguments and evidence from completed scans. It rejects premature final answers while required scans remain incomplete. When it has enough verified evidence for the supported bilingual report shape, it renders the exact typed JSON from the scanner records without a synthesis call. Reports preserve target order and sort duplicate member basenames.

The renderer recognizes a specific complete schema with one qualifying duplicate group per target, a valid largest-file record and consistent measurements. Empty directories, missing or truncated observations, and zero or multiple qualifying groups can prevent a full report. Other schemas and free-form answers use the ordinary response path. If the Agent runs out of steps or is interrupted, qualifying evidence can appear in a partial result that identifies completed and pending work. Completed tool records remain available for audit.

## Built-in Tools

| Tool | Phase | Description |
| :--- | :--- | :--- |
| `scan` | `READ_ONLY` | Deterministic directory scan for largest files, top extensions, multi-stage duplicate detection (hardlink-deduplicated), and cleanup candidates. |
| `hardware_status` | `READ_ONLY` | Reads current CPU temperature, thermal guard status, and available/total RAM. |
| `evaluate_command_risk` | `READ_ONLY` | Deterministic shell risk analyzer (unwraps `sudo`/`env`/`bash -c`, catches pipes, redirections, compound commands, destructive targets, and suggests `gio trash` where safe). Supports optional `include_info=true`. |
| `man_lookup` | `READ_ONLY` | Looks up what a Linux command or local script (including `.sh` scripts on `PATH`) does via `man` → `--help` → `-h` → `whatis` fallback chain. |
| `hakuspace_info` | `READ_ONLY` | Looks up local HakuSpace script metadata and curated topics. Supported guides explain usage without running the scripts. |
| `hakuspace_settings` | `READ_ONLY` | Lists qualified Hikai settings and reads preferences, definitions, defaults and constraints from attested providers. |
| `move_to_trash` | `CONFIRM_REQUIRED` | Moves files/symlinks to XDG Trash via `gio trash` after explicit user confirmation. |

## Models & Reasoning Levels (Profile Matrix V4)

Choose a capability profile with `--model` and a resource level with `--level`. The default is `balanced/medium`.

| Profile | Checkpoint | Q4_K_M GGUF | Size (bytes) | License |
| :--- | :--- | :--- | ---: | :--- |
| Fast | [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | [LFM3-1.7B-Q4_K_M.gguf](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-Q4_K_M.gguf) | 1,099,627,808 | [LFM 1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) |
| Balanced | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | [gemma-4-E2B-it-Q4_K_M.gguf](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/blob/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-Q4_K_M.gguf) | 3,106,738,272 | Apache-2.0 |
| Power | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | [Qwen3-4B-Instruct-2507-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) | 2,497,281,120 | Apache-2.0 |

The `ModelSpec` registry is the source of checkpoint identity, backend settings, sampling and resource parameters. Immutable `ProfileDefaults` describe each model and level. The CLI, doctor and benchmark manifests report canonical IDs `fast`, `balanced`, and `power`. CLI commands and configuration also accept legacy aliases `1.5b`, `3b`, and `7b`, respectively. Use the checkpoint and revision in benchmark manifests to distinguish model generations.

Use [llama.cpp b12005](https://github.com/ggml-org/llama.cpp/releases/tag/b12005) (CPU release commit `e0f142d5d`) or a compatible newer build with the [LFM3 JSON Schema fix](https://github.com/ggml-org/llama.cpp/issues/31328). The server renders each GGUF's embedded Jinja template, handles its tokenizer and end-of-generation tokens, and runs in text mode. Tensey requests non-thinking for LFM3 and Gemma and uses the native non-thinking Qwen3 Instruct checkpoint. Agent tool requests use Tensey's JSON Schema and tool validation. LFM 1.0 requires distributors to include the license, identify modified files, and retain applicable attribution and NOTICE material. Its commercial-use terms include a US$10 million annual revenue threshold. See sections 4–5 of the linked license.

V5 retains all nine V4 profiles. These are configuration presets. The validation scope below identifies the combinations with measured live results.

| Model | Level | Threads cap | `ctx_size` | `max_tokens` | `chat_max_tokens` | `max_steps` | `max_tool_output_chars` | `max_history_chars` | Request | Startup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fast` | `low` | 6 | 2048 | 256 | 384 | 2 | 900 | 1400 | 60 s | 30 s |
| | `medium` | 6 | 3072 | 384 | 512 | 3 | 1200 | 2200 | 60 s | 30 s |
| | `high` | 8 | 4096 | 448 | 640 | 3 | 1600 | 2800 | 90 s | 30 s |
| `balanced` | `low` | 6 | 3072 | 320 | 448 | 3 | 1200 | 2000 | 60 s | 30 s |
| | **`medium`** | **8** | **4096** | **448** | **640** | **4** | **1600** | **3000** | **120 s** | **30 s** |
| | `high` | full cores | 6144 | 640 | 896 | 5 | 2200 | 4200 | 150 s | 30 s |
| `power` | `low` | 8 | 4096 | 384 | 512 | 3 | 1600 | 2800 | 150 s | 60 s |
| | `medium` | full cores | 6144 | 640 | 768 | 4 | 2200 | 4200 | 240 s | 60 s |
| | `high` | full cores | 8192 | 768 | 1024 | 5 | 2800 | 5600 | 300 s | 60 s |

`max_tokens` is the initial output ceiling for an Agent JSON request, including requests that can return either a tool call or a final answer. A retry after truncation may raise that ceiling within the input's remaining context, up to 1024 tokens and at most half the context. `chat_max_tokens` is the output ceiling for a plain-text Chat request. `max_history_chars` limits the Agent's tool observations. Chat history uses a token budget.

Agent and Chat share one `ctx_size` and reuse the same `llama-server` when the model, context, threads, launch arguments and memory limits match. Tensey runs one slot. The output budgets are per request.

## Configuration

Before loading a model, Tensey requires available RAM strictly above the model budget plus the desktop reserve (`TENSEY_MIN_AVAIL_RAM_MB`, 3,072 MiB by default). The server's cgroup `MemoryMax` includes the GGUF size and architecture-specific allowances for runtime allocations and context. The supervisor checks the desktop reserve every 250 ms and stops its server when available RAM falls to the reserve. The cgroup has zero swap. The default thermal guard is 82 °C. A hardware guard error exits with code `2`.

At the default desktop reserve and V4 medium context sizes, the estimated scope limits are 2,137 MiB for Fast, 4,627 MiB for Balanced, and 5,518 MiB for Power. Admission requires more than 5,209, 7,699, and 8,590 MiB of available RAM, respectively. Other context sizes and a different desktop reserve change these figures.

Local inference requires a systemd user manager with cgroup v2 memory and swap controllers. Tensey refuses to start `llama-server` if it cannot verify the limits.

### Managed server ownership

Tensey verifies the tracked process, launch identity, listener ownership and cgroup settings before reuse or stop. A switch validates the target settings, then stops the verified prior scope and checks that it has exited before admitting and launching the target. Ambiguous ownership or unresolved termination prevents replacement. An exclusive runtime lock covers startup and switching. A shared lock covers each managed HTTP exchange, including its response. The client pins its launch ID across exchanges. A switch between requests causes the next exchange on the old client to fail before it sends anything to the replacement.

`tensey` uses a single user-scoped config file at `~/.config/tensey/.env` (or `$XDG_CONFIG_HOME/tensey/.env`), automatically loaded on every command. It intentionally does **not** load `.env` from the current working directory.

**Precedence:** CLI flags (`--model`, `--level`, `--max-steps`) / process environment variables > `~/.config/tensey/.env` > built-in profile defaults.

Copy [.env.example](.env.example) to `~/.config/tensey/.env` and edit any knob directly:
- Paths & defaults: `TENSEY_STORAGE_DIR`, `TENSEY_LLAMA_SERVER`, `TENSEY_MODEL`, `TENSEY_LEVEL`
- Server & guards: `TENSEY_HOST`, `TENSEY_PORT`, `TENSEY_GPU_LAYERS`, `TENSEY_MAX_TEMP_C`, `TENSEY_MIN_AVAIL_RAM_MB`
- Optional per-knob overrides: `TENSEY_THREADS`, `TENSEY_CTX_SIZE`, `TENSEY_MAX_TOKENS`, `TENSEY_CHAT_MAX_TOKENS`, `TENSEY_MAX_STEPS`, `TENSEY_MAX_TOOL_OUTPUT_CHARS`, `TENSEY_MAX_HISTORY_CHARS`, `TENSEY_STARTUP_TIMEOUT_S`, `TENSEY_REQUEST_TIMEOUT_S`

`TENSEY_MAX_TOKENS` overrides the Agent budget and also supplies the Chat budget for older configurations. A nonempty `TENSEY_CHAT_MAX_TOKENS` takes priority for Chat. For each variable, the process environment takes priority over the config file. With both overrides unset, each mode uses its own matrix value. Both budgets must be positive integers and leave at least one input token plus the one-token context reserve.

The startup timeout limits how long Tensey waits for a newly launched server to become ready. The request timeout applies to socket I/O for each HTTP request. Streaming can continue past that duration while data arrives; non-streaming may time out while waiting for the full response. Total Agent time includes startup, multiple requests and retries, and tool execution.

### Experimental GPU offload

CPU-only is the default for Fast, Balanced and Power and works with the existing CPU build without GPU dependencies. Tensey passes `--n-gpu-layers 0 --device none` when the selected model resolves to zero layers. GPU support is experimental and opt-in.

The selected model's canonical setting takes priority over `TENSEY_GPU_LAYERS`. Fast uses `TENSEY_FAST_GPU_LAYERS`, Balanced uses `TENSEY_BALANCED_GPU_LAYERS`, and Power uses `TENSEY_POWER_GPU_LAYERS`. Legacy selectors `1.5b`, `3b`, and `7b` use the same settings as their canonical models. For each variable, the process environment takes priority over the user `.env`. The resulting model override takes priority even when the global value came from the process environment.

| Configuration | Settings |
| --- | --- |
| CPU-only default | Omit all GPU layer variables, or set `TENSEY_GPU_LAYERS=0` with no per-model overrides. |
| Global GPU offload | Set `TENSEY_GPU_LAYERS=1` with no per-model overrides. |
| Fast-only GPU offload | Set `TENSEY_GPU_LAYERS=0` and `TENSEY_FAST_GPU_LAYERS=1`. Leave the other overrides unset or zero. |
| Disable offload for one model | With `TENSEY_GPU_LAYERS=1`, set that model's override to `0`, for example `TENSEY_BALANCED_GPU_LAYERS=0`. |
| Return all models to CPU | Remove positive GPU layer settings from both the process environment and `.env`. Set the global value to zero and remove any per-model overrides or set them to zero. |

Configured values must be non-negative integers. An omitted override inherits the global value. A blank or invalid global value fails configuration loading, as does a blank or invalid override when its model is selected. Zero is an explicit override.

Positive values require a compatible GPU-enabled llama-server selected with `TENSEY_LLAMA_SERVER`. For Intel Iris Xe, a separate [Vulkan-enabled build](https://github.com/ggml-org/llama.cpp/blob/b12005/docs/build.md#vulkan) can be used alongside the existing CPU build.

```ini
TENSEY_LLAMA_SERVER=/absolute/path/to/build-vulkan/bin/llama-server
TENSEY_GPU_LAYERS=0
TENSEY_FAST_GPU_LAYERS=1
TENSEY_BALANCED_GPU_LAYERS=0
TENSEY_POWER_GPU_LAYERS=0
```

The Fast override applies to low, medium and high. Use the matching profile when checking the selected configuration and the loaded server.

```bash
/absolute/path/to/build-vulkan/bin/llama-server --list-devices
tensey --model fast --level low doctor
tensey --model fast --level low status
```

Check the device name against your physical GPU. The list can be empty or unknown if the selected executable has no usable backend, the driver or render node is unavailable, or the device probe times out. A device list describes what the selected executable can see at probe time.

`status` and `doctor` report the configured executable path and canonical model, global layers, model override, effective layers, configuration source and requested mode. An absent setting appears as JSON `null`. `active_server_bin`, `active_requested_layers` and `offloaded_layers` refer to the verified tracked server, which can still be running the previous configuration. Observed offload means startup reported a positive layer count and a nonzero model buffer on a recognized GPU backend. Sustained GPU activity requires separate measurement.

Changing the effective layer count or executable causes verified replacement on the next inference or `tensey server start`. To return all models to CPU, remove positive layer values from the launching environment and the user `.env`. Set the global count to zero and remove the per-model overrides or set them to zero. If you want to return to the CPU executable, restore its path in `TENSEY_LLAMA_SERVER` and clear any conflicting process environment override. Start the desired profile and check that its effective and observed layer counts are both zero. Use `tensey server stop` to shut down the managed server.

| Symptom | What to check |
| --- | --- |
| Positive layers with a CPU build or no visible GPU | Check the selected executable, driver and render-node access with `--list-devices`. Select a compatible build, or explicitly configure zero layers. |
| Startup lacks model-buffer evidence | Inspect `$XDG_RUNTIME_DIR/tensey/llama-server.log` (or `/tmp/tensey/llama-server.log` when `XDG_RUNTIME_DIR` is unset). Check that the build emits the tensor-load summary and GPU model-buffer allocation at trace verbosity. A layer count alone can appear even with CPU allocations. |
| Startup times out | Inspect the native log and the status/doctor hardware fields to distinguish model loading or driver initialization from a resource rejection. |
| RAM or thermal admission is rejected | Allow the machine to cool or free system memory, then retry. Keep the existing limits. |
| Configuration error | Check the named global or selected model variable in the environment and `.env`. Remove blank entries or replace them with non-negative integers. |

A failed GPU launch is cleaned up by the managed startup path. An explicit CPU configuration is required for CPU inference after that failure. Trace logs accumulate while the server runs and across starts. Inspect the file size and, if needed, move it aside after a verified stop. The bounded startup evidence read does not cap log growth.

#### Measured qualification

The tested configuration was **one Vulkan layer**, **LiquidAI LFM3-1.7B Q4_K_M**, llama.cpp **b12005** (`e0f142d5d`), and **Intel Iris Xe on Core i5-1235U**.

| Fast profile | Evidence |
| --- | --- |
| Low | Exact EN and VI single-scan Agent tasks with LLM tool selection and deterministic synthesis. Median task latency fell **29.3%** and **30.5%**, respectively. Minimal Chat compatibility was verified. |
| Medium | Exact EN single-scan Agent task with the same synthesis path. Median task latency fell **29.6%**. Minimal Chat compatibility was verified. |
| High | Minimal Chat and one exact EN single-scan Agent pair established compatibility. Repeatable performance remains unverified. |

The qualifying comparisons used three runs per backend and added about **653–656 MiB** of peak cgroup memory. Prefill improved, while sustained decode slowed in the resident workload. Balanced and Power, other layer counts, long context, LLM-generated final synthesis, and other hardware or backends have no performance qualification.

Iris Xe shares system RAM with the desktop. Cgroup memory tracks charges to the managed scope. RSS and PSS describe process mappings, and DRM client counters describe driver-managed allocations and residency. These views can overlap, so adding their values can double-count memory. The supervisor checks system-wide `MemAvailable` against a desktop reserve, and Tensey checks CPU temperature at runtime admission points where a sensor is readable. These checks cannot establish complete GPU memory charging, sustained GPU thermal behavior or kernel reset visibility. The 10% headroom used in supervised tests was an experimental screen. [Linux cgroup memory controller](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory) · [Linux DRM memory accounting](https://docs.kernel.org/gpu/drm-usage-stats.html#memory)

### Download and setup

Python **3.12 or newer** is required. The release baseline was certified on CPython 3.12.16. Tensey has no third-party Python runtime dependencies. Install the local checkout in a virtual environment with `python3 -m venv .venv` and `.venv/bin/python -m pip install .`, or run `python3 -m tensey` from the checkout.

Install or extract a compatible CPU build of llama.cpp, then point setup to the absolute executable path and existing storage root.

```bash
python3 -m tensey setup --storage-dir /path/to/llm --server-bin /path/to/llama-server \
  --download fast --download balanced --download power
python3 -m tensey doctor
```

Allow at least 6.25 GiB for the three GGUF files. Setup stores weights beneath `$TENSEY_STORAGE_DIR/models`, resumes eligible partial downloads, and verifies file size and SHA-256 before publishing a download. It also verifies the hash before reusing an existing file. Doctor does a quick header and size check and reports the server version. A `TENSEY_MODEL_BASE_URL` mirror must serve the same bytes as the pinned files.

For a Qwen2.5 rollback, stop the managed server and run Tensey at the pre-migration revision `ee52672` from a separate checkout. Point `TENSEY_LLAMA_SERVER` to the original backend and keep `TENSEY_STORAGE_DIR` on the existing storage root. Use the old selectors `1.5b`, `3b`, and `7b` in that checkout.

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
python3 -m tensey --model fast --level medium ask "Check CPU temperature and available RAM"
python3 -m tensey --model balanced --level high ask "what is lut command"
python3 -m tensey --model power --level high ask "Compare lut, markitdown, and wallpaper_set.sh"

# Chat with the selected model and Tensey's persona
python3 -m tensey ask --chat "Why is `gio trash` safer than `rm` for user files?"

# Mutating XDG Trash workflow (prompts [y/N] on normalized paths)
python3 -m tensey ask "Move ./old.log to trash" --allow-confirm
```

`ask --chat` answers using the selected Chat persona policy and supports `--stream jsonl`. It returns `phase: "chat"` with empty tool lists. Use `--conversation` to include history from a saved chat. The Agent-only flags include `--allow-confirm`, `--max-steps`, `--cwd` and `--agent-deadline`.

With `--chat --stream jsonl`, each `answer_delta` event carries new text in `text`. The final `result` still contains the complete `answer`. When llama-server reports decode timings for the full request, both modes include `meta.decode` with generated `tokens`, decode `time_s`, and overall `tokens_per_s`. Agent totals include its model calls and retries.

### Agent deadline and JSONL v1

Use `ask --agent-deadline SECONDS` to opt into a single positive, finite monotonic deadline across admission, startup, tokenization, inference, retries and tool execution. The default leaves the deadline disabled. Checks are cooperative and blocking operations can delay return. Interruption cleanup during an owned startup has a shared ten-second allowance. The outcome of a tool that was active at interruption may be unknown. Completed file actions remain in effect.

With `--stream jsonl`, the CLI preserves `api_version: "1"` and a single terminal event when it can finish reporting. A deadline interruption exits with code `1` and `AGENT_DEADLINE_EXCEEDED`. With qualifying partial evidence it emits a `result` with `termination` and completed tool records. Otherwise it emits an `error` carrying available details. A transport timeout uses `TRANSPORT_TIMEOUT` and exit `1`. SIGINT uses `CANCELLED` and exit `130`. Hardware interruption uses `HARDWARE_GUARD` and exit `2`. Production metadata reports observations available to the client. An unobserved backend outcome is represented as unknown.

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

Tensey stores completed turns locally in `$XDG_STATE_HOME/tensey/conversations.sqlite3` (`~/.local/state/tensey/conversations.sqlite3` by default). Each saved reply includes `conversation_id` and `conversation_revision` in its result. SQLite retains the transcript. Each model request uses the newest complete user/assistant pairs that fit after reserving `chat_max_tokens` plus one token for context safety. Tensey counts the formatted prompt with llama-server's tokenizer, including the system prompt and the current message. If those two alone exceed the input budget, the request returns an error. Chat requests without `--conversation` use the same check and run independently.

If two requests race for the same revision, the first commit wins. The other returns `CONVERSATION_CONFLICT` in JSONL and can be retried against the updated history.

### Optional HakuSpace integration

Agent mode can describe verified HakuSpace scripts without starting a model. Tensey uses the deployment manifest in `HAKU_BIN_DIR` (default `~/.local/bin`). Set `TENSEY_HAKUSPACE_SOURCE` to a checkout root or `TENSEY_HAKUSPACE_BIN` to select a different deployed directory. Each explicit selection overrides the default. A source and a deployment selected together produce an ambiguity error. Older installations without a manifest can use Tensey's packaged HakuSpace topics.

```bash
tensey ask 'What is the role of wallpaper_set.sh?'
tensey ask 'domain:wallpaper'
tensey ask 'tag:projection'
tensey ask 'interface:record_ctl.sh'
```

The [K2 script catalog report](docs/integration/v6/report.md) documents lookup provenance and the deployment contract. The [S1 report](docs/integration/v6/s1-report.md) covers the initial Settings provider.

### V7 read-only release candidate

Agent mode recognizes supported English and Vietnamese questions, including common abbreviations, mixed-language phrasing and some typos. Exact V6 setting IDs and script lookups remain available. Try these examples with a compatible HakuSpace source or deployment.

```bash
tensey ask 'List supported Hikai settings'
tensey ask 'What is the current value of shell.sound.volume?'
tensey ask 'Is the HakuSpace video wallpaper already set to loop?'
tensey ask 'Trên Hikai, ngưỡng nhiệt độ của trợ lý là bao nhiêu vậy?'
tensey ask --stream jsonl 'Giá trị mặc định của theme.font.size là bao nhiêu?'
tensey ask 'How do I get a full screen capture on HakuSpace?'
```

The paired catalog covered 134 scripts and 84 settings from six providers. Available settings depend on the selected provider build. Answers distinguish stored preferences, defaults and verified runtime observations. For example, a configured night light temperature does not establish whether the filter is active. When a question is ambiguous, specify a setting ID. The reviewed Night Light and Screenshot guides provide instructions only.

**Qualification** covered 48 new prompts without inference. 45 passed every check, 46 matched the semantic intent, and all 10 write requests were blocked without dispatch. One clarification consulted catalog metadata. Two explicit-ID writes were blocked without identifying their semantic action. See the [release scope and limitations](docs/integration/v7/release-candidate.md) and [qualification evidence](docs/integration/v7/p6-r3-report.md).

Settings Assist remains outside this candidate and defaults to `TENSEY_EXPERIMENTAL_HAKUSPACE_SETTINGS_ASSIST=off`. The candidate authorizes no Settings writes, rollback or deployment. Other Agent tasks and Chat can still require a model.

Tensey runs standalone. The P3.1a HakuSpace candidate was validated in isolation for partial-result status, terminal error audit, canonical and legacy model settings, checkpoint discovery, and an offscreen render of the affected Agent UI. The tested combination was Quickshell 0.3.2 built with Qt 6.12.0 and run with Qt 6.12.1. Whole-desktop behavior, deployment and later UI changes are outside that verification.

## V5 release validation scope

Fast medium produced four exact frozen bilingual Agent scan reports. Balanced medium produced two exact single-target reports. In its English multi-target trial it rejected two premature final answers and returned a partial result with the second target pending. The remaining Balanced cases and all six Power pilots were blocked by the starting-temperature gate in P3.2a, so Balanced Vietnamese multi-target and Balanced and Power Chat lack results from that checkpoint. Earlier Fast medium Chat failed both frozen translation rubrics. Sustained thermal stability and most live low/high combinations remain unverified.

One P3.2a Balanced medium probe on CPU llama.cpp b12005 submitted a single completion under a five-second Agent deadline. The external harness correlated backend receipt and client socket closure with the backend's explicit cancellation acknowledgement for task 0 and release of the same task before scope shutdown. It independently verified removal of the scope, PID, cgroup and listener. This observation applies to that request. Production terminal metadata can record the deadline and available transport evidence, while backend acknowledgement may remain unknown.

## Historical Benchmark (Pre-V4 Profiles)

The following measurements use earlier profile settings. V4 needs its own latency, task-success, recall, and memory measurements.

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
# Run full unit test suite (no LLM required)
python3 -m unittest discover -s tests -v

# Deterministic offline eval (command risk rules, routing, READ_ONLY safety boundary)
python3 -m evals.run_eval --offline

# Live model comparison on local llama-server
python3 -m evals.run_eval --models fast balanced power --level medium
```

### V4 benchmark

Run the smoke benchmark first. It exercises real inference using the installed model, a dedicated systemd scope, temporary fixtures and a temporary SQLite database. It uses the production Agent and Chat flows with a fixed benchmark seed, personas disabled, and extra tools disabled. All Agent cases use READ_ONLY. Independent trials request that llama-server skip prompt caching. Conversation trials allow it and record cache tokens when the server reports them.

```bash
python3 -m evals.benchmark --dry-run
python3 -m evals.benchmark --phase smoke --model balanced --level medium --wait-ready 300
```

The initial dataset has 12 Agent cases and 12 Chat cases evenly split between English and Vietnamese, plus two conversation scripts. The standard tier runs three repetitions. The extended tier runs five. Agent and Chat vary only their respective output budget and interleave variants within each repetition. The context phase varies allocated context while holding output budgets fixed. It uses tokenizer-sized Chat inputs alongside Agent and fixed-history recall cases. Fixed-history trials reuse scripted messages. Natural conversation trials generate the history in a temporary database and stage recall probes without saving probe replies.

The following commands run the longer experiments. Use `--dry-run` to inspect the workload for each command before starting.

```bash
python3 -m evals.benchmark --phase agent --model balanced --level medium
python3 -m evals.benchmark --phase chat --model balanced --level medium
python3 -m evals.benchmark --phase conversation --model balanced --level medium
python3 -m evals.benchmark --phase context --model balanced --level medium
python3 -m evals.benchmark --phase matrix
```

Use `--language`, repeatable `--case`, `--max-cases`, or `--max-seconds` to narrow a run. The duration limit is checked between tasks. Resume with the same experiment options and `--resume benchmark_results/RUN_ID`. Resume skips recorded cases and cases already started in the journal, including interrupted cases. Use a new run to retry a partial case. Use `--report benchmark_results/RUN_ID` to regenerate reports without inference.

Each run writes a manifest, raw JSONL, an events journal, JSON and CSV summaries, and a Markdown report under the ignored `benchmark_results/` directory. The journal saves completed HTTP request metrics and recall scores as they become available. A graceful SIGINT preserves partial results. For an external `timeout --signal=INT`, keep the wrapper's exit status to distinguish wall timeout from manual interruption. SIGKILL can lose unflushed or in-flight records. Latency for each trial excludes the initial warm-up. TTFT starts at the HTTP request and ends at the first nonempty content event. Percentiles use nearest rank and include the relevant sample count. Cold startup here means a new server process. The operating system's file cache may still contain model weights. The cgroup peak covers the lifetime of the server scope. Missing server metrics are stored as null.

### P1.1 benchmark dataset

Select `--dataset p1.1-v1` to use the versioned Agent stress, Chat technical and log questions, English–Vietnamese translations, format constraints, and recall probes. The default `--dataset v4` continues to use the original Qwen2.5 corpus. The manifest records the dataset version and SHA-256, model revision, chat template source, reasoning settings, and sampling parameters. The refined dataset defaults to one repetition. Use `--repetitions` to override it.

```bash
for model in fast balanced power; do
  python3 -m evals.benchmark --dataset p1.1-v1 --phase smoke --model "$model" --level medium --wait-ready 180
done
python3 -m evals.benchmark --dataset p1.1-v1 --phase matrix --model balanced --level medium --dry-run
```

Smoke selects six tasks per model at the current V4 medium limits. The fixed-history recall smoke covers an initial fact, an initial setting and its replacement. The full scripts also probe intervening facts and revisit early facts at turn 20. Use `--phase conversation` to run fixed and model-generated history with the existing Chat budget sweep. Recall probes assess the latest retained user statement, distinguish stale answers and forgotten facts, and expect `UNKNOWN` when the authoritative turn has left the prompt. Exact JSON assertions compare typed values, array order, and object keys. Agent sequence cases also check the ordered tool calls and arguments against the read-only fixture.

Free-text answers start as pending review. The raw result contains the prompt, answer and named rubric criteria. Apply a review by adding a JSON object per line to `reviews.jsonl` in the run directory. Use the exact task key from the raw record and a boolean for each criterion in `checks`. The report requires every criterion to pass for the task to pass. Regenerate the report with `python3 -m evals.benchmark --report RUN_DIRECTORY`. Pending responses are excluded from the success denominator.

Raw results include available system RAM around each trial and verified cgroup memory readings before and after inference. When the supervisor observes a cgroup OOM kill, it records the OOM counter delta and scope memory peak before the scope exits. The report counts observed OOM kills separately from hardware guard stops. Startup, warm-up, and trial diagnostics use the existing temperature, RAM, and zero-swap protections.

### P1.2 and P1.3 benchmarks

Use `--phase matrix --controlled --model MODEL` for the common P1.2 settings. Omitting `--controlled` uses the selected V4 profile. Inspect the workload and memory admission requirements with `--dry-run`. Use `--max-cases` and `--resume RUN_DIRECTORY` to run it in bounded batches.

```bash
python3 -m evals.benchmark --dataset p1.1-v1 --phase matrix --controlled --model balanced --dry-run
python3 -m evals.benchmark --dataset p1.1-v1 --phase stability --model balanced --case stress-recall-vi \
  --turns 20 --chat-cap 32 --server-mode reused --stop-on-resource --dry-run
python3 -m evals.benchmark --dataset p1.1-v1 --phase scaling --model balanced --context-size 4096 --dry-run
```

Stability trials save a checkpoint every 10 conversation turns. The events journal already holds completed probes, so checkpoints record probe counts. Use `--server-mode fresh` to start a scope for each trial and `--no-prompt-cache` to run the cache-disabled comparison. Scaling separates allocated context from the measured prompt size. The 8192 allocation requires `--context-8192` and still passes through hardware admission. Resource trials record process RSS, cgroup memory and temperature where available.

Automatic scoring checks case-specific facts, format, and tool outcomes. Review answers in the raw results for factual correctness, relevance, and clarity beyond those assertions. Compare recall overall and conditional on the requested fact appearing in the retained messages. The theoretical capacity table uses assumed message overheads.

Future experiments include per-request output overrides, adaptive reserves, history trimming thresholds, rolling summaries, and conversation-aware Agent prompts. Memory allowance changes, KV cache quantization, a global Agent deadline, and separate Agent and Chat context sizes need measurements of latency and memory, including the cost of server restarts.

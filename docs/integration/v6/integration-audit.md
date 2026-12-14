# Tensey V6-P0 cross-repository integration audit

Audited 2026-12-14 against HakuSpace `0cf0ddc22ffb6fcba2eb2ed2dbe158cdd5f1d55f` and Tensey `d3b2767b00bf9270d7690fc66d3c9c05325d028d`. The installed Tensey checkout pointed to the same Tensey revision and was inspected independently. Both source worktrees were clean at the start.

The [core inventory](core-inventory.json) records purpose, role, interfaces, principal dependencies, side effects and source references for each script. It comes from static source inspection and caller searches. Its line numbers refer to the audited revision. References include calls and imports as well as mentions that warrant follow-up. The [settings inventory](settings-inventory.json) records each catalog ID, its backend and source validation, and the observed application path. Runtime verification is in the [baseline results](baseline-results.md).

## HakuSpace core and deployment

| Source scope | Shell | Python | Total |
|---|---:|---:|---:|
| Classic | 17 | 5 | 22 |
| Facade | 24 | 0 | 24 |
| Hikai | 3 | 17 | 20 |
| Library directory | 8 | 4 | 12 |
| Shared | 41 | 12 | 53 |
| **Total** | **93** | **38** | **131** |

By primary role there are 34 commands, 17 adapters, 62 controllers, 8 services and 10 libraries. Path and role express different facts. For example, `facade/hm_theme.sh` is a Rofi script-mode adapter, `lib/haku_pick.sh` runs a picker from stdin, and `lib/reload_config.sh` reloads the active compositor. `classic/wlr_toplevel.py` is an importable Wayland client with a secondary CLI that can activate or close windows. `shared/get_accent_color.py` has no shebang and is invoked through Python. Those distinctions matter because the deployment catalog treats all 131 as executable files.

`scripts/registry.sh::registry_core_files` selects tracked, present shell and Python files in a Git checkout. Its archive branch enumerates regular files by extension and prunes the known cache directories. `registry_get_core_scripts` maps each source to a single basename under `DEST_BIN`. `scripts/variables.sh`, the Bash and Python state helpers, and Quickshell `services/Env.qml` use `HAKU_BIN_DIR` or `~/.local/bin`. Many QML consumers pass the resulting absolute path to a process. Startup and machine configuration keep using stable basenames.

`scripts/core.sh::deploy_core` rejects basename collisions before file replacement. It supports deep symlink deployment and content-preserving copy deployment, including an unchanged-copy comparison. `scripts/link.sh` and `scripts/legacy_copy.sh` delegate core installation to it. An arbitrary bin directory contains mixed executables. A basename, executable bit or valid header alone provides no provenance. The checkout fixture and both deployed modes contain 131 unique basenames.

The current facade can open a UI, dispatch a query or run a side-effecting operation under the same name. Examples include `exit.sh --process-report` versus `--execute`, `record.sh --status` versus `--start`, and `display_share.sh --status` versus `--apply`. Libraries can have side effects on first use, for example `haku_theme.sh` initializes theme/state directories when sourced. Some internal controller queries also touch runtime paths. The inventory describes effects without promising that a command is safe or purely read-only.

K1 adds three header comments per eligible source, with the existing shebangs and Python docstrings preserved. Documented parsing reads up to 1,024 bytes and has a 768-byte preamble ceiling. Doctor consumes the existing deployment catalog and compares validated source and deployed metadata. It checks valid role values and role/scope combinations. The source audit establishes that the declared role describes what each script actually does. The release-time inventory and header ID connect to an audited source record. They confer no execution authority.

## Hikai Settings

| Page | Catalog IDs | Principal owner |
|---|---:|---|
| Look | 12 | Shell JSON, general settings, theme controller |
| Shell | 41 | Shell JSON and runtime state |
| Agent | 14 | Agent configuration and shell trigger preference |
| Wallpaper | 14 | Wallpaper JSON and general settings |
| Power & Session | 16 | Shell Idle JSON, Keep Awake state, general settings |
| Capture | 3 | General settings and a recorder availability probe |
| Advanced | 2 | General settings and the separate config editor |
| About | 0 | `InfoStore` and a diagnostic read controller |
| **Total** | **102** | |

`SettingsPanel.qml` loads the active pages. `config/SettingsCatalog.js` describes labels, UI controls, categories, availability and dependencies. `services/SettingsCoordinator.qml` validates UI drafts, queues provider patches, routes runtime requests and reconciles saved values. Its dependency rules are presentation checks. The machine interface will need provider-side checks for dependencies and prerequisites it elects to enforce.

| Provider | IDs | Read/write path |
|---|---:|---|
| General | 17 | `SettingsStore` → `setting_ctl.py` → literal assignments in `~/hakucfg/setting.sh` |
| Typography | 2 | `SettingsStore` → `theme_ctl.sh` → managed theme state and render/apply |
| Shell | 51 | `ShellSettingsStore` → `hikai_settings_ctl.py` → schema v16 `hikai-shell.json` |
| Wallpaper | 11 | `WallpaperSettingsStore` → `hikai_wallpaper_settings_ctl.py` → schema v1 `hikai-wallpaper.json` |
| Agent | 13 | `AgentSettingsStore` → `hikai_agent_ctl.py` → typed subset of Tensey's `.env` plus a separate checkout action |
| Runtime | 8 | `AppState` and `ShellSettingsStore` reads, controller argument arrays for writes |

The inventory also records the ten distributed `hakucfg` templates, generated preference files, backend-only fields, one retired wallpaper filter value and the non-setting actions for config editing, cache management, checkout management, restart and diagnostics.

### Verified gaps and elevated operations

- **HIGH for future mutation.** `setting_ctl.py::run` validates and atomically replaces `setting.sh`, but its read–modify–write sequence has no lock or expected revision. Concurrent writers can lose each other's changes. Its controller accepts any positive integer for most numeric keys while the UI imposes tighter bounds or steps. Runtime consumers may source the full shell file. A setting-specific API must delegate only a curated subset, coordinate writes with the owner, and preserve existing customized assignments. `src/core/shared/setting_ctl.py`.
- **HIGH for future mutation.** Shell layout spans `chrome.statusEdge`, a Taskbar flag and a recovery journal. Dynamic Cava may also update its position. Changing Dock icon size updates the pin document before publishing shell JSON. Theme writes can update canonical state before rendering and reloading. These paths need operation-specific verification, including partial effect reporting. `src/core/hikai/hikai_chrome_state_ctl.py`, `src/core/shared/taskbar_ctl.sh`, `src/core/hikai/hikai_settings_ctl.py`, `src/core/shared/theme_ctl.sh`.
- **HIGH for future mutation.** The current UI can point recording or inference at a different executable, change recorder or awww arguments, lower hardware guard thresholds, move or update the Agent checkout, or write executable configuration text via the config editor. Keep these outside the initial Settings Engine. Treat idle timing, lock/suspend policy, alternate output locations, GPU configuration and desktop-wide restarts as elevated operations. `src/core/shared/record_ctl.sh`, `src/core/shared/wallpaper_set.sh`, `src/core/hikai/hikai_agent_ctl.py`, `src/core/hikai/hakucfg_editor_ctl.py`.
- **MEDIUM.** `cava_manager.sh` can fall back to toggling when a color or position argument is invalid or omitted. Several Hikai-only operations return successfully outside Hikai without applying a change. Typed explicit arguments and independent read-back are necessary before exposing these as settings. `src/core/shared/cava_manager.sh`.
- **MEDIUM.** `wallpaper.browser.showMetadata` has a catalog row and persists as a boolean. No consumer of that key was found. Setting `motionPreview` to true is explicitly rejected. `all` is a legacy read-time filter value normalized to `static`. `centerPromptInterval` and `centerPromptDuration` have validation and consumers but no catalog rows. The catalog's center-prompt reset list differs from the shell controller's default. `SettingsCatalog.js`, `hikai_settings_ctl.py`, `hikai_wallpaper_settings_ctl.py`, `CenterState.qml`.
- **MEDIUM.** The raw config editor checks file scope, ownership, UTF-8, size and revision. Niri has standalone validation when the installed version supports it. Save & Reload or restore is limited to the active supported compositor, with backup and guarded reload. Editor boundaries and syntax checks do not make scripts or free-form configuration suitable for agent mutations. `src/core/hikai/hakucfg_editor_ctl.py`.
- **UNVERIFIED.** Neither catalog exposure nor a successful disk response establishes live application on Hyprland, Niri and MangoWM. Provider capabilities and observed session conditions need checkable evidence. The Hikai catalog lists those three compositors. Classic Labwc adapters do not establish Hikai support.

## Current Tensey architecture and integration

| Layer | Verified behavior | Future seam |
|---|---|---|
| Routing and Agent | `agent.py::route_tools` chooses up to two candidates before inference. `_plan_deterministic_prefetch` handles selected exact, single-tool routes. The bounded loop validates arguments, suppresses duplicate calls, and collects tool evidence. | Extend the existing `hakuspace_info` path with explicit HakuSpace intent and exact basename lookup first. Test interaction with `man_lookup` and multi-target routing. |
| Native tools and risk policy | `safety.py::ToolRegistry` hides and rejects mutating tools in `READ_ONLY`. The existing opt-in trash operation has explicit confirmation. `rules.py` provides deterministic shell-risk analysis. Generic `man_lookup` can invoke local help. | Classify discovery as read-only. Treat settings mutation as a separate typed capability with independent confirmation and verification. Keep discovery out of the generic help execution path. |
| Context and execution | Profile settings bound tool observations, accumulated history, and loop steps. Persona/trends are separately limited. `llm_client.py` fits formatted prompts using the backend tokenizer and handles bounded retry. Agent deadlines propagate through managed operations. | Compact deterministic hits inside existing budgets. Keep stable status and IDs in the audit, avoid whole catalogs in context and charge provider work to the deadline. |
| Package knowledge | `context_loader.py::query_hakuspace_info` reads packaged Markdown, matches sections and returns at most two sections with a default 1,600-character content cap. It can return the overview on a topic miss and works without an installed HakuSpace checkout. | Keep curated docs as the portable source. Report local-exact matches, local errors and packaged fallbacks distinctly in structured data. |
| Config and hardware | CLI model/level selectors beat config defaults. Process environment overrides `.env`. Canonical IDs are `fast`, `balanced` and `power`, with `1.5b`, `3b` and `7b` aliases. CPU is the default. Opt-in GPU layers use per-model then global precedence. Hardware admission, managed server signature, user scopes, memory/no-swap limits, reservations and timeout behavior remain Tensey's responsibility. | Optional provider detection and config. Existing model registry, CLI behavior and resource controls need no changes for P0/K1. |
| UI transport | Hikai `AgentService.qml` calls `python3 -m tensey` with the selected checkout in `PYTHONPATH`. It uses v1 CLI JSON for Doctor/conversations and JSONL for setup and ask. `hikai_agent_ctl.py` manages repo/env and exposes model metadata and metrics. | Keep provider versioning independent of the Agent UI stream. Preserve terminal status and current event shape. |

`AgentService._handleAskEvent` checks the string API version `"1"`, accepts result/error terminal shapes and uses the process exit status to distinguish completion, interruption, cancellation and partial results. Chat observes answer deltas and conversation titles. Neither the stream nor the current Quickshell Settings IPC provides a typed settings read/write API. Generated CLI output and script headers must not control whether an invocation is allowed.

The reviewed Tensey package uses Python 3.12+ with no third-party runtime dependency. Runtime inference still depends on the configured local server and model. With a temporary home, the CLI scan and JSONL error path verified standalone operation and all six canonical/legacy selectors. Offline tests and the isolated Hikai Agent tests exercised protocol behavior without qualifying live model inference.

## Disposition

**GO for the bounded metadata format and verified isolated deployment behavior. NO-GO for overall acceptance against the requirement that all existing HakuSpace tests pass.** The prior Classic layout diagnostic assertion still fails and the prior Leftbar runtime harness refers to removed directories. V6-K2, V6-S1 and V6-S2 remain future work. See the [integration contract](integration-contract.md) and [implementation plan](implementation-plan.md).

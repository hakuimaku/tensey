# V6-S1 HakuSpace Settings discovery

## Starting point

| Repository | Starting revision | Worktree |
|---|---|---|
| HakuSpace | `0cf0ddc22ffb6fcba2eb2ed2dbe158cdd5f1d55f` | 138 tracked modifications and 3 untracked paths from the earlier phases. Index clean. |
| Tensey | `d3b2767b00bf9270d7690fc66d3c9c05325d028d` | 7 tracked modifications and 11 untracked paths from the earlier phases. Index clean. |

The separate installed Tensey checkout reported clean at the same Tensey revision. Before S1 edits, the full Tensey suite passed 237 unit tests and 28 offline evaluations on Python 3.12.12 and 3.14.10. HakuSpace passed six metadata tests and the isolated Tray reload harness. The harness emitted the existing build/runtime Qt version and temporary D-Bus fixture warnings. The two Leftbar failures were reproduced independently. See the [prior baseline](baseline-results.md) and [K2 qualification](qualification-matrix.md).

## Pilot source audit

All ten proposed IDs map to existing fields in schema 16. UI presentation and UI draft state are in `SettingsCatalog.js`, `SettingsCoordinator.qml` and `ShellSettingsStore.qml`. The persisted schema, migrations and backend validation are in `src/core/hikai/hikai_settings_ctl.py`. The 102 audited catalog entries remain in the [coverage inventory](settings-inventory.json).

| Proposed setting | Storage field | Backend | Runtime consumer and conditions |
|---|---|---|---|
| `shell.sound.enabled` | `sound.enabled` | Boolean, default true | `SoundEffects.qml` gates all audio feedback on Hikai and store readiness. Playback also requires the sound backend and assets. |
| `shell.sound.volume` | `sound.volume` | Integer 0–100 inclusive, default 70 | `SoundEffects.qml` converts percent to 0–1 gain for Hikai effects. The UI step is 5. Any integer in range is accepted by the owner. The UI collapses this field when effects are disabled. |
| `shell.sound.system` | `sound.system` | Boolean, default true | `SoundEffects.qml` gates system and alert cues. Requires effects enabled. |
| `shell.sound.panels` | `sound.panels` | Boolean, default true | `SoundEffects.qml` gates drawer, Dashboard, Sidebar and tab cues. Requires effects enabled. |
| `shell.sound.controls` | `sound.controls` | Boolean, default true | `SoundEffects.qml` gates click, toggle, slider and related UI cues. Requires effects enabled. |
| `shell.sound.hover` | `sound.hover` | Boolean, default true | `SoundEffects.qml` gates hover cues. Requires effects enabled. |
| `shell.chrome.barVisibilityMode` | `chrome.barVisibilityMode` | `always` or `autohide`, default `always` | `ChromeLayout.qml` and the active Topbar, Leftbar or Taskbar consume the setting. Dockbar visibility is separate. |
| `shell.chrome.navigationOpenTrigger` | `chrome.navigationOpenTrigger` | `hover` or `click`, default `hover` | `components/top/Logo.qml` selects hover versus click to open Navigation. This applies where the logo is present. |
| `shell.dock.showTrash` | `dock.showTrash` | Boolean, default true | `AppBarContent.qml` renders the Trash shortcut inside Taskbar or Dockbar app content where present. |
| `shell.dock.showDevices` | `dock.showDevices` | Boolean, default true | `AppBarContent.qml` renders eligible mounted devices in app content, subject to mounted-device filtering. |

The Settings catalog lists Hyprland, Niri and MangoWM for these Hikai fields. The existing Settings IPC opens and closes the panel. It exposes no per-setting evidence of live application, drafts or current compositor conditions. The reviewed bindings do not establish the effective state of a running desktop from a preference file read.

## Implementation

- **HakuSpace** added the read-only protocol to `src/core/hikai/hikai_settings_ctl.py`. The supported definitions draw from schema 16, `CHROME_ALLOWED` and the shared volume bounds. The provider reads under the existing owning-directory lock and keeps migrations in memory. It returns only requested values and their provenance.
- **HakuSpace** added the separate source attestation `src/core/.hakuspace-settings.json`. Changes to `scripts/core_metadata.py`, `scripts/core.sh`, `scripts/variables.sh` and `scripts/registry.sh` publish, check and track the per-bin attestation through the existing Doctor and rollback paths. The existing unlink path removes the matching symlink attestation. Added `tests/test_settings_protocol.py`, its `.gitignore` exception and deployment documentation in `src/core/README.md`.
- **Tensey** added `tensey/hakuspace_settings.py`, registered `hakuspace_settings` in `tensey/safety.py`, and extended Agent dispatch and context formatting in `tensey/agent.py`. Tests are in `tests/test_hakuspace_settings.py` and the updated registry expectation in `tests/test_agent.py`. Added `evals/benchmark/hakuspace_s1.py` and updated the README, integration contract and implementation plan.

The Settings subprocess uses the existing interpreter and a sealed copy of the verified controller, with a fixed read-only subcommand. A separate full-file attestation is required in addition to K2 ownership. Copy and symlink fixtures use distinct paths under isolated homes. The [contract](integration-contract.md) documents the wire envelope, limits and selection policy.

## Results

Tensey passed 246 unit tests and 28 offline evals on each of Python 3.12.12 and 3.14.10. HakuSpace passed seven S1 protocol/deployment tests, six metadata tests, and the isolated Settings Tray harness. The benchmark passed all ten exact Agent reads with zero inference and all 50 validator probes. Intent resolution passed 10 English and 10 Vietnamese cases, including ambiguity and negative controls. Later provider calls had a median latency of 32.25 ms and reused the same fixture without reusing a subprocess. The largest compact observation was 889 characters.

The provider, schema parity, deterministic reads and isolated deployment have **GO** dispositions. Live effective-state verification, S2 write readiness and overall V6 have **NO-GO** dispositions. The two Leftbar failures reproduced independently after S1. See the [qualification matrix](s1-qualification-matrix.md), [capability inventory](s1-capability-inventory.json), [manifest](../../../benchmark_results/v6/s1/manifest.json) and [raw results](../../../benchmark_results/v6/s1/raw_results.jsonl).

To regenerate the deterministic benchmark from the Tensey checkout, use a HakuSpace worktree containing the S1 attestation. The harness builds its own temporary source, copy and symlink installations and seeds preferences only in its temporary home.

```bash
python3 -B -m evals.benchmark.hakuspace_s1 --hakuspace-root /path/to/hakuspace
```

## Limits and S2 candidates

- The attestation protects against an unexpected controller change under the local filesystem trust policy. An account able to replace both the attestation and controller can replace that evidence. A pre-S1 installation has script knowledge where K2 is deployed and requires a manifest-producing core update to offer Settings reads.
- State reads use the canonical Hikai preference under the current home. Legacy session overrides belong to the existing controller CLI. Effective values remain unverified when a session is absent, on an unsupported compositor, during UI drafts, or while a dependency is inactive. The provider reports the dependency from the preference snapshot where applicable.
- S2's smallest candidate allowlist is `shell.sound.volume`, `shell.sound.controls` and `shell.sound.hover`. These have narrowly scoped, typed effects. The candidate operation should require sound effects enabled and an owner acknowledgement. Defer the master sound toggle, which controls the sound process, as well as shell bar, Navigation and AppBar options until their effects can be verified.
- Before any S2 write exposure, require a typed target, revision-bound preview, explicitly scoped user confirmation, owner-side locking and atomic persistence, independent read-back, and an authoritative effective-state check. Define idempotence, stale-revision rejection, timeout after publication and partial or uncertain outcomes. The S1 file digest is read evidence with no write-reservation semantics.

The active installation was outside the qualification scope. Work ends at V6-S1.

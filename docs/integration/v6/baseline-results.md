# V6-P0/K1 baseline and compatibility results

Checked December 14, 2026 with Python 3.14.10 and Quickshell 0.3.2. Tensey was at `d3b2767b00bf9270d7690fc66d3c9c05325d028d` and HakuSpace at `0cf0ddc22ffb6fcba2eb2ed2dbe158cdd5f1d55f` plus the K1 changes. The installed Tensey checkout independently reported the same clean revision. See the [audit](integration-audit.md) for the compatibility boundary.

| Check | Verified result |
|---|---|
| HakuSpace source catalog | 131 eligible scripts, 131 unique basenames, 131 valid headers |
| HakuSpace syntax / source differences | `bash -n` passed for 93 shell scripts. Python compiled 38 core sources and both new Python files. Removing only each metadata block restores the corresponding baseline source byte for byte. The 38 Python ASTs match. The source modes and shebangs match. |
| Metadata regression suite | 5 passed. Covers malformed, missing, duplicate and oversized fields, invalid version/scope/role, preserved encoding prologues, bounded read, nonregular input, basename collision, absent and stale deployment files. |
| Isolated archive deployment | 131/131 valid and byte-identical in both copy and symlink mode, using `scripts/core.sh` with a custom `HAKU_BIN_DIR` |
| Doctor | Both isolated modes reported 131 validated source/deployment pairs. The copy-mode Doctor run exited 0 with unrelated health checks stubbed. Replacing one fixture copy with an executable lacking metadata produced a diagnostic for that basename and exit 1. |
| HakuSpace Python suite | 85 collected after K1 (80 existing + 5 new). 83 passed, 1 failed, 1 skipped because the GTK widget allocation check requires a display. |
| HakuSpace shell harnesses | 6/7 passed. Emoji, recording, Tray reload, Hikai shell health, Task Manager and package migration passed. Leftbar stopped on obsolete source directory references. |
| Hikai Agent controller | 12/12 passed. Included model metadata, configuration and GPU-related fixtures. |
| Hikai Agent conversation smoke | Passed with a JSONL fixture, 100 restored turns and 100 streamed deltas. The run logged a Quickshell build/runtime Qt version mismatch and an IPC socket warning. |
| Hikai Settings provider spot checks | Sound volume persisted and read back. Boolean volume was rejected. Wallpaper metadata visibility persisted, and enabling motion preview was rejected. General settings accepted positive 6,600 K although the catalog maximum is 6,500 K. Zero was rejected. No settings were applied to the live desktop. |
| Tensey unit suite | 223/223 passed with temporary HOME, XDG config and runtime directories. |
| Tensey offline eval | 28/28 passed, with 100% expected routing and risk results. |
| Standalone Tensey | With no HakuSpace config or bin directory in a temporary HOME, a real CLI scan passed. Canonical and legacy selectors `fast`, `1.5b`, `balanced`, `3b`, `power`, `7b` all returned the expected JSONL v1 `INVALID_ARGS` envelope for the same deliberately invalid Chat/Agent option combination. Unit tests exercised mocked Agent result/error streams and model registry behavior. |

## Baseline defects and environment

- The Classic rejection case in `tests/hikai/leftbar/test_contract.py:108` returned the expected exit code 2, but the controller prints `Taskbar is available in Hikai only.` and the test expects `Layout cycling is available in Hikai only`. The failure occurred before K1, after K1, and in a fresh snapshot of the HakuSpace HEAD revision.
- `tests/hikai/leftbar/test_runtime.sh:14` still copies obsolete `src/core/backend`, `theme`, `state` and `sys` directories. This failure likewise reproduced from the clean HakuSpace HEAD snapshot. No Leftbar runtime outcome was recorded for that harness.
- The first HakuSpace baseline run hit sandbox restrictions on D-Bus/Wayland sockets and fell back to a non-writable runtime path in several test fixtures. After rerunning with a private home and runtime directory and allowing private sockets, only the two Leftbar defects remained.
- The initial Tensey suite saw `fast/low` from the user's real config, which starts at 256 tokens, while one test expects the `balanced/medium` default of 448. Clearing the process environment alone still let `Path.home()` find the same home. With a temporary HOME and XDG config, all 223 tests passed. The active user configuration was left intact.

Candidate verification used local fixtures and existing test harnesses. Live model inference, whole-desktop behavior across compositors, Python 3.12 execution and production installation were outside this run. This is an implementation verification with baseline defects, so the strict all-existing-tests acceptance gate is **NO-GO**.

# V6-M1 repository consolidation and stabilization

Completed December 14, 2026. Both canonical development branches are `integration/v6`. Their HakuSpace and Tensey worktrees are clean. The HakuSpace checkout used by desktop symlinks records exactly the S2.1 files that were already present. The active installation and user preferences were checked separately.

## Git and worktree audit

| Checkout | Before M1 | After M1 |
|---|---|---|
| HakuSpace main, `/home/hakuimaku/hakuspace` | `main` at signed `94f6f224`, one commit ahead of the initial `origin/main` at `0cf0ddc2`. Empty index, 15 modified tracked files, 8 untracked files. | `main` at signed `62700c01`, clean. All 23 original changed files matched the original bytes, inodes and modification times across the commits. |
| HakuSpace S2.2, formerly `/home/hakuimaku/haku-repos/hakuspace-v6-s2.2` | Detached at `94f6f224`. Registered path absent. The worktree copy in the Trash had an empty index, 15 modified tracked files and 10 untracked files. | All 25 V6 paths match the consolidated branch. The six owner hashes in the S2.2 manifest match the mutation commit. Removed the redundant missing registration, preserving the Trash copy and ZIP. |
| HakuSpace integration, `/home/hakuimaku/haku-repos/hakuspace-v6` | Absent. | `integration/v6` at signed `9854dc51`, four commits ahead of local `main`, clean. |
| HakuSpace Agent UX and P3.1a | Registered paths absent. Both copies in the Trash were detached at signed `446bf677`, an ancestor of `94f6f224`. Empty indexes. UX had 7 modified tracked files and 1 untracked file. P3.1a had 4 modified tracked files and 1 untracked file. | Retained both registrations and relocated copies. All audited file digests match. These are earlier Agent UI and controller changes outside V6. |
| Tensey primary, `/mnt/Data/dev/tensey` | `main` and `origin/main` at signed `d3b2767`. Empty index, 8 modified tracked files and 29 untracked files. | `integration/v6` contains five implementation and evidence commits above `main`, followed by this report. Clean. Local `main` remains at `d3b2767`. |
| Tensey Antigravity fork | Clean at signed `5b06900` on `tensey-fork-20261210-1909-becb7b7d`, 15 commits behind Tensey `main` and with no unique commits relative to it. | Clean at the same revision. |
| Installed Tensey, `~/.local/share/hakuspace/tensey` | Separate clean checkout at signed `d3b2767`. | Same revision and clean status. |

Git recorded a push updating HakuSpace's `origin/main` tracking ref from `0cf0ddc2` to `62700c01` at 19:35 local time while M1 was in progress. M1 issued no push command. The four commits unique to HakuSpace `integration/v6` and the Tensey integration branch were created locally.

## Commit groups and preservation

The audit separated metadata and deployment, the Knowledge Engine, typed reads, runtime observation and draft coherence, controlled mutation and recovery, and maintenance tests. The retained S1 controller, attestation and K2 catalog were verified against the old manifests before staging. Tensey's K2 and S1 intermediate source snapshots were reconstructed and matched their benchmark hashes. This allowed staging by feature without changing the final files or rewriting signed history. Runtime observation and draft coherence share a commit because the observation verifies the snapshot accepted by that store. The controlled mutation, authorization and recovery share a commit because the experimental wire operations depend on the owner guard and journal.

| Repository | Signed commit | Contents |
|---|---|---|
| HakuSpace | `94f6f224` | Preserved K1 metadata for all 131 core scripts |
| HakuSpace | `e814848e` | Core catalog, deployment manifests, Doctor and metadata tests |
| HakuSpace | `a5b46d54` | S1 typed reads, full controller attestation and tests |
| HakuSpace | `62700c01` | S2.1 sound runtime observations and UI draft coherence |
| HakuSpace | `b6f39937` | S2.2 isolated guard, typed authorization, persistence and recovery fixtures |
| HakuSpace | `78403c86` | Classic layout-cycle diagnostic and contract regression |
| HakuSpace | `7c93c647` | Current core layout and restored dependencies for the isolated Leftbar harness |
| HakuSpace | `9854dc51` | Reproducible isolated Settings Tray reload fixture |
| Tensey | `cc1d5c7` | P0 inventories, integration audit and initial baseline |
| Tensey | `e815462` | K2 Knowledge Engine, deterministic routing, tests and K2 evidence |
| Tensey | `b7a5b95` | S1 typed Settings reads, tests and S1 evidence |
| Tensey | `de750e7` | S2.1 runtime observations, tests and S2.1 evidence |
| Tensey | `7ff112e` | S2.2 isolated mutation client, tests, docs and S2.2 evidence |

Four original benchmark manifests and four raw JSONL files are tracked at their existing paths, with **1,344 K2**, **132 S1**, **38 S2.1** and **37 S2.2** records. All eight files match their starting SHA-256 values. Each manifest's named source files were checked against the applicable commits in both repositories. Generated benchmark runs, caches, local reports, editor files, private diagrams and unrelated fixtures remain ignored. The historical local S2.2 desktop evidence is still available at `benchmark_results/v6/s2.2/active-desktop-evidence.json` with SHA-256 `94cf2f2c216b34c7c8a4ee50c0a05838170fe6ee613529f498888e95cf79f98c`. It is separate from the tracked benchmark set.

The live `shell.qml`, `ShellSettingsStore.qml`, `SettingsObservationIpc.qml`, `hikai_settings_ctl.py` and `taskbar_ctl.sh` symlinks continue to target `/home/hakuimaku/hakuspace`. Their targets, link identity and file identity matched the audit. The active preference's device, inode, size, modification time and SHA-256 also matched. The installed Tensey worktree stayed at `d3b2767`. Prior S2.1 uncertainty about successful automatic live reload remains recorded separately. [S2.1 report](s2.1-report.md)

## Leftbar maintenance and qualification

| Check | Result |
|---|---|
| Classic layout diagnostic | **Fixed.** `--layout cycle` now reports the specific Classic rejection. The contract still requires exit code 2 and now requires exact stderr and checks that the preference file and Taskbar state bytes are preserved. All seven contract tests passed. |
| Removed core directories in runtime harness | **Fixed.** The harness stages the current core tree, links the registered helper set inside the isolated fixture and restores the two historical Wayland input fixtures from the pre-removal Git tree. Quickshell and the private compositor reach phase 1. |
| Full Leftbar runtime | **NO-GO.** Phase 1 requires a full-width drawing surface. `LeftBar.qml` intentionally uses a bounded width, introduced before V6 by `d8d976c9` and updated in `9212dcdb`. With the repaired harness, the same `stable drawing plane` assertion fails at both pre-V6 `0cf0ddc2` and the integration tip. The assertion and production geometry were retained. |
| Additional legacy Leftbar checks | Rail and wallpaper geometry passed, including 1,728 wallpaper cases. The local UX harness still fails with `multiScreen is not defined` at both pre-V6 and the integration tip. It remains outside the tracked runtime fixture. |
| Integration teardown observation | The failing integration runtime harness also emitted `SoundEffects.qml`'s `Unable to assign [undefined] to QString` during exit. This did not appear in the comparable pre-V6 run. The isolated runtime, mutations and Tray tests passed. This warning remains unverified beyond the failing Leftbar harness. |

## Regression results and next starting point

| Area | Result |
|---|---|
| Tensey Python 3.12.12 | **252/252 unit tests** and **28/28 offline evaluations** |
| Tensey Python 3.14.10 | **252/252 unit tests** and **28/28 offline evaluations** |
| HakuSpace | **37/37 tests**, including core metadata, deployment, scoped Doctor checks, Settings v1/v2, actual isolated Niri runtime and Settings v3 mutations. The isolated Tray harness passed. |
| K2, S1, S2.1 and S2.2 | Paired fixtures passed. The eight retained benchmark artifacts match their recorded source checkpoints. Production Agent remains read-only. The S2.2 worker and authorization IPC remain fixture-only. |

- **Repository consolidation — GO.** Both development branches and the HakuSpace desktop checkout have clean Git status. The original signed metadata commit and all known V6 work are preserved. Earlier non-V6 worktree copies remain recoverable.
- **Full regression qualification — NO-GO.** V6-specific suites passed. The full Leftbar runtime still fails at its pre-V6 geometry assertion, and the integration teardown warning remains open.
- **S2.3 readiness — NO-GO.** The recommended base once regression qualification is cleared is HakuSpace `integration/v6` at `9854dc51` and Tensey `integration/v6` at `7ff112e` followed by this documentation commit. S2.3 still requires trusted native confirmation and production worker qualification. No S2.3 implementation or deployment was started.

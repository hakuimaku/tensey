# V6-S1 qualification matrix

Qualified December 14, 2026 with isolated homes and deployment directories. All results below concern the ten-field read-only pilot. The [capability inventory](s1-capability-inventory.json) preserves coverage for all 102 audited settings.

| Area | Disposition | Verified evidence |
|---|---|---|
| HakuSpace Settings provider | **GO** | Ten qualified IDs. Boolean, integer and enum types. `capabilities`, `describe` and `get` returned bounded, correlated responses. Absent, persisted, migrated, invalid, oversized and lock-contended preferences were exercised. Read fixtures retained the original bytes, inode and modification time. |
| Schema and validator parity | **GO** | Ten exact definitions and 50 independent validation probes passed. The owner test also exercised every integer from 0 to 100, exact types, UI steps, defaults and sound dependencies. |
| Tensey deterministic reads | **GO** | Ten of ten exact Agent reads passed with zero inference. Explicit unsupported mutations in both execution phases stayed on the read-only path. JSONL v1 and standalone behavior passed on Python 3.12. |
| Provider trust and deployment | **GO** in fixtures | Verified source, copy and symlink modes. Full-content tamper beyond the K2 prefix, absent attestation, wrong permission bits and redirected links failed closed. Doctor rejected tamper, core redeploy repaired it, and unlink preserved the expected receipt policy. Unrelated Doctor checks were stubbed in that fixture. |
| Effective runtime verification | **NO-GO** for live values | Every observed value reported `unverified`. All pilot declarations report verification unavailable. Preferences and dependencies were classified without making an effective-state claim. |
| S2 readiness | **NO-GO** for write exposure | An owner-side revision-bound transaction and an authoritative runtime acknowledgement remain prerequisites. The report lists candidates for the next design review. |
| Overall V6 acceptance | **NO-GO** | Both pre-existing Leftbar failures reproduced before and after S1. See the [baseline](baseline-results.md). |

Tensey passed **246/246 unit tests and 28/28 offline evaluations** on Python 3.12.12 and 3.14.10. The standalone Python 3.12 scan, K2 packaged fallback, S1 absent-provider result and six model selectors passed. HakuSpace passed **7/7 S1 protocol and deployment tests**, **6/6 metadata tests**, Bash and Python syntax checks, and its isolated Settings Tray reload harness. The Tray harness emitted the baseline Qt build/runtime and isolated D-Bus warnings.

## Offline measurements

| Mode | First provider call | Later provider median | Later calls |
|---|---:|---:|---:|
| Explicit source | 28.69 ms | 31.15 ms | 24 |
| Copy | 28.83 ms | 32.82 ms | 11 |
| Symlink | 35.10 ms | 33.90 ms | 11 |

The first call in each mode is one observation with operating-system caches intact. Every later operation opens a fresh provider process. Across modes the later median was **32.25 ms**. The ten exact Fast/Low Agent reads took a median of **33.67 ms**. Successful provider reads used one subprocess per request. The three benchmark mutation attempts used zero subprocesses, zero inference requests and zero preference writes.

| Operation | Request bytes | Response bytes | Largest compact observation |
|---|---:|---:|---:|
| Capabilities | 81 | 422 | No synthesis observation |
| Describe | 105–331 | 769–6,674 | 796 characters |
| Get | 101–326 | 162–3,026 | 889 characters |

The raw result set contains 132 rows. The English and Vietnamese corpora each scored **10/10** including deliberately ambiguous cases, blocked changes and out-of-scope controls. These are intent-resolution results on a small curated corpus. Mocked synthesis passed the observation and instruction separation test. Live model quality and inference latency were outside the benchmark scope.

[Benchmark manifest](../../../benchmark_results/v6/s1/manifest.json) · [Raw results](../../../benchmark_results/v6/s1/raw_results.jsonl)

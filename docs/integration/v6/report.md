# V6-K2 HakuSpace Knowledge Engine

V6-K2 adds read-only discovery and retrieval for HakuSpace core scripts. HakuSpace provides a catalog of the paths it manages and publishes a per-directory manifest during core deployment. Tensey verifies a selected provider, reads the bounded metadata block and routes results through `hakuspace_info`. Exact supported Agent requests finish before model admission and retain the JSONL v1 event envelope.

See the [integration contract](integration-contract.md) for configuration, precedence, status and limits. The [qualification matrix](qualification-matrix.md) records the measured acceptance gates.

## Implementation

- **HakuSpace.** Added `src/core/.hakuspace-core.json`. Updated `scripts/core_metadata.py`, `core.sh`, `doctor.sh`, `registry.sh`, `variables.sh` and `unlink.sh` for registry validation, manifest publication, verification, rollback coverage and symlink cleanup. Updated `src/core/README.md` and the existing `tests/test_core_metadata.py` regression suite.
- **Tensey.** Added `tensey/hakuspace_knowledge.py`. Extended `tensey/agent.py`, `cli.py`, `config.py`, `context_loader.py` and `safety.py`. Added the isolation and cross-repository fixtures in `tests/test_hakuspace_knowledge.py` and the reproducible benchmark in `evals/benchmark/hakuspace_k2.py`. Updated `.env.example`, `README.md`, the [integration contract](integration-contract.md) and [implementation plan](implementation-plan.md). The benchmark outputs local artifacts under the existing ignored benchmark directory.

A source selection must have the HakuSpace-owned checked catalog. A deployed selection must have its versioned manifest. A copy is verified from its bounded metadata fingerprint. A deployed symlink must point to the matching cataloged source file. Unlisted files and entries that fail validation are excluded. Unknown or changed metadata never authorizes help execution for owned scripts. Local metadata is supplied to synthesis as quoted observations and cannot change the existing tool registry or risk policy.

## Reproduction

Run from the Tensey checkout and substitute the HakuSpace worktree path. The harness copies the owned catalog into a temporary checkout, builds temporary copy and symlink deployments, runs deterministic probes, and writes `manifest.json` and `raw_results.jsonl`. It uses a fixed Fast/Low profile for exact Agent probes and tracks inference calls and subprocess calls. The measured code hashes and benchmark corpus hash are in the manifest.

```bash
python3 -B -m evals.benchmark.hakuspace_k2 --hakuspace-root /path/to/hakuspace
HAKUSPACE_TEST_ROOT=/path/to/hakuspace python3 -B -m unittest discover -s tests
python3 -B -m evals.run_eval --offline
```

Run the unit suite with a temporary HOME and XDG config/runtime directories to avoid inheriting the desktop's configured model level.

## Results

HakuSpace's source, copy and symlink fixtures each discovered 131 of 131 scripts. The benchmark passed 1,179 warm exact probes and 131 exact Agent probes. Cold discovery used zero subprocesses and zero full-script reads. Exact Agent probes used zero model requests. Median cold discovery was 14.60 ms, and warm exact search took 5.28 µs. English ranked an expected script first in 5/7 cases and Vietnamese in 6/7. Both languages ranked an expected script within the first three results in all seven cases.

The full Tensey suite passed 237 tests and 28 offline evals on each of Python 3.12.12 and 3.14.10. HakuSpace passed all six metadata tests. Isolated Doctor checks covered stale copies, redirected symlinks and recovery. See the [qualification matrix](qualification-matrix.md), [manifest](../../../benchmark_results/v6/k2/manifest.json) and [raw results](../../../benchmark_results/v6/k2/raw_results.jsonl).

**GO** for Knowledge Engine correctness, isolated deployment integration and deterministic retrieval. **UNMEASURED** for live LLM-assisted retrieval. **NO-GO** for overall V6 acceptance.

## Known limitations and follow-on scope

- The manifest provides local ownership and prefix-change evidence. It is not a signature or a full-script integrity measurement. The selected provider must be trusted against edits by its owning account. A source checkout still needs HakuSpace's regenerated catalog when the registry changes.
- A changed or missing header in an installed provider yields an unavailable entry until core deployment is refreshed. Existing installations need a manifest-producing core deployment to enable verified lookup. Production installation was not changed during this qualification.
- English and Vietnamese observations cover a small corpus. Ranking uses simple token overlap and a targeted bilingual alias list. The measured top-three quality and low discovery cost do not justify embeddings or persistent caching. Expand the corpus before drawing wider retrieval-quality conclusions.
- No live LLM pilot was needed for the deterministic gates. An isolated mock verifies bounded metadata observations and data/instruction separation in the synthesis path. Live answer quality and prompt/completion token usage remain unmeasured.
- The baseline HakuSpace Leftbar assertion mismatch and obsolete Leftbar runtime fixture remain separate from K2. Their prior clean-HEAD reproduction is recorded in the [P0/K1 baseline](baseline-results.md). Overall V6 remains **NO-GO**.
- V6-S1 should start with HakuSpace-owned `capabilities`, `describe` and `get` operations for a narrow set of audited settings. Report provider ownership and revision, bounds from the owning validator, and persisted versus effective state. Keep executable paths, free-form configuration and settings mutation outside that phase. Work stopped at K2.

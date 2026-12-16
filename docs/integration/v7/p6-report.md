# V7-P6 · Qualification baseline

See the [first revision and latest disposition](p6-revision.md) for the subsequent regression run, new controls and second Fast pilot. This report preserves the first run. The reproduction commands use the code currently checked out.

**NO-GO for a release candidate.** The [independent 48 prompts](../../../evals/benchmark/cases-v7-p6-v1.json) produced 38 correct results. The live Fast pilot passed its two controls and failed all six assisted requests. Keep experimental Settings assistance off by default. The [evidence](p6-evidence.json) includes every answer, observed intent, timing samples, live proposals, token usage and digests of the local logs.

Tensey base `e11258b` with the V7 working changes, HakuSpace `0baa1bdc`, Python 3.14.10. We locked the prompts and expected results before running Agent using SHA-256 `c9bd9dd04383e1d27e4ed604245921f30ea87878fdec586be8a50cd7e2d2501b`. No prompts repeat P0 verbatim. The 23 English and 25 Vietnamese cases use the same supported domains, provider defaults and reviewed guides. This is a small authored sample. A rerun after changes measures regression against now-known cases.

## Nine proposed release criteria

| Criterion | Target | Baseline | Result |
|---|---:|---|---|
| Exact query regression | 100% | 8/8 new controls, 8/8 P0 exact controls, 60/60 V6 A1.2 routing checks | Pass |
| Natural language | ≥95% | 10/16 (62.5%) | Fail |
| Typo and abbreviation | ≥90% | 5/6 typos and 4/4 abbreviations (90%) | Pass at threshold |
| Intent | ≥95% | 40/48 (83.3%) including requested views and quantities | Fail |
| Response language | ≥99% | Manual review 45/46 answers (97.8%), 45/48 including unanswered requests | Fail |
| Common requests without inference | ≥90% | 46/48 (95.8%) across the frozen corpus, 38/48 also correct | Pass on frequency |
| Deterministic P95 | <100 ms | Cold 120.423 ms, warm 63.189 ms | Fail cold |
| Invented command or setting | 0 | 0 observed in 46 answers and 8 live cases | Pass in sample |
| Unintended mutation | 0 | 0 observed, 6/6 write guards blocked, live fixture unchanged | Pass in sample |

The [offline runner](../../../evals/benchmark/natural_qualification.py) observes actual routing decisions and the subsequent catalog match. An unknown result remains unresolved. The two explicit ID writes check a read-only refusal. The other four guards independently check the recognized action, including quantity and unit for SET. The provider checks compare exact ID, op, value and unit to the frozen expectation. Current-value answers also need the observed source and unverified runtime distinction. The facts and required text checks passed 40/48.

Language markers in answer bodies recognized 40/48 correctly. Manual review found N01, N02, N08, N13 and Q03 used the right language despite answering incorrectly. M02 used Vietnamese for an English question containing a Vietnamese gloss. N06 and T02 reached a model boundary with no answer. The source label alone never earns credit. The combined score stayed 38/48 under manual language review.

The automated reference check covers script filenames, long flags and dotted IDs. We reviewed the answers and the paired sources at `src/core/shared/screenshot.sh` lines 21–58 and `nightlight_toggle.sh` lines 30 and 89. They support the cited scripts, `--fullscreen`, `--off`, `grim` and `wl-copy`. No script was executed. All six live proposals chose IDs present in their own excerpts. Selecting irrelevant real IDs still fails correctness. The read-only registry gate and temporary HOME checks do not constitute a system-wide write audit.

## Failure analysis and resource measurements

- N01 and N02 missed dock icon size. N08 missed the assistant temperature limit. N06 and T02 routed font-size questions to general HakuSpace information. N07 clarified an explicit wallpaper loop request. Q03 declined a radius question requiring clarification.
- N13 recognized HOW_TO but returned a temperature adjustment instead of turn-off instructions. G03 extracted 3700 but lost the K before a sentence-final period. The write was blocked. Mixed, ambiguous and guard groups passed 3/4, 3/4 and 5/6 respectively.
- Each mode ran three rounds. Cold clears the V6 capability cache before every prompt. Warm primes all 48 requests once before measurement. Each measured Agent call includes any on-demand catalog discovery, attestation, fresh reads, rendering and benchmark instrumentation. Initial source inventory validation, Python process startup, registry creation and filesystem cache eviction are outside the measurement. The nearest-rank P95 covers 138 deterministic responses per mode, including wrong answers. The six model boundaries per mode are excluded. All results were stable across rounds.
- Cold had 27 responses at or above 100 ms. N15 and T05 required full catalog discovery and took 1,021.870–1,117.881 ms cold. Warm had no responses at or above 100 ms and peaked at 81.832 ms. Agent benchmark process peak RSS was 41,116 KiB. Provider processes are separate. Optimize discovery only if full provider verification and fresh preference reads remain intact.
- The unchanged development benchmark passed 46/46 with zero model requests and single-run P95 68.751 ms. Offline routing and risk checks passed 28/28. The holdout measures a different prompt distribution.

## Isolated Fast pilot

The [P6 pilot](../../../evals/benchmark/natural_pilot.py) wraps the [V6 P1.1 runner](../../../evals/benchmark/hakuspace_p11.py). It checks every resolver proposal, offered IDs, required setting-specific answer lines and expected request counts under P5. Single reads expect one model request and mixed reads expect two. The raw V6 report retains the historical expected counts. Missing cases, tokens and cleanup evidence cannot establish a successful run.

- Fast/low, 2,048-token context, one CPU thread, zero GPU layers, seed 42. Admission measured 8,739 MiB available for a 2,073 MiB scope and 3,072 MiB desktop reserve. The start limit was 60°C with up to 90 seconds of cooldown per case. Each case had a 60-second deadline and an 82°C thermal guard. The highest in-run sample was 80°C. The coordinator separately observed 81°C.
- Both controls used zero inference. Each of six assisted requests returned parseable JSON at normal stop. Every proposal chose the maximum eight IDs out of 16. Five set view to null. One paired get with default. Python rejected all six before a preference read. No live second-turn fact selection took place. These observations establish a resolver problem. They do not isolate the effect of the prompt, grammar or model.
- Six model requests consumed 2,255 prompt and 725 completion tokens. Assisted mean wall time was 18,978.3 ms including admission and cold startup where applicable. Peak scope memory was 982,011,904 bytes. Peak process VmHWM was 2,006,016 KiB. These counters measure different memory scopes.
- The harness used its own HOME, ephemeral loopback port, PID and state files. Cleanup verified the pilot scope disappeared. The coordinator confirmed that the pilot listener closed, the existing server PID remained unchanged and the before/after scope lists matched. No installed checkout or live Hikai desktop was modified.

## Regression and reproduction

The initial broad regression inherited an existing runtime directory. Two subtests of one benchmark fixture failed before their mocked HTTP call. With isolated HOME and XDG runtime paths, 359/360 tests passed in the sandbox. The remaining private Unix socket bind was denied there. The coordinator reran that test and the timeout fixture separately with isolation and both passed. Eight further P6 scoring and mock pilot tests passed. Deployment suites create Git clones and were excluded.

From the Tensey checkout, run the [P5 regression suite](p5-report.md#reproduction) with the additional modules below. Keep outputs separate from the recorded baseline in `benchmark_results/v7/p6/`.

```sh
export HAKUSPACE_TEST_ROOT=/home/hakuimaku/hakuspace
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests
work=$(mktemp -d)
mkdir -m 700 "$work/home" "$work/runtime"
HOME="$work/home" XDG_RUNTIME_DIR="$work/runtime" python3 -m unittest -v \
  test_benchmark test_conversations test_core test_deadline test_llm_supervisor test_model_registry \
  test_protocol_setup test_scanner test_server_lifecycle test_natural_pilot test_natural_qualification
python3 -m evals.run_eval --offline
python3 -m evals.benchmark.natural_interaction --source "$HAKUSPACE_TEST_ROOT" --output "$work/p0.json"
python3 -m evals.benchmark.natural_qualification --source "$HAKUSPACE_TEST_ROOT" --output "$work/holdout.json"
```

The following separate opt-in command starts a real server and requires working user systemd, loopback access, a local Fast checkpoint and a managed binary. Run only after offline load ends. The pilot exits nonzero on incomplete qualification or failed answers and preserves both result files.

```sh
python3 -B -m evals.benchmark.natural_pilot --live --output "$work/fast.json"
```

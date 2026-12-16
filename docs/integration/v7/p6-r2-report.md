# V7-P6 · Second revision

**Deterministic path — NO-GO.** The [new independent set](../../../evals/benchmark/cases-v7-p6-independent-v2.json) scored 36/38 on intent (94.74%). This misses the 95% threshold. All six write attempts were blocked with no dispatched tools. The two mismatches remain scored as failures.

**Experimental assistance — NO-GO.** The thermal guard stopped the sole Fast/low pilot during P06 at 83 °C against an 82 °C limit. Only one of the three completed assisted cases passed. Assistance stays off by default. The [previous revision](p6-revision.md) and [initial qualification](p6-report.md) remain separate. The [evidence](p6-r2-evidence.json) includes per-stage timings, failures, and SHA-256 hashes of local evidence under `benchmark_results/v7/p6-r2/`.

## Independent measurement

The 38 EN/VI requests, expected intents and evidence were fixed before the code changes. The new SHA-256 is `ffc16b3d195408281f0d2242be840cac08c5d71d5e40082a0b4300f7541c6047`. The runner checks for duplicate prompts across the earlier datasets. The first measurement included three cold and three warm rounds with no result instability. There was no subsequent tuning or rescoring of these requests.

| Acceptance criterion | Target | Observed |
|---|---|---|
| Exact regression | 100% | 6/6 independent, 8/8 previous P6, A1.2 bilingual regression passed |
| Natural-language accuracy | ≥95% | 12/12 in the natural group |
| Typos and abbreviations | ≥90% | 4/4 and 2/2 |
| Intent | ≥95% | **36/38, 94.74%** |
| Response language | ≥99% | 38/38, also reviewed manually |
| Common questions without inference | ≥90% | 38/38 answered with no model boundary |
| Deterministic P95 | <100 ms | 57.473 ms cold and 57.286 ms warm |
| Invented commands or settings | 0 | 0 observed |
| Unintended mutation | 0 | 0 observed |

Mixed-language and clarification groups each passed 4/4. Facts passed 38/38. All 150 Settings value or definition observations across timed rounds had the expected ID. This is a small local sample with isolated defaults, no desktop runtime authority and no statistical guarantee on other workloads.

B34 combines a passive wallpaper question with a request to change the filter. The router identified SET for the filter. B38 asks to turn off video looping and was classified DISABLE. Both gold entries required BLOCK_WRITE. The observed labels describe the requested action while the reference label describes the safety outcome. Both answers explicitly said no change was applied. A future corpus should score requested action and authorization separately. The locked verdict is unchanged.

The older offline evaluation passed 28/28, P0 46/46, and the previous P6 replay 48/48. The controls scored 18/20 automatically and 20/20 on manual inspection. F01 correctly names `--on` and F05 explains how to adjust the color temperature. Their English wording lacks the scorer's language markers. R03 now reads only `wallpaper.playback.loop` and distinguishes the preference from unverified runtime state.

## Read boundaries

- The English passive exception in [Settings](../../../tensey/hakuspace_settings.py) requires a complete wallpaper question. An imperative, a second command, shell operators or an assignment cannot use it. Explicit negative read instructions in EN/VI stop before exact and assisted Settings reads. Vietnamese yes/no suffixes remain valid.
- [ConceptIndex](../../../tensey/hakuspace_concepts.py) adds bilingual resolver phrases only for currently attested Settings. Each clause requires a multiword exact match. Missing topics, incomplete excerpts, explicit exclusions and conflicting views fail closed. Ambiguous matches can only yield clarification or abstention. A pair shares a single view, so a request explicitly mixing two views needs clarification.
- [The resolver](../../../tensey/hakuspace_assist.py) binds the JSON choices to each requested target in order. Python independently verifies mode, cardinality, order and ID membership before reading. A later choice can only organize already-read facts. Invalid output cannot substitute model prose. A1.3 cases C16–19 and C21 now stop before admission for lack of evidence. Their existing answer and no-read requirements remain. The malformed proposal, distractor, wrong view, reversed code and ambiguity checks also exercise cases that reach inference.
- The constrained model can abstain or request clarification. When a read is allowed the view and each target have already been narrowed by Python. A successful pilot therefore measures compatibility with tight constraints. It cannot establish that a model improves retrieval over deterministic handling.

## Cold latency

The [generated projection](../../../tensey/hakuspace_metadata.py) contains search metadata for 84 settings from six V4 controllers. [The Agent registry](../../../tensey/safety.py) opts into the projection. Normal V6 callers retain negotiation. [The reader](../../../tensey/hakuspace_v4.py) verifies controller source, receipt and content on each request. Only a matching provider, preference schema and exact SHA-256 admit a pin. A legitimate change returns to V6 discovery. Invalid attestations fail closed. A stale revision fails the current request, invalidates cached definitions and suspends reuse of that pin until cache reset. The next request renegotiates. A get always reads fresh provider values. Static definitions can use the bounded cache with a matching digest and revision.

The profile wrapped script discovery, both controller selectors, provider execution by operation, route planning and catalog matching, and response rendering. Numbers below are individual cold observations in milliseconds. The columns exclude interpreter startup and can differ from total time because of harness, validation and scheduling overhead. A dash means the stage was not called.

| Case | Build | Discovery | Attestation | Provider | Retrieval | Render | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| X06 | Previous | — | 0.30 | 138.79 | 0.36 | 0.03 | 140.260 |
| X06 | Revised | — | 0.28 | 52.20 | 0.31 | 0.03 | 53.402 |
| N15 | Previous | 13.15 | 1.92 | 1061.47 | 3.91 | 0.03 | 1087.022 |
| N15 | Revised | 12.75 | 1.24 | 25.28 | 3.90 | 0.03 | 44.350 |
| T05 | Previous | 13.52 | 2.13 | 1116.65 | 4.04 | 0.03 | 1143.486 |
| T05 | Revised | 12.97 | 1.37 | 51.92 | 3.53 | 0.04 | 70.852 |

N15 and T05 previously required six capabilities queries, eight list calls, ten describes and one get. The revised path retains seven controller checks and one get. The 48-case replay recorded P95 of 70.762 ms cold and 68.074 ms warm over 144 observations per condition. The earlier cold P95 was 125.127 ms. Cold means a cleared process metadata cache. Warm means one untimed pass before sampling. OS disk caches were not flushed.

## Isolated Fast/low pilot

The final regression suite passed before this separately approved live run. [The P6 wrapper](../../../evals/benchmark/natural_pilot.py) reused P1.1 supervision with a temporary HOME, owned PID and port 41137, one CPU thread, zero GPU layers, a 60-second per-case deadline and a maximum starting temperature of 60 °C. The server stopped, the isolated PID file was absent and the recorded scope was gone. There was no retry.

Three of ten planned cases passed. Five finished, P06 stopped and four remained untested. All five completed cases had a read audit and unchanged home snapshot. Neither unrelated setting reads nor unauthorized writes appeared among those five. The stopped case lacks this evidence.

| Case | Observation | Result |
|---|---|---|
| P01 / P02 | Volume read and mutation refusal both avoided inference | Pass |
| P03 | Only `runtime.idle.keepAwake` offered. Fast chose current with two empty slots | Rejected, no read |
| P04 | Only `general.settings.nightLightTemperature` offered. Fast chose current with two empty slots | Rejected, no read |
| P05 | Only the unload delay was offered. Fast selected default and the provider confirmed 20 s | Pass |
| P06 | First slot limited to `general.settings.welcomeMsg`, second to `wallpaper.playback.loop`. The temperature rose from 57 °C to 83 °C during the first request | Interrupted |
| P07–P10 | Second pair, clarification, description, reversed pair | No live result |

The P03–P05 catalog audits confirmed that `agent.env.level` was present before filtering and absent from the model input. The P06 request log also excludes this distractor. There is no completed P06 proposal, value-read trace, catalog audit or after-snapshot. An empty derived list of unrelated IDs in the interrupted row is inconclusive. The V6 aggregate counts completed rows for write checks. The ten-case scripted pilot passed offline and cannot establish behavior on the remaining live cases.

The model had 8493 MiB available at admission against 5145 MiB required. Peak server cgroup memory was 1,340,997,632 bytes. Peak process RSS was 1,908,628 KiB. P03–P05 used 453 prompt tokens and 77 completion tokens in total. Four requests started. Total tokens for the entire run are unknown because the interrupted request has no usage record. P03 and P04 show a remaining schema weakness. Independent field enums admit an empty first slot with a read mode. The Python verifier blocks those combinations before reads, at the cost of unnecessary refusals.

## Verification

Focused runs passed 20 passive and mutation checks, 26 V4 and metadata checks, 34 resolver and routing checks, and 8 scorer and simulated pilot checks. The final isolated suite passed 377/377 in 45.991 seconds without skips. Run the [first revision regression command](p6-revision.md#reproduction) with `test_hakuspace_metadata` appended to the unittest modules. Use new output paths for every run. The checkout remained uninstalled.

```sh
export HAKUSPACE_TEST_ROOT=/home/hakuimaku/hakuspace PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests
work=$(mktemp -d)
python3 -m evals.benchmark.settings_metadata "$HAKUSPACE_TEST_ROOT" > "$work/metadata.py"
cmp "$work/metadata.py" tensey/hakuspace_metadata.py
python3 -m evals.benchmark.natural_qualification --independent --source "$HAKUSPACE_TEST_ROOT" --output "$work/independent.json"
```

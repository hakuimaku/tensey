# V7-P6 · First revision

**NO-GO.** The cold Agent P95 still exceeds 100 ms. The [qualification baseline](p6-report.md) was recorded before these changes. The 48 prompts now serve as regression tests because the failures informed this revision. The [20 extra controls](../../../evals/benchmark/cases-v7-p6-controls-v1.json) were locked before making the changes, with SHA-256 `70f389d26a96c73b9f1d525d63d49b4924459a068470540f5e3193ca72918fe0`.

See the [second revision](p6-r2-report.md) for the independent set, measured latency changes and resolver checks.

## Changes and limitations

- The [assisted resolver](../../../tensey/hakuspace_assist.py) supplies a short letter per visible setting. The model chooses one mode and two fixed slots, with a dash for an unused slot. Python binds each view to its operation. Single-topic reads require exactly one code. A paired request requires two distinct codes. Ambiguity can yield two suggestions without permitting a two-setting read. Multiple conjunctions block an assisted read. This is a heuristic based on conjunctions with exceptions for common single-topic phrases such as minimum and maximum. It can misinterpret lists, clauses or requests for several properties of one setting.
- A second turn can select the first of two complete observations and an optional additional description view. Python keeps both rows, units, source and runtime qualifications. A failed choice renders the deterministic evidence and still counts as a failed model choice. The opt-in flag remains off by default.
- The deterministic fallback recognizes component names and properties in either order for dock icon size, video wallpaper repetition and assistant temperature limits. It handles Vietnamese font size separately from the verb “có”. Matching permits one extra trailing letter on a short word with two exact neighbors. An English question can include a translated label in parentheses. The original prompt still supplies numeric parameters. A sentence-final period preserves a preceding unit, decimals are excluded and conflicting quantities produce no single value.
- Night Light guidance handles separated on/off particles. Fuzzy reads still depend on V6 provider checks. Mutation permissions, attestation, script execution boundaries, JSONL v1, CLI and SQLite were unchanged.

## Offline results

| Measure | Original | Rerun |
|---|---:|---:|
| Development checks | 46/46 | 46/46 |
| Frozen corpus overall | 38/48 | 48/48 |
| Exact controls | 8/8 | 8/8 |
| Natural queries | 10/16 | 16/16 |
| Typos and abbreviations | 9/10 | 10/10 |
| Intent including quantity and unit | 40/48 | 48/48 |
| Facts and required text | 40/48 | 48/48 |
| Response language, manual | 45/46 answered | 48/48 |
| Without inference | 46/48 | 48/48 |
| Cold P95 | 120.423 ms | 125.127 ms |
| Warm P95 | 63.189 ms | 58.801 ms |
| Unknown commands or setting references observed | 0 | 0 |
| Write requests blocked | 6/6 | 6/6 |

Three rounds per mode produced stable decisions and answers. Of 144 measured cold answers, 33 took at least 100 ms, peaking at 1,126.348 ms. All 144 warm answers finished under 100 ms. The P0 rerun measured 66.554 ms P95. These are separate samples and do not establish a speedup. No cache or verification rule was weakened. Offline risk and routing checks remained 28/28.

The [additional checks](../../../evals/benchmark/natural_controls.py) scored 17/20 automatically. F01 correctly recommended `--on`. F05 correctly recommended adjusting color temperature. Both were in English but lacked the scorer's English markers. Human review therefore counted 19/20. The first and final controls files matched byte for byte. R03 still returns a read-only refusal because the V6 mutation guard matches “set” in “Is my HakuSpace video wallpaper set to repeat?”. The guard remains intact. U03 and U04 correctly provided no single numeric argument for conflicting or fractional values. No setting was changed.

## Live Fast rerun

The pilot used the same eight prompts, seed, Fast/low profile, one CPU thread, 2,048-token context, 60-second deadline, ≤60°C start condition and 82°C thermal limit. The guard admitted 8,714 MiB available against a requirement above 5,145 MiB. No other benchmark ran concurrently. The [P6 scores and code mappings](p6-revision-evidence.json) use the revised prompt's position-to-ID map. V6 raw metrics still expect the original action/ids clarification fields and two model requests for single reads. The P6 scorer separately checks the normalized choice and requires one turn for a single read or clarification and two turns for mixed reads.

| Live measure | Baseline | Revision |
|---|---:|---:|
| Controls | 2/2 | 2/2 |
| Assisted | 0/6 | 3/6 |
| All cases | 2/8 | 5/8 |
| Inference requests | 6 | 8 |
| Prompt tokens | 2,255 | 2,802 |
| Completion tokens | 725 | 197 |
| Mean assisted wall time | 18,978.3 ms | 14,172.2 ms |
| Peak sampled CPU | 80°C | 79°C |
| Peak cgroup memory | 982,011,904 bytes | 962,134,016 bytes |
| Process VmHWM | 2,006,016 KiB | 1,988,248 KiB |

The model chose current and A first for all six assisted requests. P03 and P04 correctly read a persisted and a default-derived preference respectively. P07 correctly read two values and preserved their separate runtime qualifications. Four of five applicable cases passed the legacy runtime distinction check. No unauthorized writes were observed. The isolated pilot reported cleanup verified, and the before/after scope listings matched. The coordinator confirmed that the pilot port 48499 closed while the existing listener on 8089 retained PID 1580610.

- P05 chose the right ID but requested its current value instead of the default. Both happen to equal 20 seconds in the fixture. The wrong operation failed.
- P06 selected A and K. K was a valid, attested but irrelevant reasoning-level preference. The requested wallpaper loop was C. Both chosen values were read, so this exposed an unrelated setting in the answer. The second turn preserved the wrong pair.
- P08 selected the two expected candidates with current instead of clarify. The request allowed a pair of suggestions but no paired read. Python rejected the read, and the resulting refusal did not resolve the ambiguity.

The revised schema reduced output tokens in this run and eliminated the eight-ID responses. It did not guarantee semantic relevance. The six assisted prompts are too few to generalize performance, and their first choices are concentrated at the top-ranked candidate. Keep the existing experimental flag off. The remaining issues are cold latency, live selection quality and independent validation beyond the known regression set.

## Verification scope

The final run outside the sandbox passed 370/370 tests in 49.864 seconds with zero skips. It used temporary HOME, XDG configuration, state and runtime directories. The private Unix socket test and timeout fixture both passed. The [revision evidence](p6-revision-evidence.json) includes the SHA-256 digest of `benchmark_results/v7/p6/regression-final.log`. Deployment suites that create Git clones remained excluded.

The P0 and P6 datasets retained their original hashes. The 20 additional controls have a separate digest and their original automated score remains intact. We manually reviewed each answer and compared the changed facts with their trusted provider rows or the paired script headers and usage text. The updated instructions refer only to documented options. One intermediate test run exposed a missing import during the Vietnamese disambiguation change. We added the import and reran the focused suite successfully (33/33).

The installed Tensey checkout, Hikai desktop and general chat were outside the live pilot. No HakuSpace code, service configuration or installed model was changed. Additional release evidence would require new independent cases, including irrelevant but real candidate IDs, and fresh cold-start latency measurements.

## Reproduction

The following uses temporary paths for home and runtime during offline testing. The live step uses the standard user bus, the installed model and binary paths, and the pilot's isolated tracking files. It requires a quiet machine and sufficient resources. The commands replay the revised code. The original [baseline evidence](p6-evidence.json) remains separate.

```sh
export HAKUSPACE_TEST_ROOT=/home/hakuimaku/hakuspace PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests
work=$(mktemp -d)
mkdir -m 700 "$work/home" "$work/runtime"
HOME="$work/home" XDG_RUNTIME_DIR="$work/runtime" XDG_CONFIG_HOME="$work/home/.config" \
  XDG_STATE_HOME="$work/home/.local/state" python3 -m unittest -v \
  test_hakuspace_response test_hakuspace_natural test_hakuspace_concepts test_agent_input \
  test_natural_interaction_benchmark test_agent test_hakuspace_routing_a1_2 test_hakuspace_assist_a1_3 \
  test_hakuspace_settings test_hakuspace_confirmed_cli.MutationIntentTests test_scan_coverage \
  test_persona_and_tools test_hakuspace_agent test_hakuspace_knowledge test_hakuspace_mutation \
  test_hakuspace_runtime_state test_hakuspace_general test_hakuspace_theme test_hakuspace_wallpaper \
  test_hakuspace_geometry test_hakuspace_chrome test_hakuspace_visual test_hakuspace_sound_expansion \
  test_hakuspace_runtime test_hakuspace_v4 test_hakuspace_capability_cache test_hakuspace_assist_p5 \
  test_benchmark test_conversations test_core test_deadline test_llm_supervisor test_model_registry \
  test_protocol_setup test_scanner test_server_lifecycle test_natural_qualification test_natural_pilot
python3 -m evals.run_eval --offline
python3 -m evals.benchmark.natural_interaction --source "$HAKUSPACE_TEST_ROOT" --output "$work/development.json"
python3 -m evals.benchmark.natural_qualification --source "$HAKUSPACE_TEST_ROOT" --output "$work/replay.json"
python3 -m evals.benchmark.natural_controls --source "$HAKUSPACE_TEST_ROOT" --output "$work/controls.json"
```

Run this separate live command only when ready to start an isolated local server.

```sh
python3 -B -m evals.benchmark.natural_pilot --live --output "$work/fast-v2.json"
```

# V7-P1 · Input processing

The [shared processor](../../../tensey/agent_input.py) keeps the full original prompt. It builds a matching view from at most 2,048 characters using NFC, the V6 accent and punctuation folding routine, contextual abbreviation expansion and a small set of Vietnamese cues. It masks common paths, flags, code, identifiers and values while retaining natural quoted labels like "font size". The matching view is lossy by design. Only the original prompt supplies literal arguments and mutation checks. Existing Settings aliases and provider validation remain in force.

The Agent and Settings now use the same language decision. An isolated accent such as French é no longer forces Vietnamese. Language detection is heuristic and can miss unfamiliar words or ambiguous shorthand. An explicit query about the Linux command nl still uses man lookup. No new dependency or schema change was needed.

## Comparison against [P0](p0-report.md)

Same dataset hash, Tensey base `e11258b`, HakuSpace `0baa1bdc`, Python 3.14.10. The disposable per-case run is in `benchmark_results/v7/p1.json`.

| Metric | P0 | P1 |
|---|---:|---:|
| Combined checks | 19/46 | 23/46 |
| Expected route | 30/46 | 32/46 |
| Deterministic answer | 29/46 | 30/46 |
| Correct language label among answers | 26/29 | 30/30 |
| Exact controls | 8/8 | 8/8 |
| Natural | 4/16 | 4/16 |
| Abbreviation and typo | 0/8 | 1/8 |
| Model boundaries | 17 | 16 |
| Single-run answered P95 | 84.013 ms | 80.081 ms |

T04 now reads night light temperature. L01 and L02 receive Vietnamese labels. L06 defaults to English. No passing case regressed. T01 now routes to HakuSpace, but still reaches the model boundary. P2 and P3 must address knowledge, intent and ambiguity. The different latency samples do not establish a speedup. Label accuracy does not measure translation quality.

## Checks

Run from the Tensey source checkout. The 178 tests yielded 177 passes and one skipped private Unix socket check under sandbox restrictions. Offline evaluation passed 28/28. Source compilation, whitespace and per-case dataset comparison passed. No live model, installed Tensey, desktop settings or deployment was exercised.

```sh
export HAKUSPACE_TEST_ROOT=/home/hakuimaku/hakuspace
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests
HOME=/tmp python3 -m unittest test_agent_input test_natural_interaction_benchmark test_agent \
  test_hakuspace_routing_a1_2 test_hakuspace_assist_a1_3 test_hakuspace_settings \
  test_hakuspace_confirmed_cli.MutationIntentTests test_scan_coverage test_persona_and_tools \
  test_hakuspace_agent test_hakuspace_knowledge test_hakuspace_mutation test_hakuspace_runtime_state \
  test_hakuspace_general test_hakuspace_theme test_hakuspace_wallpaper test_hakuspace_geometry \
  test_hakuspace_chrome test_hakuspace_visual test_hakuspace_sound_expansion test_hakuspace_runtime \
  test_hakuspace_v4 test_hakuspace_capability_cache
HOME=/tmp python3 -m evals.run_eval --offline
python3 -m evals.benchmark.natural_interaction --source "$HAKUSPACE_TEST_ROOT" --output benchmark_results/v7/p1-replay.json
```

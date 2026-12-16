# Tensey V7-P0 · Natural interaction baseline

On 16 December 2026, the unchanged Tensey runtime at `e11258b` passed **19 of 46** offline behavior checks against HakuSpace `0baa1bdc` on Python 3.14.10. The eight exact controls passed. None of the eight abbreviation and typo cases passed. This diagnostic sample intentionally stresses night light. It cannot estimate production accuracy.

[Versioned cases](../../../evals/benchmark/cases-v7-p0-v1.json) · [Per-case JSON](p0-evidence.json) · [Runner](../../../evals/benchmark/natural_interaction.py)

## Reproduce

Run from the Tensey source root with a trusted local HakuSpace checkout. Use a new output path for later comparisons.

```sh
export HAKUSPACE_TEST_ROOT=/home/hakuimaku/hakuspace
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests
python3 -m evals.benchmark.natural_interaction --source "$HAKUSPACE_TEST_ROOT" --output benchmark_results/v7/replay.json
HOME=/tmp python3 -m unittest -v test_natural_interaction_benchmark
HOME=/tmp python3 -m unittest -v test_hakuspace_routing_a1_2 test_hakuspace_assist_a1_3 test_hakuspace_knowledge
HOME=/tmp python3 -m evals.run_eval --offline
```

The runner uses Fast/low, an empty temporary HOME, an isolated environment, V6 default-off Settings assistance and a read-only registry. Only HakuSpace Settings and Knowledge may run real handlers. Other dispatches record their tool name and receive empty data. The hardware admission check is stubbed for this offline run. A sentinel stops the request at server startup. Model demand counts these boundaries, with zero live inference. Unexpected dispatch to a mutating tool or files left in HOME fail the run. The command exits successfully when it produces evidence even when behavior checks fail.

Each case gives an ID, expected response language, group, expectation key and prompt. Pass requires the exact route, matching setting ID or retrieved script where applicable, expected text fragments and a matching localized label. Unknown language and missing answers cannot pass. For SET and ENABLE, the criterion is an explicit read-only rejection without tool calls. For STATUS, a temperature alone cannot establish whether night light is active. The fixture returns the default 4000 K with no preference file. It contains no information about the user's actual desktop.

| Slice | Route | Answer before inference | Label matches among answers | Pass |
|---|---:|---:|---:|---:|
| Exact controls | 8/8 | 8/8 | 8/8 | 8/8 |
| Natural | 8/16 | 7/16 | 7/7 | 4/16 |
| Abbreviations | 0/4 | 0/4 | — | 0/4 |
| Typos | 3/4 | 3/4 | 3/3 | 0/4 |
| Unaccented VI | 2/2 | 2/2 | 0/2 | 0/2 |
| Mixed | 2/2 | 2/2 | 2/2 | 2/2 |
| Fallback EN | 2/2 | 2/2 | 1/2 | 1/2 |
| Writes, status and ambiguity | 5/8 | 5/8 | 5/5 | 4/8 |
| Total | 30/46 | 29/46 | 26/29 | 19/46 |

The 17 model boundaries remain unresolved. Nearest-rank P95 for the 29 deterministic answers was **84.013 ms**, one trial per case in dataset order with shared capability cache. This includes wrong answers. Fresh-process latency, live model quality, RAM and tokens remain unmeasured. A translated label such as `Nguồn` can accompany an English script description in E04 and E06. Full translation, free-text factual correctness and command hallucination rates remain unscored. V6 exposes no general semantic intent record. The evidence leaves `intent_ok` null, including G04 and G05 where the guard worked. Three further write requests G01–G03 reached the model boundary without tool calls. No mutation was dispatched.

## Reused evidence and controls

- V6 [A1.2](../v6/a1.2-report.md) passed 60 queries, including four Linux cases checking only exclusion from Settings. [A1.3](../v6/a1.3-report.md) passed its 24 scripted cases. Exact lookup covered 134 scripts in source, copy and symlink fixtures. These three test modules ran 20 tests, with 19 passing and one skipped because the sandbox denied private Unix socket binding. Six new benchmark tests passed. Legacy offline routing and risk evaluation passed 28/28.
- V6 [P1.2](../v6/p1.2-report.md) records a fabricated `shell.idle.keepAwake` in a live model proposal. Validation stripped it before execution. This supports retaining attested candidate validation and the default-off gate. P0 did not repeat the live pilot. The [P2.3 rollout](../v6/p2.3-rollout-report.md) preserves the production mutation and rollback restrictions.

## Audit and implementation direction

1. [Settings resolution](../../../tensey/hakuspace_settings.py#L635) requires an explicit identifier, framed alias, or scope with a recognized cue. Its phrase matches lack abbreviation and typo handling. [Tool selection](../../../tensey/agent.py#L605) then routes N01 to man lookup and N03 to host hardware. P1 should retain the original request and create a separate normalized representation for matching. Keep protected paths, code, commands, identifiers and values intact. Never pass transformed text to mutation authorization.
2. Settings currently detects Vietnamese with a single accented character, while [AgentRunner](../../../tensey/agent.py#L1403) uses an additional text pattern. L01 and L02 receive English, while the French L06 is rendered with Vietnamese labels. Use a common language decision with unaccented phrase evidence and English fallback.
3. [Knowledge ranking](../../../tensey/hakuspace_knowledge.py#L356) scores exact terms and aliases. N11 and N12 retrieve screenshot.sh but still reach the model because [the terminal path](../../../tensey/agent.py#L1561) favors exact or empty results. N09 and N10 reach the Settings clarification first. P2 should connect verified metadata and setting IDs via concepts, keeping script capability, configured temperature and live status separate. P3 should distinguish guidance, questions, changes and ambiguity before dispatch. Fuzzy candidates cannot grant authority.
4. P4 needs grounded, localized output for both CLI and Hikai. P5 should restrict optional resolution to attested candidates, validate each proposal and reject unsupported claims. P6 should add independent held-out cases, repeated latency measurements and separate semantic intent, complete-language, grounding and safety checks before release qualification.

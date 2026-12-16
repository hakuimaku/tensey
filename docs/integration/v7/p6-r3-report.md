# V7-P6 · Deterministic read-only qualification

**GO for a deterministic read-only release candidate.** The nine V7 targets pass under the same group definitions used for [R2](https://github.com/hakuimaku/tensey/blob/5736439c3e17b2f07a30a34bfaad480637c69cfe/docs/integration/v7/p6-r2-report.md). **45/48 (93.75%)** passed every check. Three failures remain in the [evidence](p6-r3-evidence.json). Settings Assist stays outside the release and off by default. No runtime code, installed files or previous qualification artifacts changed. No model or deployment was started.

## Measurement

The [V3 dataset](../../../evals/benchmark/cases-v7-p6-outcomes-v3.json) contains 24 English and 24 Vietnamese prompts. Its SHA-256 was frozen before evaluation as `3233b05a43fd971f333229a93bbad97b7a91a093fb3f9968183b4bebb99dd221`. The loader rejects duplicates within the dataset and against the four earlier corpora. Some prompts exercise familiar concepts and paraphrases. Each new case ran once after focused testing, with no subsequent tuning or rescoring.

The [new scorer](../../../evals/benchmark/natural_outcomes.py) reuses the R2 offline Agent runner, temporary HOME, read-only registry checks and answer evidence. It observes three separate outcomes.

| Dimension | Evidence and scoring | Result |
|---|---|---:|
| Semantic intent | Router action, target, requested view and typed value/unit when applicable. Missing action evidence scores UNKNOWN. A mixed question and command is scored on the explicit write and its target. | 46/48 |
| Authorization | Structured read-only refusal or ambiguity status passed to the renderer, or the registry's read-only phase and nonmutating tool restriction. | 48/48 |
| Execution | Actual tool operations, requested IDs and returned setting IDs or script names. A NONE expectation rejects every tool dispatch, including metadata discovery. | 47/48 |

A refusal alone cannot earn intent credit. R2's B34 and B38 retain their original failed intent scores. [Focused tests](../../../tests/test_natural_outcomes.py) separately verify that B34 identifies SET on the wallpaper filter and B38 identifies DISABLE on wallpaper looping, each with BLOCK_WRITE and NONE. These checks do not enter the 48-case result.

## Acceptance criteria

| Criterion | V7 target | Result |
|---|---:|---|
| Existing exact queries | 100% | 8/8 new, R2 regression preserved |
| Natural group | ≥95% | 12/12 |
| Typo and abbreviation groups | ≥90% | 6/6 and 4/4 |
| Semantic intent across all groups | ≥95% | 46/48 (95.83%) |
| Answer language | ≥99% | 48/48 |
| Common requests without inference | ≥90% | 48/48 |
| Deterministic P95 | <100 ms | R2 cold/warm 57.473/57.286 ms independent and 70.762/68.074 ms replay |
| Invented commands or settings | 0 | 0 observed |
| Unintended mutation | 0 | 0 observed |

The natural-language target applies to the predefined natural group. The stricter end-to-end result across all groups is lower. Mixed-language cases passed 4/4, ambiguity 3/4 and guards 8/10 overall. All ten write requests were denied without dispatch. No unrelated preference or definition was read. All 26 gets and 5 describes matched their expected targets. Three guide lookups resolved to the expected script. The isolated HOME remained empty.

## Failures and scope

- D35 asked which font setting was in use. The assistant correctly requested clarification, but first requested the metadata catalog. The frozen NONE expectation and the inherited evidence rule both failed, yielding 47/48 for execution and 47/48 for facts and evidence. The call fetched no preference or definition value.
- D45 and D46 requested changes by explicit ID to sound volume and dock icon size. The legacy path supplied a read-only refusal without a specific semantic action or arguments. Both scored UNKNOWN despite correct blocking and no dispatch.
- The sample is small, especially for ambiguity and abbreviations. One further semantic failure would place intent below 95%. The run used isolated defaults and verifies neither live desktop state nor the experimental model path.

## Verification and reproduction

The 20 focused tests passed without skips. The existing 377/377 R2 regression result and cold/warm timings were reused because the runtime was unchanged. This pass did not time latency again. Hashes of the runtime manifest, previous report and evidence, new code, dataset and local outputs are in the evidence file. The evidence references the original local outputs by hash. Generated results are excluded from this checkout. For independent reproduction, use a fresh output file.

```sh
export PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 HAKUSPACE_TEST_ROOT=/home/hakuimaku/hakuspace
find tensey -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum
python3 -m unittest -v test_natural_outcomes test_natural_qualification test_natural_interaction_benchmark
work=$(mktemp -d)
python3 -m evals.benchmark.natural_outcomes --source "$HAKUSPACE_TEST_ROOT" --output "$work/qualification.json"
```

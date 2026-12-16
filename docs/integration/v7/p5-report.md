# V7-P5 · Bounded Settings assistance

[AgentRunner](../../../tensey/agent.py) replaces the experimental V6 Settings answer path under the existing `TENSEY_EXPERIMENTAL_HAKUSPACE_SETTINGS_ASSIST` flag. The default remains off. Exact Settings reads, including comparisons, return through [P4](p4-report.md) without model admission. A failed Settings prefetch cannot enter general answer generation. Chat and unrelated Agent tools retain their own paths.

## Controls

- The [resolver](../../../tensey/hakuspace_assist.py) uses a complete attested metadata snapshot after deterministic routing. It ranks labels, IDs, aliases and descriptions. The Fast excerpt keeps at most 16 IDs with labels and types within 1,400 characters. A per-request schema and Python validation both constrain reads to those visible IDs. Discovery stays in Python. The model can request get or describe with a matching view, clarify, or decline.
- Python limits reads to eight distinct settings. It checks the operation and ordered IDs on the fresh provider response. Clarification includes only visible choices. The model cannot contribute prose, override an observed value, authorize a change or declare runtime verification.
- A single setting takes one resolver turn. Multiple settings can use a second turn to order all primary facts and optionally select another observed description view. A get response keeps each preference, source, dependency and runtime status together. Missing, duplicate or extra IDs invalidate the choice. Python then renders the original set. Partial compact evidence or a one-step limit skips the second turn. P4 still applies its output budget and truncation notice.
- Each choice checks context, requests at most 256 tokens and disables automatic retries. A context or JSON transport failure during selection yields localized uncertainty before a read or the full deterministic response after a read. Hardware guards, deadlines and managed-server changes keep their interruption semantics.

## Evidence

Python 3.14.10, Tensey base `e11258b`, paired HakuSpace `0baa1bdc` with 84 Settings IDs. The [A1.3 cases](../../../tests/test_hakuspace_assist_a1_3.py) passed 24/24 with scripted choices. The first eight read cases now take one turn and the four mixed reads take two. C10's old scripted answer said 14 px. The fresh provider reports 12 px and port 8089. The updated checks assert both. All 15 read and clarification prompts included every expected real ID in excerpts of 772–986 characters. Seven additional bilingual ranking checks passed.

The [P5 tests](../../../tests/test_hakuspace_assist_p5.py) passed 12/12, including a real but omitted ID, malformed proposals, missing evidence, context failure, interruption, no writes under temporary HOME, and matching CLI and JSONL v1 answers. The [exact comparison test](../../../tests/test_hakuspace_settings.py) checks both preferences and runtime uncertainty with no model call.

The unchanged [development dataset](p0-report.md) passed 46/46, with zero model requests. All P4 and P5 result fields matched after excluding latency. A single P5 run measured 72.125 ms answered P95. Offline risk and routing checks passed 28/28. These checks measure deterministic behavior. They cannot establish model interpretation quality, token fit or live latency. Even a valid choice can select the wrong visible setting or view. One read uses one primary view across all IDs. No live model, Hikai desktop, deployment or P6 qualification was run.

## Reproduction

Run from the Tensey source checkout. For the broader regression, add `test_hakuspace_concepts test_hakuspace_natural test_hakuspace_response test_hakuspace_assist_p5` to the [P1 suite](p1-report.md#checks).

```sh
export HAKUSPACE_TEST_ROOT=/home/hakuimaku/hakuspace
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests
HOME=/tmp python3 -m unittest -v test_hakuspace_assist_p5 test_hakuspace_assist_a1_3 test_hakuspace_settings
HOME=/tmp python3 -m evals.run_eval --offline
python3 -m evals.benchmark.natural_interaction --source "$HAKUSPACE_TEST_ROOT" --output benchmark_results/v7/p5-replay.json
```

The paired regression passed 205 tests and skipped the private Unix socket test because this sandbox denies binding it. The socket test passed separately at P3. Local evidence is under `benchmark_results/v7/` in `p5-regression.log`, `p5-independent.log`, `p5-offline.log` and `p5.json`.

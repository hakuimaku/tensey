# V7-P3 · Intent and routing

[AgentRunner](../../../tensey/agent.py) and route_tools share the same plan. Exact V6 IDs, script names, framed aliases, resolved reads, multi-setting queries and hard exclusions retain precedence. [Natural routing](../../../tensey/hakuspace_natural.py) proposes read-only handling for unresolved supported phrases. Static aliases select candidates cheaply. Explicit unresolved Settings label reads can consult the full V6 metadata index. Normal prompts avoid loading the complete catalog.

- GET and DESCRIBE require a fresh V6 provider response matching the proposed ID. Script help requires an exact V6 metadata result and reviewed guide fingerprint. A typo never authorizes a mutation. STATUS for Night Light reports its unverified state without interpreting configured kelvin as active runtime.
- Different targets, uncertain status and fuzzy writes request clarification. Direct writes remain blocked even in the Agent confirmation phase. V6 CLI mutation classification still uses the original request. Extracted quantities are diagnostic data only.
- The [P0 dataset](../../../evals/benchmark/cases-v7-p0-v1.json) and SHA-256 are unchanged. The P1 raw-input test uses a general interface query now that the night light shorthand has a dedicated guide. A new P3 test verifies that the shorthand preserves its original prompt and uses the verified script name for metadata lookup.

## Verification

Python 3.14.10, Tensey base `e11258b`, HakuSpace `0baa1bdc`. Run the [P1 checks](p1-report.md) with `test_hakuspace_concepts test_hakuspace_natural` added to the unittest list. The repeated run passed 187 tests and skipped one private Unix socket fixture in the sandbox. The socket test passed separately outside the sandbox. Offline risk and routing checks passed 28/28. Source compilation and whitespace checks passed.

The [P0 command](p0-report.md) with output `benchmark_results/v7/p3.json` passed **46/46** development checks, including eight exact controls, with no model boundaries and a single-run answered P95 of 62.394 ms. Separately, [intent tests](../../../tests/test_hakuspace_natural.py) checked 18 additional bilingual examples including integer quantities with their units. The development benchmark itself does not score semantic intent. Neither set is a blinded release evaluation.

Additional probes found upper and lower limit questions reading the current preference. The corrected resolver uses the V6 description view for default values and constraints. A backend constraint of at least 1 K does not imply a UI maximum. User-visible guidance is tied to the audited script version described in [P2](p2-report.md).

An isolated cold “Show Hikai setting Inference server port” took 1265.536 ms, with the subsequent typo “Inference server prot” taking 57.675 ms. This expensive discovery path is absent from the 46 development cases. “Show Hikai setting Screen dim” resolved in 87.104 ms while “Which Hikai setting governs how dim my desktop gets?” remained unsupported. No live inference, installed deployment or Hikai UI was tested.

# V7-P4 · Bilingual HakuSpace responses

[The shared renderer](../../../tensey/hakuspace_response.py) turns V6 Settings rows, Knowledge results and [reviewed instructions](../../../tensey/hakuspace_guides.py) into Agent answers. Both CLI modes consume the same answer, while tool calls retain the original structured evidence. Existing render_settings and knowledge_answer imports remain usable. No Hikai code, JSONL v1 schema or SQLite format changed.

- Settings uses provider labels in English and Vietnamese labels for all 84 qualified IDs. Abbreviation expansion applies only to display labels, preserving values, units, code and quoted descriptions. The source of a preference and its runtime verification remain distinct.
- The V6 deployment and assistance contracts still show agent.env.model and runtime.idle.keepAwake alongside their labels. Explicit capability lists, ambiguity choices and provider errors retain useful identifiers. V6 wire fields, fingerprints, paths and deployment source names stay out of ordinary answer text.
- Exact script answers show descriptions or the explicitly requested projected field. The two reviewed guides render localized text only when the V6 fingerprint matches. Enable, disable and temperature guidance use separate wording. No script is executed.
- Eight Settings descriptions have dedicated Vietnamese text. Other descriptions without a reviewed translation quote the source in a Vietnamese frame. The 84 localized labels do not imply full translation of all metadata. The rule-based renderer does not validate free-form V6 experimental model output.

## Evidence

Python 3.14.10, Tensey base `e11258b`, HakuSpace `0baa1bdc`. Run the [P1 suite](p1-report.md) with `test_hakuspace_concepts test_hakuspace_natural test_hakuspace_response` added. The [response tests](../../../tests/test_hakuspace_response.py) compare eight prompts across plain CLI and JSONL v1, checking event order, matching answer text, prompt retention, zero model turns and the continued presence of structured evidence.

- The unchanged [P0 dataset](p0-report.md) passed 46/46 development checks, matching all P3 case IDs, prompts, expectations, route lists, observed call summaries and model-boundary decisions. Answered P95 was 87.148 ms in a single run. Evidence is local in `benchmark_results/v7/p4.json`.
- Offline risk and routing checks passed 28/28. All six response tests passed. A further smoke check rendered 84 attested rows in two languages and three description views, checking 504 outputs for nonempty text, repeated memory terminology and accidental raw fields.
- Source compilation, whitespace and diff checks passed. The live Hikai desktop, installed Tensey and real-model behavior were not exercised. The deployment suites create Git clones, so the CLI comparison uses the existing checkout with a temporary HOME instead.
- The final paired regression run passed 193 tests, skipped one private Unix socket check under sandbox restrictions and had no failures. The same socket check passed separately outside the sandbox during P3. The log is in `benchmark_results/v7/p4-final-regression.log`.

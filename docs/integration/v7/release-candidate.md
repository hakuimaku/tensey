# V7 release candidate · Deterministic read-only HakuSpace Agent

**GO for a read-only release candidate.** The nine V7 acceptance criteria pass under the [R3 qualification](p6-r3-report.md). The Python package remains `tensey 0.1.0`. This decision covers the Agent's supported English and Vietnamese HakuSpace queries. It does not authorize deployment, Settings changes or rollback. The candidate has no new third-party runtime dependencies.

## Supported behavior

| Request | Result |
|---|---|
| Ask for a setting by ID, supported alias or natural phrasing | Read the provider's current preference or describe its default, constraints or meaning. Distinguish stored, migrated and default-derived values from effective runtime observations. |
| Ask about a script or feature | Look up local metadata. Night Light and Screenshot also have reviewed explanations, usage and troubleshooting guidance. Tensey does not invoke the scripts to provide this help. |
| Ask whether Night Light is active | Report unverified status when only the configured temperature is available. |
| Ask an ambiguous question | Request clarification. Providing an exact setting ID can resolve the ambiguity. |
| Request a Settings change | Refuse the change in the read-only path. Matching a name, correcting a typo or extracting a numeric value grants no write authority. |

The [input processor](../../../tensey/agent_input.py) retains the original prompt for technical arguments and builds a separate matching view. [Retrieval](../../../tensey/hakuspace_concepts.py) and [routing](../../../tensey/hakuspace_natural.py) handle supported abbreviations, mixed-language questions, unaccented Vietnamese and some misspellings. The [renderer](../../../tensey/hakuspace_response.py) produces localized answers while preserving structured tool evidence and the CLI JSONL v1 contract. Some Vietnamese descriptions quote the original provider text.

## Compatibility and boundaries

- The [V6 read-only provider contract](https://github.com/hakuimaku/tensey/blob/5736439c3e17b2f07a30a34bfaad480637c69cfe/docs/integration/v6/p2.2-release-candidate.md) remains in place. Exact IDs, provider selection, attestation and read-only execution retain their roles. The paired catalog contained 134 scripts and 84 qualified settings across Shell, General, Theme, Wallpaper, Agent and Runtime State. Other builds can expose different subsets.
- The [metadata optimization](https://github.com/hakuimaku/tensey/blob/5736439c3e17b2f07a30a34bfaad480637c69cfe/docs/integration/v7/p6-r2-report.md#cold-latency) rechecks the selected controller and accepts static search metadata only for matching provider identity, schema and full controller digest. Changed but valid builds fall back to V6 discovery. Invalid attestations fail closed. Every preference read still queries its provider.
- Script guides rely on the V6 metadata header fingerprint. A matching header cannot establish that an installed script body is identical or running correctly. The [guide provenance](p2-report.md#guide-provenance) identifies the versions reviewed.
- The candidate keeps `TENSEY_EXPERIMENTAL_HAKUSPACE_SETTINGS_ASSIST=off` by default. Experimental Settings Assist is excluded. The [last isolated pilot](https://github.com/hakuimaku/tensey/blob/5736439c3e17b2f07a30a34bfaad480637c69cfe/docs/integration/v7/p6-r2-report.md#isolated-fastlow-pilot) stopped during P06 at 83 °C against an 82 °C limit. It provided no completed P06 read or write audit. R3 ran no live model and did not requalify assistance.
- The [standalone CLI and HakuSpace configuration](../../../README.md#optional-hakuspace-integration) remain available. The qualification used a paired source checkout with isolated defaults. It did not install software, modify a live desktop or qualify the UI. Chat, file actions and other model-assisted workflows remain outside this decision.

## Evidence and known failures

The [frozen independent set](../../../evals/benchmark/cases-v7-p6-outcomes-v3.json) contains 24 English and 24 Vietnamese cases. Each ran once. **45/48 (93.75%) passed all checks.** The natural-language acceptance threshold applies to the predefined natural group, which passed 12/12. The small sample limits generalization.

| Measure | Observed result |
|---|---|
| Exact, natural, typo, abbreviation, mixed | 8/8, 12/12, 6/6, 4/4, 4/4 |
| Semantic intent including requested target and parameters | 46/48 (95.83%) |
| Authorization | 48/48 |
| Execution and answer evidence | 47/48 each |
| Response language and answers without inference | 48/48 each |
| Write attempts blocked without dispatch | 10/10 |
| Unrelated setting values, invented commands or settings, unintended mutations | 0 observed |
| Reused R2 deterministic P95, cold and warm | 57.473 / 57.286 ms independent, 70.762 / 68.074 ms replay |

D35 correctly requested clarification about a font but consulted catalog metadata first. Its reference required zero calls, so it failed execution and evidence. D45 and D46 requested explicit-ID changes to volume and dock icon size. Both were blocked without dispatch. The legacy refusal carried no specific action, so the two semantic scores remain UNKNOWN and count as failures.

R3 passed 20 focused tests. It reused the [377-test R2 regression and latency evidence](p6-r2-evidence.json) because the runtime was unchanged. R2's historical 36/38 intent result remains recorded. R3 separates semantic intent, authorization and execution on a new corpus. See the [R3 report and reproduction commands](p6-r3-report.md#verification-and-reproduction) and [machine-readable evidence](p6-r3-evidence.json).

The [historical integration reports](https://github.com/hakuimaku/tensey/tree/5736439c3e17b2f07a30a34bfaad480637c69cfe/docs/integration) preserve earlier results. The four [V6 snapshots](../v6) are fixtures for the [Settings audit](../../../evals/audit_hakuspace_settings.py) and provider tests.

# Cross-repository integration contract

HakuSpace owns its core script descriptions and installation catalog. Tensey owns selection, discovery, retrieval, and Agent formatting. The metadata format is documented in HakuSpace’s `src/core/README.md`. The [core inventory](core-inventory.json) and [settings inventory](settings-inventory.json) record the P0 audit.

## V6-K2 command knowledge

### Selection and ownership

- Set at most one of `TENSEY_HAKUSPACE_SOURCE` (the HakuSpace repository root) or `TENSEY_HAKUSPACE_BIN` (the deployed bin directory). An explicit setting supplies the only candidate. Both together generate `ambiguous_provider`. If neither is set, use `HAKU_BIN_DIR` or the user's `~/.local/bin`. No catalog merging, PATH scan, repository search, or home-directory scan occurs. Process variables override Tensey's env file as with other config.
- A source checkout has a HakuSpace-owned `src/core/.hakuspace-core.json` containing its cataloged relative paths. Deployment and Doctor compare it with the existing core registry. An installed directory has a separate `.hakuspace-core.json` published atomically by core deployment after verifying its destinations.
- The deployment manifest has a version, owner, deployment mode, revision and path-to-prefix-digest map. In symlink mode it also records the canonical source root. The deployed link must exactly name the declared source file and the source catalog must agree with the manifest. Copy entries must be direct regular files. Unlisted files are ignored. The receipt is local ownership evidence under the user's filesystem trust, with no authority to execute files.
- Catalogs, directory handles and metadata targets are constrained to the file types, paths and owners the provider accepts. Symlink lookups open the verified source target and recheck the deployed link. Stale or missing entries are reported and excluded from the result set. Invalid or conflicting catalogs fail closed. A request selects one verified snapshot. A later request rereads the selected catalog and metadata, so relevant edits, missing files and a new deployment revision are observed without persistent cache state.

### Read and retrieval

| Limit | Value |
|---|---:|
| Catalog payload per read | 65,536 bytes, with one additional byte to detect overflow |
| Core entries | 256 |
| Metadata prefix per entry | 1,024 bytes maximum, 768-byte preamble maximum |
| Total script bytes per snapshot | At most 256 KiB |
| Query text | 2,048 characters |
| Explicit basename targets | 16 |
| Results per lookup | 8 |
| Model observation | Existing profile's output and history budgets |

The reader stops after the validated preamble and adjacent-field lookahead. It uses directory-relative opens, Linux file descriptors and regular-file checks, with no subprocess or source-code evaluation. Catalog fields and headers use strict JSON duplicate and type checks. The record retains basename, metadata version, description, scope, role, domain, tags, optional interface ID, relative provider path and sampled-prefix fingerprint. Responses include the provider label, mode and revision. Failed lookups and capped results have explicit status and truncation fields.

Exact basename wins. Interface IDs, partial names, domains, tags and descriptive terms use deterministic scores and stable basename ordering. Bilingual word normalization and a small Vietnamese query alias list affect search only. `domain:`, `tag:` and `interface:` are explicit lookup forms. Interface ID matches describe the header reference. Invocation flags, side effects and runtime state remain outside the metadata contract.

`hakuspace_info` remains the Agent tool. Exact supported requests use the deterministic prefetch path and return before model admission. Broader comparisons can use compact structured results as quoted observations. An owned script cannot fall through to executable help, including through generic command inspection and risk enrichment. General Linux lookups retain their existing man/help behavior outside this scope. With the default provider absent, portable packaged context is labeled as such. An explicitly configured but missing or invalid provider reports that status. Tensey keeps JSONL v1 without adding a HakuSpace dependency.

See the [K2 report](report.md) for the qualification results.

## V6-S1 typed Hikai Settings reads

S1 qualifies ten settings in preference schema 16. The [capability inventory](s1-capability-inventory.json) retains all 102 catalog rows with their S1 scope. HakuSpace owns the defaults, accepted enum values, backend constraints and availability definitions. Tensey's separate English and Vietnamese aliases identify stable IDs. The numeric UI step and the mandatory backend step are distinct. Sound-effects volume allows every integer from 0 to 100 while its UI step is five. Sound effects and system audio are separate. Shell bar visibility applies to the active Topbar, Leftbar or Taskbar, with separate Dockbar and compositor settings.

### Provider selection and execution

S1 uses the K2 source/bin selection and ambiguity rules. A separate local `.hakuspace-settings.json` attestation is required for Settings execution even when K2 metadata is valid. The checked-in source attestation covers the complete `src/core/hikai/hikai_settings_ctl.py` file. Deployed attestations bind the controller's full SHA-256 to the K2 manifest revision. Symlink deployments also verify the exact target, matching source catalog and source attestation. Doctor verifies the source/deployed evidence, and optional absence in a historical K2 archive leaves Settings unavailable.

Tensey opens only that allowlisted controller with no symlink traversal except the exact deployed link. It verifies a regular executable with user or root ownership and rejects group/other write permission. It hashes the full bounded controller and runs a sealed snapshot through the existing Python interpreter, passing only `settings-protocol`. The child runs with isolated Python flags and a minimal environment. Tool inputs select an operation and IDs. Trust depends on the selected local files and the account that owns them. This local checksum can be replaced along with the code by an account with write access to both files.

### Wire protocol and read semantics

The request is one UTF-8 JSON object written to stdin. The required keys are `version` (integer 1), `request_id` and `op`. `describe` and `get` require `ids` (one to ten distinct stable IDs). `capabilities` returns IDs and `write:false`. Other operations, unknown fields or IDs, duplicate keys and type mismatches return stable status codes without values. The response echoes the request ID, operation, provider and protocol version and reports preference schema 16 independently. Representative request and response:

```json
{"version":1,"request_id":"r1","op":"get","ids":["shell.sound.volume"]}
```

```json
{"version":1,"preference_schema":16,"provider":"hakuspace.hikai.shell","request_id":"r1","op":"get","status":"ok","document_source":"default_derived","revision":null,"settings":[{"id":"shell.sound.volume","type":"integer","unit":"%","preference":{"source":"default_derived","value":70},"dependency":{"status":"satisfied","id":"shell.sound.enabled","evidence":"preference_snapshot"},"effective":{"status":"unverified","reason":"no_authoritative_runtime_observation"}}]}
```

The provider reads the canonical user preference with the owning controller's safe opener and a shared directory lock. It reports `default_derived` when the document is absent. It labels already stored, validated fields `persisted`, even in an older document. Values created or changed by migration are `migrated_in_memory` and have no persisted field in the response. Invalid, oversized, inaccessible or busy preferences return an unavailable status. The response contains no filesystem path or full preference document. The regular Hikai CLI retains its own fixture override. S1 uses the home-relative canonical file and ignores that override.

The `sha256:` revision identifies the exact stored document bytes, including whitespace and unrelated settings. External edits can change it. A missing document has no revision. S1 neither reserves the revision nor accepts it as a write precondition.

The v1 dependency result evaluates only the preference snapshot, and all v1 effective values remain `unverified`. Settings v2 keeps the same preference evidence and operations. It adds a separate runtime observation for three supported sound settings.

| Bound | Limit |
|---|---:|
| Request and response | 2,048 and 16,384 bytes |
| Preference document | 262,144 bytes |
| Controller snapshot | 131,072 bytes |
| Owner lock wait | Up to 250 ms |
| Tensey invocation | Up to 2 seconds, capped by the Agent deadline |
| Natural-language input and ID set | 2,048 characters and 10 IDs |
| Model observation | Existing tool and history budgets |

Agent `hakuspace_settings` reads exact and resolved bounded queries before model admission. Unsupported mutations return a read-only result in either execution phase. Explicit comparison/synthesis can use compact structured observations and the existing guarded model admission. JSONL v1 still uses the existing start, tool and result events. See the [S1 qualification](s1-qualification-matrix.md).

## V6-S2.1 Hikai runtime observation

Settings v2 preserves all ten S1 reads and adds a HakuSpace-owned runtime observation for `shell.sound.volume`, `shell.sound.controls` and `shell.sound.hover`. The controller correlates the exact current preference bytes with an identified Quickshell instance and the snapshot accepted by the UI store. Each result can distinguish persisted or derived preferences, consumer values, drafts, conflicts, revision lag and effective verification. Runtime verification applies to configured gain or group policy. It provides no proof of audible playback.

Tensey retains the whole-controller attestation and sealed execution. On a correlated unsupported-version response from an older controller, Tensey retries Settings v1. Agent exact queries and JSONL v1 keep their existing entrypoints. The [runtime contract](s2.1-runtime-contract.md) records the fixed IPC and local trust policy, bounds, status rules, and external-change behavior. The [qualification matrix](s2.1-qualification-matrix.md) gives the isolated evidence.

## V6-S2.2 controlled mutation design

The [original S2.2 design](s2.2-mutation-design.md) scoped the three candidate sound fields and the owner-verified authorization path.

The [S2.2 experimental implementation contract](s2.2-mutation-contract.md) specifies the original fixture-only Settings v3 operations, Quickshell guard and journal. Ordinary capabilities and every normal Agent tool retain read-only Settings access. Settings v1 and v2 and all ten read capabilities retain their existing contracts.

Start with one explicit setting per operation for narrow native shell preferences. A request carries a stable ID, typed target, expected revision, and correlation ID. A validation/preview operation returns the normalized target, side effects, dependency state and an expiring revision-bound confirmation scope. Tensey checks policy before calling the provider again with an explicit user confirmation. HakuSpace revalidates the value, capability and revision under the provider's write lock, delegates to the owning controller, and independently reads back the persisted value. Native apply is verified separately through an owner acknowledgement or active state probe. Publish that result distinctly from persistence. Reject stale confirmation and stale revisions, obsolete sessions and unsupported IDs. Retry with a new read and preview when the revision or session changes.

Operation results need stable distinctions between unavailable provider, unsupported version/ID, invalid value, inactive dependency, conflict, missing authorization, provider error, verified write and partial or unverified apply. Preserve the old value on a failed operation when the owner supports rollback. If verification fails or the request times out after publication, return an uncertain or partial outcome with enough information for a read-only status check. Avoid assuming failure status means nothing changed. A second explicit set to the same confirmed target is safe only if the provider guarantees its idempotence.

For initial S2 exclude arbitrary config text, raw file writes, application launch, lifecycle actions, user-controlled command or argument settings, network-backed repo operations, executable paths, cache deletion and security/thermal/memory guard changes. Defer desktop-wide theme operations, compound layout and pin writes, idle and lock policy, and restart-requiring options until their specific authorization, transaction and effective verification contracts are tested. The contract adds no generic shell executor.

## V6-S2.3 confirmed Agent mutations

The Settings v3 qualification envelope uses a separate session activation from S2.2. It permits one absolute assignment to volume, controls or hover after an exact preview and one trusted user decision. The fixed worker role has its own full-content attestation and uses the existing controller transaction under the Quickshell guard. Ordinary installations continue to advertise ten reads and `write: false`.

Tensey classifies supported requests before inference. The CLI uses its controlling TTY. Hikai uses native Apply and Cancel over a dedicated parent-child pipe. The ask transport remains JSONL v1, and conversational text and tool arguments convey no approval. Refused and ambiguous Settings requests stay out of generic tools. Persistence, runtime confirmation and supersession are separate outcomes. If publication may have occurred, the host queries status and never repeats the commit automatically.

Qualification covers cooperating writers and the observed conflicting interleavings. A non-cooperating writer can still race the final revision check and rename. Production Agent writes and rollback remain disabled. [Confirmation contract](s2.3-confirmation-contract.md) · [Owner trust policy](s2.3-worker-trust.md) · [Qualification matrix](s2.3-qualification-matrix.md)

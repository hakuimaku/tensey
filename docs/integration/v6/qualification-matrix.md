# V6-K2 qualification matrix

Qualified December 14, 2026 using isolated HakuSpace and Tensey fixtures. This matrix covers knowledge discovery, retrieval and integration. The [P0/K1 baseline](baseline-results.md) records the earlier desktop results.

The [M1.1 regression matrix](m1.1-qualification-matrix.md) records the later cross-repository qualification and current project gates.

| Gate | Result | Evidence |
|---|---|---|
| Knowledge Engine correctness | **GO** | 131/131 entries discovered in each source, copy and symlink fixture. All five scopes and roles covered. Paired fixtures check K1 parser agreement, malformed input, filesystem boundaries, invalidation and bounded reads. |
| Deployment integration | **GO** in isolated fixtures | Real core deployment published a manifest for both modes. Doctor validated both manifests and rejected a changed copy and a redirected symlink. Redeploy recovered both cases. Unlink removed the symlink receipt and preserved the copy receipt with its files. Unrelated Doctor probes were stubbed. |
| Deterministic retrieval | **GO** | 1,179/1,179 warm exact probes and 131/131 Agent exact probes passed. All six structured cases returned their expected sets. A related-script query returned the expected top three. An 18-match domain query returned eight rows with explicit truncation. |
| Bounded discovery and authorization | **PASS** | Across nine cold runs, discovery invoked zero subprocesses and read zero full script files. All exact Agent probes used zero inference requests and zero tokens. Tests rejected invalid and conflicting catalogs, special files and redirected links, and verified that an owned script with unusable metadata could not reach help execution. |
| Provenance and prompts | **PASS** | Results include provider, mode, revision and relative source identity. The synthesis integration test kept an adversarial description out of system instructions, supplied it as quoted data and preserved the read-only tool set. |
| Tensey compatibility | **PASS** | 237/237 unit tests and 28/28 offline evals on CPython 3.12.12 and 3.14.10. The standalone 3.12 CLI smoke covered scan, packaged HakuSpace fallback, JSONL v1 and all six model selectors. |
| HakuSpace metadata regression | **PASS** | 6/6 metadata tests and syntax checks for the deployment and Doctor changes. |
| LLM-assisted retrieval | **UNMEASURED** | The mocked handoff passed. Live answer quality and prompt/completion token use were outside the deterministic qualification. |
| Overall V6 acceptance | **NO-GO** | The two pre-existing Leftbar issues were reproduced separately. The Classic assertion expects a different diagnostic while the exit status is correct. The runtime harness still refers to removed directories. |

## Offline benchmark

Cold runs create a fresh in-memory index while leaving the operating system's file cache intact. Warm probes reuse that snapshot. Content opens exclude descriptor-only identity checks. Memory figures come from Python allocation tracing and represent retained and peak allocator usage during one snapshot. There were three cold runs and 393 warm probes per mode.

| Provider | Cold median | Warm exact median | Content opens per cold run | Catalog bytes | Script bytes | Retained / peak allocations |
|---|---:|---:|---:|---:|---:|---:|
| Source | 19.96 ms | 5.83 µs | 133 | 8,208 | 34,141 | 129,762 / 218,943 B |
| Copy | 12.46 ms | 5.09 µs | 133 | 26,228 | 34,141 | 129,283 / 239,042 B |
| Symlink | 15.04 ms | 5.11 µs | 134 | 30,474 | 34,141 | 129,287 / 259,499 B |

Across providers, the cold median was 14.60 ms and the warm exact median was 5.28 µs. A fresh Agent exact request took a median of 13.50 ms. The artifact contains 1,344 measured rows. [Manifest](../../../benchmark_results/v6/k2/manifest.json) · [Raw results](../../../benchmark_results/v6/k2/raw_results.jsonl)

## Semantic retrieval on the offline corpus

| Language | Cases | Hit@1 | Hit@3 | Mean recall@5 |
|---|---:|---:|---:|---:|
| English | 7 | 5/7 | 7/7 | 85.7% |
| Vietnamese | 7 | 6/7 | 7/7 | 90.5% |

The largest compact observation was 861 characters and 861 UTF-8 bytes under a 900-character Fast/Low tool budget. English font lookup and Vietnamese wallpaper lookup are examples where the first result or the top-five set can omit an expected script. This limited corpus supports the current deterministic design and leaves broader semantic and model-assisted quality unqualified.

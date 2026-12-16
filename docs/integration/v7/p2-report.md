# V7-P2 · Offline concept retrieval

[ConceptIndex](../../../tensey/hakuspace_concepts.py) consumes a V6 knowledge snapshot and validated Settings capabilities. It has no registry, command dispatcher or mutation authority. On HakuSpace `0baa1bdc` it represented all 134 catalogued scripts and 84 qualified settings in 217 concepts, with the night light script and temperature setting linked. Metadata-only entries have no fabricated guide.

Ranking compares normalized phrases of up to eight words. A direct alias outranks a one-edit candidate, including an adjacent transposition. Weak domain and tag matches can suggest related items. They cannot independently select an answer. Equal scores and independent strong matches such as “nightlight và screenshot” require disambiguation. Lexical ordering stabilizes equal fuzzy aliases. The ranker declines inputs over 48 matching tokens. Scores are ordering heuristics, with no statistical calibration.

## Guide provenance

The English and Vietnamese notes were checked against HakuSpace source revision `0baa1bdc074603fbd0124eacbe629a0e40fadfc2`.

| Concept | Audited source in HakuSpace | Supported facts |
|---|---|---|
| Night Light | `src/core/shared/nightlight_toggle.sh` lines 14–33, 45–88 and `src/core/shared/setting_ctl.py` lines 312–316 | Kelvin configuration, hyprsunset or gammastep, --on applies a setting and --check tests for a process |
| Screenshot | `src/core/shared/screenshot.sh` lines 1–43 | Region selection, --fullscreen, clipboard and required tools |

The [V6 inventory](../v6/core-inventory.json) provides historical interface context. Guides attach only when the matching V6 metadata fingerprint is present. V6 reads a bounded header prefix. A body-only edit may leave that fingerprint unchanged. These notes describe the reviewed version and cannot prove the deployed script body, enabled state, process health or current settings. They are data only. No script was invoked. Missing or changed headers detach the guide. A failed or truncated capabilities response contributes no Settings candidates.

## Verification

```sh
env HOME=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:tests HAKUSPACE_TEST_ROOT=/home/hakuimaku/hakuspace \
  python3 -m unittest -v test_hakuspace_concepts test_agent_input
```

All ten tests passed on Python 3.14.10. The paired test checked coverage against actual catalog IDs and both guides. Fixtures covered missing and changed sources, failed attestation, weak matches, competing subjects, commands and near misses. Replaying the P0 dataset into `benchmark_results/v7/p2.json` produced the same 46 rows as P1 apart from timing, with 23 passing. Routing is integrated separately in P3.

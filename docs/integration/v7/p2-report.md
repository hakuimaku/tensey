# HakuSpace script guides

## Guide provenance

The English and Vietnamese notes were checked against HakuSpace source revision `0baa1bdc074603fbd0124eacbe629a0e40fadfc2`.

| Concept | Audited source in HakuSpace | Supported facts |
|---|---|---|
| Night Light | `src/core/shared/nightlight_toggle.sh` lines 14–33, 45–88 and `src/core/shared/setting_ctl.py` lines 312–316 | Kelvin configuration, hyprsunset or gammastep, --on applies a setting and --check tests for a process |
| Screenshot | `src/core/shared/screenshot.sh` lines 1–43 | Region selection, --fullscreen, clipboard and required tools |

The [V6 inventory](https://github.com/hakuimaku/tensey/blob/5736439c3e17b2f07a30a34bfaad480637c69cfe/docs/integration/v6/core-inventory.json) provides historical interface context. Guides attach only when the matching V6 metadata fingerprint is present. V6 reads a bounded header prefix. A body-only edit may leave that fingerprint unchanged. These notes describe the reviewed version and cannot prove the deployed script body, enabled state, process health or current settings. They are data only. No script was invoked. Missing or changed headers detach the guide. A failed or truncated capabilities response contributes no Settings candidates.

See the [original retrieval report](https://github.com/hakuimaku/tensey/blob/5736439c3e17b2f07a30a34bfaad480637c69cfe/docs/integration/v7/p2-report.md) for the ranking design and historical checks.

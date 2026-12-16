# V6 integration implementation plan

## Delivered in V6-P0 and V6-K1

1. Record the audited revisions in both worktrees and the separate installed Tensey checkout. Build the script inventory from the deployment catalog and the settings inventory from the active QML catalog and owning controllers.
2. Document the metadata block, role vocabulary, source limits and structured interface ID. Add three comments per eligible source while preserving every original byte.
3. Validate source scope, role, fields, supported version and read limits. Validate basename uniqueness using the same catalog as deployment. Run read-only validation through HakuSpace Doctor for copy and symlink modes, with a tracked regression suite.
4. Verify metadata coverage, syntax, identical Python ASTs and source bodies, copy and symlink fixtures, Doctor's status for stale copies, and standalone Tensey compatibility. Record baseline failures and retain the current release disposition.

## Delivered in V6-K2

1. HakuSpace publishes a checked-in catalog from its existing deployment registry and a per-directory manifest for copy and symlink installs. Doctor verifies the recorded revision and bounded metadata evidence. Rollback and symlink cleanup account for the manifest.
2. Tensey discovers one configured provider and indexes only its owned paths. Exact and bounded set lookups use the existing `hakuspace_info` route. Legacy generic command inspection avoids script help for owned entries. Portable topics retain the packaged source.
3. Isolated fixtures compare the K1 and K2 parsers and exercise every cataloged basename in source, copy and symlink modes. The benchmark separates cold discovery, warm search, exact Agent dispatch and semantic retrieval. See the [K2 report](report.md) and [qualification matrix](qualification-matrix.md).

## Delivered in V6-S1

1. Added a versioned read-only subcommand to the Hikai shell preference controller for ten qualified settings. Definitions reuse the v16 defaults, enum definitions and shared volume limits. Preference provenance and dependency state are reported separately from unverified effective state.
2. Added source and deployment attestations for the fixed controller. Tensey verifies full controller bytes before each invocation and uses bounded transport without accepting tool-supplied paths, arguments or environment overrides.
3. Integrated `hakuspace_settings` into deterministic dispatch and qualified its protocol, retrieval, compatibility and authorization boundaries in isolated fixtures. See the [S1 report](s1-report.md) and [qualification matrix](s1-qualification-matrix.md).

## Delivered in V6-S2.1

1. Qualified read-only Settings v2 observations for the three sound candidates in an isolated Hikai and Niri runtime. Kept S1 v1 responses and all ten read capabilities.
2. Correlated one identified Quickshell instance with the controller digest of the snapshot accepted by its Settings store. Added field-wise draft merge, explicit conflicts and stale UI save rejection through the existing owner path.
3. Qualified source, copy and symlink Settings deployments, strict response handling, deterministic Agent reads and standalone compatibility. See the [S2.1 report](s2.1-report.md) and [matrix](s2.1-qualification-matrix.md).

## V6-S2.2 isolated implementation

1. Start with one provider, one setting per explicit confirmed request, and a curated allowlist of reversible live settings. Use stable IDs and existing controllers.
2. Require validated target and revision, owner lock, scoped confirmation and independent read-back. Exercise stale drafts, parallel reads/writes, external UI changes, interruption, late application, rollback and timeout with unknown outcome.
3. Gate additional providers on an explicit choice and verified apply semantics. Leave config text, commands, arguments, lifecycle operations, installer changes and resource/hardware safeguards outside the initial capability.

S2.2 implements the owner guard, authorization path and revision-bound transaction inside the fixture. It preserves the production read policy and leaves rollback disabled. See the [mutation contract](s2.2-mutation-contract.md) and [S2.2 qualification](s2.2-qualification-matrix.md).

## V6-S2.3 isolated qualification

1. S2.3a qualifies role-specific worker attestation and fixed sealed execution in source, copy and symlink modes. Qualification has a private session activation record and a separate journal. The installed shell defaults to disabled.
2. S2.3b recognizes explicit English and Vietnamese assignments for the three original fields. The CLI requires an exact owner-issued confirmation on the controlling TTY. Deterministic requests use zero inference.
3. S2.3c presents the same owner preview using native Apply and Cancel actions. A private child process carries confirmation and status, keeping the general JSONL v1 transport read-only.

See the [S2.3 report](s2.3-report.md), [qualification matrix](s2.3-qualification-matrix.md), [worker trust policy](s2.3-worker-trust.md) and [confirmation contract](s2.3-confirmation-contract.md).

## Recommended S3 scope

Begin with a separately authorized release and trust review for the same three operations. Qualify the decision to enable a particular local installation, disabling and revocation behavior, updater or restart interleavings, and the current local same-UID policy. Keep broader settings, new compositors, rollback and model-proposed actions outside this initial release review. Broader LLM-assisted evaluation belongs to the separately planned A1/P1 work.

# Reproduce V6-S3.3a in isolated snapshots

Use the two existing canonical repositories. Qualify the patch in a plain Git export. The active canonical HakuSpace checkout also serves desktop symlinks.

```bash
tensey=/mnt/Data/dev/tensey
haku=/home/hakuimaku/hakuspace
scratch=$(mktemp -d)
mkdir -p "$scratch"/{candidate,old-haku,old-tensey,s31-haku,s31-tensey,home,config,cache,data,state,runtime,output}
chmod 700 "$scratch"/{home,runtime}
git -C "$haku" archive f00c9700ff0570006c0a945402f74d52aa5f557a | tar -x -C "$scratch/old-haku"
git -C "$tensey" archive 5dbd4969ea6a8b2e4f30c8e8704674c43495d3e6 | tar -x -C "$scratch/old-tensey"
git -C "$haku" archive fb0055814b410237a6d2771ffaedc8c852803a8c | tar -x -C "$scratch/s31-haku"
git -C "$tensey" archive 0dc94167d27e2466367d922590028fcf48640b70 | tar -x -C "$scratch/s31-tensey"
cp -a "$scratch/old-haku/." "$scratch/candidate/"
git -C "$scratch/candidate" apply --check "$tensey/docs/integration/v6/s3.3a-hakuspace.patch"
git -C "$scratch/candidate" apply "$tensey/docs/integration/v6/s3.3a-hakuspace.patch"

export HOME="$scratch/home" XDG_CONFIG_HOME="$scratch/config" XDG_CACHE_HOME="$scratch/cache"
export XDG_DATA_HOME="$scratch/data" XDG_STATE_HOME="$scratch/state" XDG_RUNTIME_DIR="$scratch/runtime"
export PYTHONDONTWRITEBYTECODE=1
unset DISPLAY WAYLAND_DISPLAY NIRI_SOCKET HYPRLAND_INSTANCE_SIGNATURE MANGO_INSTANCE_SIGNATURE DBUS_SESSION_BUS_ADDRESS
unset HAKU_BIN_DIR TENSEY_HAKUSPACE_SOURCE TENSEY_HAKUSPACE_BIN HAKUSPACE_SETTINGS_QUALIFICATION
export HAKUSPACE_S31_SNAPSHOT="$scratch/s31-haku" TENSEY_S31_SNAPSHOT="$scratch/s31-tensey"

cd "$tensey"
HAKUSPACE_TEST_ROOT="$scratch/candidate" dbus-run-session -- python3 -B -m unittest discover -s tests -v
python3 -B -m evals.run_eval --offline
python3 -B -m evals.audit_hakuspace_settings --hakuspace-root "$HAKUSPACE_S31_SNAPSHOT" --tensey-root "$TENSEY_S31_SNAPSHOT"
env -u HAKUSPACE_TEST_ROOT dbus-run-session -- python3 -B -m unittest discover -s tests -v
dbus-run-session -- python3 -B -m evals.benchmark.hakuspace_s33a \
  --hakuspace-root "$scratch/candidate" --output "$scratch/output"

cd "$scratch/candidate"
(source scripts/variables.sh && registry_core_files | python3 -B scripts/core_metadata.py "$SOURCE_CORE" --check-source-catalog)
TENSEY_TEST_ROOT="$tensey" dbus-run-session -- python3 -B -m unittest discover -s tests -v
HAKUSPACE_THEME_ARTIFACT_DIR="$scratch/tray" dbus-run-session -- bash tests/hikai/settings/test_tray_reload.sh
python3 -B tests/hikai/leftbar/test_contract.py
HAKUSPACE_LEFTBAR_ARTIFACT_DIR="$scratch/leftbar" bash tests/hikai/leftbar/test_runtime.sh
```

Repeat paired and offline Tensey runs with certified CPython 3.12.12 and 3.14.10. Run desktop fixtures in sequence. The benchmark uses real PTYs and a real Hikai confirmation surface with automated local keyboard input. Confirmation-to-persistence and confirmation-to-runtime include only the machine portion after confirmation. Runtime scope is isolated Niri, with the test fixture's dummy audio backend and display. The observed result is configured consumer policy.

To reproduce cross-version verification, run the following from each Tensey checkout with each HakuSpace export as `HAKUSPACE_TEST_ROOT`. The older Tensey source has a historical full-file store comparison that applies to its original guard. Use its wire and deployment tests for cross-version verification of the candidate guard.

```bash
PYTHONPATH=tests dbus-run-session -- python3 -B -m unittest \
  test_hakuspace_settings test_hakuspace_runtime test_hakuspace_confirmed_cli \
  test_hakuspace_v4.SchemaTests.test_wire_order_and_read_only_across_deployment_modes -v
```

From each HakuSpace export, run `TENSEY_TEST_ROOT=<selected-client> PYTHONPATH=tests dbus-run-session -- python3 -B -m unittest test_agent_settings_confirmation -v`. The v4 check reproduces sorted 24/24/2 pages, compares all descriptors and verifies canonical bytes are untouched by reads. Malformed v5 samples and rejected old-controller negotiation are covered by `test_hakuspace_sound_expansion` in the new Tensey source. Owner and worker negative fixtures are in the candidate patch.

[Manifest](manifest.json) · [Raw benchmark results](raw_results.jsonl) · [Summary](summary.json) · [Runtime samples](runtime.json) · [Negative and recovery cases](negative_and_recovery.json) · [Compatibility and protected state](verification.json)

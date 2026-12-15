# Reproduce V6-S3.2 in disposable fixtures

Run from the Tensey checkout with its S3.2 changes. Use local canonical repos for the two historical archives. The commands below operate on ordinary exported files and private test homes. Only apply the patch inside the disposable candidate directory.

```bash
haku=/home/hakuimaku/hakuspace
tensey=/mnt/Data/dev/tensey
scratch=$(mktemp -d)
mkdir -p "$scratch"/{haku-s31,tensey-s31,candidate,output,home,config,cache,data,state,runtime}
chmod 700 "$scratch/runtime"
git -C "$haku" archive fb0055814b410237a6d2771ffaedc8c852803a8c | tar -x -C "$scratch/haku-s31"
git -C "$tensey" archive 0dc94167d27e2466367d922590028fcf48640b70 | tar -x -C "$scratch/tensey-s31"
cp -a "$scratch/haku-s31/." "$scratch/candidate/"
git -C "$scratch/candidate" apply --check "$tensey/docs/integration/v6/s3.2-hakuspace.patch"
git -C "$scratch/candidate" apply "$tensey/docs/integration/v6/s3.2-hakuspace.patch"

export HOME="$scratch/home" XDG_CONFIG_HOME="$scratch/config" XDG_CACHE_HOME="$scratch/cache"
export XDG_DATA_HOME="$scratch/data" XDG_STATE_HOME="$scratch/state" XDG_RUNTIME_DIR="$scratch/runtime"
unset WAYLAND_DISPLAY DISPLAY NIRI_SOCKET DBUS_SESSION_BUS_ADDRESS HAKU_BIN_DIR
unset TENSEY_HAKUSPACE_SOURCE TENSEY_HAKUSPACE_BIN
export HAKUSPACE_TEST_ROOT="$scratch/candidate"
export HAKUSPACE_S31_SNAPSHOT="$scratch/haku-s31" TENSEY_S31_SNAPSHOT="$scratch/tensey-s31"

cd "$tensey"
python3 -B -m evals.audit_hakuspace_settings --hakuspace-root "$scratch/haku-s31" --tensey-root "$scratch/tensey-s31"
python3 -B -m unittest discover -s tests -v
python3 -B -m evals.run_eval --offline
python3 -B -m evals.benchmark.hakuspace_s32 \
  --hakuspace-root "$scratch/candidate" --baseline-hakuspace-root "$scratch/haku-s31" \
  --output "$scratch/output" --inventory "$scratch/output/capability-inventory.json"
env -u HAKUSPACE_TEST_ROOT python3 -B -m unittest discover -s tests -v

cd "$scratch/candidate"
TENSEY_TEST_ROOT="$tensey" python3 -B -m unittest discover -s tests -v
python3 -B tests/hikai/leftbar/test_contract.py
HAKUSPACE_THEME_ARTIFACT_DIR="$scratch/tray" bash tests/hikai/settings/test_tray_reload.sh
HAKUSPACE_LEFTBAR_ARTIFACT_DIR="$scratch/leftbar" bash tests/hikai/leftbar/test_runtime.sh
```

Repeat the paired Tensey unit and offline runs using CPython 3.12.12. The example `python3` is CPython 3.14.10 in the captured run. Full paired coverage uses the system Quickshell, Niri, Labwc and Wayland fixture tools already required by the baseline. Bare unit tests can run without paired sources.

The benchmark swaps all 50 defaults to legal alternative values derived from the frozen inventory, then uses source, copy and symlink instances with private state. Every exact input carries a stable ID. The raw rows record full deterministic Agent latency and the sum of time spent running the provider subprocesses. The pilot comparison interleaves single-probe v1 and v4 negotiation plus detail on the same host. Both fixture checksums and process counts are checked. Timestamps and timing samples vary between runs.

[Manifest](manifest.json) · [Raw results](raw_results.jsonl) · [Summary](summary.json) · [Negative and discovery checks](negative_and_discovery.json) · [Pilot comparison](pilot_comparison.json) · [Protected baseline](protected_baseline.json)

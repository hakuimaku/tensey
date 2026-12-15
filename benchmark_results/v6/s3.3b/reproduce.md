# Reproduce S3.3b qualification

Use HakuSpace baseline `df81df69a97e774f7c9aa915c0c5398ffa07bc4c` and the signed Tensey implementation identified by the manifest. Keep the active configuration and installed Tensey outside the fixture.

From the Tensey checkout, export HakuSpace into a disposable directory and replay the patch. The export has no Git metadata.

```bash
scratch=$(mktemp -d)
mkdir "$scratch/hakuspace"
git -C /home/hakuimaku/hakuspace archive df81df69a97e774f7c9aa915c0c5398ffa07bc4c |
  tar -xf - -C "$scratch/hakuspace"
patch_path="$PWD/docs/integration/v6/s3.3b-hakuspace.patch"
(cd "$scratch/hakuspace" && git apply --check "$patch_path" && git apply "$patch_path")
```

Compare patched file hashes and modes with `manifest.json`. Run desktop suites sequentially. Use a separate HOME, XDG runtime, config, state, data and cache per suite and initialize them outside the active desktop. Remove inherited compositor and provider overrides. Give the XDG runtime directory mode 0700. Use a new private D-Bus for each suite.

```bash
unset DISPLAY WAYLAND_DISPLAY NIRI_SOCKET HYPRLAND_INSTANCE_SIGNATURE MANGO_INSTANCE_SIGNATURE DBUS_SESSION_BUS_ADDRESS
unset HAKUSPACE_SETTINGS_QUALIFICATION HAKUSPACE_HIKAI_SETTINGS_FILE TENSEY_HAKUSPACE_SOURCE TENSEY_HAKUSPACE_BIN HAKU_BIN_DIR
tensey_root=$PWD
private_run() (
  fixture_root=$(mktemp -d "$scratch/session.XXXXXX")
  mkdir -m 700 "$fixture_root"/{home,runtime,config,state,data,cache}
  export HOME="$fixture_root/home" XDG_RUNTIME_DIR="$fixture_root/runtime"
  export XDG_CONFIG_HOME="$fixture_root/config" XDG_STATE_HOME="$fixture_root/state"
  export XDG_DATA_HOME="$fixture_root/data" XDG_CACHE_HOME="$fixture_root/cache"
  dbus-run-session -- "$@"
)
private_run python3 -B -m evals.benchmark.hakuspace_s33b \
  --hakuspace-root "$scratch/hakuspace" --output "$scratch/benchmark"
(cd "$scratch/hakuspace" && TENSEY_TEST_ROOT="$tensey_root" \
  private_run python3 -B -m unittest discover -s tests -v)
HAKUSPACE_TEST_ROOT="$scratch/hakuspace" \
  private_run python3 -B -m unittest discover -s tests -v
python3 -B -m evals.run_eval --offline
```

Repeat the Tensey unit and offline commands with qualified CPython 3.12 and 3.14. The native test fixture operates actual Quickshell UI with a virtual keyboard. The CLI harness owns a real PTY and types the displayed operation code automatically. Recorded machine latency excludes the confirmation interval. No model backend is required.

The benchmark records exact assignments and natural-language assignments separately. Each case verifies the whole persisted document and independently samples the effective runtime after successful persistence. Extra rows cover observations, no-ops, cancellation, loss and recovery, and the single-output Niri work-area probe. The manifest binds the source files and evidence. The [geometry evidence](../../../docs/integration/v6/s3.3b-geometry-evidence.md) describes the reservation limits.

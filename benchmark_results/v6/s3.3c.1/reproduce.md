# Reproduce S3.3c.1 in isolated Niri

Use the Tensey implementation and HakuSpace baseline from the manifest. Replay the HakuSpace patch in an export with no Git metadata.

```bash
scratch=$(mktemp -d)
mkdir "$scratch/hakuspace"
git -C /home/hakuimaku/hakuspace archive 32e1f6b083a88a788665776c710bbbf8c17a5302 |
  tar -xf - -C "$scratch/hakuspace"
patch_path="$PWD/docs/integration/v6/s3.3c.1-hakuspace.patch"
(cd "$scratch/hakuspace" && git apply --check "$patch_path" && git apply "$patch_path")

private_run() (
  fixture_root=$(mktemp -d "$scratch/session.XXXXXX")
  mkdir -m 700 "$fixture_root"/{home,runtime,config,state,data,cache}
  unset DISPLAY WAYLAND_DISPLAY NIRI_SOCKET HYPRLAND_INSTANCE_SIGNATURE MANGO_INSTANCE_SIGNATURE DBUS_SESSION_BUS_ADDRESS
  unset HAKU_BIN_DIR HAKUSPACE_HIKAI_SETTINGS_FILE HAKUSPACE_SETTINGS_QUALIFICATION TENSEY_HAKUSPACE_SOURCE TENSEY_HAKUSPACE_BIN
  unset QT_QPA_PLATFORM QT_QPA_PLATFORMTHEME QT_QPA_PLATFORMTHEME_QT6
  export HOME="$fixture_root/home" XDG_RUNTIME_DIR="$fixture_root/runtime"
  export XDG_CONFIG_HOME="$fixture_root/config" XDG_STATE_HOME="$fixture_root/state"
  export XDG_DATA_HOME="$fixture_root/data" XDG_CACHE_HOME="$fixture_root/cache"
  export PYTHONDONTWRITEBYTECODE=1
  dbus-run-session -- "$@"
)

private_run python3 -B -m evals.benchmark.hakuspace_s33c1 --hakuspace-root "$scratch/hakuspace" --output "$scratch/benchmark"
tensey_root=$PWD
(cd "$scratch/hakuspace" && private_run env TENSEY_TEST_ROOT="$tensey_root" CHROME_LAYOUT_EVIDENCE="$scratch/layout.json" \
   python3 -B -m unittest discover -s tests -v)
private_run env HAKUSPACE_TEST_ROOT="$scratch/hakuspace" python3 -B -m unittest discover -s tests -v
python3 -B -m evals.run_eval --offline
```

Repeat the Tensey suites with qualified CPython 3.12 and 3.14. Run desktop suites sequentially. The CLI fixture confirms on a PTY, and the native fixture sends keyboard input to the actual confirmation window. The machine times exclude the automated confirmation interval. The input mount inventory is fake. The mounted Dock consumer and its filtering logic are the production components.

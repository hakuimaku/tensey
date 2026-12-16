# Reproduce S3.3c.2 Visual Effects qualification

Use the HakuSpace entry and Tensey implementation revisions from the manifest. Replay the exact HakuSpace patch in a disposable source export. The active HakuSpace checkout supplies the desktop through symlinks.

```bash
visual_scratch=$(mktemp -d)
mkdir "$visual_scratch/hakuspace" "$visual_scratch/tensey"
git -C /home/hakuimaku/hakuspace archive df70e6617ed33add2defba83fd43365c993514bb |
    tar -xf - -C "$visual_scratch/hakuspace"
visual_manifest=/mnt/Data/dev/tensey/benchmark_results/v6/s3.3c.2/manifest.json
visual_tensey_commit=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["tensey_implementation"])' "$visual_manifest")
git -C /mnt/Data/dev/tensey archive "$visual_tensey_commit" | tar -xf - -C "$visual_scratch/tensey"
visual_patch=/mnt/Data/dev/tensey/docs/integration/v6/s3.3c.2-hakuspace.patch
(cd "$visual_scratch/hakuspace" && git apply --check "$visual_patch" && git apply "$visual_patch")
```

Verify the replayed files against `patch.reapplied_exact_files` in the manifest, including modes. The controller's existing receipts bind its exact content. Run each desktop suite serially in a fresh private session.

```bash
visual_private() (
    visual_session=$(mktemp -d "$visual_scratch/session.XXXXXXXX")
    mkdir -m 700 "$visual_session/"{home,runtime,config,state,data,cache}
    unset DISPLAY WAYLAND_DISPLAY NIRI_SOCKET HYPRLAND_INSTANCE_SIGNATURE MANGO_INSTANCE_SIGNATURE DBUS_SESSION_BUS_ADDRESS
    unset HAKU_BIN_DIR HAKUSPACE_HIKAI_SETTINGS_FILE HAKUSPACE_SETTINGS_QUALIFICATION TENSEY_HAKUSPACE_SOURCE TENSEY_HAKUSPACE_BIN
    unset QT_QPA_PLATFORM QT_QPA_PLATFORMTHEME QT_QPA_PLATFORMTHEME_QT6
    env HOME="$visual_session/home" XDG_RUNTIME_DIR="$visual_session/runtime" XDG_CONFIG_HOME="$visual_session/config" \
        XDG_STATE_HOME="$visual_session/state" XDG_DATA_HOME="$visual_session/data" XDG_CACHE_HOME="$visual_session/cache" \
        PYTHONDONTWRITEBYTECODE=1 dbus-run-session -- "$@"
)

(cd "$visual_scratch/tensey" && visual_private python3 -B -m evals.benchmark.hakuspace_s33c2 \
    --hakuspace-root "$visual_scratch/hakuspace" --output "$visual_scratch/visual-matrix")

(cd "$visual_scratch/hakuspace" && visual_private env TENSEY_TEST_ROOT="$visual_scratch/tensey" \
    VISUAL_DOCK_EVIDENCE="$visual_scratch/dock.json" VISUAL_SAFETY_EVIDENCE="$visual_scratch/safety.json" \
    python3 -B -m unittest discover -s tests -v)
(cd "$visual_scratch/tensey" && visual_private env HAKUSPACE_TEST_ROOT="$visual_scratch/hakuspace" \
    HAKUSPACE_HISTORY_ROOT=/home/hakuimaku/hakuspace python3 -B -m unittest discover -s tests -v)
(cd "$visual_scratch/tensey" && visual_private python3 -B -m evals.run_eval --offline)
```

Export the historical HakuSpace and Tensey S3.1 inputs named in `tests/test_hakuspace_settings_inventory.py` when using Git-free test snapshots and supply them through `HAKUSPACE_S31_SNAPSHOT` and `TENSEY_S31_SNAPSHOT`. Repeat the paired unit and offline evaluation runs with certified CPython 3.12.12 and 3.14.10. The confirmation fixtures send real terminal or Wayland keyboard input. They do not represent human reaction times. Read-only lost-response recovery sometimes lacks inference telemetry and records it as unavailable.

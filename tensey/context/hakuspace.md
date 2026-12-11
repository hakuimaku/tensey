## overview
HakuSpace is an Arch Linux (yay/pacman) Wayland dotfiles & desktop shell suite for Hyprland, Niri, MangoWM, and Labwc.
It has two switchable shell modes: **Hikai** (Quickshell) and **Classic** (Waybar + Rofi + SwayNC).
Uses hybrid deployment (Deep Symlink or Copy). Personal overrides live in `~/hakucfg/` and are preserved on updates.

## modes
- **Hikai**: native Quickshell (topbar/leftbar, dock, HakuMenu, dashboard, wallpaper/video, lock screen).
- **Classic**: Waybar (9 wallpaper-synced schemes) + Rofi + SwayNC + Hyprlock.
- Switch: `backend_switcher.sh`, `haku_backend.sh set hikai|classic`, or `haku_backend.sh --toggle` (in `~/.local/bin/`).

## scripts
Core scripts in `src/core/` are deployed flat to `$HAKU_BIN_DIR` (`~/.local/bin`), organized into 5 roles:
- `facade/`: hotkey/CLI entrypoints (`haku.sh`, `hakumenu.sh`, `launcher.sh`, `wallpaper_select.sh`, `record.sh`, `backend_switcher.sh`).
- `shared/`: cross-shell backends (`haku_backend.sh`, `theme_ctl.sh`, `wallpaper_ctl.sh`, `power_ctl.sh`, `record_ctl.sh`).
- `hikai/`: Quickshell controllers (`qs_supervisor.sh`, `hikai_settings_ctl.py`, `hikai_agent_ctl.py`, `dockbar_ctl.sh`).
- `classic/`: Waybar/Rofi/SwayNC adapters (`waybar_ctl.sh`, `appbar_ctl.sh`, `*_rofi.sh`).
- `lib/`: shared sourced libs (`haku_state.*`, `haku_cache.*`, `haku_theme.sh`).

## configs
Deployed from `src/home/` to `$HOME`:
- `~/.config/`: `hypr`, `niri`, `mango`, `labwc`, `quickshell`, `waybar`, `rofi`, `swaync`, `kitty`, `fish`, `starship.toml`, `btop`, `cava`, `fastfetch`, `mpv`, `gtk-3.0`, `Thunar`, `xfce4`, `systemd`, `xdg-desktop-portal`, `mimeapps.list`.
- `$HOME`: `.zshrc`, `.nanorc`, `.themes/`, `.local/`, `Templates/`.
- `ONCE_CONFIGS`: copied once on install, skipped by `update.sh` (e.g. Thunar, btop).
- `~/hakucfg/`: user overrides (`setting.sh`, `config/*`, `wm/*-custom.*`).

## management
Root scripts in `~/hakuspace`:
- `./install.sh`: full setup (WM, Symlink/Copy, packages, deploy, `~/hakucfg`).
- `./update.sh`: pull (`main`/tag), backup to `~/.backup/`, resync, migrate state, keep `ONCE_CONFIGS` & `~/hakucfg`.
- `./link.sh [mod|--all]` & `./unlink.sh --all <wm>`: modular symlink management.
- `./packages.sh [group]`: install package groups from `src/packages/pkg-*.txt`.
- `./doctor.sh` (read-only symlink/state check), `./rollback.sh` (restore `~/.backup/`), `./scripts/setup.sh`, `./scripts/assets.sh`.

## keybindings
- `SUPER + Space`: Launcher | `SUPER + Q`: Kitty | `SUPER + C`: Close | `SUPER + E`/`B`: Files/Browser
- `SUPER + TAB`: HakuMenu | `SUPER + N`: Notifications | `SUPER + V`/`/`: Clipboard/Emoji
- `SUPER + P`/`K`: Screenshot/Record | `SUPER + Y`: Wallpaper/Theme | `SUPER + T`: Cava
- `SUPER + Z`/`SHIFT + Z`: Taskbar/Bar mode | `SUPER + SHIFT + E`/`Q`: Exit/Power | `SUPER + 1..9`: Workspaces

## troubleshooting
- Hikai won't start: `~/.local/bin/haku_backend.sh --verify` or `--recover` (back to Classic).
- Logs: `${XDG_RUNTIME_DIR}/hakuspace/` (runtime) and `~/hakuspace/log/` (install/update).
- Broken/overwritten symlinks: run `./doctor.sh` or restore with `./rollback.sh`.

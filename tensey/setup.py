"""Environment verification (doctor) and setup/model provisioning for tensey."""

from __future__ import annotations

import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from tensey.config import (
    MODEL_FILES,
    VALID_LEVELS,
    VALID_MODELS,
    TenseyConfig,
    get_default_env_file,
    load_config,
)
from tensey.hardware import check_hardware
from tensey.llm_client import LlamaServerClient


MODEL_DOWNLOAD_URLS: dict[str, str] = {
    "1.5b": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "3b": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
    "7b": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf",
}

_DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def resolve_model_download_url(model_id: str) -> str:
    """Resolve the GGUF download URL for a model ID, respecting TENSEY_MODEL_BASE_URL."""
    if model_id not in MODEL_FILES:
        valid = ", ".join(VALID_MODELS)
        raise ValueError(f"Unknown model {model_id!r}. Valid models: {valid}")
    base_url = os.environ.get("TENSEY_MODEL_BASE_URL", "").strip()
    if base_url:
        return f"{base_url.rstrip('/')}/{MODEL_FILES[model_id]}"
    return MODEL_DOWNLOAD_URLS[model_id]


def run_doctor(
    config: TenseyConfig,
    *,
    env_file: Path | None = None,
) -> dict[str, Any]:
    """Inspect config, llama-server, installed GGUF models, hardware, and capabilities."""
    resolved_env_file = env_file if env_file is not None else get_default_env_file()
    models_dir = config.profile.model_path.parent
    storage_dir = models_dir.parent

    models: list[dict[str, Any]] = []
    for model_id in VALID_MODELS:
        filename = MODEL_FILES[model_id]
        model_path = models_dir / filename
        installed = model_path.is_file() and model_path.stat().st_size > 0
        size_mb = round(model_path.stat().st_size / (1024 * 1024), 1) if installed else 0.0
        models.append(
            {
                "id": model_id,
                "filename": filename,
                "path": str(model_path),
                "installed": installed,
                "size_mb": size_mb,
                "active": model_id == config.profile.model,
            }
        )

    hw = check_hardware(config.max_temp_c, config.min_avail_ram_mb)
    client = LlamaServerClient(config)
    server_bin_exists = config.server_bin.exists()
    any_model_installed = any(m["installed"] for m in models)
    active_model_installed = any(m["installed"] and m["active"] for m in models)

    issues: list[dict[str, str]] = []
    if not resolved_env_file.is_file():
        issues.append(
            {
                "code": "MISSING_ENV_FILE",
                "severity": "warning",
                "message": f"Config file not found at {resolved_env_file}.",
            }
        )
    if not server_bin_exists:
        issues.append(
            {
                "code": "MISSING_SERVER_BIN",
                "severity": "error",
                "message": f"llama-server binary not found at {config.server_bin}.",
            }
        )
    if not any_model_installed:
        issues.append(
            {
                "code": "NO_MODELS_INSTALLED",
                "severity": "error",
                "message": f"No GGUF models found in {models_dir}.",
            }
        )
    elif not active_model_installed:
        issues.append(
            {
                "code": "ACTIVE_MODEL_MISSING",
                "severity": "warning",
                "message": f"Active model {config.profile.model!r} is not installed at {config.profile.model_path}.",
            }
        )
    if not hw.can_run_local:
        issues.append(
            {
                "code": "HARDWARE_GUARD",
                "severity": "warning",
                "message": hw.reason,
            }
        )

    ready = bool(server_bin_exists and any_model_installed)
    return {
        "ready": ready,
        "env_file": str(resolved_env_file),
        "env_exists": resolved_env_file.is_file(),
        "storage_dir": str(storage_dir),
        "defaults": {
            "model": config.profile.model,
            "level": config.profile.level,
            "profile": config.profile.name,
        },
        "levels": list(VALID_LEVELS),
        "models": models,
        "server": {
            "bin_path": str(config.server_bin),
            "bin_exists": server_bin_exists,
            "healthy": client.health(),
            "pid": client.read_pid(),
            "active_profile": client.read_active_profile(),
            "url": config.base_url,
        },
        "hardware": asdict(hw),
        "capabilities": {
            "chat_conversations": True,
            "conversation_use_with_transcript": True,
            "conversation_titles": True,
            "gio_trash": shutil.which("gio") is not None,
            "phases": ["read_only", "confirm_required"],
        },
        "issues": issues,
    }


def _update_env_file(
    env_file: Path,
    updates: dict[str, str],
    *,
    create_defaults: dict[str, str],
) -> bool:
    """Create or selectively update KEY=VALUE entries in an env file without losing comments."""
    env_file.parent.mkdir(parents=True, exist_ok=True)
    if not env_file.is_file():
        lines = [
            "# tensey configuration (auto-generated by `tensey setup`)",
            "# CLI flags (--model, --level, --max-steps) and process env vars take precedence.",
            "",
        ]
        merged = {**create_defaults, **updates}
        for key, value in merged.items():
            lines.append(f"{key}={value}")
        env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return True

    if not updates:
        return False

    existing_lines = env_file.read_text(encoding="utf-8").splitlines()
    remaining = dict(updates)
    new_lines: list[str] = []
    changed = False

    for raw in existing_lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            check = stripped[len("export ") :].strip() if stripped.startswith("export ") else stripped
            key = check.split("=", 1)[0].strip()
            if key in remaining:
                new_val = remaining.pop(key)
                replacement = f"{key}={new_val}"
                if raw != replacement:
                    changed = True
                new_lines.append(replacement)
                continue
        new_lines.append(raw)

    if remaining:
        changed = True
        for key, value in remaining.items():
            new_lines.append(f"{key}={value}")

    if changed:
        env_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return changed


def _download_file_atomic(
    url: str,
    target_path: Path,
    *,
    model_id: str,
    emit: Callable[..., None],
    timeout_s: float = 30.0,
) -> int:
    """Stream-download a model file into `<target>.part` and atomically replace target."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = target_path.with_name(f"{target_path.name}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "tensey/0.1.0"})

    downloaded = 0
    last_percent = -1.0
    last_emit_t = 0.0

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_len = resp.headers.get("Content-Length")
            total_bytes = int(raw_len) if raw_len and raw_len.isdigit() else None
            with part_path.open("wb") as fh:
                while True:
                    chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    percent = (
                        round((downloaded / total_bytes) * 100.0, 1)
                        if total_bytes and total_bytes > 0
                        else None
                    )
                    should_emit = (
                        (now - last_emit_t >= 0.4)
                        or (percent is not None and percent - last_percent >= 1.0)
                        or (total_bytes is not None and downloaded >= total_bytes)
                    )
                    if should_emit:
                        emit(
                            "setup_progress",
                            step="download",
                            model=model_id,
                            downloaded_bytes=downloaded,
                            total_bytes=total_bytes,
                            percent=percent,
                        )
                        last_emit_t = now
                        if percent is not None:
                            last_percent = percent

        if downloaded <= 0:
            raise RuntimeError(f"Downloaded empty file from {url}")
        os.replace(part_path, target_path)
        return downloaded
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError, RuntimeError):
        part_path.unlink(missing_ok=True)
        raise


def run_setup(
    config: TenseyConfig,
    *,
    env_file: Path | None = None,
    storage_dir: Path | None = None,
    server_bin: Path | None = None,
    model: str | None = None,
    level: str | None = None,
    download_models: list[str] | None = None,
    event_fn: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Initialize config, create model storage directories, optionally download models, and verify."""

    def _emit(event: str, **payload: Any) -> None:
        if event_fn is not None:
            event_fn(event, payload)

    resolved_env_file = env_file if env_file is not None else get_default_env_file()
    effective_storage = storage_dir if storage_dir is not None else config.profile.model_path.parent.parent
    effective_models_dir = effective_storage / "models"
    actions: list[str] = []

    if model is not None and model not in VALID_MODELS:
        valid = ", ".join(VALID_MODELS)
        raise ValueError(f"Unknown model {model!r}. Valid models: {valid}")
    if level is not None and level not in VALID_LEVELS:
        valid = ", ".join(VALID_LEVELS)
        raise ValueError(f"Unknown level {level!r}. Valid levels: {valid}")

    requested_downloads = list(dict.fromkeys(download_models or []))
    for model_id in requested_downloads:
        if model_id not in MODEL_FILES:
            valid = ", ".join(VALID_MODELS)
            raise ValueError(f"Unknown model {model_id!r}. Valid models: {valid}")

    _emit("setup_step", step="config", status="running", message=f"Checking config at {resolved_env_file}")
    updates: dict[str, str] = {}
    if storage_dir is not None:
        updates["TENSEY_STORAGE_DIR"] = str(effective_storage)
    if server_bin is not None:
        updates["TENSEY_LLAMA_SERVER"] = str(server_bin)
    if model is not None:
        updates["TENSEY_MODEL"] = model
    if level is not None:
        updates["TENSEY_LEVEL"] = level

    create_defaults = {
        "TENSEY_STORAGE_DIR": str(effective_storage),
        "TENSEY_MODEL": model or config.profile.model,
        "TENSEY_LEVEL": level or config.profile.level,
        "TENSEY_HOST": config.host,
        "TENSEY_PORT": str(config.port),
        "TENSEY_MAX_TEMP_C": str(config.max_temp_c),
        "TENSEY_MIN_AVAIL_RAM_MB": str(config.min_avail_ram_mb),
    }
    if server_bin is not None or config.server_bin.exists():
        create_defaults["TENSEY_LLAMA_SERVER"] = str(server_bin or config.server_bin)

    env_existed = resolved_env_file.is_file()
    env_changed = _update_env_file(resolved_env_file, updates, create_defaults=create_defaults)
    if not env_existed:
        actions.append(f"created_env:{resolved_env_file}")
    elif env_changed:
        actions.append(f"updated_env:{resolved_env_file}")
    _emit("setup_step", step="config", status="done", message="Configuration ready")

    _emit("setup_step", step="dirs", status="running", message=f"Ensuring {effective_models_dir}")
    effective_models_dir.mkdir(parents=True, exist_ok=True)
    actions.append(f"ensured_dir:{effective_models_dir}")
    _emit("setup_step", step="dirs", status="done", message="Model directory ready")

    for model_id in requested_downloads:
        target_path = effective_models_dir / MODEL_FILES[model_id]
        if target_path.is_file() and target_path.stat().st_size > 0:
            actions.append(f"model_exists:{model_id}")
            _emit(
                "setup_step",
                step="download",
                model=model_id,
                status="skipped",
                message=f"Model {model_id} already installed",
            )
            continue

        url = resolve_model_download_url(model_id)
        _emit(
            "setup_step",
            step="download",
            model=model_id,
            status="running",
            message=f"Downloading {model_id} from {url}",
        )
        size_bytes = _download_file_atomic(url, target_path, model_id=model_id, emit=_emit)
        actions.append(f"downloaded_model:{model_id}:{size_bytes}")
        _emit(
            "setup_step",
            step="download",
            model=model_id,
            status="done",
            message=f"Downloaded {model_id}",
        )

    _emit("setup_step", step="verify", status="running", message="Verifying environment")
    reloaded = load_config(model=model, level=level, env_file=resolved_env_file)
    doctor = run_doctor(reloaded, env_file=resolved_env_file)
    _emit("setup_step", step="verify", status="done", message="Verification complete", ready=doctor["ready"])

    return {
        "actions": actions,
        "doctor": doctor,
    }

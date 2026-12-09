"""Configuration and model profiles for tensey."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from tensey.hardware import detect_physical_cores


def get_default_env_file() -> Path:
    """Return the user-scoped config .env path (~/.config/tensey/.env)."""
    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return xdg_config / "tensey" / ".env"


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without external dependencies."""
    if not path.is_file():
        return {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}

    values: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key] = val
    return values


def _env_get(key: str, default: str | None, file_env: dict[str, str]) -> str | None:
    if key in os.environ:
        return os.environ[key]
    if key in file_env:
        return file_env[key]
    return default


def get_default_storage_dir(file_env: dict[str, str] | None = None) -> Path:
    """Resolve storage directory from TENSEY_STORAGE_DIR or XDG_DATA_HOME/tensey."""
    env_map = file_env or {}
    if env_dir := _env_get("TENSEY_STORAGE_DIR", None, env_map):
        return Path(env_dir)
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    return xdg_data / "tensey"


def get_default_threads(file_env: dict[str, str] | None = None) -> int:
    """Resolve thread count from TENSEY_THREADS or physical CPU cores capped at 6."""
    env_map = file_env or {}
    if raw_threads := _env_get("TENSEY_THREADS", None, env_map):
        threads = int(raw_threads)
        if threads < 1:
            raise ValueError("TENSEY_THREADS must be at least 1")
        return threads
    return min(6, max(1, detect_physical_cores()))


@dataclass(frozen=True)
class ModelProfile:
    """Inference profile tuned for local CPU bandwidth and thermal limits."""

    name: str
    model_path: Path
    threads: int
    ctx_size: int
    max_tokens: int


@dataclass(frozen=True)
class TenseyConfig:
    """Runtime configuration for tensey."""

    server_bin: Path
    host: str
    port: int
    profile: ModelProfile
    max_temp_c: float
    min_avail_ram_mb: int
    pid_file: Path
    state_file: Path
    log_file: Path
    request_timeout_s: float = 60.0
    startup_timeout_s: float = 30.0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def get_profiles(
    storage_dir: Path | None = None,
    threads: int | None = None,
) -> dict[str, ModelProfile]:
    """Return built-in model profiles under the configured storage directory."""
    models_dir = (storage_dir or get_default_storage_dir()) / "models"
    resolved_threads = threads if threads is not None else get_default_threads()
    return {
        "fast": ModelProfile(
            name="fast",
            model_path=models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            threads=resolved_threads,
            ctx_size=2048,
            max_tokens=200,
        ),
        "balanced": ModelProfile(
            name="balanced",
            model_path=models_dir / "qwen2.5-3b-instruct-q4_k_m.gguf",
            threads=resolved_threads,
            ctx_size=2048,
            max_tokens=200,
        ),
    }


def load_config(profile_name: str = "fast", env_file: Path | None = None) -> TenseyConfig:
    """Build TenseyConfig for the requested profile name.

    Reads defaults from ~/.config/tensey/.env when present; process environment
    variables always take precedence over file values.
    """
    file_env = load_env_file(env_file if env_file is not None else get_default_env_file())
    storage_dir = get_default_storage_dir(file_env)
    threads = get_default_threads(file_env)
    profiles = get_profiles(storage_dir=storage_dir, threads=threads)
    if profile_name not in profiles:
        valid = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown profile {profile_name!r}. Valid profiles: {valid}")

    runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "tensey"
    local_server = storage_dir / "llama.cpp" / "build" / "bin" / "llama-server"
    if env_server := _env_get("TENSEY_LLAMA_SERVER", None, file_env):
        server_bin = Path(env_server)
    elif local_server.exists():
        server_bin = local_server
    elif which_server := shutil.which("llama-server"):
        server_bin = Path(which_server)
    else:
        server_bin = local_server

    startup_timeout_s = float(_env_get("TENSEY_STARTUP_TIMEOUT_S", "30.0", file_env) or "30.0")
    request_timeout_s = float(_env_get("TENSEY_REQUEST_TIMEOUT_S", "60.0", file_env) or "60.0")
    if startup_timeout_s <= 0:
        raise ValueError("TENSEY_STARTUP_TIMEOUT_S must be positive")
    if request_timeout_s <= 0:
        raise ValueError("TENSEY_REQUEST_TIMEOUT_S must be positive")

    return TenseyConfig(
        server_bin=server_bin,
        host=_env_get("TENSEY_HOST", "127.0.0.1", file_env) or "127.0.0.1",
        port=int(_env_get("TENSEY_PORT", "8089", file_env) or "8089"),
        profile=profiles[profile_name],
        max_temp_c=float(_env_get("TENSEY_MAX_TEMP_C", "82.0", file_env) or "82.0"),
        min_avail_ram_mb=int(_env_get("TENSEY_MIN_AVAIL_RAM_MB", "3072", file_env) or "3072"),
        pid_file=runtime_dir / "llama-server.pid",
        state_file=runtime_dir / "server-state.json",
        log_file=runtime_dir / "llama-server.log",
        request_timeout_s=request_timeout_s,
        startup_timeout_s=startup_timeout_s,
    )

"""Configuration and model profiles for tensey."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


def get_default_storage_dir() -> Path:
    """Resolve storage directory from TENSEY_STORAGE_DIR or XDG_DATA_HOME/tensey."""
    if env_dir := os.environ.get("TENSEY_STORAGE_DIR"):
        return Path(env_dir)
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    return xdg_data / "tensey"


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

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def get_profiles(storage_dir: Path | None = None) -> dict[str, ModelProfile]:
    """Return built-in model profiles under the configured storage directory."""
    models_dir = (storage_dir or get_default_storage_dir()) / "models"
    return {
        "fast": ModelProfile(
            name="fast",
            model_path=models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            threads=6,
            ctx_size=2048,
            max_tokens=200,
        ),
        "balanced": ModelProfile(
            name="balanced",
            model_path=models_dir / "qwen2.5-3b-instruct-q4_k_m.gguf",
            threads=6,
            ctx_size=2048,
            max_tokens=200,
        ),
    }


def load_config(profile_name: str = "fast") -> TenseyConfig:
    """Build TenseyConfig for the requested profile name."""
    profiles = get_profiles()
    if profile_name not in profiles:
        valid = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown profile {profile_name!r}. Valid profiles: {valid}")

    runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "tensey"
    storage_dir = get_default_storage_dir()
    local_server = storage_dir / "llama.cpp" / "build" / "bin" / "llama-server"
    if env_server := os.environ.get("TENSEY_LLAMA_SERVER"):
        server_bin = Path(env_server)
    elif local_server.exists():
        server_bin = local_server
    elif which_server := shutil.which("llama-server"):
        server_bin = Path(which_server)
    else:
        server_bin = local_server
    return TenseyConfig(
        server_bin=server_bin,
        host=os.environ.get("TENSEY_HOST", "127.0.0.1"),
        port=int(os.environ.get("TENSEY_PORT", "8089")),
        profile=profiles[profile_name],
        max_temp_c=float(os.environ.get("TENSEY_MAX_TEMP_C", "82.0")),
        min_avail_ram_mb=int(os.environ.get("TENSEY_MIN_AVAIL_RAM_MB", "3072")),
        pid_file=runtime_dir / "llama-server.pid",
        state_file=runtime_dir / "server-state.json",
        log_file=runtime_dir / "llama-server.log",
    )

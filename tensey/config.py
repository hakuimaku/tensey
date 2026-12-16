"""Configuration and model profiles for tensey."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from tensey.hardware import detect_physical_cores
from tensey.models import MODELS, PROFILE_LEVELS, ModelSpec, get_profile_defaults, resolve_model_id
from tensey.server_runtime import PARALLEL_SLOTS, http_url, profile_signature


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


def get_default_threads(
    file_env: dict[str, str] | None = None,
    *,
    cap: int | None = 6,
) -> int:
    """Resolve thread count from TENSEY_THREADS or physical CPU cores (optionally capped)."""
    env_map = file_env or {}
    if raw_threads := _env_get("TENSEY_THREADS", None, env_map):
        threads = int(raw_threads)
        if threads < 1:
            raise ValueError("TENSEY_THREADS must be at least 1")
        return threads
    cores = max(1, detect_physical_cores())
    return min(cap, cores) if cap is not None else cores


VALID_MODELS = tuple(MODELS)
VALID_LEVELS = PROFILE_LEVELS
VALID_PERSONA_MODES = ("auto", "on", "off")
CONTEXT_RESERVE_TOKENS = 1

MODEL_FILES = {model_id: spec.filename for model_id, spec in MODELS.items()}

@dataclass(frozen=True)
class ModelProfile:
    """Inference profile defined by (model, level) tuned for local CPU/RAM limits."""

    name: str
    model: str
    level: str
    model_path: Path
    threads: int
    ctx_size: int
    max_tokens: int
    chat_max_tokens: int
    max_steps: int = 3
    max_tool_output_chars: int = 1200
    max_history_chars: int = 2400
    request_timeout_s: float = 60.0
    startup_timeout_s: float = 30.0
    gpu_layers: int = 0
    global_gpu_layers: int | None = None
    model_gpu_layers: int | None = None

    @property
    def gpu_configuration(self) -> dict[str, int | str | None]:
        source = "default"
        if self.model_gpu_layers is not None:
            source = "model_override"
        elif self.global_gpu_layers is not None:
            source = "global"
        return {
            "model": self.model,
            "global_layers": self.global_gpu_layers,
            "model_override_layers": self.model_gpu_layers,
            "effective_layers": self.gpu_layers,
            "configuration_source": source,
        }

    @property
    def model_spec(self) -> ModelSpec:
        return MODELS[self.model]

    @property
    def server_signature(self) -> dict[str, object]:
        """Server-side parameters that require restarting llama-server when changed."""
        return profile_signature(
            self.model_path, self.ctx_size, self.threads, PARALLEL_SLOTS, self.model_spec.server_args,
            self.gpu_layers,
        )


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
    persona_mode: str = "auto"
    open_tools: bool = False
    hakuspace_source: str | None = None
    hakuspace_bin: str | None = None
    hakuspace_settings_llm_assist: bool = False

    @property
    def base_url(self) -> str:
        return http_url(self.host, self.port)


def _env_positive_int(key: str, default: int, file_env: dict[str, str]) -> int:
    raw = _env_get(key, None, file_env)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if value < 1:
        raise ValueError(f"{key} must be at least 1")
    return value


def _env_gpu_layers(key: str, file_env: dict[str, str]) -> int | None:
    raw = _env_get(key, None, file_env)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be a non-negative integer") from exc
    if value < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return value


def get_profile(
    model: str = "balanced",
    level: str = "medium",
    *,
    storage_dir: Path | None = None,
    file_env: dict[str, str] | None = None,
    threads: int | None = None,
) -> ModelProfile:
    """Build a ModelProfile for the given (model, level) pair with optional env overrides."""
    model = resolve_model_id(model)
    spec = MODELS[model]
    defaults = get_profile_defaults(model, level)

    env_map = file_env or {}
    global_gpu_layers = _env_gpu_layers("TENSEY_GPU_LAYERS", env_map)
    model_gpu_layers = _env_gpu_layers(f"TENSEY_{model.upper()}_GPU_LAYERS", env_map)
    models_dir = (storage_dir or get_default_storage_dir(env_map)) / "models"
    resolved_threads = threads if threads is not None else get_default_threads(env_map, cap=defaults.threads_cap)
    ctx_size = _env_positive_int("TENSEY_CTX_SIZE", defaults.ctx_size, env_map)
    max_tokens = _env_positive_int("TENSEY_MAX_TOKENS", defaults.max_tokens, env_map)
    chat_default = max_tokens if _env_get("TENSEY_MAX_TOKENS", None, env_map) else defaults.chat_max_tokens
    chat_max_tokens = _env_positive_int("TENSEY_CHAT_MAX_TOKENS", chat_default, env_map)
    for setting, output_tokens in (("TENSEY_MAX_TOKENS", max_tokens), ("TENSEY_CHAT_MAX_TOKENS", chat_max_tokens)):
        if ctx_size - output_tokens - CONTEXT_RESERVE_TOKENS < 1:
            raise ValueError(f"{setting} leaves no input space in TENSEY_CTX_SIZE={ctx_size}")

    return ModelProfile(
        name=f"{model}/{level}",
        model=model,
        level=level,
        model_path=models_dir / spec.filename,
        threads=resolved_threads,
        ctx_size=ctx_size,
        max_tokens=max_tokens,
        chat_max_tokens=chat_max_tokens,
        max_steps=_env_positive_int("TENSEY_MAX_STEPS", defaults.max_steps, env_map),
        max_tool_output_chars=_env_positive_int("TENSEY_MAX_TOOL_OUTPUT_CHARS", defaults.max_tool_output_chars, env_map),
        max_history_chars=_env_positive_int("TENSEY_MAX_HISTORY_CHARS", defaults.max_history_chars, env_map),
        request_timeout_s=defaults.request_timeout_s,
        startup_timeout_s=defaults.startup_timeout_s,
        gpu_layers=model_gpu_layers if model_gpu_layers is not None else (global_gpu_layers or 0),
        global_gpu_layers=global_gpu_layers,
        model_gpu_layers=model_gpu_layers,
    )


def load_config(
    model: str | None = None,
    level: str | None = None,
    env_file: Path | None = None,
) -> TenseyConfig:
    """Build TenseyConfig for the requested (model, level) pair.

    Reads defaults from ~/.config/tensey/.env when present; CLI arguments take
    precedence for model/level, and process environment variables always take
    precedence over file values.
    """
    file_env = load_env_file(env_file if env_file is not None else get_default_env_file())
    resolved_model = model if model is not None else (_env_get("TENSEY_MODEL", "balanced", file_env) or "balanced")
    resolved_level = level if level is not None else (_env_get("TENSEY_LEVEL", "medium", file_env) or "medium")
    storage_dir = get_default_storage_dir(file_env)
    profile = get_profile(model=resolved_model, level=resolved_level, storage_dir=storage_dir, file_env=file_env)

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

    raw_startup = _env_get("TENSEY_STARTUP_TIMEOUT_S", None, file_env)
    raw_request = _env_get("TENSEY_REQUEST_TIMEOUT_S", None, file_env)
    startup_timeout_s = float(raw_startup) if raw_startup else profile.startup_timeout_s
    request_timeout_s = float(raw_request) if raw_request else profile.request_timeout_s
    if startup_timeout_s <= 0:
        raise ValueError("TENSEY_STARTUP_TIMEOUT_S must be positive")
    if request_timeout_s <= 0:
        raise ValueError("TENSEY_REQUEST_TIMEOUT_S must be positive")

    persona_mode = (_env_get("TENSEY_PERSONA", "auto", file_env) or "auto").strip().lower()
    if persona_mode not in VALID_PERSONA_MODES:
        valid = ", ".join(VALID_PERSONA_MODES)
        raise ValueError(f"Unknown TENSEY_PERSONA {persona_mode!r}. Valid values: {valid}")

    return TenseyConfig(
        server_bin=server_bin,
        host=_env_get("TENSEY_HOST", "127.0.0.1", file_env) or "127.0.0.1",
        port=int(_env_get("TENSEY_PORT", "8089", file_env) or "8089"),
        profile=profile,
        max_temp_c=float(_env_get("TENSEY_MAX_TEMP_C", "82.0", file_env) or "82.0"),
        min_avail_ram_mb=int(_env_get("TENSEY_MIN_AVAIL_RAM_MB", "3072", file_env) or "3072"),
        pid_file=runtime_dir / "llama-server.pid",
        state_file=runtime_dir / "server-state.json",
        log_file=runtime_dir / "llama-server.log",
        request_timeout_s=request_timeout_s,
        startup_timeout_s=startup_timeout_s,
        persona_mode=persona_mode,
        open_tools=(_env_get("TENSEY_OPEN_TOOLS", "off", file_env) or "off").strip().lower()
        in ("1", "true", "on", "yes"),
        hakuspace_source=_env_get("TENSEY_HAKUSPACE_SOURCE", None, file_env) or None,
        hakuspace_bin=_env_get("TENSEY_HAKUSPACE_BIN", None, file_env) or None,
        hakuspace_settings_llm_assist=(
            (_env_get("TENSEY_EXPERIMENTAL_HAKUSPACE_SETTINGS_ASSIST", "off", file_env) or "off")
            .strip()
            .lower()
            in ("1", "true", "on", "yes")
        ),
    )

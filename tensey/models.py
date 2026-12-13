"""Text inference checkpoints and their capability tiers."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


PROFILE_LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class ProfileDefaults:
    threads_cap: int | None
    ctx_size: int
    max_tokens: int
    chat_max_tokens: int
    max_steps: int
    max_tool_output_chars: int
    max_history_chars: int
    request_timeout_s: float
    startup_timeout_s: float


@dataclass(frozen=True)
class ModelSpec:
    checkpoint: str
    repository: str
    revision: str
    filename: str
    size_bytes: int
    sha256: str
    architecture: str
    license: str
    disable_thinking: bool
    chat_temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    overhead_mib: int
    context_kib_per_token: int
    aliases: tuple[str, ...]
    quantization: str
    # None preserves the unrestricted expanded-context policy.
    expanded_agent_context_levels: frozenset[str] | None
    profiles: Mapping[str, ProfileDefaults] = field(hash=False)

    def __post_init__(self) -> None:
        profiles = dict(self.profiles)
        if profiles.keys() != set(PROFILE_LEVELS):
            raise ValueError(f"{self.checkpoint} profiles must define exactly {', '.join(PROFILE_LEVELS)}")
        levels = self.expanded_agent_context_levels
        if levels is not None and not levels.issubset(profiles):
            raise ValueError(f"{self.checkpoint} has unknown expanded Agent context levels")
        object.__setattr__(self, "profiles", MappingProxyType(profiles))

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repository}/resolve/{self.revision}/{self.filename}"

    @property
    def server_args(self) -> tuple[str, ...]:
        text_args = ("--jinja", "--no-mmproj")
        if self.disable_thinking:
            return (*text_args, "--reasoning", "off", "--reasoning-budget", "0")
        return text_args

    @property
    def sampling(self) -> dict[str, int | float]:
        return {"top_p": self.top_p, "top_k": self.top_k, "repeat_penalty": self.repeat_penalty, "min_p": 0.0}


# Overheads leave room above measured medium-profile RSS, including graph and load buffers.
MODELS = {
    "fast": ModelSpec(
        checkpoint="LiquidAI/LFM3-1.7B",
        repository="LiquidAI/LFM3-1.7B-GGUF",
        revision="cd0c74c575b5c416f3011b5b4c298077f26ca8c2",
        filename="LFM3-1.7B-Q4_K_M.gguf",
        size_bytes=1099627808,
        sha256="3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
        architecture="lfm3",
        license="LFM 1.0",
        disable_thinking=True,
        chat_temperature=0.1,
        top_p=0.95,
        top_k=50,
        repeat_penalty=1.1,
        overhead_mib=896,
        context_kib_per_token=64,
        aliases=("1.5b",),
        quantization="Q4_K_M",
        expanded_agent_context_levels=frozenset(),
        profiles={
            "low": ProfileDefaults(
                threads_cap=6, ctx_size=2048, max_tokens=256, chat_max_tokens=384, max_steps=2,
                max_tool_output_chars=900, max_history_chars=1400, request_timeout_s=60.0, startup_timeout_s=30.0,
            ),
            "medium": ProfileDefaults(
                threads_cap=6, ctx_size=3072, max_tokens=384, chat_max_tokens=512, max_steps=3,
                max_tool_output_chars=1200, max_history_chars=2200, request_timeout_s=60.0, startup_timeout_s=30.0,
            ),
            "high": ProfileDefaults(
                threads_cap=8, ctx_size=4096, max_tokens=448, chat_max_tokens=640, max_steps=3,
                max_tool_output_chars=1600, max_history_chars=2800, request_timeout_s=90.0, startup_timeout_s=30.0,
            ),
        },
    ),
    "balanced": ModelSpec(
        checkpoint="google/gemma-4-E2B-it",
        repository="unsloth/gemma-4-E2B-it-GGUF",
        revision="0314792d7f1f7e229411f620751375812bb9faf2",
        filename="gemma-4-E2B-it-Q4_K_M.gguf",
        size_bytes=3106738272,
        sha256="740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8",
        architecture="gemma4",
        license="Apache-2.0",
        disable_thinking=True,
        chat_temperature=1.0,
        top_p=0.95,
        top_k=64,
        repeat_penalty=1.0,
        overhead_mib=1280,
        context_kib_per_token=96,
        aliases=("3b",),
        quantization="Q4_K_M",
        expanded_agent_context_levels=frozenset({"high"}),
        profiles={
            "low": ProfileDefaults(
                threads_cap=6, ctx_size=3072, max_tokens=320, chat_max_tokens=448, max_steps=3,
                max_tool_output_chars=1200, max_history_chars=2000, request_timeout_s=60.0, startup_timeout_s=30.0,
            ),
            "medium": ProfileDefaults(
                threads_cap=8, ctx_size=4096, max_tokens=448, chat_max_tokens=640, max_steps=4,
                max_tool_output_chars=1600, max_history_chars=3000, request_timeout_s=120.0, startup_timeout_s=30.0,
            ),
            "high": ProfileDefaults(
                threads_cap=None, ctx_size=6144, max_tokens=640, chat_max_tokens=896, max_steps=5,
                max_tool_output_chars=2200, max_history_chars=4200, request_timeout_s=150.0, startup_timeout_s=30.0,
            ),
        },
    ),
    "power": ModelSpec(
        checkpoint="Qwen/Qwen3-4B-Instruct-2507",
        repository="unsloth/Qwen3-4B-Instruct-2507-GGUF",
        revision="a06e946bb6b655725eafa393f4a9745d460374c9",
        filename="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        size_bytes=2497281120,
        sha256="3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
        architecture="qwen3",
        license="Apache-2.0",
        disable_thinking=False,
        chat_temperature=0.7,
        top_p=0.8,
        top_k=20,
        repeat_penalty=1.0,
        overhead_mib=2176,
        context_kib_per_token=160,
        aliases=("7b",),
        quantization="Q4_K_M",
        expanded_agent_context_levels=None,
        profiles={
            "low": ProfileDefaults(
                threads_cap=8, ctx_size=4096, max_tokens=384, chat_max_tokens=512, max_steps=3,
                max_tool_output_chars=1600, max_history_chars=2800, request_timeout_s=150.0, startup_timeout_s=60.0,
            ),
            "medium": ProfileDefaults(
                threads_cap=None, ctx_size=6144, max_tokens=640, chat_max_tokens=768, max_steps=4,
                max_tool_output_chars=2200, max_history_chars=4200, request_timeout_s=240.0, startup_timeout_s=60.0,
            ),
            "high": ProfileDefaults(
                threads_cap=None, ctx_size=8192, max_tokens=768, chat_max_tokens=1024, max_steps=5,
                max_tool_output_chars=2800, max_history_chars=5600, request_timeout_s=300.0, startup_timeout_s=60.0,
            ),
        },
    ),
}


def _build_alias_index(models: Mapping[str, ModelSpec]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for model_id, spec in models.items():
        for alias in spec.aliases:
            if alias in models or alias in aliases:
                raise ValueError(f"Duplicate model selector {alias!r}")
            aliases[alias] = model_id
    return aliases


_MODEL_ALIASES = _build_alias_index(MODELS)
MODEL_SELECTORS = (*MODELS, *_MODEL_ALIASES)


def resolve_model_id(model: str) -> str:
    model_id = _MODEL_ALIASES.get(model, model)
    if model_id not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Valid models: {', '.join(MODEL_SELECTORS)}")
    return model_id


def get_profile_defaults(model: str, level: str) -> ProfileDefaults:
    """Look up immutable profile defaults without host or environment settings."""
    spec = MODELS[resolve_model_id(model)]
    if level not in PROFILE_LEVELS:
        raise ValueError(f"Unknown level {level!r}. Valid levels: {', '.join(PROFILE_LEVELS)}")
    return spec.profiles[level]


def supports_expanded_agent_context(model: str, level: str) -> bool:
    levels = MODELS[resolve_model_id(model)].expanded_agent_context_levels
    return levels is None or level in levels

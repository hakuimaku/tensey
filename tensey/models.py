"""Text inference checkpoints and their capability tiers."""

from dataclasses import dataclass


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
        "LiquidAI/LFM3-1.7B", "LiquidAI/LFM3-1.7B-GGUF",
        "cd0c74c575b5c416f3011b5b4c298077f26ca8c2", "LFM3-1.7B-Q4_K_M.gguf", 1099627808,
        "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
        "lfm3", "LFM 1.0", True, 0.1, 0.95, 50, 1.1, 896, 64,
    ),
    "balanced": ModelSpec(
        "google/gemma-4-E2B-it", "unsloth/gemma-4-E2B-it-GGUF",
        "0314792d7f1f7e229411f620751375812bb9faf2", "gemma-4-E2B-it-Q4_K_M.gguf", 3106738272,
        "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8",
        "gemma4", "Apache-2.0", True, 1.0, 0.95, 64, 1.0, 1280, 96,
    ),
    "power": ModelSpec(
        "Qwen/Qwen3-4B-Instruct-2507", "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "a06e946bb6b655725eafa393f4a9745d460374c9", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120,
        "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
        "qwen3", "Apache-2.0", False, 0.7, 0.8, 20, 1.0, 2176, 160,
    ),
}

_MODEL_ALIASES = {"1.5b": "fast", "3b": "balanced", "7b": "power"}
MODEL_SELECTORS = (*MODELS, *_MODEL_ALIASES)


def resolve_model_id(model: str) -> str:
    model_id = _MODEL_ALIASES.get(model, model)
    if model_id not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Valid models: {', '.join(MODEL_SELECTORS)}")
    return model_id


def supports_expanded_agent_context(model: str, level: str) -> bool:
    tier = resolve_model_id(model)
    return tier == "power" or (tier == "balanced" and level == "high")

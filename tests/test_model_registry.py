import json
import os
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, astuple, replace
from pathlib import Path
from unittest.mock import Mock, patch

from tests.server_fixture import SYNTHETIC_ELF, SYNTHETIC_GGUF, ServerHost

from evals.benchmark.runner import clean_config
from tensey.agent import AgentRunner
from tensey.config import MODEL_FILES, VALID_LEVELS, VALID_MODELS, get_profile, load_config
from tensey.context_loader import resolve_persona_policy
from tensey.hardware import HardwareStatus
from tensey.llm_client import LlamaServerClient
from tensey.llm_supervisor import memory_budget_mb
from tensey.models import (
    MODELS, MODEL_SELECTORS, ProfileDefaults, _build_alias_index, get_profile_defaults, resolve_model_id,
    supports_expanded_agent_context,
)
from tensey.safety import build_default_registry
from tensey.server_runtime import StartupSettings
from tensey.setup import resolve_model_download_url, run_setup


EXPECTED_PROFILES = {
    ("fast", "low"): (6, 2048, 256, 384, 2, 900, 1400, 60.0, 30.0),
    ("fast", "medium"): (6, 3072, 384, 512, 3, 1200, 2200, 60.0, 30.0),
    ("fast", "high"): (8, 4096, 448, 640, 3, 1600, 2800, 90.0, 30.0),
    ("balanced", "low"): (6, 3072, 320, 448, 3, 1200, 2000, 60.0, 30.0),
    ("balanced", "medium"): (8, 4096, 448, 640, 4, 1600, 3000, 120.0, 30.0),
    ("balanced", "high"): (None, 6144, 640, 896, 5, 2200, 4200, 150.0, 30.0),
    ("power", "low"): (8, 4096, 384, 512, 3, 1600, 2800, 150.0, 60.0),
    ("power", "medium"): (None, 6144, 640, 768, 4, 2200, 4200, 240.0, 60.0),
    ("power", "high"): (None, 8192, 768, 1024, 5, 2800, 5600, 300.0, 60.0),
}
CHECKPOINTS = {
    "fast": (
        "LiquidAI/LFM3-1.7B", "LiquidAI/LFM3-1.7B-GGUF",
        "cd0c74c575b5c416f3011b5b4c298077f26ca8c2", "LFM3-1.7B-Q4_K_M.gguf", 1099627808,
        "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4", "lfm3", "LFM 1.0",
    ),
    "balanced": (
        "google/gemma-4-E2B-it", "unsloth/gemma-4-E2B-it-GGUF",
        "0314792d7f1f7e229411f620751375812bb9faf2", "gemma-4-E2B-it-Q4_K_M.gguf", 3106738272,
        "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8", "gemma4", "Apache-2.0",
    ),
    "power": (
        "Qwen/Qwen3-4B-Instruct-2507", "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "a06e946bb6b655725eafa393f4a9745d460374c9", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120,
        "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597", "qwen3", "Apache-2.0",
    ),
}
ALIASES = {"fast": "1.5b", "balanced": "3b", "power": "7b"}
HEALTHY = HardwareStatus(50, "fixture", 12000, 16000, True, "OK")


class TestModelRegistryParity(unittest.TestCase):
    def setUp(self):
        self.root = root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.env_file = root / "tensey" / ".env"
        self.enterContext(patch.dict(os.environ, {
            "HOME": str(root), "XDG_CONFIG_HOME": str(root), "XDG_DATA_HOME": str(root),
            "XDG_RUNTIME_DIR": str(root),
        }, clear=True))
        self.enterContext(patch("tensey.config.detect_physical_cores", return_value=12))
        self.enterContext(patch("evals.benchmark.runner.detect_physical_cores", return_value=12))

    def test_clean_benchmark_and_effective_runtime_profiles(self):
        for (model, level), (cap, *values) in EXPECTED_PROFILES.items():
            expected = (cap if cap is not None else 12, *values)
            with self.subTest(model=model, level=level):
                for config in (load_config(ALIASES[model], level), clean_config(model, level)):
                    profile = config.profile
                    self.assertEqual(profile.name, f"{model}/{level}")
                    self.assertEqual(profile.model_path, self.root / "tensey" / "models" / CHECKPOINTS[model][3])
                    self.assertEqual((
                        profile.threads, profile.ctx_size, profile.max_tokens, profile.chat_max_tokens,
                        profile.max_steps, profile.max_tool_output_chars, profile.max_history_chars,
                        profile.request_timeout_s, profile.startup_timeout_s,
                    ), expected)
                    self.assertEqual((config.request_timeout_s, config.startup_timeout_s), tuple(values[-2:]))
        self.assertEqual(load_config().profile.name, "balanced/medium")

    def test_public_lookup_returns_immutable_defaults(self):
        for (model, level), expected in EXPECTED_PROFILES.items():
            with self.subTest(model=model, level=level):
                defaults = get_profile_defaults(model, level)
                self.assertIsInstance(defaults, ProfileDefaults)
                self.assertEqual(astuple(defaults), expected)
                self.assertIs(get_profile_defaults(ALIASES[model], level), defaults)
        defaults = get_profile_defaults("3b", "medium")
        with self.assertRaises(FrozenInstanceError):
            defaults.ctx_size = 1234
        with self.assertRaises(TypeError):
            MODELS["balanced"].profiles["medium"] = defaults
        with self.assertRaisesRegex(ValueError, "Unknown model 'missing'"):
            get_profile_defaults("missing", "medium")
        with self.assertRaisesRegex(ValueError, "Unknown level 'extreme'. Valid levels: low, medium, high"):
            get_profile_defaults("3b", "extreme")

    def test_registry_rejects_missing_levels_and_duplicate_selectors(self):
        fast = MODELS["fast"]
        with self.assertRaisesRegex(ValueError, "profiles must define exactly low, medium, high"):
            replace(fast, profiles={"low": fast.profiles["low"], "high": fast.profiles["high"]})
        with self.assertRaisesRegex(ValueError, "unknown expanded Agent context levels"):
            replace(fast, expanded_agent_context_levels=frozenset({"extreme"}))
        for alias in ("3b", "balanced"):
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "Duplicate model selector"):
                _build_alias_index({**MODELS, "fast": replace(fast, aliases=(alias,))})

    def test_thread_detection_and_timeout_validation(self):
        for cores, expected in ((4, 4), (0, 1)):
            with (
                self.subTest(cores=cores),
                patch("tensey.config.detect_physical_cores", return_value=cores),
                patch("evals.benchmark.runner.detect_physical_cores", return_value=cores),
            ):
                for model in ("fast", "power"):
                    self.assertEqual(load_config(model).profile.threads, expected)
                    self.assertEqual(clean_config(model, "medium").profile.threads, expected)
        for key in ("TENSEY_REQUEST_TIMEOUT_S", "TENSEY_STARTUP_TIMEOUT_S"):
            with self.subTest(key=key), patch.dict(os.environ, {key: "0"}):
                with self.assertRaisesRegex(ValueError, f"{key} must be positive"):
                    load_config()

    def test_env_precedence_and_benchmark_isolation(self):
        self.env_file.parent.mkdir()
        self.env_file.write_text(
            "TENSEY_MODEL=7b\nTENSEY_LEVEL=low\nTENSEY_THREADS=10\nTENSEY_CTX_SIZE=1024\n"
            "TENSEY_MAX_TOKENS=301\nTENSEY_REQUEST_TIMEOUT_S=92.5\nTENSEY_STARTUP_TIMEOUT_S=32.5\n"
            "TENSEY_MAX_STEPS=6\nTENSEY_MAX_TOOL_OUTPUT_CHARS=2000\nTENSEY_MAX_HISTORY_CHARS=3100\n"
            "TENSEY_MIN_AVAIL_RAM_MB=3400\nTENSEY_PERSONA=on\nTENSEY_OPEN_TOOLS=yes\n"
        )
        config = load_config()
        self.assertEqual(config.profile.name, "power/low")
        self.assertEqual((config.profile.threads, config.profile.max_tokens, config.profile.chat_max_tokens), (10, 301, 301))
        self.assertEqual((config.request_timeout_s, config.startup_timeout_s), (92.5, 32.5))
        with patch.dict(os.environ, {
            "TENSEY_MODEL": "fast", "TENSEY_LEVEL": "high", "TENSEY_THREADS": "11",
            "TENSEY_MAX_TOKENS": "302", "TENSEY_CHAT_MAX_TOKENS": "1022",
            "TENSEY_REQUEST_TIMEOUT_S": "94.5", "TENSEY_STARTUP_TIMEOUT_S": "34.5",
        }):
            self.assertEqual(load_config().profile.name, "fast/high")
            config = load_config("3b", "medium")
            profile = config.profile
            self.assertEqual(profile.name, "balanced/medium")
            self.assertEqual((profile.ctx_size, profile.threads, profile.max_tokens, profile.chat_max_tokens),
                             (1024, 11, 302, 1022))
            self.assertEqual((profile.max_steps, profile.max_tool_output_chars, profile.max_history_chars),
                             (6, 2000, 3100))
            self.assertEqual((profile.request_timeout_s, profile.startup_timeout_s), (120.0, 30.0))
            self.assertEqual((config.request_timeout_s, config.startup_timeout_s), (94.5, 34.5))
            self.assertEqual(get_profile("3b", "medium", threads=13).threads, 13)
            benchmark = clean_config("3b", "medium")
            self.assertEqual((benchmark.profile.ctx_size, benchmark.profile.threads), (4096, 8))
            self.assertEqual((benchmark.profile.max_tokens, benchmark.profile.chat_max_tokens), (448, 640))
            self.assertEqual((benchmark.request_timeout_s, benchmark.startup_timeout_s), (120.0, 30.0))
            self.assertEqual((benchmark.min_avail_ram_mb, benchmark.persona_mode, benchmark.open_tools),
                             (3400, "off", False))
            with patch.dict(os.environ, {"TENSEY_CHAT_MAX_TOKENS": "1023"}):
                with self.assertRaisesRegex(ValueError, "TENSEY_CHAT_MAX_TOKENS leaves no input space"):
                    load_config()

    def test_model_metadata_and_memory_budget(self):
        self.assertEqual(VALID_MODELS, ("fast", "balanced", "power"))
        self.assertEqual(VALID_LEVELS, ("low", "medium", "high"))
        self.assertEqual(MODEL_SELECTORS, ("fast", "balanced", "power", "1.5b", "3b", "7b"))
        self.assertEqual(MODEL_FILES, {model: values[3] for model, values in CHECKPOINTS.items()})
        for model, values in CHECKPOINTS.items():
            with self.subTest(model=model):
                alias = ALIASES[model]
                self.assertEqual(resolve_model_id(alias), model)
                spec = MODELS[model]
                self.assertEqual((
                    spec.checkpoint, spec.repository, spec.revision, spec.filename, spec.size_bytes,
                    spec.sha256, spec.architecture, spec.license,
                ), values)
                self.assertEqual(spec.quantization, "Q4_K_M")
                self.assertEqual(resolve_model_download_url(alias),
                                 f"https://huggingface.co/{values[1]}/resolve/{values[2]}/{values[3]}")
                self.assertEqual((spec.overhead_mib, spec.context_kib_per_token),
                                 {"fast": (896, 64), "balanced": (1280, 96), "power": (2176, 160)}[model])
                self.assertEqual(memory_budget_mb(alias, spec.size_bytes, 4097),
                                 {"fast": 2202, "balanced": 4628, "power": 5199}[model])

    def test_auto_persona_and_open_tools(self):
        expanded = {("balanced", "high"), ("power", "low"), ("power", "medium"), ("power", "high")}
        self.assertTrue(supports_expanded_agent_context("7b", "unknown"))
        with patch.dict(os.environ, {"TENSEY_OPEN_TOOLS": "on"}), patch(
            "tensey.agent.check_hardware", return_value=HEALTHY,
        ):
            for model, level in EXPECTED_PROFILES:
                with self.subTest(model=model, level=level):
                    enabled = (model, level) in expanded
                    alias = ALIASES[model]
                    self.assertEqual(supports_expanded_agent_context(alias, level), enabled)
                    self.assertEqual(resolve_persona_policy(alias, level), "always" if enabled else "chat_only")
                    config = load_config(alias, level)
                    client = Mock()
                    client.chat_json.return_value = {
                        "action": "final_answer", "tool": None, "arguments": {}, "answer": "Chào.",
                    }
                    AgentRunner(config, build_default_registry(config=config), client).run("chào mày")
                    schema = client.chat_json.call_args.args[2]
                    if enabled:
                        self.assertIn("system_software", schema["properties"]["tool"]["enum"])
                    else:
                        self.assertNotIn("tool", schema["properties"])

    def test_requests_keep_model_sampling_and_distinct_output_caps(self):
        sampling = {"fast": (0.1, 0.95, 50, 1.1), "balanced": (1.0, 0.95, 64, 1.0), "power": (0.7, 0.8, 20, 1.0)}
        for model, (chat_temperature, top_p, top_k, repeat_penalty) in sampling.items():
            with self.subTest(model=model):
                client = LlamaServerClient(load_config(model))
                with patch.object(client, "_request_chat", side_effect=[("Chat", "stop", 1), ("{}", "stop", 1)]) as req:
                    client.chat_text([{"role": "user", "content": "Chat"}])
                    client.chat_json("system", "user", {"type": "object"})
                _, _, agent_cap, chat_cap, *_ = EXPECTED_PROFILES[model, "medium"]
                for call, temp, cap in zip(req.call_args_list, (chat_temperature, 0.1), (chat_cap, agent_cap), strict=True):
                    payload = call.args[0]
                    self.assertEqual(
                        {key: payload[key] for key in ("temperature", "top_p", "top_k", "repeat_penalty", "min_p", "max_tokens")},
                        {"temperature": temp, "top_p": top_p, "top_k": top_k, "repeat_penalty": repeat_penalty,
                         "min_p": 0.0, "max_tokens": cap},
                    )

    def test_server_argv_and_reuse(self):
        binary = self.root / "llama-server"
        binary.write_bytes(SYNTHETIC_ELF)
        binary.chmod(0o755)
        host = ServerHost(self, self.root)
        memory_coefficients = {"fast": (896, 64), "balanced": (1280, 96), "power": (2176, 160)}
        for model, level in EXPECTED_PROFILES:
            with self.subTest(model=model, level=level):
                config = replace(load_config(model, level), server_bin=binary, host="127.0.0.2", port=9876)
                profile = config.profile
                profile.model_path.parent.mkdir(parents=True, exist_ok=True)
                if not profile.model_path.exists():
                    profile.model_path.write_bytes(SYNTHETIC_GGUF)
                cap, ctx, *_ = EXPECTED_PROFILES[model, level]
                threads = cap if cap is not None else 12
                overhead, per_token = memory_coefficients[model]
                budget = 1 + overhead + (ctx * per_token + 1023) // 1024
                model_args = ["--jinja", "--no-mmproj"]
                if model != "power":
                    model_args += ["--reasoning", "off", "--reasoning-budget", "0"]
                signature = {
                    "model_path": str(profile.model_path), "ctx_size": ctx, "threads": threads,
                    "parallel": 1, "model_args": model_args, "gpu_layers": 0,
                }
                self.assertEqual(profile.server_signature, signature)
                client = LlamaServerClient(config)
                client.ensure_running()
                state = json.loads(config.state_file.read_text())
                for key, value in {
                    **signature, "profile": f"{model}/{level}", "memory_max_mb": budget, "reserve_mb": 3072,
                    "server_bin": str(binary), "host": "127.0.0.2", "port": 9876, "state_version": 2,
                    "offloaded_gpu_layers": 0,
                }.items():
                    self.assertEqual(state[key], value)
                self.assertTrue(state["scope"].endswith(f"-{state['run_id']}.scope"))
                self.assertEqual(host.events[-2:], [("admit", 3072, budget), "launch"])
                self.assertEqual(host.launches[-1], [
                    "systemd-run", "--user", "--scope", "--quiet", "--expand-environment=no",
                    f"--unit={state['scope']}", f"--property=MemoryMax={budget * 1048576}",
                    "--property=MemorySwapMax=0", "--property=OOMPolicy=continue", "--property=TimeoutStopSec=2s",
                    sys.executable, "-m", "tensey.llm_supervisor", state["scope"],
                    str(config.pid_file), str(client._failure_file), state["run_id"], str(budget), "3072",
                    str(binary), "-m", str(profile.model_path), "--host", "127.0.0.2", "--port", "9876",
                    "-t", str(threads), "-c", str(ctx), "--parallel", "1",
                    "--n-gpu-layers", "0", "--device", "none", *model_args,
                ])
                settings = StartupSettings.from_config(config)
                for field in signature:
                    self.assertFalse(client._matches_active_server({**state, field: None}, settings), field)
                request_only = replace(config, profile=replace(profile, max_tokens=123, chat_max_tokens=234),
                                       request_timeout_s=45.0, startup_timeout_s=46.0)
                self.assertTrue(client._matches_active_server(state, StartupSettings.from_config(request_only)))

    def test_setup_and_doctor_keep_canonical_payloads(self):
        config = load_config()
        events = []
        with (
            patch("tensey.setup.check_hardware", return_value=HEALTHY),
            patch("tensey.setup.LlamaServerClient") as client,
        ):
            client.return_value.health.return_value = False
            client.return_value.read_active_state.return_value = None
            result = run_setup(config, env_file=self.env_file, model="7b", level="high",
                               event_fn=lambda event, data: events.append((event, data)))
        models_dir = self.root / "tensey" / "models"
        self.assertEqual(result["actions"], [f"created_env:{self.env_file}", f"ensured_dir:{models_dir}"])
        self.assertIn("TENSEY_MODEL=power\nTENSEY_LEVEL=high\n", self.env_file.read_text())
        doctor = result["doctor"]
        self.assertEqual(doctor["defaults"], {"model": "power", "level": "high", "profile": "power/high"})
        self.assertEqual(doctor["levels"], ["low", "medium", "high"])
        self.assertEqual(doctor["capabilities"]["phases"], ["read_only", "confirm_required"])
        self.assertEqual(doctor["models"], [
            {
                "id": model, "checkpoint": checkpoint, "architecture": arch, "license": license_name,
                "quantization": "Q4_K_M", "revision": revision, "expected_sha256": digest, "filename": filename,
                "path": str(models_dir / filename), "installed": False, "size_mb": 0.0, "active": model == "power",
            }
            for model, (checkpoint, _, revision, filename, _, digest, arch, license_name) in CHECKPOINTS.items()
        ])
        self.assertEqual(events[-1], ("setup_step", {
            "step": "verify", "status": "done", "message": "Verification complete", "ready": False,
        }))

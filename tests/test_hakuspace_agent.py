"""Targeted qualification tests for read-only Agent Configuration knowledge."""

import hashlib
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.audit_hakuspace_settings import DOCS, ROOT
from evals.benchmark.hakuspace_s1 import NoInference, make_fixture
from tensey.agent import AgentRunner
from tensey.config import load_config
from tensey.hakuspace_chrome import CHROME_IDS
from tensey.hakuspace_geometry import GEOMETRY_IDS
from tensey.hakuspace_intent import classify_mutation
from tensey.hakuspace_mutation import OWNER_MUTATION_IDS
from tensey.hakuspace_providers import (
    AGENT_PROVIDER, GENERAL_PROVIDER, PROVIDERS_ATTESTATION, SHELL_PROVIDER, THEME_PROVIDER, WALLPAPER_PROVIDER,
)
from tensey.hakuspace_settings import resolve_intent
from tensey.hakuspace_v4 import QUERY_DOMAINS, query_agent_settings
from tensey.hakuspace_visual import VISUAL_IDS
from tensey.safety import build_default_registry


INVENTORY = json.loads((ROOT / DOCS / "s3.1-settings-inventory.json").read_bytes())["settings"]
BY_ID = {row["stable_id"]: row for row in INVENTORY}
AGENT_6 = [
    "agent.env.level",
    "agent.env.maxTempC",
    "agent.env.minAvailRamMb",
    "agent.env.model",
    "agent.env.port",
    "agent.env.threads",
]
DEFERRED_AGENT = sorted(row["stable_id"] for row in INVENTORY if row["stable_id"].startswith("agent.") and row["stable_id"] not in AGENT_6)
WALLPAPER_10 = sorted(
    row["stable_id"]
    for row in INVENTORY
    if row["stable_id"].startswith("wallpaper.") and row["classification"]["risk"] != "excluded"
)
THEME_IDS = sorted(row["stable_id"] for row in INVENTORY if row["stable_id"].startswith("theme."))
GENERAL_9 = sorted(
    row["stable_id"]
    for row in INVENTORY
    if row["stable_id"].startswith("general.")
    and row["authoritative_type"] in ("boolean", "integer", "string")
    and row["classification"]["risk"] != "excluded"
    and row["ui"].get("control") != "path"
)
SHELL_50 = sorted(row["stable_id"] for row in INVENTORY if row["proposed"]["s3_2_scalar_read"])
READ_ROOT = os.environ.get("HAKUSPACE_TEST_ROOT")


def has_agent_attestation(root):
    if not root:
        return False
    receipt = Path(root) / "src/core" / PROVIDERS_ATTESTATION
    if not receipt.is_file():
        return False
    return AGENT_PROVIDER.name in json.loads(receipt.read_text(encoding="utf-8")).get("providers", {})


class AgentRoutingTests(unittest.TestCase):
    def test_inventory_counts_and_preserved_limits(self):
        self.assertEqual(len(AGENT_6), 6)
        self.assertEqual(len(DEFERRED_AGENT), 7)
        self.assertEqual(len(SHELL_50) + len(GENERAL_9) + len(THEME_IDS) + len(WALLPAPER_10) + len(AGENT_6), 77)
        self.assertEqual(sum(len(ids) for ids in QUERY_DOMAINS.values()), 14)
        self.assertEqual(len(set((*OWNER_MUTATION_IDS, *GEOMETRY_IDS, *CHROME_IDS, *VISUAL_IDS))), 14)

    def test_deterministic_bilingual_routing_and_mutation_rejection(self):
        prompts = (
            ("What is agent.env.model?", "get", ("agent.env.model",), "current"),
            ("Giá trị hiện tại của agent.env.port là gì?", "get", ("agent.env.port",), "current"),
            ("Allowed range for agent.env.minAvailRamMb", "describe", ("agent.env.minAvailRamMb",), "constraints"),
            ("Khoảng giá trị hợp lệ của agent.env.maxTempC?", "describe", ("agent.env.maxTempC",), "constraints"),
            ("Default value of agent.env.threads", "describe", ("agent.env.threads",), "default"),
            ("Describe agent.env.level", "describe", ("agent.env.level",), "description"),
            ("Settings: agent model", "get", (), "current"),
            ("Mô tả cài đặt: agent min ram", "describe", (), "description"),
        )
        for prompt, op, ids, view in prompts:
            with self.subTest(prompt=prompt):
                intent = resolve_intent(prompt)
                self.assertIsNotNone(intent)
                self.assertEqual((intent.op, intent.ids, intent.view), (op, ids, view))
                self.assertIsNone(intent.status)
        for prompt in (
            "Set agent.env.model to power",
            "Đặt agent.env.level thành high",
            "Change agent.env.port = 9000",
        ):
            self.assertEqual(resolve_intent(prompt).status, "read_only")
            mutation = classify_mutation(prompt)
            self.assertIsNotNone(mutation)
            self.assertEqual(mutation.error, "unsupported_mutation_request")
            self.assertIsNone(mutation.setting)


@unittest.skipUnless(READ_ROOT, "paired HakuSpace source checkout required")
class PairedAgentProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(READ_ROOT).resolve(strict=True)
        cls.attested = has_agent_attestation(cls.source)

    def test_backward_compatibility_or_77_qualified_capabilities(self):
        with TemporaryDirectory(prefix="tensey-agent-compat-") as area, patch.dict(os.environ, {"HOME": area}):
            cap = query_agent_settings("capabilities", complete=True, source_root=self.source)
            self.assertEqual(cap["status"], "ok")
            if not self.attested:
                self.assertEqual(len(cap["ids"]), 71)
                self.assertEqual(
                    query_agent_settings("get", ["agent.env.model"], source_root=self.source)["status"],
                    "provider_unattested",
                )
                return
            self.assertGreaterEqual(len(cap["ids"]), 77)
            self.assertTrue(set([*SHELL_50, *GENERAL_9, *THEME_IDS, *WALLPAPER_10, *AGENT_6]) <= set(cap["ids"]))
            for provider_name in (
                SHELL_PROVIDER.name,
                GENERAL_PROVIDER.name,
                THEME_PROVIDER.name,
                WALLPAPER_PROVIDER.name,
                AGENT_PROVIDER.name,
            ):
                self.assertIn(provider_name, cap["providers"])
            agent_cap = query_agent_settings("capabilities", prefix="agent", complete=True, source_root=self.source)
            self.assertEqual(agent_cap["ids"], AGENT_6)

    def test_schema_parity_ui_discrepancy_and_deferred_fields(self):
        if not self.attested:
            self.skipTest("requires S3.5a Agent provider attestation")
        with TemporaryDirectory(prefix="tensey-agent-schema-") as area, patch.dict(os.environ, {"HOME": area}):
            described = query_agent_settings("describe", AGENT_6, source_root=self.source)
            self.assertEqual(described["status"], "ok")
            self.assertEqual(described["provider"], AGENT_PROVIDER.name)
            self.assertEqual(described["preference_schema"], 1)
            rows = {row["id"]: row for row in described["settings"]}
            for setting_id in AGENT_6:
                row = rows[setting_id]
                inv = BY_ID[setting_id]
                self.assertEqual(row["default"], inv["authoritative_default"]["value"])
                self.assertEqual(row["storage_key"], inv["storage_key"])
                self.assertEqual(row["access"], {"read": True, "write": False, "verify_runtime": False})

            ram = rows["agent.env.minAvailRamMb"]
            self.assertEqual(ram["constraints"], {"minimum": 512, "maximum": 65536, "quantum": 1})
            self.assertEqual(ram["unit"], "MB")
            self.assertEqual(ram["ui_step"], 256)

            temp = rows["agent.env.maxTempC"]
            self.assertEqual(temp["constraints"], {"minimum": 50, "maximum": 100, "quantum": 1})
            self.assertEqual(temp["unit"], "°C")
            self.assertEqual(temp["ui_step"], 1)

            for deferred in DEFERRED_AGENT:
                self.assertEqual(
                    query_agent_settings("get", [deferred], source_root=self.source)["status"],
                    "unsupported_setting",
                )

    def test_zero_inference_allowlist_secret_isolation_and_zero_side_effects(self):
        if not self.attested:
            self.skipTest("requires S3.5a Agent provider attestation")
        with TemporaryDirectory(prefix="tensey-agent-runner-") as area:
            home = Path(area)
            config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                             hakuspace_source=str(self.source))
            runner = AgentRunner(config, build_default_registry(config), NoInference())
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}):
                default_res = runner.run("What is agent.env.model?")
                self.assertIn('"3b"', default_res.answer)
                self.assertEqual([c.tool for c in default_res.tool_calls], ["hakuspace_settings"])
                self.assertFalse((home / ".config").exists())

                env_file = home / ".config/tensey/.env"
                env_file.parent.mkdir(parents=True)
                content = (
                    "TENSEY_STORAGE_DIR=/secret/storage/path\n"
                    "SECRET_TOKEN=must_never_leak\n"
                    "TENSEY_GPU_LAYERS=42\n"
                    "TENSEY_MODEL=fast\n"
                    "TENSEY_LEVEL=low\n"
                    "TENSEY_PORT=8089\n"
                    "TENSEY_MAX_TEMP_C=82.0\n"
                    "TENSEY_MIN_AVAIL_RAM_MB=2560\n"
                )
                env_file.write_text(content, encoding="utf-8")
                expected_rev = "sha256:" + hashlib.sha256(content.encode("utf-8")).hexdigest()

                migrated = query_agent_settings("get", AGENT_6, source_root=self.source)
                self.assertEqual(migrated["status"], "ok")
                self.assertEqual(migrated["document_source"], "migrated_in_memory")
                self.assertEqual(migrated["revision"], expected_rev)
                self.assertNotIn("must_never_leak", json.dumps(migrated))
                self.assertNotIn("/secret/storage/path", json.dumps(migrated))
                by_id = {row["id"]: row for row in migrated["settings"]}
                self.assertEqual(by_id["agent.env.maxTempC"]["preference"], {"source": "persisted", "value": 82, "persisted": 82})
                self.assertEqual(by_id["agent.env.threads"]["preference"], {"source": "migrated_in_memory", "value": 0})
                self.assertEqual(by_id["agent.env.model"]["effective"], {"status": "unverified", "reason": "no_authoritative_runtime_observation"})

                res_alias = runner.run("Settings: agent model")
                self.assertIn('"fast"', res_alias.answer)
                self.assertNotIn("must_never_leak", res_alias.answer)

                res_range = runner.run("Allowed range for agent.env.minAvailRamMb")
                self.assertIn("512", res_range.answer)
                self.assertIn("65536", res_range.answer)

                mixed = query_agent_settings(
                    "get",
                    ["shell.sound.volume", "general.settings.welcomeMsg", "theme.font.family",
                     "wallpaper.proxy.maxCacheMiB", "agent.env.model"],
                    runtime=True,
                    source_root=self.source,
                )
                self.assertEqual(mixed["status"], "ok")
                self.assertEqual(len(mixed["settings"]), 5)
                self.assertEqual(mixed["settings"][4]["preference"]["value"], "fast")
                self.assertEqual(mixed["settings"][4]["effective"]["status"], "unverified")
                self.assertEqual(env_file.read_text(encoding="utf-8"), content)
                self.assertEqual(set(env_file.parent.iterdir()), {env_file})

    def test_deployment_modes_and_tamper_fail_closed(self):
        if not self.attested:
            self.skipTest("requires S3.5a Agent provider attestation")
        with TemporaryDirectory(prefix="tensey-agent-deploy-") as area:
            repo, home, providers = make_fixture(self.source, Path(area))
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}):
                for mode, flags in providers.items():
                    with self.subTest(mode=mode):
                        got = query_agent_settings("get", ["agent.env.model", "agent.env.port"], **flags)
                        self.assertEqual(got["status"], "ok")
                        self.assertEqual(got["mode"], mode)
                        self.assertEqual(got["document_source"], "default_derived")
                self.assertFalse((home / ".config").exists())

                copy_bin = Path(providers["copy"]["bin_dir"])
                receipt = copy_bin / PROVIDERS_ATTESTATION
                saved_receipt = receipt.read_bytes()
                receipt.write_bytes(saved_receipt.replace(b"hikai/hikai_agent_settings_ctl.py", b"hikai/wrong.py"))
                self.assertEqual(query_agent_settings("get", ["agent.env.model"], bin_dir=copy_bin)["status"], "invalid_attestation")
                self.assertEqual(query_agent_settings("capabilities", bin_dir=copy_bin)["status"], "invalid_attestation")
                receipt.write_bytes(saved_receipt)

                ctl = copy_bin / "hikai_agent_settings_ctl.py"
                ctl.write_bytes(ctl.read_bytes() + b"\n# tamper\n")
                self.assertEqual(query_agent_settings("get", ["agent.env.model"], bin_dir=copy_bin)["status"], "controller_digest_mismatch")


if __name__ == "__main__":
    unittest.main()

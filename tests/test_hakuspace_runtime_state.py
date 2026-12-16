"""Targeted qualification tests for read-only Runtime State requested-state knowledge."""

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
    AGENT_PROVIDER, GENERAL_PROVIDER, PROVIDERS_ATTESTATION, RUNTIME_PROVIDER, SHELL_PROVIDER, THEME_PROVIDER,
    WALLPAPER_PROVIDER,
)
from tensey.hakuspace_settings import resolve_intent
from tensey.hakuspace_v4 import QUERY_DOMAINS, query_agent_settings
from tensey.hakuspace_visual import VISUAL_IDS
from tensey.safety import build_default_registry


INVENTORY = json.loads((ROOT / DOCS / "s3.1-settings-inventory.json").read_bytes())["settings"]
BY_ID = {row["stable_id"]: row for row in INVENTORY}
RUNTIME_7 = [
    "runtime.cava.colorMode",
    "runtime.cava.dynamicPosition",
    "runtime.cava.enabled",
    "runtime.cava.height",
    "runtime.cava.position",
    "runtime.dockbar.enabled",
    "runtime.idle.keepAwake",
]
DEFERRED_RUNTIME = ["runtime.layout.mode"]
AGENT_6 = [
    "agent.env.level",
    "agent.env.maxTempC",
    "agent.env.minAvailRamMb",
    "agent.env.model",
    "agent.env.port",
    "agent.env.threads",
]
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


def has_runtime_attestation(root):
    if not root:
        return False
    receipt = Path(root) / "src/core" / PROVIDERS_ATTESTATION
    if not receipt.is_file():
        return False
    return RUNTIME_PROVIDER.name in json.loads(receipt.read_text(encoding="utf-8")).get("providers", {})


class RuntimeRoutingTests(unittest.TestCase):
    def test_inventory_counts_and_preserved_limits(self):
        self.assertEqual(len(RUNTIME_7), 7)
        self.assertEqual(sorted(row["stable_id"] for row in INVENTORY if row["stable_id"].startswith("runtime.")),
                         sorted([*RUNTIME_7, *DEFERRED_RUNTIME]))
        self.assertEqual(len(SHELL_50) + len(GENERAL_9) + len(THEME_IDS) + len(WALLPAPER_10) + len(AGENT_6) + len(RUNTIME_7), 84)
        self.assertEqual(sum(len(ids) for ids in QUERY_DOMAINS.values()), 14)
        self.assertEqual(len(set((*OWNER_MUTATION_IDS, *GEOMETRY_IDS, *CHROME_IDS, *VISUAL_IDS))), 14)

    def test_deterministic_bilingual_routing_and_mutation_rejection(self):
        prompts = (
            ("What is runtime.cava.enabled?", "get", ("runtime.cava.enabled",), "current"),
            ("Giá trị hiện tại của runtime.cava.height là gì?", "get", ("runtime.cava.height",), "current"),
            ("Allowed range for runtime.cava.height", "describe", ("runtime.cava.height",), "constraints"),
            ("Khoảng giá trị hợp lệ của runtime.cava.position?", "describe", ("runtime.cava.position",), "constraints"),
            ("Default value of runtime.dockbar.enabled", "describe", ("runtime.dockbar.enabled",), "default"),
            ("Describe runtime.idle.keepAwake", "describe", ("runtime.idle.keepAwake",), "description"),
            ("Settings: cava visualizer", "get", (), "current"),
            ("Mô tả cài đặt: keep awake", "describe", (), "description"),
        )
        for prompt, op, ids, view in prompts:
            with self.subTest(prompt=prompt):
                intent = resolve_intent(prompt)
                self.assertIsNotNone(intent)
                self.assertEqual((intent.op, intent.ids, intent.view), (op, ids, view))
                self.assertIsNone(intent.status)
        for prompt in (
            "Set runtime.cava.enabled to true",
            "Đặt runtime.cava.height thành 100",
            "Change runtime.dockbar.enabled = true",
        ):
            self.assertEqual(resolve_intent(prompt).status, "read_only")
            mutation = classify_mutation(prompt)
            self.assertIsNotNone(mutation)
            self.assertEqual(mutation.error, "unsupported_mutation_request")
            self.assertIsNone(mutation.setting)


@unittest.skipUnless(READ_ROOT, "paired HakuSpace source checkout required")
class PairedRuntimeProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(READ_ROOT).resolve(strict=True)
        cls.attested = has_runtime_attestation(cls.source)

    def test_backward_compatibility_or_84_qualified_capabilities(self):
        with TemporaryDirectory(prefix="tensey-rt-compat-") as area, patch.dict(os.environ, {"HOME": area}):
            cap = query_agent_settings("capabilities", complete=True, source_root=self.source)
            self.assertEqual(cap["status"], "ok")
            if not self.attested:
                self.assertEqual(len(cap["ids"]), 77)
                self.assertEqual(
                    query_agent_settings("get", ["runtime.cava.enabled"], source_root=self.source)["status"],
                    "provider_unattested",
                )
                return
            self.assertEqual(len(cap["ids"]), 84)
            self.assertEqual(cap["ids"], sorted([*SHELL_50, *GENERAL_9, *THEME_IDS, *WALLPAPER_10, *AGENT_6, *RUNTIME_7]))
            self.assertEqual(
                cap["providers"],
                [
                    SHELL_PROVIDER.name,
                    GENERAL_PROVIDER.name,
                    THEME_PROVIDER.name,
                    WALLPAPER_PROVIDER.name,
                    AGENT_PROVIDER.name,
                    RUNTIME_PROVIDER.name,
                ],
            )
            rt_cap = query_agent_settings("capabilities", prefix="runtime", complete=True, source_root=self.source)
            self.assertEqual(rt_cap["ids"], RUNTIME_7)

    def test_schema_parity_dependencies_and_deferred_layout_mode(self):
        if not self.attested:
            self.skipTest("requires S3.5b Runtime State provider attestation")
        with TemporaryDirectory(prefix="tensey-rt-schema-") as area, patch.dict(os.environ, {"HOME": area}):
            described = query_agent_settings("describe", RUNTIME_7, source_root=self.source)
            self.assertEqual(described["status"], "ok")
            self.assertEqual(described["provider"], RUNTIME_PROVIDER.name)
            self.assertEqual(described["preference_schema"], 1)
            rows = {row["id"]: row for row in described["settings"]}
            for setting_id in RUNTIME_7:
                row = rows[setting_id]
                inv = BY_ID[setting_id]
                self.assertEqual(row["default"], inv["authoritative_default"]["value"])
                self.assertEqual(row["access"], {"read": True, "write": False, "verify_runtime": False})

            self.assertEqual(rows["runtime.cava.height"]["constraints"], {"minimum": 32, "maximum": 300, "quantum": 1})
            self.assertEqual(rows["runtime.cava.height"]["unit"], "px")
            self.assertEqual(rows["runtime.cava.height"]["ui_step"], 1)
            self.assertEqual(
                query_agent_settings("get", ["runtime.layout.mode"], source_root=self.source)["status"],
                "unsupported_setting",
            )

    def test_zero_inference_per_file_provenance_and_zero_side_effects(self):
        if not self.attested:
            self.skipTest("requires S3.5b Runtime State provider attestation")
        with TemporaryDirectory(prefix="tensey-rt-runner-") as area:
            home = Path(area)
            config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                             hakuspace_source=str(self.source))
            runner = AgentRunner(config, build_default_registry(config), NoInference())
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}):
                default_res = runner.run("What is runtime.cava.colorMode?")
                self.assertIn('"accent"', default_res.answer)
                self.assertEqual([c.tool for c in default_res.tool_calls], ["hakuspace_settings"])
                self.assertFalse((home / ".local").exists())

                state_dir = home / ".local/state/hakuspace/state"
                state_dir.mkdir(parents=True)
                (state_dir / "[cava].enabled").write_text("0\n", encoding="utf-8")
                (state_dir / "[cava].color-mode").write_text("0\n", encoding="utf-8")
                (state_dir / "[cava].dynamic-position").write_text("1\n", encoding="utf-8")
                (state_dir / "[cava].height").write_text("60\n", encoding="utf-8")
                (state_dir / "[desktop].dockbar.requested").write_text("0\n", encoding="utf-8")

                partial = query_agent_settings("get", RUNTIME_7, source_root=self.source)
                self.assertEqual(partial["status"], "ok")
                self.assertEqual(partial["document_source"], "migrated_in_memory")
                by_id = {row["id"]: row for row in partial["settings"]}
                self.assertEqual(by_id["runtime.cava.colorMode"]["preference"], {"source": "persisted", "value": "surface", "persisted": "surface"})
                self.assertEqual(by_id["runtime.cava.dynamicPosition"]["preference"], {"source": "persisted", "value": True, "persisted": True})
                self.assertEqual(by_id["runtime.cava.height"]["preference"], {"source": "persisted", "value": 60, "persisted": 60})
                self.assertEqual(by_id["runtime.cava.position"]["preference"], {"source": "migrated_in_memory", "value": "top"})
                self.assertEqual(by_id["runtime.idle.keepAwake"]["preference"], {"source": "migrated_in_memory", "value": False})
                self.assertEqual(by_id["runtime.cava.position"]["dependency_status"], [
                    {"id": "runtime.cava.enabled", "status": "inactive", "evidence": "preference_snapshot"},
                    {"id": "runtime.cava.dynamicPosition", "status": "inactive", "evidence": "preference_snapshot"},
                ])
                self.assertEqual(by_id["runtime.dockbar.enabled"]["dependency_status"], [
                    {"id": "runtime.layout.mode", "status": "unverified", "evidence": "runtime_not_observed"},
                ])
                self.assertEqual(by_id["runtime.cava.enabled"]["effective"], {"status": "unverified", "reason": "no_authoritative_runtime_observation"})

                res_alias = runner.run("Settings: cava visualizer")
                self.assertIn("false", res_alias.answer)
                res_range = runner.run("Allowed range for runtime.cava.height")
                self.assertIn("32", res_range.answer)
                self.assertIn("300", res_range.answer)

                mixed = query_agent_settings(
                    "get",
                    ["shell.sound.volume", "general.settings.welcomeMsg", "theme.font.family",
                     "wallpaper.proxy.maxCacheMiB", "agent.env.model", "runtime.cava.height"],
                    runtime=True,
                    source_root=self.source,
                )
                self.assertEqual(mixed["status"], "ok")
                self.assertEqual(len(mixed["settings"]), 6)
                self.assertEqual(mixed["settings"][5]["preference"]["value"], 60)
                self.assertEqual(mixed["settings"][5]["effective"]["status"], "unverified")
                self.assertEqual(len(list(state_dir.iterdir())), 5)

    def test_deployment_modes_and_tamper_fail_closed(self):
        if not self.attested:
            self.skipTest("requires S3.5b Runtime State provider attestation")
        with TemporaryDirectory(prefix="tensey-rt-deploy-") as area:
            repo, home, providers = make_fixture(self.source, Path(area))
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}):
                for mode, flags in providers.items():
                    with self.subTest(mode=mode):
                        got = query_agent_settings("get", ["runtime.cava.enabled", "runtime.cava.height"], **flags)
                        self.assertEqual(got["status"], "ok")
                        self.assertEqual(got["mode"], mode)
                        self.assertEqual(got["document_source"], "default_derived")
                self.assertFalse((home / ".local").exists())

                copy_bin = Path(providers["copy"]["bin_dir"])
                receipt = copy_bin / PROVIDERS_ATTESTATION
                saved_receipt = receipt.read_bytes()
                receipt.write_bytes(saved_receipt.replace(b"hikai/hikai_runtime_state_ctl.py", b"hikai/wrong.py"))
                self.assertEqual(query_agent_settings("get", ["runtime.cava.enabled"], bin_dir=copy_bin)["status"], "invalid_attestation")
                self.assertEqual(query_agent_settings("capabilities", bin_dir=copy_bin)["status"], "invalid_attestation")
                receipt.write_bytes(saved_receipt)

                ctl = copy_bin / "hikai_runtime_state_ctl.py"
                ctl.write_bytes(ctl.read_bytes() + b"\n# tamper\n")
                self.assertEqual(query_agent_settings("get", ["runtime.cava.enabled"], bin_dir=copy_bin)["status"], "controller_digest_mismatch")


if __name__ == "__main__":
    unittest.main()

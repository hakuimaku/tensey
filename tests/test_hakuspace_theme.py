"""Targeted qualification tests for read-only Theme Settings knowledge and bounded string support."""

import hashlib
import json
import os
import subprocess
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
    GENERAL_PROVIDER, PROVIDERS_ATTESTATION, SHELL_PROVIDER, THEME_PROVIDER,
)
from tensey.hakuspace_settings import resolve_intent
from tensey.hakuspace_v4 import QUERY_DOMAINS, query_agent_settings
from tensey.hakuspace_visual import VISUAL_IDS
from tensey.safety import build_default_registry


INVENTORY = json.loads((ROOT / DOCS / "s3.1-settings-inventory.json").read_bytes())["settings"]
BY_ID = {row["stable_id"]: row for row in INVENTORY}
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


def has_theme_attestation(root):
    if not root:
        return False
    receipt = Path(root) / "src/core" / PROVIDERS_ATTESTATION
    if not receipt.is_file():
        return False
    return THEME_PROVIDER.name in json.loads(receipt.read_text(encoding="utf-8")).get("providers", {})


class ThemeRoutingTests(unittest.TestCase):
    def test_inventory_counts_and_preserved_limits(self):
        self.assertEqual(THEME_IDS, ["theme.font.family", "theme.font.size"])
        self.assertEqual(len(SHELL_50) + len(GENERAL_9) + len(THEME_IDS), 61)
        self.assertEqual(sum(len(ids) for ids in QUERY_DOMAINS.values()), 14)
        self.assertEqual(len(set((*OWNER_MUTATION_IDS, *GEOMETRY_IDS, *CHROME_IDS, *VISUAL_IDS))), 14)

    def test_deterministic_bilingual_routing_and_mutation_rejection(self):
        prompts = (
            ("What is theme.font.family?", "get", ("theme.font.family",), "current"),
            ("Giá trị hiện tại của theme.font.size là gì?", "get", ("theme.font.size",), "current"),
            ("Allowed range for theme.font.family", "describe", ("theme.font.family",), "constraints"),
            ("Khoảng giá trị hợp lệ của theme.font.size?", "describe", ("theme.font.size",), "constraints"),
            ("Default value of theme.font.family", "describe", ("theme.font.family",), "default"),
            ("Describe theme.font.size", "describe", ("theme.font.size",), "description"),
            ("Settings: font family", "get", (), "current"),
            ("Mô tả cài đặt: font size", "describe", (), "description"),
        )
        for prompt, op, ids, view in prompts:
            with self.subTest(prompt=prompt):
                intent = resolve_intent(prompt)
                self.assertIsNotNone(intent)
                self.assertEqual((intent.op, intent.ids, intent.view), (op, ids, view))
                self.assertIsNone(intent.status)
        for prompt in (
            "Set theme.font.size to 16",
            "Đặt theme.font.family thành monospace",
            "Change theme.font.size = 18",
        ):
            self.assertEqual(resolve_intent(prompt).status, "read_only")
            mutation = classify_mutation(prompt)
            self.assertIsNotNone(mutation)
            self.assertEqual(mutation.error, "unsupported_mutation_request")
            self.assertIsNone(mutation.setting)


@unittest.skipUnless(READ_ROOT, "paired HakuSpace source checkout required")
class PairedThemeProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(READ_ROOT).resolve(strict=True)
        cls.attested = has_theme_attestation(cls.source)

    def test_backward_compatibility_or_61_qualified_capabilities(self):
        with TemporaryDirectory(prefix="tensey-theme-compat-") as area, patch.dict(os.environ, {"HOME": area}):
            cap = query_agent_settings("capabilities", complete=True, source_root=self.source)
            self.assertEqual(cap["status"], "ok")
            if not self.attested:
                self.assertEqual(len(cap["ids"]), 59)
                self.assertEqual(
                    query_agent_settings("get", THEME_IDS, source_root=self.source)["status"],
                    "provider_unattested",
                )
                return
            self.assertGreaterEqual(len(cap["ids"]), 61)
            self.assertTrue(set([*SHELL_50, *GENERAL_9, *THEME_IDS]) <= set(cap["ids"]))
            for provider_name in (SHELL_PROVIDER.name, GENERAL_PROVIDER.name, THEME_PROVIDER.name):
                self.assertIn(provider_name, cap["providers"])
            theme_cap = query_agent_settings("capabilities", prefix="theme", complete=True, source_root=self.source)
            self.assertEqual(theme_cap["ids"], THEME_IDS)

    def test_schema_parity_and_ui_discrepancies(self):
        if not self.attested:
            self.skipTest("requires S3.4b Theme provider attestation")
        with TemporaryDirectory(prefix="tensey-theme-schema-") as area, patch.dict(os.environ, {"HOME": area}):
            described = query_agent_settings("describe", THEME_IDS, source_root=self.source)
            self.assertEqual(described["status"], "ok")
            self.assertEqual(described["provider"], THEME_PROVIDER.name)
            self.assertEqual(described["preference_schema"], 1)
            rows = {row["id"]: row for row in described["settings"]}
            family = rows["theme.font.family"]
            self.assertEqual(family["type"], "string")
            self.assertEqual(family["storage_key"], "FONT_FAMILY")
            self.assertEqual(family["default"], "monospace")
            self.assertEqual(family["constraints"], {"min_length": 1, "max_bytes": 128})
            self.assertEqual(family["access"], {"read": True, "write": False, "verify_runtime": False})

            size = rows["theme.font.size"]
            inv_size = BY_ID["theme.font.size"]
            self.assertEqual(size["type"], "integer")
            self.assertEqual(size["storage_key"], "FONT_SIZE")
            self.assertEqual(size["default"], inv_size["authoritative_default"]["value"])
            self.assertEqual(size["unit"], "px")
            self.assertEqual(size["ui_step"], 1)
            self.assertEqual(size["constraints"], {"minimum": 1, "maximum": None, "quantum": 1})

    def test_zero_inference_bash_q_parsing_and_zero_side_effects(self):
        if not self.attested:
            self.skipTest("requires S3.4b Theme provider attestation")
        with TemporaryDirectory(prefix="tensey-theme-agent-") as area:
            home = Path(area)
            config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                             hakuspace_source=str(self.source))
            runner = AgentRunner(config, build_default_registry(config), NoInference())
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home)}):
                default_res = runner.run("What is theme.font.family?")
                self.assertIn('"monospace"', default_res.answer)
                self.assertFalse((home / ".local").exists())

                state_file = home / ".local/state/hakuspace/state/[theme].appearance.env"
                state_file.parent.mkdir(parents=True)
                quoted = subprocess.run(
                    ["bash", "-c", 'printf "%q\\n" "$1"', "_", "MartianMono Nerd Font"],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()
                content = (
                    "THEME_STATE_VERSION=2\n"
                    "ACCENT_SEED=\\#61462e\n"
                    f"FONT_FAMILY={quoted}\n"
                    "FONT_SIZE=16\n"
                )
                state_file.write_text(content, encoding="utf-8")
                raw_before = state_file.read_bytes()
                expected_rev = "sha256:" + hashlib.sha256(raw_before).hexdigest()

                res_family = runner.run("What is theme.font.family?")
                self.assertIn('"MartianMono Nerd Font"', res_family.answer)
                self.assertEqual([c.tool for c in res_family.tool_calls], ["hakuspace_settings"])

                res_range_family = runner.run("Allowed range for theme.font.family")
                self.assertIn("nonempty string (up to 128 bytes)", res_range_family.answer)

                res_range_size = runner.run("Khoảng giá trị hợp lệ của theme.font.size?")
                self.assertIn("≥1 px", res_range_size.answer)

                res_alias = runner.run("Settings: font size")
                self.assertIn("16 px", res_alias.answer)

                mixed = query_agent_settings(
                    "get",
                    ["shell.sound.volume", "general.settings.welcomeMsg", "theme.font.family", "theme.font.size"],
                    runtime=True,
                    source_root=self.source,
                )
                self.assertEqual(mixed["status"], "ok")
                self.assertEqual(
                    [r["id"] for r in mixed["settings"]],
                    ["shell.sound.volume", "general.settings.welcomeMsg", "theme.font.family", "theme.font.size"],
                )
                self.assertEqual(mixed["settings"][2]["preference"]["value"], "MartianMono Nerd Font")
                self.assertEqual(mixed["settings"][2]["effective"]["status"], "unverified")
                self.assertEqual(
                    query_agent_settings("get", THEME_IDS, source_root=self.source)["revision"],
                    expected_rev,
                )

                legacy_v1_both = "THEME_STATE_VERSION=1\nACCENT_COLOR=\\#ffffff\nFONT_FAMILY='Fira Code'\nFONT_SIZE=16\n"
                state_file.write_text(legacy_v1_both, encoding="utf-8")
                migrated = query_agent_settings("get", THEME_IDS, source_root=self.source)
                self.assertEqual(migrated["status"], "ok")
                self.assertEqual(migrated["document_source"], "migrated_in_memory")
                self.assertEqual(migrated["settings"][0]["preference"], {"source": "persisted", "value": "Fira Code", "persisted": "Fira Code"})
                self.assertEqual(migrated["settings"][1]["preference"], {"source": "persisted", "value": 16, "persisted": 16})
                self.assertEqual(state_file.read_text(encoding="utf-8"), legacy_v1_both)

                marker = home / "pwned"
                state_file.write_text(f"FONT_FAMILY=$(touch {marker})\nFONT_SIZE=14\n", encoding="utf-8")
                bad = query_agent_settings("get", THEME_IDS, source_root=self.source)
                self.assertEqual(bad["status"], "preferences_invalid")
                self.assertFalse(marker.exists())

            self.assertEqual(set(state_file.parent.iterdir()), {state_file})

    def test_deployment_modes_and_tamper_fail_closed(self):
        if not self.attested:
            self.skipTest("requires S3.4b Theme provider attestation")
        with TemporaryDirectory(prefix="tensey-theme-deploy-") as area:
            repo, home, providers = make_fixture(self.source, Path(area))
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home)}):
                for mode, flags in providers.items():
                    with self.subTest(mode=mode):
                        got = query_agent_settings("get", THEME_IDS, **flags)
                        self.assertEqual(got["status"], "ok")
                        self.assertEqual(got["mode"], mode)
                        self.assertEqual(got["document_source"], "default_derived")
                self.assertFalse((home / ".local").exists())

                copy_bin = Path(providers["copy"]["bin_dir"])
                receipt = copy_bin / PROVIDERS_ATTESTATION
                saved_receipt = receipt.read_bytes()
                receipt.write_bytes(saved_receipt.replace(b"shared/theme_settings_ctl.py", b"shared/wrong.py"))
                self.assertEqual(query_agent_settings("get", THEME_IDS, bin_dir=copy_bin)["status"], "invalid_attestation")
                self.assertEqual(query_agent_settings("capabilities", bin_dir=copy_bin)["status"], "invalid_attestation")
                receipt.write_bytes(saved_receipt)

                ctl = copy_bin / "theme_settings_ctl.py"
                ctl.write_bytes(ctl.read_bytes() + b"\n# tamper\n")
                self.assertEqual(query_agent_settings("get", THEME_IDS, bin_dir=copy_bin)["status"], "controller_digest_mismatch")


if __name__ == "__main__":
    unittest.main()

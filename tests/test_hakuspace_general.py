"""Targeted qualification tests for General Settings read-only knowledge and reusable provider routing."""

import hashlib
import json
import os
import shutil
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
from tensey.hakuspace_providers import GENERAL_PROVIDER, PROVIDERS_ATTESTATION, SHELL_PROVIDER
from tensey.hakuspace_settings import resolve_intent
from tensey.hakuspace_v4 import QUERY_DOMAINS, query_agent_settings
from tensey.hakuspace_visual import VISUAL_IDS
from tensey.safety import build_default_registry


INVENTORY = json.loads((ROOT / DOCS / "s3.1-settings-inventory.json").read_bytes())["settings"]
BY_ID = {row["stable_id"]: row for row in INVENTORY}
QUALIFIED_GENERAL = sorted(
    row["stable_id"]
    for row in INVENTORY
    if row["stable_id"].startswith("general.")
    and row["authoritative_type"] in ("boolean", "integer", "string")
    and row["classification"]["risk"] != "excluded"
    and row["ui"].get("control") != "path"
)
DEFERRED_GENERAL = sorted(
    row["stable_id"]
    for row in INVENTORY
    if row["stable_id"].startswith("general.") and row["stable_id"] not in QUALIFIED_GENERAL
)
SHELL_50 = sorted(
    row["stable_id"] for row in INVENTORY if row["proposed"]["s3_2_scalar_read"]
)
READ_ROOT = os.environ.get("HAKUSPACE_TEST_ROOT")


def has_providers_receipt(root):
    return bool(root and (Path(root) / "src/core" / PROVIDERS_ATTESTATION).is_file())


class GeneralRoutingTests(unittest.TestCase):
    def test_inventory_classification_counts(self):
        self.assertEqual(len(QUALIFIED_GENERAL), 9)
        self.assertEqual(len(DEFERRED_GENERAL), 8)
        self.assertEqual(len(SHELL_50) + len(QUALIFIED_GENERAL), 59)
        self.assertEqual(sum(len(ids) for ids in QUERY_DOMAINS.values()), 14)
        self.assertEqual(len(set((*OWNER_MUTATION_IDS, *GEOMETRY_IDS, *CHROME_IDS, *VISUAL_IDS))), 14)

    def test_deterministic_bilingual_routing_and_mutation_rejection(self):
        prompts = (
            ("What is general.settings.nightLightTemperature?", "get", ("general.settings.nightLightTemperature",), "current"),
            ("Giá trị hiện tại của general.settings.ramThresholdMb là gì?", "get", ("general.settings.ramThresholdMb",), "current"),
            ("Allowed range for general.settings.nightLightTemperature", "describe", ("general.settings.nightLightTemperature",), "constraints"),
            ("Khoảng giá trị hợp lệ của general.settings.wallInterval?", "describe", ("general.settings.wallInterval",), "constraints"),
            ("Default value of general.settings.welcomeMsg", "describe", ("general.settings.welcomeMsg",), "default"),
            ("Describe general.settings.accentColorMode", "describe", ("general.settings.accentColorMode",), "description"),
            ("Settings: night light warmth", "get", (), "current"),
            ("Mô tả cài đặt: ram threshold", "describe", (), "description"),
        )
        for prompt, op, ids, view in prompts:
            with self.subTest(prompt=prompt):
                intent = resolve_intent(prompt)
                self.assertIsNotNone(intent)
                self.assertEqual((intent.op, intent.ids, intent.view), (op, ids, view))
                self.assertIsNone(intent.status)
        for deferred_id in DEFERRED_GENERAL:
            intent = resolve_intent(f"What is {deferred_id}?")
            self.assertEqual((intent.op, intent.ids), ("get", (deferred_id,)))
        for prompt in (
            "Set general.settings.nightLightTemperature to 3500",
            "Đặt general.settings.welcomeMsg thành false",
            "Change general.settings.ramThresholdMb = 512",
        ):
            self.assertEqual(resolve_intent(prompt).status, "read_only")
            mutation = classify_mutation(prompt)
            self.assertIsNotNone(mutation)
            self.assertEqual(mutation.error, "unsupported_mutation_request")
            self.assertIsNone(mutation.setting)


@unittest.skipUnless(READ_ROOT, "paired HakuSpace source checkout required")
class PairedGeneralProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(READ_ROOT).resolve(strict=True)
        cls.attested = has_providers_receipt(cls.source)

    def test_pre_s34a_backward_compatibility_or_qualified_capabilities(self):
        with TemporaryDirectory(prefix="tensey-gen-compat-") as area, patch.dict(os.environ, {"HOME": area}):
            cap = query_agent_settings("capabilities", complete=True, source_root=self.source)
            self.assertEqual(cap["status"], "ok")
            if not self.attested:
                self.assertEqual(len(cap["ids"]), 50)
                self.assertEqual(query_agent_settings("get", [QUALIFIED_GENERAL[0]], source_root=self.source)["status"],
                                 "provider_unattested")
                return
            receipt = json.loads((self.source / "src/core" / PROVIDERS_ATTESTATION).read_text(encoding="utf-8"))
            has_theme = "hakuspace.theme.settings" in receipt.get("providers", {})
            expected_ids = [*SHELL_50, *QUALIFIED_GENERAL]
            expected_providers = [SHELL_PROVIDER.name, GENERAL_PROVIDER.name]
            if has_theme:
                expected_ids.extend(["theme.font.family", "theme.font.size"])
                expected_providers.append("hakuspace.theme.settings")
            self.assertEqual(len(cap["ids"]), len(expected_ids))
            self.assertEqual(cap["ids"], sorted(expected_ids))
            self.assertEqual(cap["providers"], expected_providers)
            gen_cap = query_agent_settings("capabilities", prefix="general", complete=True, source_root=self.source)
            self.assertEqual(gen_cap["ids"], QUALIFIED_GENERAL)
            shell_cap = query_agent_settings("capabilities", prefix="shell", complete=True, source_root=self.source)
            self.assertEqual(shell_cap["ids"], SHELL_50)

    def test_schema_parity_and_ui_discrepancies(self):
        if not self.attested:
            self.skipTest("requires S3.4a General provider attestation")
        with TemporaryDirectory(prefix="tensey-gen-schema-") as area, patch.dict(os.environ, {"HOME": area}):
            described = query_agent_settings("describe", QUALIFIED_GENERAL, source_root=self.source)
            self.assertEqual(described["status"], "ok")
            self.assertEqual(described["provider"], GENERAL_PROVIDER.name)
            self.assertEqual(described["preference_schema"], 1)
            for row in described["settings"]:
                sid = row["id"]
                inv = BY_ID[sid]
                with self.subTest(id=sid):
                    self.assertEqual(row["catalog_id"], inv["catalog_id"])
                    self.assertEqual(row["storage_key"], inv["storage_key"])
                    self.assertEqual(row["default"], inv["authoritative_default"]["value"])
                    self.assertEqual(row["unit"], inv["ui"].get("unit"))
                    self.assertEqual(row["ui_step"], inv["ui"].get("step"))
                    self.assertEqual(row["access"], {"read": True, "write": False, "verify_runtime": False})
                    bc = inv["backend_constraints"]
                    if row["type"] == "boolean":
                        self.assertEqual(row["constraints"], {})
                    elif row["type"] == "enum":
                        self.assertEqual(row["constraints"], {"values": bc["values"]})
                    else:
                        self.assertEqual(
                            row["constraints"],
                            {"minimum": bc["min"], "maximum": bc.get("max"), "quantum": bc.get("backend_step", 1)},
                        )
            for deferred_id in DEFERRED_GENERAL:
                self.assertEqual(query_agent_settings("get", [deferred_id], source_root=self.source)["status"],
                                 "unsupported_setting")

    def test_zero_inference_bilingual_agent_reads_and_zero_side_effects(self):
        if not self.attested:
            self.skipTest("requires S3.4a General provider attestation")
        with TemporaryDirectory(prefix="tensey-gen-agent-") as area:
            home = Path(area)
            marker = home / "shell-executed"
            cfg_dir = home / "hakucfg"
            cfg_dir.mkdir()
            template = (self.source / "src/home/hakucfg/setting.sh").read_text(encoding="utf-8")
            setting_sh = cfg_dir / "setting.sh"
            setting_sh.write_text(
                template
                .replace("NIGHT_LIGHT_TEMPERATURE=4000", "NIGHT_LIGHT_TEMPERATURE=7000")
                .replace("ACCENT_COLOR_BASED_ON_WALLPAPER=true", "ACCENT_COLOR_BASED_ON_WALLPAPER=false")
                .replace('REC_OPTS="-f 60"', f'REC_OPTS="$(touch {marker})"'),
                encoding="utf-8",
            )
            raw_before = setting_sh.read_bytes()
            expected_rev = "sha256:" + hashlib.sha256(raw_before).hexdigest()
            config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                             hakuspace_source=str(self.source))
            runner = AgentRunner(config, build_default_registry(config), NoInference())
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home)}):
                res_get = runner.run("What is general.settings.nightLightTemperature?")
                self.assertIn("7000 K", res_get.answer)
                self.assertEqual([c.tool for c in res_get.tool_calls], ["hakuspace_settings"])

                res_range = runner.run("Khoảng giá trị hợp lệ của general.settings.nightLightTemperature?")
                self.assertIn("≥1 K", res_range.answer)
                self.assertIn("bước UI 100", res_range.answer)

                res_alias = runner.run("Settings: wallpaper accent color")
                self.assertIn("vivid", res_alias.answer)
                self.assertIn("inactive", res_alias.answer)

                res_list = runner.run("List Hikai settings this Agent supports")
                self.assertIn("general.settings.accentColorBasedOnWallpaper", res_list.answer)

                res_deferred = runner.run("What is general.settings.wallDir?")
                self.assertIn("outside the qualified", res_deferred.answer)

                direct = query_agent_settings(
                    "get",
                    ["shell.sound.volume", "general.settings.nightLightTemperature"],
                    runtime=True,
                    source_root=self.source,
                )
                self.assertEqual(direct["status"], "ok")
                self.assertEqual([r["id"] for r in direct["settings"]],
                                 ["shell.sound.volume", "general.settings.nightLightTemperature"])
                self.assertEqual(direct["settings"][1]["preference"]["value"], 7000)
                self.assertEqual(direct["settings"][1]["effective"]["status"], "unverified")
                self.assertEqual(
                    query_agent_settings("get", ["general.settings.ramThresholdMb"], source_root=self.source)["revision"],
                    expected_rev,
                )
            self.assertFalse(marker.exists())
            self.assertEqual(set(cfg_dir.iterdir()), {setting_sh})
            self.assertEqual(setting_sh.read_bytes(), raw_before)

    def test_deployment_modes_and_tamper_fail_closed(self):
        if not self.attested:
            self.skipTest("requires S3.4a General provider attestation")
        with TemporaryDirectory(prefix="tensey-gen-deploy-") as area:
            repo, home, providers = make_fixture(self.source, Path(area))
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home)}):
                for mode, flags in providers.items():
                    with self.subTest(mode=mode):
                        got = query_agent_settings("get", QUALIFIED_GENERAL, **flags)
                        self.assertEqual(got["status"], "ok")
                        self.assertEqual(got["mode"], mode)
                        self.assertEqual(got["document_source"], "default_derived")
                self.assertFalse((home / "hakucfg").exists())

                copy_bin = Path(providers["copy"]["bin_dir"])
                receipt = copy_bin / PROVIDERS_ATTESTATION
                saved_receipt = receipt.read_bytes()
                receipt.write_bytes(saved_receipt.replace(b"shared/setting_ctl.py", b"shared/wrong.py"))
                self.assertEqual(query_agent_settings("get", ["general.settings.welcomeMsg"], bin_dir=copy_bin)["status"],
                                 "invalid_attestation")
                self.assertEqual(query_agent_settings("capabilities", bin_dir=copy_bin)["status"],
                                 "invalid_attestation")
                receipt.write_bytes(saved_receipt)

                ctl = copy_bin / "setting_ctl.py"
                ctl.write_bytes(ctl.read_bytes() + b"\n# tamper\n")
                self.assertEqual(query_agent_settings("get", ["general.settings.welcomeMsg"], bin_dir=copy_bin)["status"],
                                 "controller_digest_mismatch")


if __name__ == "__main__":
    unittest.main()

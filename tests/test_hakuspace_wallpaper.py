"""Targeted qualification tests for read-only Wallpaper Settings knowledge."""

import copy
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
    GENERAL_PROVIDER, PROVIDERS_ATTESTATION, SHELL_PROVIDER, THEME_PROVIDER, WALLPAPER_PROVIDER,
)
from tensey.hakuspace_settings import resolve_intent
from tensey.hakuspace_v4 import QUERY_DOMAINS, query_agent_settings
from tensey.hakuspace_visual import VISUAL_IDS
from tensey.safety import build_default_registry


INVENTORY = json.loads((ROOT / DOCS / "s3.1-settings-inventory.json").read_bytes())["settings"]
BY_ID = {row["stable_id"]: row for row in INVENTORY}
WALLPAPER_10 = sorted(
    row["stable_id"]
    for row in INVENTORY
    if row["stable_id"].startswith("wallpaper.")
    and row["classification"]["risk"] != "excluded"
)
DEFERRED_WALLPAPER = sorted(
    row["stable_id"]
    for row in INVENTORY
    if row["stable_id"].startswith("wallpaper.")
    and row["classification"]["risk"] == "excluded"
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


def has_wallpaper_attestation(root):
    if not root:
        return False
    receipt = Path(root) / "src/core" / PROVIDERS_ATTESTATION
    if not receipt.is_file():
        return False
    return WALLPAPER_PROVIDER.name in json.loads(receipt.read_text(encoding="utf-8")).get("providers", {})


class WallpaperRoutingTests(unittest.TestCase):
    def test_inventory_counts_and_preserved_limits(self):
        self.assertEqual(len(WALLPAPER_10), 10)
        self.assertEqual(DEFERRED_WALLPAPER, ["wallpaper.browser.showMetadata"])
        self.assertEqual(len(SHELL_50) + len(GENERAL_9) + len(THEME_IDS) + len(WALLPAPER_10), 71)
        self.assertEqual(sum(len(ids) for ids in QUERY_DOMAINS.values()), 14)
        self.assertEqual(len(set((*OWNER_MUTATION_IDS, *GEOMETRY_IDS, *CHROME_IDS, *VISUAL_IDS))), 14)

    def test_deterministic_bilingual_routing_and_mutation_rejection(self):
        prompts = (
            ("What is wallpaper.browser.filter?", "get", ("wallpaper.browser.filter",), "current"),
            ("Giá trị hiện tại của wallpaper.proxy.maxCacheMiB là gì?", "get", ("wallpaper.proxy.maxCacheMiB",), "current"),
            ("Allowed range for wallpaper.proxy.maxCacheMiB", "describe", ("wallpaper.proxy.maxCacheMiB",), "constraints"),
            ("Khoảng giá trị hợp lệ của wallpaper.playback.unloadDelaySec?", "describe", ("wallpaper.playback.unloadDelaySec",), "constraints"),
            ("Default value of wallpaper.playback.profile", "describe", ("wallpaper.playback.profile",), "default"),
            ("Describe wallpaper.browser.sort", "describe", ("wallpaper.browser.sort",), "description"),
            ("Settings: wallpaper filter", "get", (), "current"),
            ("Mô tả cài đặt: proxy cache size", "describe", (), "description"),
        )
        for prompt, op, ids, view in prompts:
            with self.subTest(prompt=prompt):
                intent = resolve_intent(prompt)
                self.assertIsNotNone(intent)
                self.assertEqual((intent.op, intent.ids, intent.view), (op, ids, view))
                self.assertIsNone(intent.status)
        for prompt in (
            "Set wallpaper.proxy.maxCacheMiB to 2048",
            "Đặt wallpaper.browser.filter thành video",
            "Change wallpaper.playback.loop = false",
        ):
            self.assertEqual(resolve_intent(prompt).status, "read_only")
            mutation = classify_mutation(prompt)
            self.assertIsNotNone(mutation)
            self.assertEqual(mutation.error, "unsupported_mutation_request")
            self.assertIsNone(mutation.setting)


@unittest.skipUnless(READ_ROOT, "paired HakuSpace source checkout required")
class PairedWallpaperProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(READ_ROOT).resolve(strict=True)
        cls.attested = has_wallpaper_attestation(cls.source)

    def test_backward_compatibility_or_71_qualified_capabilities(self):
        with TemporaryDirectory(prefix="tensey-wall-compat-") as area, patch.dict(os.environ, {"HOME": area}):
            cap = query_agent_settings("capabilities", complete=True, source_root=self.source)
            self.assertEqual(cap["status"], "ok")
            if not self.attested:
                self.assertEqual(len(cap["ids"]), 61)
                self.assertEqual(
                    query_agent_settings("get", ["wallpaper.browser.filter"], source_root=self.source)["status"],
                    "provider_unattested",
                )
                return
            self.assertGreaterEqual(len(cap["ids"]), 71)
            self.assertTrue(set([*SHELL_50, *GENERAL_9, *THEME_IDS, *WALLPAPER_10]) <= set(cap["ids"]))
            for provider_name in (
                SHELL_PROVIDER.name,
                GENERAL_PROVIDER.name,
                THEME_PROVIDER.name,
                WALLPAPER_PROVIDER.name,
            ):
                self.assertIn(provider_name, cap["providers"])
            wall_cap = query_agent_settings("capabilities", prefix="wallpaper", complete=True, source_root=self.source)
            self.assertEqual(wall_cap["ids"], WALLPAPER_10)

    def test_schema_parity_ui_discrepancy_and_deferred_show_metadata(self):
        if not self.attested:
            self.skipTest("requires S3.4c Wallpaper provider attestation")
        with TemporaryDirectory(prefix="tensey-wall-schema-") as area, patch.dict(os.environ, {"HOME": area}):
            described = query_agent_settings("describe", WALLPAPER_10, source_root=self.source)
            self.assertEqual(described["status"], "ok")
            self.assertEqual(described["provider"], WALLPAPER_PROVIDER.name)
            self.assertEqual(described["preference_schema"], 1)
            rows = {row["id"]: row for row in described["settings"]}
            for setting_id in WALLPAPER_10:
                row = rows[setting_id]
                inv = BY_ID[setting_id]
                self.assertEqual(row["default"], inv["authoritative_default"]["value"])
                self.assertEqual(row["storage_key"], inv["storage_key"])
                self.assertEqual(row["access"], {"read": True, "write": False, "verify_runtime": False})

            cache = rows["wallpaper.proxy.maxCacheMiB"]
            self.assertEqual(cache["constraints"], {"minimum": 64, "maximum": 65536, "quantum": 1})
            self.assertEqual(cache["unit"], "MiB")
            self.assertEqual(cache["ui_step"], 64)

            delay = rows["wallpaper.playback.unloadDelaySec"]
            self.assertEqual(delay["constraints"], {"minimum": 1, "maximum": 600, "quantum": 1})
            self.assertEqual(delay["unit"], "s")
            self.assertEqual(delay["ui_step"], 1)

            self.assertEqual(
                query_agent_settings("get", ["wallpaper.browser.showMetadata"], source_root=self.source)["status"],
                "unsupported_setting",
            )

    def test_zero_inference_legacy_migration_and_zero_lock_side_effects(self):
        if not self.attested:
            self.skipTest("requires S3.4c Wallpaper provider attestation")
        with TemporaryDirectory(prefix="tensey-wall-agent-") as area:
            home = Path(area)
            config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                             hakuspace_source=str(self.source))
            runner = AgentRunner(config, build_default_registry(config), NoInference())
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home)}):
                default_res = runner.run("What is wallpaper.proxy.maxCacheMiB?")
                self.assertIn("4096 MiB", default_res.answer)
                self.assertEqual([c.tool for c in default_res.tool_calls], ["hakuspace_settings"])
                self.assertFalse((home / "hakucfg").exists())

                state_file = home / "hakucfg/hikai/hikai-wallpaper.json"
                state_file.parent.mkdir(parents=True)
                doc = {
                    "version": 1,
                    "playback": {
                        "profile": "low-memory", "hardwareDecode": "prefer", "pauseWhenFullscreen": False,
                        "unloadWhenHidden": True, "unloadDelaySec": 45, "loop": True,
                    },
                    "proxy": {"buildPolicy": "manual", "maxCacheMiB": 4097},
                    "browser": {"filter": "all", "sort": "newest", "showMetadata": True, "motionPreview": False},
                }
                raw_text = json.dumps(doc, indent=2) + "\n"
                state_file.write_text(raw_text, encoding="utf-8")
                expected_rev = "sha256:" + hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

                migrated = query_agent_settings("get", ["wallpaper.browser.filter", "wallpaper.proxy.maxCacheMiB"], source_root=self.source)
                self.assertEqual(migrated["status"], "ok")
                self.assertEqual(migrated["document_source"], "migrated_in_memory")
                self.assertEqual(migrated["revision"], expected_rev)
                self.assertEqual(migrated["settings"][0]["preference"], {"source": "migrated_in_memory", "value": "static"})
                self.assertEqual(migrated["settings"][1]["preference"], {"source": "persisted", "value": 4097, "persisted": 4097})
                self.assertEqual(state_file.read_text(encoding="utf-8"), raw_text)
                self.assertEqual(set(state_file.parent.iterdir()), {state_file})

                res_range = runner.run("Allowed range for wallpaper.proxy.maxCacheMiB")
                self.assertIn("64", res_range.answer)
                self.assertIn("65536", res_range.answer)

                res_alias = runner.run("Settings: wallpaper filter")
                self.assertIn("static", res_alias.answer)

                mixed = query_agent_settings(
                    "get",
                    ["shell.sound.volume", "general.settings.welcomeMsg", "theme.font.family", "wallpaper.proxy.maxCacheMiB"],
                    runtime=True,
                    source_root=self.source,
                )
                self.assertEqual(mixed["status"], "ok")
                self.assertEqual(
                    [r["id"] for r in mixed["settings"]],
                    ["shell.sound.volume", "general.settings.welcomeMsg", "theme.font.family", "wallpaper.proxy.maxCacheMiB"],
                )
                self.assertEqual(mixed["settings"][3]["preference"]["value"], 4097)
                self.assertEqual(mixed["settings"][3]["effective"]["status"], "unverified")
                self.assertEqual(set(state_file.parent.iterdir()), {state_file})

    def test_deployment_modes_and_tamper_fail_closed(self):
        if not self.attested:
            self.skipTest("requires S3.4c Wallpaper provider attestation")
        with TemporaryDirectory(prefix="tensey-wall-deploy-") as area:
            repo, home, providers = make_fixture(self.source, Path(area))
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home)}):
                for mode, flags in providers.items():
                    with self.subTest(mode=mode):
                        got = query_agent_settings("get", ["wallpaper.browser.filter", "wallpaper.proxy.maxCacheMiB"], **flags)
                        self.assertEqual(got["status"], "ok")
                        self.assertEqual(got["mode"], mode)
                        self.assertEqual(got["document_source"], "default_derived")
                self.assertFalse((home / "hakucfg").exists())

                copy_bin = Path(providers["copy"]["bin_dir"])
                receipt = copy_bin / PROVIDERS_ATTESTATION
                saved_receipt = receipt.read_bytes()
                receipt.write_bytes(saved_receipt.replace(b"hikai/hikai_wallpaper_settings_ctl.py", b"hikai/wrong.py"))
                self.assertEqual(query_agent_settings("get", ["wallpaper.browser.filter"], bin_dir=copy_bin)["status"], "invalid_attestation")
                self.assertEqual(query_agent_settings("capabilities", bin_dir=copy_bin)["status"], "invalid_attestation")
                receipt.write_bytes(saved_receipt)

                ctl = copy_bin / "hikai_wallpaper_settings_ctl.py"
                ctl.write_bytes(ctl.read_bytes() + b"\n# tamper\n")
                self.assertEqual(query_agent_settings("get", ["wallpaper.browser.filter"], bin_dir=copy_bin)["status"], "controller_digest_mismatch")


if __name__ == "__main__":
    unittest.main()

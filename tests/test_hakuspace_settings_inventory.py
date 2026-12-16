import ast
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals.audit_hakuspace_settings import (
    CATALOG, DOCS, ROOT, build, encoded, enumerate_catalog, js_literal, static_value,
)


class StaticCatalogTests(unittest.TestCase):
    def test_read_literal_preserves_text_and_does_not_evaluate_expressions(self):
        self.assertEqual(js_literal('{id: "key", label: "Keep text, foo: bar"}'),
                         {"id": "key", "label": "Keep text, foo: bar"})
        with self.assertRaises(ValueError):
            js_literal('{id: runCommand()}')
        with self.assertRaises(ValueError):
            js_literal('{id: "first", id: "second"}')
        with self.assertRaises(ValueError):
            static_value(ast.parse('call()', mode="eval").body, {})

    def test_rejects_unknown_descriptor_assembly(self):
        with self.assertRaisesRegex(ValueError, "assembly"):
            enumerate_catalog("var descriptors = customCatalogue()")


@unittest.skipUnless(os.environ.get("HAKUSPACE_TEST_ROOT"), "paired HakuSpace source checkout required")
class PairedCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        area = Path(cls.enterClassContext(TemporaryDirectory(prefix="tensey-s31-")))
        cls.haku = historical_source(area, "haku", "HAKUSPACE_S31_SNAPSHOT",
                                     os.environ.get("HAKUSPACE_HISTORY_ROOT", os.environ["HAKUSPACE_TEST_ROOT"]),
                                     "fb0055814b410237a6d2771ffaedc8c852803a8c")
        cls.tensey = historical_source(area, "tensey", "TENSEY_S31_SNAPSHOT", ROOT,
                                       "0dc94167d27e2466367d922590028fcf48640b70")
        cls.inventory, cls.matrix = build(cls.haku, cls.tensey)

    def test_deterministic_source_reconciliation_and_all_dispositions(self):
        names = ("settings-inventory", "capability-matrix")
        for name, value in zip(names, (self.inventory, self.matrix), strict=True):
            self.assertEqual(encoded(value), (ROOT / DOCS / f"s3.1-{name}.json").read_bytes())
        self.assertEqual(build(self.haku, self.tensey), (self.inventory, self.matrix))
        summary = self.inventory["summary"]
        self.assertEqual(summary["providers"], {"shell": 51, "general": 17, "wallpaper": 11, "agent": 13,
                                                "runtime-state": 8, "theme": 2})
        self.assertEqual(summary["value_semantics"], {"independent_scalar_preference": 92, "list_preference": 2,
                                                      "derived_value": 1, "runtime_only": 7})
        rows = {row["catalog_id"]: row for row in self.inventory["settings"]}
        self.assertEqual((len(rows), len({row["stable_id"] for row in rows.values()})), (102, 102))
        self.assertTrue(all(row["proposed"]["disposition"] for row in rows.values()))
        self.assertTrue(all(dep["id"] in rows for row in rows.values() for dep in row["dependencies"]))
        self.assertEqual({row["id"] for row in self.inventory["non_catalog_preferences"]} & rows.keys(), set())

    def test_legacy_ids_defaults_and_pilot_boundaries(self):
        rows = {row["catalog_id"]: row for row in self.inventory["settings"]}
        for old, new in (("colorMode", "shell.appearance.colorMode"), ("surface", "shell.appearance.surfaceTone"),
                         ("radius", "shell.appearance.baseRadius"), ("idle-enabled", "shell.idle.enabled"),
                         ("idle-dimTimeout", "shell.idle.dimTimeout")):
            self.assertEqual(rows[old]["stable_id"], new)
        prompt_list = rows["shell.topbar.centerPromptList"]
        self.assertEqual((len(prompt_list["authoritative_default"]["value"]), len(prompt_list["ui"]["default"])), (7, 5))
        self.assertFalse(prompt_list["proposed"]["s3_2_scalar_read"])
        self.assertEqual(rows["shell.sound.volume"]["backend_constraints"]["backend_step"], 1)
        self.assertEqual({row["stable_id"] for row in rows.values() if row["current"]["qualified_isolated_mutation"]},
                         {"shell.sound.volume", "shell.sound.controls", "shell.sound.hover"})
        self.assertEqual({row["stable_id"] for row in rows.values() if row["proposed"]["s3_3_isolated_mutation_candidate"]},
                         {"shell.sound.system", "shell.sound.panels"})
        self.assertFalse(any(row["current"]["production_mutation_eligible"] for row in rows.values()))
        summary = self.inventory["summary"]
        self.assertEqual((summary["current_reads"], summary["s3_2_scalar_read_total"], summary["s3_2_new_read_candidates"]),
                         (10, 50, 40))

    def test_duplicate_id_and_unmapped_controller_fail(self):
        source = (self.haku / CATALOG).read_text()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            enumerate_catalog(source.replace('id: "dockbar"', 'id: "layout"', 1))
        original = Path.is_file
        blocked_path = self.haku / "src/core/hikai/hikai_settings_ctl.py"
        with patch.object(Path, "is_file", lambda path: path != blocked_path and original(path)):
            with self.assertRaisesRegex(ValueError, "Missing controller"):
                build(self.haku, self.tensey)

    def test_new_catalog_entry_requires_explicit_reconciliation(self):
        source = (self.haku / CATALOG).read_bytes()
        changed = source.replace(b'id: "font-size"', b'id: "audited-new-id"', 1)
        from evals import audit_hakuspace_settings as audit
        original = audit.read
        with patch.object(audit, "read", lambda path: changed if path == self.haku / CATALOG else original(path)):
            with self.assertRaisesRegex(ValueError, "requires reconciliation"):
                build(self.haku, self.tensey)


def historical_source(area, name, environment_key, repo, revision):
    if root := os.environ.get(environment_key):
        return Path(root).resolve(strict=True)
    destination = area / name
    destination.mkdir()
    archive = area / (name + ".tar")
    subprocess.run(["git", "archive", "--output", str(archive), revision], cwd=repo, check=True, timeout=60)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(destination)], check=True, timeout=60)
    archive.unlink()
    return destination

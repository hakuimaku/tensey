"""Candidate retrieval is read-only and tied to the provided V6 snapshot."""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from tensey.hakuspace_concepts import ConceptIndex, GUIDES, NIGHT_LIGHT, SCREENSHOT, TEMPERATURE
from tensey.hakuspace_knowledge import KnowledgeIndex, KnowledgeRecord, discover
from tensey.hakuspace_v4 import query_agent_settings


def catalog_fixture():
    records = {
        g.script: KnowledgeRecord(g.script, f"shared/{g.script}", g.explanation[0], 1, "shared", "command",
                                  g.key.split(".")[0], ("test",), g.script, g.fingerprint)
        for g in GUIDES
    }
    return KnowledgeIndex("fixture", "ready", records=records)


def capabilities_fixture():
    return {"status": "ok", "op": "capabilities",
            "settings": [{"id": TEMPERATURE}, {"id": "agent.env.port"}, {"id": "theme.font.family"}]}


class ConceptIndexTests(unittest.TestCase):
    def test_synonyms_typos_and_mixed_language(self):
        index = ConceptIndex(catalog_fixture(), capabilities_fixture())
        for prompt in ("nightlight", "lọc ánh sáng xanh", "làm ấm màn hình", "eye comfort",
                       "nightligth", "night ligth", "blue light filter", "chinh nl trong hs ntn"):
            with self.subTest(prompt=prompt):
                best = index.rank(prompt).best
                self.assertEqual(best.concept.key, NIGHT_LIGHT)
                self.assertEqual(best.concept.script, "nightlight_toggle.sh")
                self.assertEqual(best.concept.setting, TEMPERATURE)
                self.assertEqual(best.fuzzy, "ligth" in prompt)
        self.assertEqual(index.rank("Cổng agnet trên Hikai là gì?").best.concept.setting, "agent.env.port")
        self.assertEqual(index.rank("screenshto").best.concept.key, SCREENSHOT)
        self.assertEqual(index.rank("screen shot").best.concept.key, SCREENSHOT)

    def test_unavailable_and_changed_sources(self):
        previous = catalog_fixture()
        name = GUIDES[0].script
        changed = replace(previous.records[name], fingerprint="0" * 64)
        for snapshot in (None, replace(previous, status="invalid_provider"), replace(previous, records={name: changed})):
            index = ConceptIndex(snapshot, capabilities_fixture())
            best = index.rank("eye comfort").best
            self.assertIsNone(best.concept.guide)
            self.assertIsNone(best.concept.script)
            self.assertEqual(best.concept.setting, TEMPERATURE)
        for error in ({"status": "controller_digest_mismatch"}, {"truncated": True}, {"op": "get"}):
            index = ConceptIndex(previous, {**capabilities_fixture(), **error})
            self.assertIsNone(index.rank("nightlight").best.concept.setting)
            self.assertIsNone(index.rank("agent port").best)
        self.assertIsNone(ConceptIndex().rank("nightlight").best)

    def test_conflicting_targets_and_weak_tags(self):
        index = ConceptIndex(catalog_fixture(), capabilities_fixture())
        for query in ("nightlight and screenshot", "test", "agent port and font family"):
            self.assertTrue(index.rank(query).ambiguous)
            self.assertIsNone(index.rank(query).best)
        for query in ("man nl", "night flight", "port", "light", "x " * 50 + "screenshot", "`nightlight`"):
            self.assertIsNone(index.rank(query).best, query)

    @unittest.skipUnless(os.getenv("HAKUSPACE_TEST_ROOT"), "Needs a paired HakuSpace source checkout")
    def test_real_snapshot_coverage_and_reviewed_guides(self):
        root = Path(os.environ["HAKUSPACE_TEST_ROOT"]).resolve()
        source = discover(source_root=root)
        catalog = query_agent_settings("capabilities", source_root=root, complete=True, include_metadata=True)
        self.assertEqual(catalog["status"], "ok")
        with patch("subprocess.Popen", side_effect=AssertionError("retrieval must not execute scripts")):
            index = ConceptIndex(source, catalog)
            self.assertEqual({c.script for c in index.concepts.values() if c.script}, set(source.records))
            self.assertEqual({c.setting for c in index.concepts.values() if c.setting}, set(catalog["ids"]))
            for guide in GUIDES:
                self.assertEqual(index.concepts[guide.key].guide, guide)
            self.assertEqual(index.rank("Inference server port").best.concept.setting, "agent.env.port")
            self.assertEqual(index.rank("script chụp màn hình").best.concept.script, "screenshot.sh")
            self.assertTrue(index.rank("quay màn hình").ambiguous)

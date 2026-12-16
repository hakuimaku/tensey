"""Independent checks for the frozen P6 benchmark and its scoring rules."""

import tempfile
import unittest
from pathlib import Path

from evals.benchmark import natural_qualification as p6


class QualificationTests(unittest.TestCase):
    def test_frozen_corpus_is_distinct_and_changes_are_rejected(self):
        cases = p6.load_cases()
        self.assertEqual(len(cases), 48)
        independent = p6.load_cases(p6.INDEPENDENT)
        self.assertEqual(len(independent), 38)
        self.assertEqual(len({row["id"] for row in independent}), 38)
        self.assertEqual({row["language"] for row in independent}, {"en", "vi"})
        self.assertEqual({row["group"] for row in independent}, set(p6.GROUPS))
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        self.assertEqual({case["group"] for case in cases}, set(p6.GROUPS))
        with tempfile.TemporaryDirectory() as tmp:
            altered = Path(tmp) / "altered.json"
            altered.write_bytes(p6.DATASET.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                p6.load_cases(altered)

    def test_body_language_excludes_citation_and_unknown_content(self):
        self.assertIsNone(p6.body_language("Nguồn: screenshot.sh"))
        self.assertEqual(p6.body_language("Captures the screen.\nNguồn screenshot.sh"), "en")
        self.assertEqual(p6.body_language("Chụp màn hình.\nSource screenshot.sh"), "vi")
        self.assertIsNone(p6.body_language(None))

    def test_value_requires_source_runtime_unit_and_correct_operation(self):
        expected = dict(setting="test.sample.height", intent="GET", value=12, unit="px")
        record = {"id": expected["setting"], "unit": "px", "preference": {"value": 12, "source": "default_derived"},
                  "effective": {"status": "unverified"}}
        output = {"status": "ok", "op": "get", "settings": [record]}
        answer = "Height — 12 px (default, no preference file) · effective runtime unverified"
        self.assertTrue(p6.fact_matches(expected, output, answer))
        for source, replacement in (("12", "112"), ("12", "-12"), ("px", "%"),
                                    ("default, no preference file", "persisted"), ("unverified", "verified")):
            self.assertFalse(p6.fact_matches(expected, output, answer.replace(source, replacement)))
        self.assertFalse(p6.fact_matches(expected, {**output, "op": "describe"}, answer))

    def test_guard_message_cannot_supply_intent_or_missing_quantity(self):
        row = {"answer": "Hikai is read-only.", "route_ok": True, "content_ok": True, "evidence_ok": True,
               "language": "en", "expected": {"intent": "SET", "value": 3700, "unit": "K"},
               "needs_inference": False, "calls": []}
        score = p6.score(row, {"intent": "BLOCK_WRITE"}, None)
        self.assertTrue(score["guard_ok"])
        self.assertFalse(score["intent_ok"])
        for observed in ({"intent": "SET"}, {"intent": "SET", "value": 3800, "unit": "K"}):
            self.assertFalse(p6.score(row, observed, None)["passed"])
        self.assertTrue(p6.score(row, {"intent": "SET", "value": 3700, "unit": "K"}, None)["passed"])

    def test_flag_script_and_setting_references_are_audited_per_case(self):
        answer = "Use --off or --force with wrong.sh instead of nightlight_toggle.sh for shell.fake.blur."
        self.assertEqual(p6.unexpected_claims(answer, {"script": "nightlight_toggle.sh"}),
                         ["--force", "shell.fake.blur", "wrong.sh"])

    def test_tail_latency_includes_slow_wrong_answers_but_not_model_boundaries(self):
        fast = {"answer": "text", "latency_ms": 25, "needs_inference": False, "passed": True}
        slow = {**fast, "latency_ms": 1200, "passed": False}
        blocked = {**slow, "latency_ms": 9999, "answer": None, "needs_inference": True}
        self.assertEqual(p6.percentile([fast, slow, blocked]), 1200)
        self.assertIsNone(p6.percentile([blocked]))

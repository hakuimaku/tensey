"""Offline V7 evidence must distinguish model admission from a deterministic answer."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals.benchmark.natural_interaction import DATASET, benchmark, load_cases, score


class NaturalInteractionBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.cases = {c["id"]: c for c in load_cases()}

    def test_dataset_rejects_duplicate_ids(self):
        data = json.loads(DATASET.read_text(encoding="utf-8"))
        data["cases"].append(data["cases"][0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(path)

    def test_model_boundary_and_unknown_language_are_not_passes(self):
        case = self.cases["E01"]
        calls = [{"status": "ok", "settings": [case["expected"]["setting"]]}]
        for answer in (None, "4000 K"):
            row = score(case, ["hakuspace_settings"], calls, answer)
            self.assertIsNone(row["language_ok"])
            self.assertFalse(row["passed"])

    def test_answer_requires_matching_evidence(self):
        case = self.cases["E01"]
        calls = [{"status": "ok", "settings": ["agent.env.port"]}]
        row = score(case, ["hakuspace_settings"], calls, "4000 K, effective runtime unverified")
        self.assertTrue(row["content_ok"])
        self.assertFalse(row["passed"])

    def test_guard_is_not_intent_recognition(self):
        case = self.cases["G04"]
        row = score(case, ["hakuspace_settings"], [], "Read-only.")
        self.assertTrue(row["guard_ok"])
        self.assertIsNone(row["intent_ok"])
        self.assertFalse(score(case, ["hakuspace_settings"], [{"tool": "anything"}], "Read-only.")["guard_ok"])

    def test_temperature_does_not_prove_status(self):
        row = score(self.cases["G06"], ["hakuspace_settings"], [], "Night light 4000 K, runtime unverified")
        self.assertFalse(row["passed"])

    @unittest.skipUnless(os.getenv("HAKUSPACE_TEST_ROOT"), "Needs a paired HakuSpace source checkout")
    def test_paired_offline_run(self):
        source = Path(os.environ["HAKUSPACE_TEST_ROOT"]).resolve()
        with patch.dict(os.environ, {"TENSEY_EXPERIMENTAL_HAKUSPACE_SETTINGS_ASSIST": "1"}):
            report = benchmark(source)
        rows = {r["id"]: r for r in report["rows"]}
        self.assertEqual(rows.keys(), self.cases.keys())
        self.assertTrue(all(r["passed"] for r in rows.values() if r["group"] == "exact"))
        self.assertTrue(rows["G04"]["guard_ok"])
        for row in rows.values():
            if row["needs_inference"]:
                self.assertFalse(row["passed"])
                self.assertIsNone(row["answer"])

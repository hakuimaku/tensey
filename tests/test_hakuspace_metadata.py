"""A pinned V4 metadata projection cannot confer authority or cache a user value."""

from hashlib import sha256
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.benchmark.hakuspace_s1 import make_fixture
from evals.benchmark.settings_metadata import projection
from tensey import hakuspace_v4 as v4
from tensey.hakuspace_providers import PROVIDERS_ATTESTATION
from tensey.hakuspace_settings import TransportMetrics

SOURCE = Path(os.environ.get("HAKUSPACE_TEST_ROOT", "/home/hakuimaku/hakuspace"))


def terms(**kwargs):
    return v4.query_agent_settings("capabilities", include_metadata=True, complete=True,
                                   pinned_metadata=True, **kwargs)


class MetadataTests(unittest.TestCase):
    def setUp(self):
        v4.clear_capability_cache()
        self.addCleanup(v4.clear_capability_cache)
        area = TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.home = Path(area.name)
        self.enterContext(patch.dict(os.environ, {"HOME": area.name, "PATH": os.defpath}, clear=True))

    def test_pins_match_live_v4_and_contain_only_search_metadata(self):
        self.assertEqual(Path(v4.__file__).with_name("hakuspace_metadata.py").read_text(),
                         projection(SOURCE) + "\n")
        with patch.object(v4, "run_provider", side_effect=AssertionError("unexpected discovery")):
            result = terms(source_root=SOURCE)
        self.assertEqual(len(result["ids"]), 84)
        self.assertTrue(all(row.keys() == {"id", "label", "aliases", "type", "description"}
                            for row in result["settings"]))

    def test_recheck_receipt_and_controller_even_when_warm(self):
        _, _, fixture = make_fixture(SOURCE, self.home)
        directory = Path(fixture["copy"]["bin_dir"])
        self.assertEqual(terms(bin_dir=directory)["status"], "ok")
        for file, status in ((directory / PROVIDERS_ATTESTATION, "invalid_attestation"),
                             (directory / "hikai_runtime_state_ctl.py", "controller_digest_mismatch")):
            saved = file.read_bytes()
            file.write_bytes(saved.replace(b"hikai/hikai_runtime_state_ctl.py", b"hikai/wrong.py")
                             if status == "invalid_attestation" else saved + b"\n")
            self.assertEqual(terms(bin_dir=directory)["status"], status)
            file.write_bytes(saved)

        controller = directory / "hikai_runtime_state_ctl.py"
        changed = controller.read_bytes().replace(b'"Cava height"', b'"Visualizer band height"')
        controller.write_bytes(changed)
        receipt = directory / PROVIDERS_ATTESTATION
        doc = json.loads(receipt.read_text())
        doc["providers"]["hakuspace.hikai.runtime"]["sha256"] = sha256(changed).hexdigest()
        receipt.write_text(json.dumps(doc))
        metrics = TransportMetrics()
        result = terms(bin_dir=directory, metrics=metrics)
        self.assertGreater(metrics.subprocesses, 0)
        labels = {r["id"]: r["label"] for r in result["settings"]}
        self.assertEqual(labels["runtime.cava.height"], "Visualizer band height")

    def test_get_fresh_even_when_pinned_and_renegotiate_after_stale(self):
        def read(expected_processes):
            metrics = TransportMetrics()
            result = v4.query_agent_settings("get", ["runtime.idle.keepAwake"], source_root=SOURCE,
                                             metrics=metrics, pinned_metadata=True)
            self.assertEqual(metrics.subprocesses, expected_processes)
            return result

        self.assertFalse(read(1)["settings"][0]["preference"]["value"])
        state = self.home / ".local/state/hakuspace/state/[system].idle-inhibit.enabled"
        state.parent.mkdir(parents=True)
        state.write_text("1\n")
        self.assertTrue(read(1)["settings"][0]["preference"]["value"])

        def stale(controller, payload, metrics):
            reply = json.loads(original(controller, payload, metrics))
            reply["status"] = "stale_catalog"
            return json.dumps({k: reply[k] for k in v4.BASE.split()}).encode()

        original = v4.run_provider
        with patch.object(v4, "run_provider", stale):
            self.assertEqual(read(1)["status"], "stale_catalog")
        self.assertTrue(read(2)["settings"][0]["preference"]["value"])

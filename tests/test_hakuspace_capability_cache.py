"""Targeted V6-A1.1 tests for bounded digest-keyed capability and static schema caching."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from evals.benchmark.hakuspace_s1 import make_fixture
from tensey.hakuspace_knowledge import ProviderError
from tensey.hakuspace_providers import PROVIDERS_ATTESTATION, SHELL_PROVIDER
from tensey.hakuspace_settings import CONTROLLER_PATH, MAX_RESPONSE
from tensey.hakuspace_v4 import (
    MAX_CAPABILITY_CACHE_ENTRIES, ScalarReader, capability_cache_info, clear_capability_cache,
    query_agent_settings,
)


SOURCE = Path("/home/hakuimaku/hakuspace")
ALL_MIXED = (
    "shell.sound.volume",
    "general.settings.welcomeMsg",
    "theme.font.family",
    "wallpaper.proxy.maxCacheMiB",
    "agent.env.model",
    "runtime.cava.height",
)


def new_metrics():
    return SimpleNamespace(subprocesses=0, ipc_subprocesses=0, request_bytes=0, response_bytes=0)


class CapabilityCacheTests(unittest.TestCase):
    def setUp(self):
        clear_capability_cache()

    def tearDown(self):
        clear_capability_cache()

    def test_warm_subprocess_reduction_and_fresh_preference_reads(self):
        with TemporaryDirectory(prefix="tensey-a11-live-") as area:
            home = Path(area)
            env = {**os.environ, "HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}
            with patch.dict(os.environ, env):
                m_cold_cap = new_metrics()
                cap_cold = query_agent_settings("capabilities", complete=True, source_root=SOURCE, metrics=m_cold_cap)
                self.assertEqual(cap_cold["status"], "ok")
                self.assertEqual(len(cap_cold["ids"]), 84)
                self.assertEqual(m_cold_cap.subprocesses, 14)

                m_warm_cap = new_metrics()
                cap_warm = query_agent_settings("capabilities", complete=True, source_root=SOURCE, metrics=m_warm_cap)
                self.assertEqual(cap_warm["ids"], cap_cold["ids"])
                self.assertEqual(m_warm_cap.subprocesses, 0)

                m_cold_alias = new_metrics()
                alias_cold = query_agent_settings("get", alias="cava visualizer", source_root=SOURCE, metrics=m_cold_alias)
                self.assertEqual(alias_cold["status"], "ok")
                self.assertGreaterEqual(m_cold_alias.subprocesses, 11)

                m_warm_alias_get = new_metrics()
                alias_warm_get = query_agent_settings("get", alias="cava visualizer", source_root=SOURCE, metrics=m_warm_alias_get)
                self.assertEqual(alias_warm_get["status"], "ok")
                self.assertEqual(m_warm_alias_get.subprocesses, 1)

                m_warm_alias_desc = new_metrics()
                alias_warm_desc = query_agent_settings("describe", alias="agent model", source_root=SOURCE, metrics=m_warm_alias_desc)
                self.assertEqual(alias_warm_desc["status"], "ok")
                self.assertEqual(m_warm_alias_desc.subprocesses, 0)

                m_warm_exact = new_metrics()
                exact_get = query_agent_settings("get", ["runtime.cava.height"], source_root=SOURCE, metrics=m_warm_exact)
                self.assertEqual(exact_get["status"], "ok")
                self.assertEqual(exact_get["settings"][0]["preference"]["value"], 72)
                self.assertEqual(m_warm_exact.subprocesses, 1)

                m_warm_mixed = new_metrics()
                mixed = query_agent_settings("get", list(ALL_MIXED), source_root=SOURCE, metrics=m_warm_mixed)
                self.assertEqual(mixed["status"], "ok")
                self.assertEqual(m_warm_mixed.subprocesses, 6)

                state_file = home / ".local/state/hakuspace/state/[cava].height"
                state_file.parent.mkdir(parents=True)
                state_file.write_text("120\n", encoding="utf-8")
                m_updated = new_metrics()
                updated = query_agent_settings("get", ["runtime.cava.height"], source_root=SOURCE, metrics=m_updated)
                self.assertEqual(updated["document_source"], "persisted")
                self.assertEqual(updated["settings"][0]["preference"]["value"], 120)
                self.assertEqual(m_updated.subprocesses, 1)

                cap_warm["ids"].append("mutated.id")
                self.assertEqual(len(query_agent_settings("capabilities", complete=True, source_root=SOURCE)["ids"]), 84)

    def test_fresh_attestation_tamper_rejection_and_digest_invalidation(self):
        with TemporaryDirectory(prefix="tensey-a11-attest-") as area:
            repo, home, providers = make_fixture(SOURCE, Path(area))
            copy_bin = Path(providers["copy"]["bin_dir"])
            env = {**os.environ, "HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}
            with patch.dict(os.environ, env):
                warm = query_agent_settings("capabilities", complete=True, bin_dir=copy_bin)
                self.assertEqual(warm["status"], "ok")
                self.assertEqual(len(warm["ids"]), 84)
                self.assertEqual(capability_cache_info()["entries"], 6)

                receipt = copy_bin / PROVIDERS_ATTESTATION
                saved_receipt = receipt.read_bytes()
                receipt.write_bytes(saved_receipt.replace(b"hikai/hikai_runtime_state_ctl.py", b"hikai/wrong.py"))
                self.assertEqual(query_agent_settings("capabilities", bin_dir=copy_bin)["status"], "invalid_attestation")
                self.assertEqual(query_agent_settings("get", ["runtime.cava.enabled"], bin_dir=copy_bin)["status"], "invalid_attestation")
                receipt.write_bytes(saved_receipt)

                ctl = copy_bin / "hikai_runtime_state_ctl.py"
                saved_ctl = ctl.read_bytes()
                ctl.write_bytes(saved_ctl + b"\n# tamper\n")
                self.assertEqual(query_agent_settings("get", ["runtime.cava.enabled"], bin_dir=copy_bin)["status"], "controller_digest_mismatch")
                ctl.write_bytes(saved_ctl)

                # Legitimate digest change invalidates old key cleanly.
                import hashlib
                new_ctl = saved_ctl.replace(b'"Cava height"', b'"Visualizer band height"')
                ctl.write_bytes(new_ctl)
                new_sha = hashlib.sha256(new_ctl).hexdigest()
                receipt_doc = json.loads(saved_receipt.decode("utf-8"))
                receipt_doc["providers"]["hakuspace.hikai.runtime"]["sha256"] = new_sha
                receipt.write_text(json.dumps(receipt_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

                m_reloaded = new_metrics()
                desc = query_agent_settings("describe", ["runtime.cava.height"], bin_dir=copy_bin, metrics=m_reloaded)
                self.assertEqual(desc["status"], "ok")
                self.assertEqual(desc["settings"][0]["label"], "Visualizer band height")
                self.assertEqual(m_reloaded.subprocesses, 2)

    def test_never_caches_failures_or_legacy_v1_and_bounds_lru(self):
        with patch("tensey.hakuspace_v4.run_provider", side_effect=ProviderError("provider_timeout")):
            with self.assertRaises(ProviderError):
                ScalarReader(b"timeout-bytes", provider=SHELL_PROVIDER, use_cache=True)
        self.assertEqual(capability_cache_info()["entries"], 0)

        def v1_reply(_, payload, _metrics=None):
            req = json.loads(payload)
            return json.dumps({
                "version": 1, "preference_schema": SHELL_PROVIDER.preference_schema,
                "provider": SHELL_PROVIDER.name, "request_id": req["request_id"],
                "op": req["op"], "status": "unsupported_protocol",
            }).encode("ascii")

        with patch("tensey.hakuspace_v4.run_provider", side_effect=v1_reply):
            reader = ScalarReader(b"legacy-v1-bytes", provider=SHELL_PROVIDER, use_cache=True)
            self.assertEqual(reader.capability["version"], 1)
        self.assertEqual(capability_cache_info()["entries"], 0)

        with TemporaryDirectory(prefix="tensey-a11-v1-") as area:
            home = Path(area)
            with patch.dict(os.environ, {"HOME": str(home)}), \
                    patch("tensey.hakuspace_v4.select_controller", return_value=(b"v1-ctl", "source")), \
                    patch("tensey.hakuspace_v4.run_provider", side_effect=v1_reply), \
                    patch("tensey.hakuspace_v4.legacy_settings", return_value={"status": "ok", "version": 2, "settings": []}) as legacy:
                res = query_agent_settings("get", ["shell.sound.volume"], source_root=SOURCE)
                self.assertEqual(res["status"], "ok")
                self.assertEqual(legacy.call_count, 1)
        self.assertEqual(capability_cache_info()["entries"], 0)

        shell_bytes = (SOURCE / "src/core" / CONTROLLER_PATH).read_bytes()
        with TemporaryDirectory(prefix="tensey-a11-lru-") as area, patch.dict(os.environ, {"HOME": area}):
            clear_capability_cache()
            for index in range(MAX_CAPABILITY_CACHE_ENTRIES + 8):
                variant = shell_bytes + f"\n# lru-{index}\n".encode("ascii")
                ScalarReader(variant, provider=SHELL_PROVIDER, use_cache=True)
            self.assertEqual(capability_cache_info()["entries"], MAX_CAPABILITY_CACHE_ENTRIES)


if __name__ == "__main__":
    unittest.main()

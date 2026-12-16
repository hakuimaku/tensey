import copy
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals.audit_hakuspace_settings import CATALOG, DOCS, ROOT, enumerate_catalog
from evals.benchmark.hakuspace_s1 import VOLUME, controller_module, make_fixture
from tensey.hakuspace_knowledge import ProviderError
from tensey.hakuspace_settings import CONTROLLER_PATH, RUNTIME_IDS, compact_settings, resolve_intent
from tensey.hakuspace_v4 import (
    BASE, LIMITS, OPERATIONS, ScalarReader, clear_capability_cache, query_agent_settings,
)

from test_hakuspace_settings_inventory import historical_source


PROVIDER = "hakuspace.hikai.shell"
REVISION = "sha256:" + "a" * 64
READ_ROOT = os.environ.get("HAKUSPACE_TEST_ROOT")
EXPECTED = {row["stable_id"]: row for row in json.loads(
    (ROOT / DOCS / "s3.1-settings-inventory.json").read_bytes())["settings"] if row["proposed"]["s3_2_scalar_read"]}


def envelope(request, **data):
    return dict(version=request["version"], preference_schema=16, provider=PROVIDER,
                request_id=request["request_id"], op=request["op"], status="ok") | data


def capabilities(request):
    return envelope(request, catalog_revision=REVISION, catalog_size=50, operations=list(OPERATIONS),
                    limits=LIMITS.copy(), write=False)


class ResponseTests(unittest.TestCase):
    def test_runtime_routing_is_explicit_in_both_languages(self):
        for prompt in (f"What is the value currently applied for {VOLUME}?",
                       f"Giá trị đang áp dụng của {VOLUME} là gì?"):
            self.assertEqual(resolve_intent(prompt).arguments, {"op": "get", "ids": [VOLUME], "runtime": True})
        for prompt in (f"What is the current value of {VOLUME}?", f"Giá trị hiện tại của {VOLUME} là gì?"):
            self.assertEqual(resolve_intent(prompt).arguments, {"op": "get", "ids": [VOLUME]})

    def test_malformed_or_uncorrelated_probe_never_admits_fallback(self):
        invalid = [
            b'{"status":NaN}', b'{"status":Infinity}', b'{"version":4,"version":4}',
            b'{"x":"\\ud800"}', b"x" * 16385,
            {"provider": "foreign"}, {"preference_schema": "16"}, {"write": 0},
            {"catalog_size": True}, {"extra": False}, {"limits": LIMITS | {"request_ids": 10.0}},
            {"version": 1, "status": "unsupported_protocol"},
        ]
        for mutation in invalid:
            with self.subTest(mutation=str(mutation)[:100]):
                def reply(code, data, metrics):
                    return mutation if isinstance(mutation, bytes) else json.dumps(
                        capabilities(json.loads(data)) | mutation).encode()

                with patch("tensey.hakuspace_v4.select_controller", return_value=(b"attested", "source")), \
                        patch("tensey.hakuspace_v4.run_provider", side_effect=reply) as provider, \
                        patch("tensey.hakuspace_v4.legacy_settings", side_effect=AssertionError("legacy fallback")):
                    self.assertEqual(query_agent_settings("get", [VOLUME])["status"], "invalid_v4_response")
                    self.assertEqual(provider.call_count, 1)

    def test_exact_fallback_and_timeout(self):
        def fallback(code, data, metrics):
            keys = envelope(json.loads(data), version=1, status="unsupported_protocol")
            self.assertEqual(set(keys), set(BASE.split()))
            return json.dumps(keys).encode()

        with patch("tensey.hakuspace_v4.select_controller", return_value=(b"attested", "source")), \
                patch("tensey.hakuspace_v4.run_provider", side_effect=fallback), \
                patch("tensey.hakuspace_v4.legacy_settings", return_value={"status": "ok"}) as legacy:
            self.assertEqual(query_agent_settings("get", [VOLUME])["status"], "ok")
            legacy.assert_called_once_with(b"attested", "get", [VOLUME], None)

        with patch("tensey.hakuspace_v4.select_controller", return_value=(b"attested", "source")), \
                patch("tensey.hakuspace_v4.run_provider", side_effect=ProviderError("provider_timeout")), \
                patch("tensey.hakuspace_v4.legacy_settings", side_effect=AssertionError("legacy fallback")):
            self.assertEqual(query_agent_settings("get", [VOLUME])["status"], "provider_timeout")

    def test_page_contract_and_controller_snapshot(self):
        ids = sorted(EXPECTED)
        names = ["same"] * 50
        mutations = {
            "wrong_revision": lambda result: result.update(catalog_revision="sha256:" + "b" * 64),
            "same_cursor": lambda result: result.update(next_after_id=result["after_id"]),
            "wrong_total": lambda result: result.update(total=49),
            "wrong_truncation": lambda result: result.update(truncated=False),
            "wrong_provider": lambda result: result.update(provider="hakuspace.hikai.other"),
            "unsorted": lambda result: result["settings"].reverse(),
            "duplicate": lambda result: result["settings"].__setitem__(1, result["settings"][0]),
            "non_advancing": lambda result: result["settings"][0].update(id=result["after_id"]),
        }

        def make_reply(code, data, metrics):
            self.assertIs(code, trusted)
            request = json.loads(data)
            if request["op"] == "capabilities":
                return json.dumps(capabilities(request)).encode()
            cursor = request["after_id"]
            start = ids.index(cursor) + 1 if cursor else 0
            selected = ids[start:start + 24]
            more = start + len(selected) < len(ids)
            rows = [{"id": name, "label": names[index], "type": "boolean",
                     "availability": {"status": "supported", "shells": ["hikai"], "compositors": ["hyprland", "niri", "mango"]}}
                    for index, name in enumerate(selected)]
            result = envelope(request, catalog_revision=REVISION, prefix=None, after_id=cursor, limit=24,
                              total=50, count=len(rows), settings=rows, truncated=more,
                              next_after_id=selected[-1] if more else None)
            if cursor and mutation:
                mutations[mutation](result)
            return json.dumps(result).encode()

        trusted = bytes(range(16))
        for mutation in (None, *mutations):
            with self.subTest(mutation=mutation), patch("tensey.hakuspace_v4.run_provider", side_effect=make_reply):
                reader = ScalarReader(trusted)
                if mutation is None:
                    result = reader.pages()
                    self.assertEqual((result["pages"], result["ids"]), (3, ids))
                else:
                    with self.assertRaisesRegex(ProviderError, "invalid_v4_response"):
                        reader.pages()

    def test_compact_caps_use_utf8_bytes_and_keep_truncation(self):
        output = {"status": "ok", "op": "describe", "settings": [
            {"id": f"shell.group.field{i}", "description": "Mô tả cài đặt"} for i in range(15)
        ]}
        for budget in (130, 400, 3000):
            compact = compact_settings(output, budget)
            self.assertLessEqual(len(compact.encode()), min(budget, 1400))
            result = json.loads(compact)
            self.assertLessEqual(len(result["settings"]), 8)
            self.assertTrue(result["truncated"])


@unittest.skipUnless(READ_ROOT, "paired HakuSpace source checkout required")
class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(READ_ROOT)
        cls.candidate = controller_module(cls.source)
        if not hasattr(cls.candidate, "FIELDS"):
            raise unittest.SkipTest("S3.2 candidate snapshot required for v4 parity tests")
        cls.area = Path(cls.enterClassContext(TemporaryDirectory(prefix="tensey-s32-")))
        cls.baseline_root = historical_source(cls.area, "baseline", "HAKUSPACE_S31_SNAPSHOT",
                                              os.environ.get("HAKUSPACE_HISTORY_ROOT", READ_ROOT),
                                              "fb0055814b410237a6d2771ffaedc8c852803a8c")
        cls.baseline = controller_module(cls.baseline_root)

    def test_current_inventory_and_qml_projection(self):
        old, new = self.baseline, self.candidate
        self.assertEqual(old.encoded_preferences(old.DEFAULTS), new.encoded_preferences(new.DEFAULTS))
        self.assertEqual(set(EXPECTED), set(new.FIELDS))
        self.assertEqual(Counter(field.kind for field in new.FIELDS.values()), {"boolean": 25, "integer": 12, "enum": 13})
        catalog = enumerate_catalog((self.source / CATALOG).read_text())
        qml = CATALOG.parent.parent
        for relative in (CATALOG, qml / "config/Defaults.js", qml / "services/IdleService.qml",
                         qml / "services/SettingsCoordinator.qml"):
            self.assertEqual((self.source / relative).read_bytes(), (self.baseline_root / relative).read_bytes(), relative)
        store = qml / "services/ShellSettingsStore.qml"
        def split_guard(root):
            before, guard = (root / store).read_bytes().split(b"    function mutationEligible(", 1)
            guard, after = guard.split(b"    function releaseMutation(", 1)
            return before, guard, after

        before, guard, after = split_guard(self.source)
        historical_before, historical_guard, historical_after = split_guard(self.baseline_root)
        if hasattr(new, "DOMAIN_RUNTIME_PROTOCOL"):
            old_block = b'        if (mutationTarget && section === "sound" && (key === mutationTarget || key === "enabled")) return'
            new_block = (
                b'        const path = section + "." + key\n'
                b'        if (mutationTarget && (path === mutationTarget\n'
                b'                || (mutationTarget.startsWith("sound.") ? path === "sound.enabled"\n'
                b'                    : GeometrySettingsState.dependencies(mutationTarget).includes(path)))) return'
            )
            if hasattr(new, "CHROME_IDS"):
                dependency = b'                    : ChromeSettingsState.keys.includes(mutationTarget) ? ChromeSettingsState.inputs.includes(path)\n'
                self.assertIn(dependency, before)
                self.assertIn(b'ChromeSettingsState.layoutIdentity(key)', guard)
                before = before.replace(dependency, b'', 1)
            if hasattr(new, "VISUAL_IDS"):
                dependency = b'                    : ChromeSettingsState.visualKeys.includes(mutationTarget) ? ChromeSettingsState.visualDependencies(mutationTarget).includes(path)\n'
                self.assertIn(dependency, before)
                self.assertIn(b'ChromeSettingsState.visualIdentity(key)', guard)
                before = before.replace(dependency, b'', 1)
            self.assertIn(new_block, before)
            self.assertEqual(before.replace(new_block, old_block, 1), historical_before)
            self.assertEqual(after, historical_after)
            self.assertIn(b'qualified === true && ["sound.system", "sound.panels"].includes(key)', guard)
            self.assertIn(b'["appearance.baseRadius", "roundedScreen.radius"].includes(key)', guard)
            signature = b"mutationEligible(key, revision, qualified, geometry, chrome)" if hasattr(new, "CHROME_IDS") else b"mutationEligible(key, revision, qualified, geometry)"
            if hasattr(new, "VISUAL_IDS"):
                signature = signature[:-1] + b", visual)"
            self.assertIn(signature, guard)
        elif hasattr(new, "EXTENDED_RUNTIME_PROTOCOL"):
            self.assertEqual((before, after), (historical_before, historical_after))
            self.assertIn(b'qualified === true && ["system", "panels"].includes(key)', guard)
            self.assertIn(b"mutationEligible(key, revision, qualified)", guard)
        else:
            self.assertEqual((before, after), (historical_before, historical_after))
            self.assertEqual(guard, historical_guard)
        for name, record in EXPECTED.items():
            desc = new.scalar_definition(name, new.FIELDS[name])
            with self.subTest(setting=name):
                self.assertEqual(desc["catalog_id"], record["catalog_id"])
                self.assertIn(desc["catalog_id"], catalog)
                self.assertEqual(desc["storage_key"], record["storage_key"])
                self.assertEqual(desc["default"], record["authoritative_default"]["value"])
                self.assertIs(type(desc["default"]), type(record["authoritative_default"]["value"]))
                self.assertEqual(desc["ui_step"], record["ui"]["step"])
                self.assertEqual(desc["unit"], record["ui"].get("unit"))
                backend = record["backend_constraints"]
                if desc["type"] == "integer":
                    self.assertEqual(desc["constraints"], {"minimum": backend["min"], "maximum": backend["max"],
                                                           "quantum": backend["backend_step"]})
                elif desc["type"] == "enum":
                    self.assertEqual(desc["constraints"]["values"], backend["values"])
        inventory = json.loads((ROOT / DOCS / "s3.1-settings-inventory.json").read_bytes())
        prompt = next(row for row in inventory["settings"] if row["stable_id"] == "shell.topbar.centerPromptList")
        self.assertEqual((len(prompt["ui"]["default"]), len(new.DEFAULTS["topbar"]["centerPromptList"])), (5, 7))
        idle = (self.source / qml / "services/IdleService.qml").read_text()
        self.assertIn("effectiveLockTimeout + (settings.displayOffEnabled ? settings.displayOffTimeout : 0)", idle)
        self.assertIn("effectiveDisplayTimeout + (settings.suspendEnabled ? settings.suspendTimeout : 0)", idle)
        self.assertEqual(tuple(new.RUNTIME_IDS), RUNTIME_IDS)
        for name, field in new.FIELDS.items():
            self.assertFalse(new.scalar_definition(name, field)["access"]["write"])

    def test_validator_default_endpoints_interstitial_and_types(self):
        old, new = self.baseline, self.candidate

        def accepts(module, value, partial=True):
            try:
                return True, module.validate(value, partial=partial)
            except ValueError as error:
                return False, str(error)

        for name, field in new.FIELDS.items():
            group, key = name.split(".")[1:]
            probes = [None, "", "true", "24", [], {}, 1.0, True, False, -1, 0, 1, -24, 24, field.default]
            if field.kind == "integer":
                low, high, quantum = field.domain
                probes.extend((low-1, low, low+1, low+quantum, (low+high)//2, high-1, high, high+1))
                if name in (VOLUME, "shell.dock.iconSize"):
                    probes.extend(range(low - 1, high + 2))
            elif field.kind == "enum":
                probes.extend(field.domain)
            for value in probes:
                data = {group: {key: value}}
                self.assertEqual(accepts(old, data), accepts(new, data), (name, value, type(value)))
        for patch_data in ({}, {"dock": {}}, {"dock": {"unknown": 1}}, {"other": {}}, {"version": True},
                           {"chrome": {"statusEdge": "right"}}, {"topbar": {"centerPromptList": ["one", "one"]}},
                           {"topbar": {"centerPromptDuration": 3}}, {"topbar": {"centerPromptInterval": 86399}}):
            self.assertEqual(accepts(old, patch_data), accepts(new, patch_data))
            self.assertEqual(accepts(old, patch_data, False), accepts(new, patch_data, False))

    def test_every_historical_schema_migration(self):
        baseline = self.baseline
        for version in range(1, 17):
            data = copy.deepcopy(baseline.DEFAULTS)
            data["version"] = version
            if version <= 6:
                del data["appearance"]["colorMode"]
            if version <= 10:
                del data["chrome"]
            if version <= 12:
                del data["sound"]
            if version <= 7:
                del data["idle"]
            if version <= 2:
                del data["dock"]
            if version == 1:
                del data["roundedScreen"]
                data["topbar"] = {"clock": False, "recorder": False}
            if version in (3, 4):
                for key in ("showTrash", "showDevices"):
                    del data["dock"][key]
                if version == 3:
                    for key in ("hoverLift", "hoverScale"):
                        del data["dock"][key]
            if version == 5:
                data["dock"]["style"] = "bar"
            if version in (8, 9):
                data["idle"]["dimTimeout"] = 307
            if version == 11:
                data["topbar"]["recorder"] = False
            if version >= 11 and version <= 15:
                data["chrome"].pop("agentOpenTrigger")
            expected = baseline.migrate(data)
            self.assertEqual(self.candidate.migrate(data), expected, version)
            self.assertEqual(expected[1], version < 16)

    def test_legacy_read_write_reset_and_dock_side_effect(self):
        results = []
        for source in (self.baseline_root, self.source):
            with TemporaryDirectory(dir=self.area) as scratch:
                home = Path(scratch)
                controller = source / "src/core" / CONTROLLER_PATH
                prefs = home / "hakucfg/hikai/hikai-shell.json"
                pins = home / "hakucfg/config/taskbar-pin-apps"
                pins.parent.mkdir(parents=True)
                pins.write_bytes((source / "src/home/hakucfg/config/taskbar-pin-apps").read_bytes())
                snapshots = []
                for action in ("read", "write", "read", "reset", "read"):
                    result = subprocess.run(["python3", "-B", str(controller), action], check=True, capture_output=True,
                                            env={"PATH": os.environ["PATH"], "HOME": scratch,
                                                 "HAKUSPACE_HIKAI_SETTINGS_JSON": '{"dock":{"iconSize":52},"sound":{"volume":37}}'},
                                            timeout=5)
                    reply = json.loads(result.stdout)
                    reply.pop("path")
                    snapshots.append((reply, prefs.read_bytes() if prefs.exists() else None,
                                      pins.read_bytes() if pins.exists() else None))
                results.append(snapshots)
        self.assertEqual(*results)
        self.assertIsNone(results[1][0][1])
        self.assertIsNotNone(results[1][1][2])
        self.assertNotEqual(results[1][1][2], results[1][3][2])

    def test_wire_order_and_read_only_across_deployment_modes(self):
        with TemporaryDirectory(dir=self.area) as scratch:
            repo, home, providers = make_fixture(self.source, Path(scratch))
            sample = list(reversed(sorted(EXPECTED)[-10:]))
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home)}):
                for mode, flags in providers.items():
                    with self.subTest(mode=mode):
                        discovery = query_agent_settings("capabilities", prefix="shell", complete=True, **flags)
                        self.assertEqual((discovery["pages"], discovery["ids"]), (3, sorted(EXPECTED)))
                        prefix = query_agent_settings("capabilities", prefix="shell.sound", **flags)
                        self.assertEqual(len(prefix["ids"]), 6)
                        for op in ("describe", "get"):
                            reply = query_agent_settings(op, sample, **flags)
                            self.assertEqual([row["id"] for row in reply["settings"]], sample)
                        self.assertEqual(reply["document_source"], "default_derived")
                        self.assertTrue(all(row["effective"]["status"] == "unverified" for row in reply["settings"]))
                        self.assertEqual(query_agent_settings("get", alias="visibility", **flags)["status"], "ambiguous_setting")
                        self.assertEqual(query_agent_settings("get", alias="colorMode", **flags)["settings"][0]["id"],
                                         "shell.appearance.colorMode")
                        self.assertEqual(query_agent_settings("get", ["shell.topbar.centerPromptList"], **flags)["status"],
                                         "unsupported_setting")
                        self.assertEqual(query_agent_settings("get", [VOLUME], runtime=True, **flags)["version"], 2)
                self.assertFalse((home / "hakucfg").exists())
            blob = (repo / "src/core" / CONTROLLER_PATH).read_bytes()
            self.assertLessEqual(len(blob), 131072)
            self.assertEqual(json.loads((repo / "src/core/.hakuspace-settings.json").read_bytes())["sha256"],
                             hashlib.sha256(blob).hexdigest())

    def test_corrupted_detail_values_fail_closed(self):
        mutations = [
            lambda row: row.update(default=True),
            lambda row: row["constraints"].update(quantum=True),
            lambda row: row["constraints"].update(minimum=101),
            lambda row: row["constraints"].update(maximum=101, quantum=5),
            lambda row: row["preference"].update(value=70.0),
            lambda row: row["preference"].update(value=71),
            lambda row: row["effective"].update(status="applied", value=70),
            lambda row: row["access"].update(write=True),
            lambda row: row["dependency_status"][0].update(status="observed"),
        ]
        with TemporaryDirectory(dir=self.area) as home, patch.dict(os.environ, {"HOME": home}):
            clear_capability_cache()
            for index, change in enumerate(mutations):
                def reply(_, payload, metrics):
                    request = json.loads(payload)
                    result = self.candidate.settings_response(payload)
                    if request["op"] == "get":
                        change(result["settings"][0])
                    return json.dumps(result).encode()

                with patch("tensey.hakuspace_v4.run_provider", side_effect=reply) as provider:
                    result = query_agent_settings("get", [VOLUME], source_root=self.source)
                    self.assertEqual(result["status"], "invalid_v4_response")
                    self.assertEqual(provider.call_count, 2 if index == 0 else 1)

    def test_exact_legacy_wire_contract(self):
        with TemporaryDirectory(dir=self.area) as home, patch.dict(os.environ, {"HOME": home, "XDG_RUNTIME_DIR": home}):
            for version in (1, 2, 3):
                for op in ("capabilities", "get", "describe"):
                    request = {"version": version, "op": op, "request_id": "parity"}
                    if op != "capabilities":
                        request["ids"] = [VOLUME]
                    data = json.dumps(request).encode()
                    self.assertEqual(self.baseline.settings_response(data), self.candidate.settings_response(data))

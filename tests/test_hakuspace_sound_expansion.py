"""Compatibility and fail-closed checks for the explicit Sound extension."""

import copy
import json
from unittest import TestCase
from unittest.mock import Mock, patch

from tensey.hakuspace_intent import PANELS, SYSTEM, classify_mutation
from tensey.hakuspace_knowledge import ProviderError
from tensey.hakuspace_mutation import valid_operation
from tensey.hakuspace_settings import EXTENDED_RUNTIME_IDS, PROVIDER, resolve_intent, validate_response
from tensey.hakuspace_v4 import query_agent_settings, scalar_read

import test_hakuspace_runtime


class ExtendedRuntimeTests(TestCase):
    def setUp(self):
        wire = test_hakuspace_runtime.RuntimeWireTests()
        wire.setUp()
        self.request = wire.request | {"version": 5, "ids": [SYSTEM]}
        self.response = wire.response | {"version": 5}
        self.response["runtime"]["version"] = 2
        self.response["settings"][0].update(id=SYSTEM, type="boolean", unit=None,
                                           preference={"source": "persisted", "value": False, "persisted": False},
                                           observed={"value": False, "draft": False, "conflict": False},
                                           effective={"status": "verified", "reason": "configured_consumer", "value": False})
        self.response["runtime"]["compositor"] = "niri"

    def test_strict_version_value_order_and_compositor(self):
        self.assertEqual(validate_response(json.dumps(self.response).encode(), self.request), self.response)
        for corrupt in (
            lambda r: r["runtime"].update(version=1),
            lambda r: r["runtime"].update(compositor="hyprland"),
            lambda r: r["settings"][0]["effective"].update(value=0),
            lambda r: r["settings"][0].update(id=PANELS),
            lambda r: r["settings"][0]["observed"].update(draft=True),
            lambda r: r["runtime"].update(correlation="revision_mismatch"),
            lambda r: r["runtime"]["sound"].update(daemon="stopped"),
        ):
            invalid = copy.deepcopy(self.response)
            corrupt(invalid)
            with self.assertRaises(ProviderError):
                validate_response(json.dumps(invalid).encode(), self.request)

    def test_extended_caps_and_legacy_fallback(self):
        request = dict(version=5, request_id="cap", op="capabilities")
        shape = dict(version=5, request_id="cap", op="capabilities", provider=PROVIDER, preference_schema=16,
                     status="ok", write=False, ids=list(EXTENDED_RUNTIME_IDS), runtime_ids=list(EXTENDED_RUNTIME_IDS))
        self.assertEqual(validate_response(json.dumps(shape).encode(), request), shape)
        with self.assertRaises(ProviderError):
            validate_response(json.dumps(shape | {"runtime_ids": list(EXTENDED_RUNTIME_IDS[:3])}).encode(), request)

        def query(result, **replacement):
            calls = []
            def provider(code, payload, metrics):
                self.assertEqual(code, b"verified bytes")
                req = json.loads(payload)
                calls.append(req["version"])
                return json.dumps(dict(version=1, op=req["op"], provider=PROVIDER, preference_schema=16,
                                       request_id=req["request_id"], status="unsupported_protocol") | replacement).encode()

            with patch("tensey.hakuspace_v4.select_controller", return_value=(b"verified bytes", "source")), \
                    patch("tensey.hakuspace_settings.run_provider", side_effect=provider), \
                    patch("tensey.hakuspace_v4.run_provider", side_effect=AssertionError("unexpected v4 fallback")):
                self.assertEqual(query_agent_settings("get", [SYSTEM], runtime=True)["status"], result)
            self.assertEqual(calls, [5])

        query("runtime_extension_unavailable")
        query("invalid_provider_response", request_id="wrong")
        query("invalid_provider_response", runtime={"status": "verified"})

    def test_runtime_intents_and_absolute_boolean_assignments(self):
        for prompt, setting, value in (
            ("Turn off Hikai system sounds.", SYSTEM, False), ("Enable Hikai panel sounds.", PANELS, True),
            ("Tắt âm thanh hệ thống của Hikai.", SYSTEM, False), ("Bật âm thanh ngăn kéo Hikai.", PANELS, True),
            ("Set shell.sound.system to false", SYSTEM, False), ("Đặt shell.sound.panels thành true", PANELS, True),
        ):
            intent = classify_mutation(prompt)
            self.assertIsNone(intent.error)
            self.assertEqual((intent.setting, intent.target), (setting, value))
            self.assertIs(type(intent.target), bool)
        for prompt in ("Mute Linux.", "Toggle sound.", "Turn everything off.", "Turn off system sound.",
                       "Tắt âm thanh hệ thống.", "shell.sound.system=1", "Toggle Hikai panel sounds",
                       "Set shell.sound.enabled to false", "Set shell.sound.system to false and shell.sound.panels to true"):
            self.assertIsNotNone(classify_mutation(prompt).error, prompt)
        for prompt in ("Runtime Settings: Drawers & navigation", "Trạng thái cài đặt: System & alerts",
                       "What is currently applied for shell.sound.system?"):
            self.assertTrue(resolve_intent(prompt).arguments["runtime"])
        self.assertNotIn("runtime", resolve_intent("What is the current value of shell.sound.system?").arguments)

    def test_mixed_query_uses_the_same_snapshot_and_leaves_other_rows_unverified(self):
        unsupported = "shell.dock.iconSize"
        source = self.response["settings"][0]
        preferred = {"status": "ok", "revision": self.response["revision"], "document_source": "persisted", "settings": [
            {"id": unsupported, "preference": {"value": 36}, "effective": {"status": "unverified"}},
            {"id": SYSTEM, "type": "boolean", "preference": source["preference"], "effective": {"status": "unverified"}},
        ]}
        reader = Mock(controller=b"verified bytes", metrics=None)
        for revision, expected in ((self.response["revision"], "verified"), ("sha256:" + "f"*64, "unverified")):
            reader.request.return_value = copy.deepcopy(preferred)
            sampled = self.response | {"revision": revision}
            with patch("tensey.hakuspace_v4.runtime_read", return_value=sampled) as observed:
                result = scalar_read(reader, "get", [unsupported, SYSTEM], runtime=True)
                self.assertEqual([row["effective"]["status"] for row in result["settings"]], ["unverified", expected])
                observed.assert_called_once_with(b"verified bytes", [SYSTEM], None)

    def test_owner_only_strict_preview_values(self):
        row = dict(operation="f"*32, phase="previewed", previous=True, target=False, setting=SYSTEM,
                   revision="sha256:"+"1"*64, session="abcdef", channel="qualified_tty", outcome=None, reason=None,
                   result_revision=None, expires_in_ms=30, timings_us={}, ipc_calls=3)
        self.assertTrue(valid_operation(row, {"qualification": "e"*32}))
        for target in (0, 1, 1.0, "false"):
            self.assertFalse(valid_operation(row | {"target": target}, {"qualification": "e"*32}))
        self.assertFalse(valid_operation(row | {"channel": "isolated_tty"}, {"fixture": "e"*32}))
        self.assertFalse(valid_operation(row | {"setting": "shell.sound.enabled"}, {"qualification": "e"*32}))

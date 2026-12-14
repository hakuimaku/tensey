"""Strict Settings v3 validation and the isolated client authorization boundary."""

import copy
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from tensey.hakuspace_mutation import FixtureMutationClient, MutationProtocolError, validate_mutation_response
from tensey.hakuspace_settings import PROVIDER, RUNTIME_IDS, query_settings
from tensey.safety import ExecutionPhase, build_default_registry


VOLUME = RUNTIME_IDS[0]
OPERATION = "1" * 32
REVISION = "sha256:" + "2" * 64
AFTER = "sha256:" + "3" * 64


class MutationClientTests(unittest.TestCase):
    def setUp(self):
        self.row = {"operation": OPERATION, "phase": "terminal", "setting": VOLUME, "previous": 70, "target": 37,
                    "revision": REVISION, "session": "instance1", "channel": "isolated_test", "outcome": "persisted_verified",
                    "reason": "independent_readback", "result_revision": AFTER, "expires_in_ms": 1200,
                    "timings_us": {"lock_held": 23, "persistence": 15}, "ipc_calls": 3}
        self.status = {"version": 3, "provider": PROVIDER, "preference_schema": 16, "request_id": "request1",
                       "op": "status", "status": "ok", "operation": self.row,
                       "observation": {"current_revision": AFTER, "runtime": "verified", "reason": "configured_consumer",
                                       "ipc_calls": 3, "runtime_us": 1700}}
        self.request = {"version": 3, "request_id": "request1", "op": "status", "operation": OPERATION}

    def validate(self, response):
        return validate_mutation_response(json.dumps(response).encode(), self.request)

    def test_runtime_success_requires_a_recorded_same_revision(self):
        self.assertEqual(self.validate(self.status), self.status)
        for location, changes in (("observation", {"current_revision": REVISION}),
                                  ("observation", {"runtime": "verified", "reason": "runtime_absent"}),
                                  ("operation", {"target": True}),
                                  ("operation", {"outcome": "publication_uncertain", "reason": "publication_unproven"}),
                                  ("operation", {"reason": "guard_expired"}),
                                  ("operation", {"operation": "7" * 32}),
                                  ("operation", {"operation_path": "/private"})):
            with self.subTest(changes=changes), self.assertRaisesRegex(MutationProtocolError, "invalid_mutation_response"):
                reply = copy.deepcopy(self.status)
                reply[location].update(changes)
                self.validate(reply)

    def test_only_original_typed_preview_can_be_authorized(self):
        def provider(code, payload, metrics):
            request = json.loads(payload)
            op = request["op"]
            phase = "previewed" if op == "preview" else "authorized"
            row = self.row | {"phase": phase, "outcome": None, "reason": None, "result_revision": None}
            reply = {"version": 3, "provider": PROVIDER, "preference_schema": 16, "request_id": request["request_id"],
                     "op": op, "status": "ok", "operation": row}
            if op == "preview":
                reply["preview"] = {"challenge": "4" * 32, "no_op": False, "constraints": {"minimum": 0, "maximum": 100, "step": None},
                                    "effect": "configured_sound_consumer", "dependency": "sound_enabled", "target_draft": False,
                                    "unrelated_draft": False, "conflict": False, "eligible": True}
            return json.dumps(reply).encode()

        client = FixtureMutationClient("5" * 32, channel="isolated_test")
        with patch("tensey.hakuspace_mutation.select_controller", return_value=(b"fixture", "source")), \
                patch("tensey.hakuspace_mutation.run_provider", side_effect=provider) as run:
            preview = client.preview(VOLUME, 37)
            with self.assertRaisesRegex(MutationProtocolError, "confirmation_mismatch"):
                client.authorize(replace(preview, target=38), True)
            with self.assertRaisesRegex(MutationProtocolError, "confirmation_mismatch"):
                client.authorize(preview, "approve")
            self.assertEqual(run.call_count, 1)
            result = client.authorize(preview, True)
            self.assertEqual(result["operation"]["phase"], "authorized")

    def test_normal_registry_and_settings_provider_expose_no_mutation_operation(self):
        with patch("tensey.hakuspace_settings.subprocess.Popen", side_effect=AssertionError("mutation spawned")):
            for op in ("preview", "authorize", "commit", "cancel", "status"):
                self.assertEqual(query_settings(op, [VOLUME], protocol=3)["status"], "read_only")
        registry = build_default_registry()
        for phase in ExecutionPhase:
            names = [tool.name for tool in registry.list_tools(phase)]
            self.assertIn("hakuspace_settings", names)
            self.assertFalse(any("mutation" in name for name in names))

"""Verify Settings v2 transport, downgrade rules and effective-state guards."""

import copy
import json
import unittest
from unittest.mock import patch

from tensey.hakuspace_settings import (
    PROVIDER, RUNTIME_IDS, RUNTIME_PROVIDER, query_settings, render_settings, resolve_intent, validate_response,
)


VOLUME = RUNTIME_IDS[0]
REVISION = "sha256:" + "1" * 64


class RuntimeWireTests(unittest.TestCase):
    def setUp(self):
        self.request = {"version": 2, "op": "get", "request_id": "fixture", "ids": [VOLUME]}
        self.response = {"version": 2, "op": "get", "request_id": "fixture", "preference_schema": 16,
                         "provider": PROVIDER, "status": "ok", "document_source": "persisted", "revision": REVISION}
        self.response["runtime"] = {
            "status": "observed", "provider": RUNTIME_PROVIDER, "version": 1, "instance": "instance1",
            "shell": "hikai", "compositor": "niri", "wayland": True, "ready": True, "loading": False,
            "compositor_ready": True,
            "saving": False, "pending": False, "dirty": False, "conflicted": False, "invalid": False,
            "revision": REVISION, "source": "persisted", "correlation": "matched", "age_ms": 30, "ipc_calls": 3,
            "sound": {"master": True, "enabled": True, "available": True, "master_draft": False,
                      "daemon": "ready", "mute": "unknown"},
        }
        self.response["settings"] = [{
            "id": VOLUME, "type": "integer", "unit": "%",
            "preference": {"source": "persisted", "value": 37, "persisted": 37},
            "dependency": {"status": "satisfied", "id": "shell.sound.enabled", "evidence": "preference_snapshot"},
            "observed": {"value": 37, "draft": False, "conflict": False},
            "effective": {"status": "verified", "reason": "configured_consumer", "value": 37},
        }]

    def test_changed_or_stale_evidence_cannot_report_applied(self):
        self.assertEqual(validate_response(json.dumps(self.response).encode(), self.request), self.response)
        for change in ({"revision": "sha256:" + "2" * 64}, {"wayland": False}, {"compositor_ready": False}, {"pending": True},
                       {"conflicted": True}, {"age_ms": 1001}, {"correlation": "preference_changed"},
                       {"config_path": "/private/runtime"}, {"shell": "classic"}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "invalid_provider_response"):
                response = copy.deepcopy(self.response)
                response["runtime"].update(change)
                validate_response(json.dumps(response).encode(), self.request)
        for change in ({"value": True}, {"draft": True}, {"value": 42}, {"conflict": True}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "invalid_provider_response"):
                response = copy.deepcopy(self.response)
                response["settings"][0]["observed"].update(change)
                validate_response(json.dumps(response).encode(), self.request)

    def test_render_separates_draft_observation_from_preference(self):
        row = self.response["settings"][0]
        self.response["runtime"]["dirty"] = True
        row["observed"]["value"] = 42
        row["observed"]["draft"] = True
        row["effective"] = {"status": "unverified", "reason": "draft_active"}
        output = validate_response(json.dumps(self.response).encode(), self.request)
        for prompt, observation, draft in (("Effective value of shell.sound.volume", "observed runtime 42%", "unsaved draft active"),
                                           ("Giá trị đang áp dụng shell.sound.volume", "runtime quan sát được 42%", "bản nháp chưa lưu")):
            answer = render_settings(output, resolve_intent(prompt))
            self.assertIn("37%", answer)
            self.assertIn(observation, answer)
            self.assertIn(draft, answer)
            self.assertNotIn("verified configured", answer)

    def test_only_correlated_old_version_causes_read_only_fallback(self):
        versions = []

        def historical_controller(_, encoded, metrics):
            request = json.loads(encoded)
            versions.append(request["version"])
            response = {"version": 1, "preference_schema": 16, "provider": PROVIDER,
                        "op": request["op"], "request_id": request["request_id"]}
            if request["version"] == 2:
                response["status"] = "unsupported_protocol"
            else:
                response.update(status="ok", ids=list(RUNTIME_IDS), write=False)
            return json.dumps(response).encode()

        with patch("tensey.hakuspace_settings.select_controller", return_value=(b"fixture", "copy")), \
                patch("tensey.hakuspace_settings.run_provider", side_effect=historical_controller):
            self.assertEqual(query_settings("capabilities")["version"], 1)
        self.assertEqual(versions, [2, 1])
        with patch("tensey.hakuspace_settings.select_controller", return_value=(b"fixture", "copy")), \
                patch("tensey.hakuspace_settings.run_provider", return_value=b"{}") as run:
            self.assertEqual(query_settings("capabilities")["status"], "invalid_provider_response")
        run.assert_called_once()

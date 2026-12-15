"""Fail closed when routing or validating domain-aware Settings."""

import json
import unittest
from unittest.mock import Mock, patch

from tensey.hakuspace_geometry import BASE_RADIUS, BORDER, SCREEN_RADIUS
from tensey.hakuspace_intent import classify_mutation
from tensey.hakuspace_settings import PREFERENCE_SCHEMA, PROVIDER, SOUND_VOLUME_ID
from tensey.hakuspace_v4 import DOMAINS, ProviderError, merge_runtime, scalar_read, validate_domain_response


class GeometryTests(unittest.TestCase):
    def test_assignments_and_ambiguous_mutation(self):
        examples = (
            ("Set `shell.appearance.baseRadius` to 16.", BASE_RADIUS, 16),
            ("Đặt độ bo góc giao diện Hikai thành 16.", BASE_RADIUS, 16),
            ("Đặt độ bo góc màn hình Hikai thành 18.", SCREEN_RADIUS, 18),
            ("Đặt độ dày viền màn hình Hikai thành 3.", BORDER, 3),
        )
        for prompt, setting, value in examples:
            with self.subTest(prompt=prompt):
                intent = classify_mutation(prompt)
                self.assertEqual((intent.setting, intent.target, intent.error), (setting, value, None))
        for value in ('true', '16.5', '"16"', '`16`'):
            self.assertIsNotNone(classify_mutation(f"Set {BASE_RADIUS} to {value}").error)
        for prompt in ("Increase the radius.", "Đổi độ bo góc.", "Make the border smaller."):
            self.assertEqual(classify_mutation(prompt).error, "unsupported_mutation_request")

    def test_only_exact_correlated_legacy_unsupported_is_accepted(self):
        request = {"version": 6, "op": "capabilities", "request_id": "fixture"}
        common = {"provider": PROVIDER, "request_id": "fixture", "preference_schema": PREFERENCE_SCHEMA, "op": "capabilities"}
        older = {**common, "version": 1, "status": "unsupported_protocol"}
        supported = {**common, "version": 6, "status": "ok", "domain": None, "domains": DOMAINS, "write": False}
        for expected in (older, supported):
            self.assertEqual(validate_domain_response(json.dumps(expected).encode(), request), expected)
        broadened = {**DOMAINS, "geometry": [BASE_RADIUS, SCREEN_RADIUS, BORDER]}
        for reply in (older | {"domain": None}, older | {"request_id": "other"},
                      supported | {"write": True}, supported | {"domains": broadened}):
            with self.assertRaises(ProviderError):
                validate_domain_response(json.dumps(reply).encode(), request)

    def test_different_revision_or_provenance_prevents_merge(self):
        scalar = {"id": BASE_RADIUS, "type": "integer", "preference": {"value": 12}, "effective": {"status": "unverified"}}
        snapshot = {"revision": "a", "document_source": "persisted", "settings": [scalar]}
        candidate = {"settings": [{**scalar, "effective": {"status": "verified"}}]}
        for revision, source in (("b", "persisted"), ("a", "migrated_in_memory")):
            merge_runtime(snapshot, {**candidate, "revision": revision, "document_source": source})
            self.assertEqual(scalar["effective"]["status"], "unverified")
        merge_runtime(snapshot, {**candidate, "revision": "a", "document_source": "persisted"})
        self.assertEqual(scalar["effective"]["status"], "verified")


    def test_mixed_domain_reads_require_same_observed_session(self):
        ids = [BASE_RADIUS, SOUND_VOLUME_ID]
        preferences = {"status": "ok", "revision": "a", "document_source": "persisted",
                       "settings": [{"id": name, "type": "integer", "preference": {"value": 12},
                                     "effective": {"status": "unverified"}} for name in ids]}
        reader = Mock()
        reader.request.return_value = preferences

        def sample(_controller, _metrics, op, **fields):
            if op == "capabilities":
                return {"version": 6, "status": "ok"}
            domain = fields["domain"]
            row, = (item for item in preferences["settings"] if item["id"] in fields["ids"])
            return {**preferences, "runtime": {"status": "observed", "instance": domain,
                                               "compositor": "niri", "shell": "hikai"},
                    "settings": [{**row, "effective": {"status": "verified"}}]}

        with patch("tensey.hakuspace_v4.domain_request", side_effect=sample):
            result = scalar_read(reader, "get", ids, runtime=True)
        self.assertEqual([row["effective"]["status"] for row in result["settings"]], ["unverified", "unverified"])

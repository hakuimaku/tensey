import json
import unittest

from tensey.hakuspace_chrome import CLOCK, DEVICES, TITLE, TRASH, consumer_matches
from tensey.hakuspace_intent import classify_mutation
from tensey.hakuspace_settings import PREFERENCE_SCHEMA, PROVIDER
from tensey.hakuspace_v4 import ProviderError, validate_domain_response


class ChromeClientTests(unittest.TestCase):
    def test_deterministic_commands_do_not_grant_operational_actions(self):
        for prompt, expected in (
            ("Set `shell.topbar.clock` to false.", (CLOCK, False)),
            ("Enable the Hikai window title module.", (TITLE, True)),
            ("Hide the Hikai Dock trash icon.", (TRASH, False)),
            ("Show devices in the Hikai Dock.", (DEVICES, True)),
            ("Tắt đồng hồ trên thanh Hikai.", (CLOCK, False)),
            ("Bật hiển thị tiêu đề cửa sổ Hikai.", (TITLE, True)),
            ("Ẩn biểu tượng thùng rác trên Dock Hikai.", (TRASH, False)),
            ("Hiện thiết bị trên Dock Hikai.", (DEVICES, True)),
        ):
            intent = classify_mutation(prompt)
            self.assertEqual((intent.setting, intent.target), expected)
        for prompt in ("Empty the Trash.", "Delete files in Trash.", "Unmount this device.", "Open this drive.",
                       "Change system time.", "Close the active window.", "Hide everything."):
            intent = classify_mutation(prompt)
            self.assertTrue(intent is None or intent.error, prompt)

    def test_correlated_legacy_unsupported_discovery(self):
        request = {"op": "discover", "request_id": "request"}
        frame = {"op": "discover", "request_id": "request", "provider": PROVIDER, "preference_schema": PREFERENCE_SCHEMA,
                 "version": 6, "domain": None, "status": "unsupported_operation"}
        self.assertEqual(validate_domain_response(json.dumps(frame).encode(), request), frame)
        for invalid in (frame | {"request_id": "different"}, frame | {"domains": {}}, frame | {"domain": "chrome"}):
            with self.assertRaises(ProviderError):
                validate_domain_response(json.dumps(invalid).encode(), request)

    def test_enabled_empty_device_model_is_valid(self):
        self.assertTrue(consumer_matches({"policy": True, "count": 0, "eligible": 0, "shown": True, "visible": False},
                                         DEVICES, True))
        self.assertFalse(consumer_matches({"policy": True, "count": 0, "eligible": 1, "shown": True, "visible": False},
                                          DEVICES, True))

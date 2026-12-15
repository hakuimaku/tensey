import json
import unittest

from tensey.hakuspace_intent import classify_mutation
from tensey.hakuspace_settings import PROVIDER, PREFERENCE_SCHEMA
from tensey.hakuspace_v4 import ProviderError, validate_domain_response
from tensey.hakuspace_visual import ACTION_STYLE, HOVER_LIFT, HOVER_SCALE, TAB_STYLE, VISUAL_DOMAIN, VISUAL_IDS, accepted_visual


class VisualClientTests(unittest.TestCase):
    def test_visual_intent_is_absolute_and_enum_members_are_exact(self):
        for prompt, expected in (
            ("Set shell.dock.hoverLift to 20.", (HOVER_LIFT,20)),
            ("Đặt mức phóng to khi rê chuột trên Dock Hikai thành 30%.", (HOVER_SCALE,30)),
            ("Set shell.chrome.hakuMenuTabStyle to pill.", (TAB_STYLE,"pill")),
        ):
            with self.subTest(prompt=prompt):
                intent=classify_mutation(prompt)
                self.assertEqual((intent.setting,intent.target),expected)
        for prompt in ("Make it bigger.", "Increase the animation.", "Đổi giao diện.", "Tăng kích thước Dock.",
                       "Tắt mọi hiệu ứng.", "Set shell.dock.hoverLift to true.", "Set shell.chrome.hakuMenuTabStyle to PILL.",
                       "Set shell.chrome.actionLayerAnimation to /tmp/test.", "Set shell.dock.hoverScale to 101."):
            with self.subTest(prompt=prompt):
                intent=classify_mutation(prompt)
                self.assertTrue(intent is None or intent.error)
        for value in (True, None, "0", 0.0):
            self.assertFalse(accepted_visual(HOVER_LIFT,value))
        self.assertFalse(accepted_visual(TAB_STYLE,"Pill"))
        self.assertEqual(classify_mutation("Đặt hiệu ứng mở Action Layer Hikai thành fade.").error, "unsupported_mutation_request")
        self.assertNotIn(ACTION_STYLE, VISUAL_IDS)

    def test_domain_info_accepts_closed_exact_attested_response(self):
        request={"op":"domain_info","domain":VISUAL_DOMAIN,"request_id":"probe-1"}
        base={"version":6,"provider":PROVIDER,"preference_schema":PREFERENCE_SCHEMA,**request}
        def check(row, sent=request):
            return validate_domain_response(json.dumps(row).encode(),sent)
        approved={**base,"status":"ok","write":False,"ids":list(VISUAL_IDS)}
        missing={**base,"status":"unsupported_operation"}
        self.assertEqual(check(approved),approved)
        self.assertEqual(check(missing),missing)
        for row in (approved|{"write":True}, approved|{"ids":list(reversed(VISUAL_IDS))}, missing|{"ids":[]},
                    approved|{"provider":"other"}, missing|{"request_id":"another"}, approved|{"version":7},
                    approved|{"domain":"unknown"}):
            with self.subTest(row=row):
                with self.assertRaises(ProviderError):
                    check(row)
        with self.assertRaises(ProviderError):
            check(approved|{"domain":"unknown"},request|{"domain":"unknown"})

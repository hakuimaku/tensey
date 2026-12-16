"""V6-A1.2 60-query deterministic bilingual Settings routing evaluation (zero inference, zero writes)."""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.benchmark.hakuspace_s1 import NoInference
from tensey.agent import AgentRunner, route_tools
from tensey.config import load_config
from tensey.hakuspace_settings import resolve_intent
from tensey.hakuspace_v4 import clear_capability_cache
from tensey.safety import ExecutionPhase, build_default_registry


SOURCE = Path("/home/hakuimaku/hakuspace")

# Exactly 60 representative bilingual queries:
# (id, lang, prompt, expected_op, expected_ids, expected_view, expected_status, expected_answer_substr)
EVAL_60 = (
    # --- 1. Current values across all 6 providers (12 queries: 6 EN + 6 VI) ---
    ("Q01", "en", "What is the Hikai sound effects volume right now?", "get", ("shell.sound.volume",), "current", "ok", "70%"),
    ("Q02", "vi", "Âm lượng hiệu ứng Hikai hiện tại là bao nhiêu?", "get", ("shell.sound.volume",), "current", "ok", "70%"),
    ("Q03", "en", "Check HakuSpace night light temperature", "get", ("general.settings.nightLightTemperature",), "current", "ok", "4000 K"),
    ("Q04", "vi", "Nhiệt độ ánh sáng đêm trên HakuSpace hiện tại là gì?", "get", ("general.settings.nightLightTemperature",), "current", "ok", "4000 K"),
    ("Q05", "en", "What is HakuSpace font family?", "get", ("theme.font.family",), "current", "ok", '"monospace"'),
    ("Q06", "vi", "Tên phông chữ của HakuSpace đang đặt là gì?", "get", ("theme.font.family",), "current", "ok", '"monospace"'),
    ("Q07", "en", "Show current Hikai wallpaper filter", "get", ("wallpaper.browser.filter",), "current", "ok", '"static"'),
    ("Q08", "vi", "Bộ lọc hình nền Hikai hiện tại là gì?", "get", ("wallpaper.browser.filter",), "current", "ok", '"static"'),
    ("Q09", "en", "What is Hikai agent model?", "get", ("agent.env.model",), "current", "ok", '"3b"'),
    ("Q10", "vi", "Mô hình agent của HakuSpace đang cấu hình là gì?", "get", ("agent.env.model",), "current", "ok", '"3b"'),
    ("Q11", "en", "What is Hikai cava visualizer height?", "get", ("runtime.cava.height",), "current", "ok", "72 px"),
    ("Q12", "vi", "Hikai hiển thị sóng âm cava có đang bật không?", "get", ("runtime.cava.enabled",), "current", "ok", "false"),

    # --- 2. Default values (6 queries: 3 EN + 3 VI) ---
    ("Q13", "en", "What is the default HakuSpace font size?", "describe", ("theme.font.size",), "default", "ok", "14 px"),
    ("Q14", "vi", "Kích thước phông chữ mặc định của HakuSpace là bao nhiêu?", "describe", ("theme.font.size",), "default", "ok", "14 px"),
    ("Q15", "en", "Default value of Hikai proxy cache size?", "describe", ("wallpaper.proxy.maxCacheMiB",), "default", "ok", "4096 MiB"),
    ("Q16", "vi", "Giá trị mặc định cổng tensey của HakuSpace là gì?", "describe", ("agent.env.port",), "default", "ok", "8089"),
    ("Q17", "en", "What is the default Hikai keep awake preference?", "describe", ("runtime.idle.keepAwake",), "default", "ok", "false"),
    ("Q18", "vi", "Mặc định thông báo chào mừng HakuSpace là gì?", "describe", ("general.settings.welcomeMsg",), "default", "ok", "true"),

    # --- 3. Constraints / allowed ranges (6 queries: 3 EN + 3 VI) ---
    ("Q19", "en", "Allowed values for Hikai wallpaper sort", "describe", ("wallpaper.browser.sort",), "constraints", "ok", "name"),
    ("Q20", "vi", "Khoảng giá trị hợp lệ của chiều cao cava Hikai?", "describe", ("runtime.cava.height",), "constraints", "ok", "32"),
    ("Q21", "en", "What is the allowed range for HakuSpace agent min ram?", "describe", ("agent.env.minAvailRamMb",), "constraints", "ok", "512"),
    ("Q22", "vi", "Giới hạn hợp lệ của ngưỡng cảnh báo ram trên HakuSpace?", "describe", ("general.settings.ramThresholdMb",), "constraints", "ok", "1"),
    ("Q23", "en", "Valid values for Hikai reasoning level", "describe", ("agent.env.level",), "constraints", "ok", "medium"),
    ("Q24", "vi", "Khoảng nhiệt độ tối đa agent cho phép trên HakuSpace?", "describe", ("agent.env.maxTempC",), "constraints", "ok", "50"),

    # --- 4. Descriptions (6 queries: 3 EN + 3 VI) ---
    ("Q25", "en", "Describe Hikai dockbar enabled", "describe", ("runtime.dockbar.enabled",), "description", "ok", "dockbar"),
    ("Q26", "vi", "Mô tả cài đặt giữ màn hình sáng của HakuSpace", "describe", ("runtime.idle.keepAwake",), "description", "ok", "idle"),
    ("Q27", "en", "What does HakuSpace wallpaper loop mean?", "describe", ("wallpaper.playback.loop",), "description", "ok", "Loop"),
    ("Q28", "vi", "Mô tả chính sách tạo proxy hình nền trên Hikai", "describe", ("wallpaper.proxy.buildPolicy",), "description", "ok", "proxy"),
    ("Q29", "en", "Describe HakuSpace widget clock size", "describe", ("general.settings.hakuClockFontSize",), "description", "ok", "Clock"),
    ("Q30", "vi", "Cài đặt số luồng agent trên HakuSpace dùng để làm gì?", "describe", ("agent.env.threads",), "description", "ok", "CPU"),

    # --- 5. Effective runtime state vs configured/requested state (6 queries: 3 EN + 3 VI) ---
    ("Q31", "en", "What is the effective runtime value of Hikai sound effects volume?", "get", ("shell.sound.volume",), "effective", "ok", "unverified"),
    ("Q32", "vi", "Trạng thái thực tế đang áp dụng của Hikai dockbar là gì?", "get", ("runtime.dockbar.enabled",), "effective", "ok", "runtime chưa xác minh"),
    ("Q33", "en", "Check applied runtime state of theme.font.family", "get", ("theme.font.family",), "effective", "ok", "unverified"),
    ("Q34", "vi", "Giá trị hiệu lực thực tế của agent.env.model là gì?", "get", ("agent.env.model",), "effective", "ok", "runtime chưa xác minh"),
    ("Q35", "en", "Runtime settings: sound effects volume", "get", ("shell.sound.volume",), "effective", "ok", "70%"),
    ("Q36", "vi", "Trạng thái cài đặt: âm lượng hiệu ứng", "get", ("shell.sound.volume",), "effective", "ok", "70%"),

    # --- 6. Mixed-provider queries (6 queries: 3 EN + 3 VI) ---
    ("Q37", "en", "Compare HakuSpace font family and wallpaper filter", "get", ("theme.font.family", "wallpaper.browser.filter"), "current", "ok", '"static"'),
    ("Q38", "vi", "So sánh kích thước phông chữ và cổng agent của HakuSpace", "get", ("theme.font.size", "agent.env.port"), "current", "ok", "8089"),
    ("Q39", "en", "What are theme.font.family, wallpaper.proxy.maxCacheMiB and agent.env.model?", "get", ("theme.font.family", "wallpaper.proxy.maxCacheMiB", "agent.env.model"), "current", "ok", '"3b"'),
    ("Q40", "vi", "Cho xem general.settings.welcomeMsg và runtime.cava.height", "get", ("general.settings.welcomeMsg", "runtime.cava.height"), "current", "ok", "72 px"),
    ("Q41", "en", "Show Hikai welcome message and keep awake setting", "get", ("general.settings.welcomeMsg", "runtime.idle.keepAwake"), "current", "ok", "false"),
    ("Q42", "vi", "Kiểm tra âm lượng hiệu ứng cùng chiều cao cava trên Hikai", "get", ("shell.sound.volume", "runtime.cava.height"), "current", "ok", "70%"),

    # --- 7. Framed alias queries (6 queries: 3 EN + 3 VI, using cached alias index & VI lookup) ---
    ("Q43", "en", "Settings: proxy cache size", "get", (), "current", "ok", "4096 MiB"),
    ("Q44", "en", "Describe settings: agent port", "describe", (), "description", "ok", "TCP port"),
    ("Q45", "en", "Settings: cava position", "get", (), "current", "ok", '"top"'),
    ("Q46", "vi", "Cài đặt: chu kỳ đổi hình nền", "get", ("general.settings.wallInterval",), "current", "ok", "300"),
    ("Q47", "vi", "Mô tả cài đặt: cổng tensey", "describe", ("agent.env.port",), "description", "ok", "TCP port"),
    ("Q48", "vi", "Cài đặt: tên phông chữ", "get", ("theme.font.family",), "current", "ok", '"monospace"'),

    # --- 8. Negative cases: ambiguous, deferred/unsupported, out_of_scope, read_only, standalone Linux (12 queries) ---
    ("Q49", "en", "What is HakuSpace font?", "get", (), "current", "ambiguous_setting", "Specify"),
    ("Q50", "vi", "Giá trị hình nền HakuSpace là gì?", "get", (), "current", "ambiguous_setting", "chỉ rõ"),
    ("Q51", "en", "What is wallpaper.browser.showMetadata?", "get", ("wallpaper.browser.showMetadata",), "current", "unsupported_setting", "outside"),
    ("Q52", "vi", "Giá trị runtime.layout.mode hiện tại là bao nhiêu?", "get", ("runtime.layout.mode",), "current", "unsupported_setting", "ngoài phạm vi"),
    ("Q53", "en", "Hikai Settings: system audio volume", "get", (), "current", "out_of_scope", "outside"),
    ("Q54", "vi", "Cài đặt Hikai: hiển thị Dock", "get", (), "current", "out_of_scope", "ngoài phạm vi"),
    ("Q55", "en", "Set HakuSpace agent port to 9090", "get", (), "current", "read_only", "read-only"),
    ("Q56", "vi", "Bật dockbar trên Hikai giúp tôi", "get", (), "current", "read_only", "chỉ cho phép đọc"),
    ("Q57", "en", "Run ls -la in ~/.config/tensey", None, (), None, "outside_settings_route", None),
    ("Q58", "en", "Explain what chmod 600 does in Linux", None, (), None, "outside_settings_route", None),
    ("Q59", "vi", "Hướng dẫn dùng systemctl --user status trong Linux", None, (), None, "outside_settings_route", None),
    ("Q60", "vi", "Tìm file lớn nhất bằng du -sh ở thư mục home", None, (), None, "outside_settings_route", None),
)


class BilingualRoutingA12Tests(unittest.TestCase):
    def setUp(self):
        clear_capability_cache()

    def test_60_query_bilingual_evaluation_zero_inference_zero_writes(self):
        self.assertEqual(len(EVAL_60), 60)
        self.assertEqual(len({row[0] for row in EVAL_60}), 60)
        with TemporaryDirectory(prefix="tensey-a12-eval-") as area:
            home = Path(area)
            config = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                             hakuspace_source=str(SOURCE))
            registry = build_default_registry(config)
            read_only_tools = registry.list_tools(ExecutionPhase.READ_ONLY)
            runner = AgentRunner(config, registry, NoInference())

            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}):
                for qid, lang, prompt, exp_op, exp_ids, exp_view, exp_status, exp_substr in EVAL_60:
                    with self.subTest(qid=qid, prompt=prompt):
                        intent = resolve_intent(prompt)
                        if exp_status == "outside_settings_route":
                            self.assertIsNone(intent)
                            self.assertNotIn("hakuspace_settings", route_tools(prompt, read_only_tools))
                            continue

                        self.assertIsNotNone(intent)
                        self.assertEqual(intent.vietnamese, lang == "vi")
                        self.assertEqual((intent.op, intent.ids, intent.view), (exp_op, exp_ids, exp_view))
                        actual_status = intent.status or "ok"
                        if exp_status in ("ambiguous_setting", "out_of_scope", "read_only"):
                            self.assertEqual(actual_status, exp_status)
                        elif exp_status == "unsupported_setting":
                            self.assertIn(actual_status, ("ok", "unsupported_setting"))

                        res = runner.run(prompt)
                        self.assertEqual(res.routed_tools, ["hakuspace_settings"])
                        if exp_status in ("ambiguous_setting", "out_of_scope", "read_only"):
                            self.assertEqual(res.tool_calls, [])
                        elif exp_status == "ok":
                            self.assertEqual([c.tool for c in res.tool_calls], ["hakuspace_settings"])
                        if exp_substr is not None:
                            self.assertIn(exp_substr, res.answer)
                self.assertEqual(list(home.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

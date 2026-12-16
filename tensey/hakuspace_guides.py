"""Reviewed bilingual HakuSpace instructions, never tool arguments."""

from dataclasses import dataclass

TEMPERATURE = "general.settings.nightLightTemperature"
NIGHT_LIGHT = "display.night_light"
SCREENSHOT = "capture.screenshot"


@dataclass(frozen=True)
class Guide:
    key: str
    script: str
    fingerprint: str
    aliases: tuple[str, ...]
    explanation: tuple[str, str]
    usage: tuple[str, str]
    diagnostics: tuple[str, str]
    setting: str | None = None


# V6 authenticates metadata prefixes only. The usage notes refer to the reviewed
# HakuSpace revision documented in docs/integration/v7/p2-report.md.
GUIDES = (
    Guide(
        NIGHT_LIGHT, "nightlight_toggle.sh",
        "7caa3f2e04fd1ee7ea4500ac9075f4f4a3e722fd2cce4c032866b26f35b040fe",
        ("night light", "nightlight", "blue light filter", "eye comfort", "loc anh sang xanh",
         "lam am man hinh", "anh sang dem", "screen warmth", "warm the screen"),
        ("Night Light adjusts display color temperature using hyprsunset or gammastep.",
         "Ánh sáng đêm điều chỉnh nhiệt độ màu màn hình bằng hyprsunset hoặc gammastep."),
        ("In Night Light settings, choose a lower color temperature in kelvin for a warmer display.",
         "Trong phần Ánh sáng đêm, chọn nhiệt độ màu thấp hơn (K) để màn hình ấm hơn."),
        ("The --check option checks for a running hyprsunset or gammastep process.",
         "Tùy chọn --check kiểm tra xem tiến trình hyprsunset hoặc gammastep có đang chạy không."),
        TEMPERATURE,
    ),
    Guide(
        SCREENSHOT, "screenshot.sh",
        "6e00fd14e64db3264deec6fa36ad3cabd9ce0d5753beb40f8f17bc73eff49de9",
        ("screenshot", "screenshots", "screen shot", "screen capture", "chup man hinh"),
        ("Captures a screen region or the full screen and copies the image to the clipboard.",
         "Chụp một vùng hoặc toàn màn hình và sao chép ảnh vào bảng tạm."),
        ("Select a region by default or use --fullscreen for the entire screen.",
         "Mặc định bạn chọn một vùng. Tùy chọn --fullscreen chụp toàn màn hình."),
        ("Check whether grim and wl-copy are available.", "Kiểm tra xem có grim và wl-copy chưa."),
    ),
)

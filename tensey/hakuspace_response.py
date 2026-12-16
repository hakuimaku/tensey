"""Bilingual presentation of verified HakuSpace results, separate from tool observations."""

from __future__ import annotations

import json
import re

from tensey.hakuspace_guides import GUIDES, NIGHT_LIGHT, Guide

MAX_RENDER_ROWS = 8
MAX_OBSERVATION_BYTES = 1400

VI_LABELS = {
    "agent.env.level": "Mức suy luận",
    "agent.env.maxTempC": "Ngưỡng nhiệt độ tối đa",
    "agent.env.minAvailRamMb": "RAM trống tối thiểu",
    "agent.env.model": "Mô hình đã cấu hình",
    "agent.env.port": "Cổng máy chủ suy luận",
    "agent.env.threads": "Số luồng CPU",
    "general.settings.accentColorBasedOnWallpaper": "Lấy màu nhấn từ hình nền",
    "general.settings.accentColorMode": "Màu nhấn của hình nền",
    "general.settings.hakuClockFontSize": "Cỡ chữ đồng hồ",
    "general.settings.hakuGeneralFontSize": "Cỡ chữ tiện ích",
    "general.settings.hakuTerminalFontSize": "Cỡ chữ cửa sổ dòng lệnh",
    "general.settings.nightLightTemperature": "Nhiệt độ màu của ánh sáng đêm",
    "general.settings.ramThresholdMb": "Ngưỡng cảnh báo RAM",
    "general.settings.wallInterval": "Chu kỳ đổi hình nền",
    "general.settings.welcomeMsg": "Thông báo chào mừng",
    "runtime.cava.colorMode": "Chế độ màu Cava",
    "runtime.cava.dynamicPosition": "Vị trí động của Cava",
    "runtime.cava.enabled": "Hiển thị sóng âm Cava",
    "runtime.cava.height": "Chiều cao Cava",
    "runtime.cava.position": "Vị trí Cava",
    "runtime.dockbar.enabled": "Hiển thị thanh dock",
    "runtime.idle.keepAwake": "Giữ màn hình sáng",
    "shell.appearance.baseRadius": "Bán kính bo góc giao diện",
    "shell.appearance.colorMode": "Chế độ giao diện",
    "shell.appearance.surfaceTone": "Tông màu bề mặt",
    "shell.chrome.actionLayerAnimation": "Hiệu ứng đóng mở bảng thao tác",
    "shell.chrome.agentOpenTrigger": "Kích hoạt Agent ở cạnh dưới",
    "shell.chrome.barVisibilityMode": "Hiển thị thanh trạng thái",
    "shell.chrome.hakuMenuAnimation": "Hiệu ứng đóng mở HakuMenu",
    "shell.chrome.hakuMenuHoverScale": "Độ phóng to khi rê chuột trong HakuMenu",
    "shell.chrome.hakuMenuOpenTrigger": "Kích hoạt HakuMenu ở cạnh trên",
    "shell.chrome.hakuMenuTabStyle": "Kiểu thẻ HakuMenu",
    "shell.chrome.navigationOpenTrigger": "Mở điều hướng bằng logo",
    "shell.chrome.notificationPopupPosition": "Vị trí thông báo",
    "shell.dock.exclusiveSpace": "Dành chỗ cho thanh dock",
    "shell.dock.hoverLift": "Độ nâng khi rê chuột trên thanh dock",
    "shell.dock.hoverScale": "Độ phóng to khi rê chuột trên thanh dock",
    "shell.dock.iconSize": "Kích thước biểu tượng trên thanh dock",
    "shell.dock.showDevices": "Hiển thị thiết bị đã gắn",
    "shell.dock.showTrash": "Hiển thị thùng rác",
    "shell.dock.visibilityMode": "Chế độ hiển thị thanh dock",
    "shell.idle.dimEnabled": "Làm mờ màn hình",
    "shell.idle.dimPercent": "Độ sáng khi làm mờ",
    "shell.idle.dimTimeout": "Thời gian chờ trước khi làm mờ",
    "shell.idle.displayOffEnabled": "Tắt màn hình",
    "shell.idle.displayOffTimeout": "Thời gian chờ tắt màn hình sau khi khóa",
    "shell.idle.enabled": "Quản lý trạng thái không hoạt động",
    "shell.idle.inhibitOnAudio": "Giữ máy thức khi phát âm thanh",
    "shell.idle.lockEnabled": "Khóa phiên",
    "shell.idle.lockTimeout": "Thời gian chờ khóa sau khi làm mờ",
    "shell.idle.respectAppInhibitors": "Tôn trọng yêu cầu giữ máy thức của ứng dụng",
    "shell.idle.suspendEnabled": "Tạm ngưng máy",
    "shell.idle.suspendTimeout": "Thời gian chờ tạm ngưng sau khi tắt màn hình",
    "shell.roundedScreen.borderThickness": "Độ dày viền màn hình",
    "shell.roundedScreen.radius": "Bán kính bo góc màn hình",
    "shell.sound.controls": "Âm thanh nút và điều khiển",
    "shell.sound.enabled": "Hiệu ứng âm thanh",
    "shell.sound.hover": "Âm thanh khi rê chuột",
    "shell.sound.panels": "Âm thanh bảng và điều hướng",
    "shell.sound.system": "Âm thanh hệ thống và cảnh báo",
    "shell.sound.volume": "Âm lượng hiệu ứng",
    "shell.topbar.cava": "Sóng âm Cava trên thanh trên cùng",
    "shell.topbar.cavaStyle": "Kiểu sóng âm Cava",
    "shell.topbar.center": "Mô-đun trung tâm",
    "shell.topbar.centerPromptEnabled": "Tin nhắn định kỳ ở giữa",
    "shell.topbar.clock": "Đồng hồ",
    "shell.topbar.drawerOptions": "Tùy chọn ngăn kéo",
    "shell.topbar.notifications": "Thông báo",
    "shell.topbar.quickControls": "Điều khiển nhanh",
    "shell.topbar.tray": "Khay hệ thống",
    "shell.topbar.windowTitle": "Tiêu đề cửa sổ",
    "shell.topbar.workspaces": "Không gian làm việc",
    "theme.font.family": "Phông chữ",
    "theme.font.size": "Cỡ chữ",
    "wallpaper.browser.filter": "Bộ lọc thư viện hình nền",
    "wallpaper.browser.sort": "Thứ tự sắp xếp hình nền",
    "wallpaper.playback.hardwareDecode": "Giải mã hình nền bằng phần cứng",
    "wallpaper.playback.loop": "Lặp video hình nền",
    "wallpaper.playback.pauseWhenFullscreen": "Tạm dừng hình nền khi toàn màn hình",
    "wallpaper.playback.profile": "Cấu hình chất lượng phát hình nền",
    "wallpaper.playback.unloadDelaySec": "Thời gian chờ giải phóng hình nền",
    "wallpaper.playback.unloadWhenHidden": "Giải phóng hình nền khi bị che",
    "wallpaper.proxy.buildPolicy": "Chính sách tạo bản video tối ưu",
    "wallpaper.proxy.maxCacheMiB": "Dung lượng tối đa cho bộ nhớ đệm video"
}

MESSAGES = {
    "night_light_status": ("Night Light on/off status is unverified.",
                           "Trạng thái bật/tắt ánh sáng đêm chưa xác minh được."),
    "unverified_guide": ("HakuSpace documentation is unverified.", "Chưa xác minh được tài liệu HakuSpace."),
    "unverified_data": ("HakuSpace data is unverified.", "Chưa xác minh được dữ liệu HakuSpace."),
    "read_only": ("Hikai Settings discovery is read-only. No change was applied.",
                  "Tra cứu Cài đặt Hikai chỉ cho phép đọc. Chưa có thay đổi nào được áp dụng."),
    "ambiguous_setting": ("Specify which Hikai setting you mean, or provide its ID.",
                          "Hãy chỉ rõ tên hoặc mã cài đặt Hikai bạn muốn xem."),
    "out_of_scope": ("This is outside the Hikai Settings pilot. System volume, Dock visibility and compositor configuration are separate.",
                     "Mục này ngoài phạm vi thử nghiệm. Âm lượng hệ thống, hiển thị Dock và cấu hình trình tổng hợp là các mục riêng."),
    "unsupported_setting": ("The requested setting is outside the qualified Hikai Settings pilot.",
                            "Mục yêu cầu ngoài phạm vi Cài đặt Hikai đã xác minh."),
    "runtime_extension_unavailable": ("Effective runtime unverified. This Hikai controller does not support extended Sound observation.",
                                      "Runtime chưa xác minh. Controller Hikai này chưa hỗ trợ quan sát Sound mở rộng."),
}
SOURCE_LABELS = {
    "persisted": ("persisted", "đã lưu"), "default_derived": ("default, no preference file", "mặc định, chưa có tệp cài đặt"),
    "migrated_in_memory": ("migrated in memory", "chuyển đổi trong bộ nhớ"),
}


RUNTIME_LABELS = {
    "configured_consumer": ("verified configured consumer state", "đã xác minh cấu hình đang dùng"),
    "classic_shell": ("inactive in Classic", "không hoạt động trong Classic"),
    "sound_disabled": ("sound effects disabled", "hiệu ứng âm thanh đang tắt"),
    "sound_backend_unavailable": ("sound backend unavailable", "backend âm thanh chưa sẵn sàng"),
    "unsupported_compositor": ("compositor unqualified", "compositor chưa được xác minh"),
    "compositor_unconfirmed": ("no compositor state observed", "chưa quan sát được trạng thái compositor"),
    "target_conflict": ("target draft conflicts with disk", "bản nháp của mục này xung đột với tệp"),
    "store_conflict": ("Settings draft conflict", "bản nháp Cài đặt có xung đột"),
    "store_busy": ("Settings reload or save pending", "Cài đặt đang chờ đọc lại hoặc lưu"),
    "consumer_absent": ("no applicable mounted bar consumer", "chưa có thành phần thanh công cụ phù hợp"),
    "chrome_unsettled": ("bar layout is transitioning", "bố cục thanh công cụ đang chuyển đổi"),
    "geometry_unsettled": ("Geometry consumers are not settled", "các thành phần Geometry chưa ổn định"),
    "draft_active": ("unsaved draft active", "đang dùng bản nháp chưa lưu"),
    "revision_mismatch": ("runtime has accepted a different revision", "runtime đã đọc revision khác"),
    "preference_changed": ("preferences changed during the read", "tệp tùy chọn thay đổi trong lúc đọc"),
    "revision_unavailable": ("no comparable revision", "thiếu revision để đối chiếu"),
    "preference_override": ("runtime uses a preference override", "runtime dùng tệp tùy chọn thay thế"),
    "ambiguous_runtime": ("multiple Hikai sessions", "có nhiều phiên Hikai"),
}


_VI_DESCRIPTIONS = {
    "agent.env.port": "Cổng TCP (TCP port) đã cấu hình cho máy chủ Tensey. Chưa xác minh cổng đang lắng nghe.",
    "agent.env.threads": "Số luồng CPU dùng khi suy luận. Giá trị 0 cho phép tự nhận diện số lõi vật lý.",
    "general.settings.nightLightTemperature": "Nhiệt độ màu của ánh sáng đêm, tính bằng kelvin (K).",
    "runtime.idle.keepAwake": "Yêu cầu giữ màn hình sáng khi máy ở trạng thái nghỉ (idle). Chưa xác minh hiệu lực.",
    "runtime.dockbar.enabled": "Yêu cầu hiển thị thanh dockbar. Chưa xác minh thanh này đang hiện.",
    "wallpaper.proxy.buildPolicy": "Quy định thời điểm tạo bản video tối ưu (proxy) cho hình nền.",
    "wallpaper.playback.loop": "Phát lặp lại video hình nền.",
    "shell.sound.volume": "Điều chỉnh âm lượng chung của hiệu ứng âm thanh Hikai.",
}


_TERMS = {
    "SFX": ("sound effects", "hiệu ứng âm thanh"),
    "RAM": ("memory (RAM)", "bộ nhớ RAM"),
    "CPU": ("processor (CPU)", "bộ xử lý (CPU)"),
    "GPU": ("graphics processor (GPU)", "bộ xử lý đồ họa (GPU)"),
}


def expand_label(label: str, vietnamese: bool) -> str:
    """Expand abbreviations only in presentation labels, never inside values or source quotes."""
    def expand(match):
        term = _TERMS[match[0]][vietnamese]
        if term.endswith(match[0]) and label[:match.end()].casefold().endswith(term.casefold()):
            return match[0]
        return term[0].upper() + term[1:] if match.start() == 0 else term

    return re.sub(r"(?<!\()\b(?:SFX|RAM|CPU|GPU)\b", expand, label)


def _setting_label(row, vietnamese):
    key = row["id"]
    label = VI_LABELS.get(key) if vietnamese else row.get("label")
    if not label:
        return key
    label = expand_label(label, vietnamese)
    # V6 deployment and bounded assistance expose these references to identify
    # the configured model and the requested idle-inhibitor state.
    if key in ("agent.env.model", "runtime.idle.keepAwake"):
        return f"{label} ({key})"
    return label


def _value(value, unit, vietnamese):
    if type(value) is bool:
        wording = ("bật" if value else "tắt") if vietnamese else ("enabled" if value else "disabled")
        return f"{wording} ({json.dumps(value)})"
    return json.dumps(value, ensure_ascii=False) + display_unit(unit or "")


def render_value(row, lang):
    state = row["preference"]
    unit = row["unit"] or ""
    line = _value(state["value"], unit, lang) + f" ({SOURCE_LABELS[state['source']][lang]})"
    if row.get("dependency", {}).get("status") == "inactive":
        line += ", điều kiện hiệu ứng âm thanh không thỏa" if lang else ", sound-effects dependency inactive"
    elif any(item["status"] == "inactive" for item in row.get("dependency_status", [])):
        line += " · điều kiện phụ thuộc chưa thỏa" if lang else " · preference dependency inactive"
    observed = row.get("observed")
    if observed is not None:
        line += (" · runtime quan sát được " if lang else " · observed runtime ") + _value(observed["value"], unit, lang)
    effective = row["effective"]
    reason = RUNTIME_LABELS.get(effective["reason"])
    if reason is not None:
        if effective["status"] == "unverified":
            line += " · runtime chưa xác minh" if lang else " · effective runtime unverified"
        return line + " · " + reason[lang]
    return line + (" · runtime chưa xác minh" if lang else " · effective runtime unverified")


def display_unit(unit):
    return unit if unit in ("", "%") else " " + unit


def render_settings(output, intent, max_chars=MAX_OBSERVATION_BYTES):
    status = output["status"]
    lang = intent.vietnamese
    if status != "ok":
        if status == "ambiguous_setting" and output.get("candidates"):
            label = "Hãy chọn mã cài đặt" if lang else "Choose a setting ID"
            return bounded_settings_lines([label, *output["candidates"]], False, lang, max_chars)
        if status in MESSAGES:
            return MESSAGES[status][lang][:max(0, max_chars)]
        if intent.view == "effective":
            return (f"Runtime Hikai chưa xác minh ({status})." if lang
                    else f"Effective Hikai runtime unverified ({status}).")[:max(0, max_chars)]
        return (f"Không thể đọc Cài đặt Hikai ({status})." if lang else
                f"Hikai Settings read unavailable ({status}).")[:max(0, max_chars)]
    if intent.op == "capabilities":
        title = "Cài đặt Hikai hỗ trợ đọc" if lang else "Readable Hikai settings"
        ids = output["ids"]
        return bounded_settings_lines([title, *ids[:MAX_RENDER_ROWS]], len(ids) > MAX_RENDER_ROWS or output.get("truncated"),
                                      lang, max_chars)
    lines = []
    for row in output["settings"][:MAX_RENDER_ROWS]:
        prefix = _setting_label(row, lang) + " — "
        if intent.op == "describe":
            if intent.view == "default":
                line = ("Mặc định " if lang else "Default ") + _value(row["default"], row["unit"], lang)
            elif intent.view == "constraints":
                rules = row["constraints"]
                if row["type"] == "integer":
                    if rules["maximum"] is None:
                        line = f"≥{rules['minimum']}{display_unit(row['unit'] or '')}"
                    else:
                        line = f"{rules['minimum']}–{rules['maximum']}{display_unit(row['unit'] or '')}"
                    if row["ui_step"] is not None:
                        line += (f", bước UI {row['ui_step']}" if lang else f", UI step {row['ui_step']}")
                    quantum = rules.get("quantum", rules.get("step"))
                    if quantum in (None, 1):
                        line += ", mọi số nguyên trong khoảng" if lang else ", any integer in range"
                    else:
                        line += f", bội số của {quantum}" if lang else f", multiples of {quantum}"
                elif row["type"] == "enum":
                    line = ", ".join(rules["values"])
                elif row["type"] == "string":
                    line = (f"chuỗi không rỗng (tối đa {rules['max_bytes']} byte)" if lang
                            else f"nonempty string (up to {rules['max_bytes']} bytes)")
                else:
                    line = "true hoặc false" if lang else "true or false"
            else:
                line = row["description"]
                if lang:
                    line = _VI_DESCRIPTIONS.get(row["id"], "Mô tả gốc " + json.dumps(line, ensure_ascii=False))
        else:
            line = render_value(row, lang)
        lines.append(prefix + line)
    return bounded_settings_lines(lines, len(output["settings"]) > MAX_RENDER_ROWS, lang, max_chars)


def bounded_settings_lines(lines, truncated, lang, budget):
    note = "Đã rút gọn kết quả." if lang else "Result truncated."
    budget = max(0, budget)
    while lines and len("\n".join([*lines, note] if truncated else lines)) > budget:
        lines.pop()
        truncated = True
    return "\n".join([*lines, note] if truncated else lines)[:budget]


_KNOWLEDGE_FIELDS = {
    "scope": ("Scope", "Phạm vi"),
    "kind": ("Role", "Vai trò"),
    "domain": ("Domain", "Nhóm chức năng"),
    "tags": ("Tags", "Thẻ"),
    "interface": ("Interface", "Giao diện"),
}


def knowledge_answer(result, *, vietnamese=False):
    """Show descriptions by default and honor explicit V6 single-field projections."""
    lines = []
    for row in result["results"]:
        script = row["basename"]
        if row.get("description"):
            guide = next((g for g in GUIDES if g.script == script and g.fingerprint == row.get("fingerprint")), None)
            if guide:
                text = guide.explanation[vietnamese]
            else:
                quote = json.dumps(row["description"], ensure_ascii=False)
                text = f"Mô tả gốc {quote}" if vietnamese else quote
        else:
            details = []
            for key, labels in _KNOWLEDGE_FIELDS.items():
                if key in row and row[key] is not None:
                    value = ", ".join(row[key]) if key == "tags" else row[key]
                    details.append(f"{labels[vietnamese]} — {value}")
            text = ", ".join(details) or ("Chưa có mô tả" if vietnamese else "No description available")
        lines.append(f"{script} — {text}")
    for name, reason in result["unavailable"].items():
        status = "Chưa xác minh được" if vietnamese else "Unverified"
        lines.append(f"{name} — {status} ({reason})")
    if not lines:
        lines.append("Không tìm được tài liệu đã xác minh." if vietnamese else "No verified HakuSpace documentation.")
    if result["ambiguous"]:
        lines.append("Kết quả không duy nhất." if vietnamese else "The lookup is ambiguous.")
    if result["truncated"]:
        lines.append("Đã giới hạn kết quả." if vietnamese else "Results are truncated.")
    if result["source"]:
        lines.append("Nguồn HakuSpace." if vietnamese else "Source HakuSpace.")
    return "\n".join(lines)


def render_guide(guide: Guide, intent: str, matching: str, vietnamese: bool) -> str:
    notes = {"HOW_TO": guide.usage, "TROUBLESHOOT": guide.diagnostics}
    text = notes.get(intent, guide.explanation)[vietnamese]
    if intent == "HOW_TO" and guide.key == NIGHT_LIGHT:
        particles = re.findall(r"\b(?:turn|switch) (?:\w+ ){0,7}?(on|off)\b", matching)
        enable = "on" in particles or bool(re.search(r"\b(?:enable|bat)\b", matching))
        disable = "off" in particles or bool(re.search(r"\b(?:disable|tat)\b", matching))
        if enable and disable:
            text = ("Dùng --on để bật hoặc --off để tắt ánh sáng đêm." if vietnamese else
                    "Use --on to enable Night Light or --off to disable it.")
        elif disable:
            text = ("Dùng tùy chọn --off để tắt ánh sáng đêm." if vietnamese else
                    "Use the --off option to turn Night Light off.")
        elif enable:
            text = ("Dùng tùy chọn --on để bật ánh sáng đêm." if vietnamese else
                    "Use the --on option to enable Night Light.")
    source = "Nguồn" if vietnamese else "Source"
    return f"{text}\n{source} {guide.script}."

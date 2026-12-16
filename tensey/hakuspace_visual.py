"""Validate the closed Visual Effects wire contract."""

import re

HOVER_LIFT = "shell.dock.hoverLift"
HOVER_SCALE = "shell.dock.hoverScale"
TAB_STYLE = "shell.chrome.hakuMenuTabStyle"
ACTION_STYLE = "shell.chrome.actionLayerAnimation"
VISUAL_IDS = (HOVER_LIFT, HOVER_SCALE, TAB_STYLE)
VISUAL_DOMAIN = "visual-effects"
VISUAL_PROVIDER = "hakuspace.hikai.visual-effects"

INTEGER_LIMITS = {HOVER_LIFT: 48, HOVER_SCALE: 100}
ENUM_MEMBERS = {TAB_STYLE: ("underline", "pill")}
UNITS = {HOVER_LIFT: " px", HOVER_SCALE: "%", TAB_STYLE: ""}


def accepted_visual(setting, value):
    if setting in INTEGER_LIMITS:
        return type(value) is int and 0 <= value <= INTEGER_LIMITS[setting]
    return type(value) is str and value in ENUM_MEMBERS.get(setting, ())


def visual_constraints(setting):
    if setting in INTEGER_LIMITS:
        return {"minimum": 0, "maximum": INTEGER_LIMITS[setting], "quantum": 1}
    return {"values": list(ENUM_MEMBERS[setting])}


def visual_number(value, maximum):
    return type(value) in (float, int) and 0 <= value <= maximum


def visual_consumer(row, setting):
    if (type(row) is not dict or type(row.get("output")) is not str
            or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", row["output"])
            or type(row.get("idle")) is not bool or type(row.get("shown")) is not bool):
        return False
    common = {"output", "host", "idle", "shown"}
    if setting in (HOVER_LIFT, HOVER_SCALE):
        flags = {"moving", "input_safe"}
        numbers = set("size slot_width slot_height icon_width pointer_width pointer_height headroom padding viewport_width viewport_height mask_width mask_height".split())
        return (row.keys() == common | numbers | flags | {"lift", "scale", "influence", "icon_lift", "icon_scale", "pointer_y"}
                and row["host"] in ("dock", "bottom") and all(type(row[k]) is bool for k in flags)
                and accepted_visual(HOVER_LIFT, row["lift"]) and accepted_visual(HOVER_SCALE, row["scale"])
                and all(visual_number(row[k], 16384) for k in numbers)
                and visual_number(row["influence"], 1) and visual_number(row["icon_lift"], 48)
                and visual_number(row["icon_scale"], 2) and row["icon_scale"] >= 1
                and type(row["pointer_y"]) in (float, int) and -200 <= row["pointer_y"] <= 0)
    return (setting == TAB_STYLE
            and row.keys() == common | {"style", "page", "underline", "pill", "indicator_width", "indicator_height"}
            and row["host"] in ("menu", "bottom") and accepted_visual(TAB_STYLE, row["style"])
            and row["page"] in ("menu", "performance") and type(row["underline"]) is bool and type(row["pill"]) is bool
            and visual_number(row["indicator_width"], 16384) and visual_number(row["indicator_height"], 1024))


def visual_matches(row, setting, value):
    if setting in (HOVER_LIFT, HOVER_SCALE):
        size = row["size"]
        lift, scale, influence = row["lift"], row["scale"], row["influence"]
        headroom = lift + size * scale / 100
        def near(actual, expected):
            return abs(actual - expected) <= 0.02
        settled = row["moving"] or (near(row["icon_lift"], influence * lift)
                                    and near(row["icon_scale"], 1 + influence * scale / 100))
        return (row["lift" if setting == HOVER_LIFT else "scale"] == value
                and size > 0 and row["viewport_width"] > 0 and row["viewport_height"] > 0
                and near(row["slot_width"], size + 16) and near(row["slot_height"], size + 13)
                and near(row["icon_width"], size * row["icon_scale"]) and settled
                and near(row["headroom"], headroom + 4) and near(row["padding"], size * scale / 200)
                and near(row["pointer_width"], row["slot_width"]) and near(row["pointer_y"], -headroom)
                and near(row["pointer_height"], row["slot_height"] + headroom)
                and (not row["shown"] or row["input_safe"] and row["mask_width"] > 0 and row["mask_height"] > 0))
    return (row["style"] == value and row["underline"] is (value == "underline") and row["pill"] is (value == "pill")
            and row["indicator_width"] > 0 and row["indicator_height"] > 0 and row["shown"])

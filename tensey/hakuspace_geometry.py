"""Bounded identities and consumer evidence for the Geometry integration."""

import re

BASE_RADIUS = "shell.appearance.baseRadius"
SCREEN_RADIUS = "shell.roundedScreen.radius"
BORDER = "shell.roundedScreen.borderThickness"
GEOMETRY_IDS = (BASE_RADIUS, SCREEN_RADIUS)
GEOMETRY_INTENT_IDS = (*GEOMETRY_IDS, BORDER)
GEOMETRY_PROVIDER = "hakuspace.hikai.geometry"
DOMAIN_PROTOCOL = 6
GEOMETRY_BOUNDS = 32768


def valid_frame(frame):
    quantities = "width height frame_width frame_height radius mask border left_inset right_inset top_inset bottom_inset bar_left dock_zone".split()
    if (type(frame) is not dict or frame.keys() != set(quantities) | set("output edge visual horizontal left right".split())
            or not all(type(frame[key]) in (int, float) and 0 <= frame[key] <= GEOMETRY_BOUNDS for key in quantities)
            or type(frame["output"]) is not str or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", frame["output"])
            or frame["edge"] not in ("top", "left", "bottom") or type(frame["visual"]) is not bool):
        return False
    for side, length in (("horizontal", 3), ("left", 2), ("right", 2)):
        item = frame[side]
        if (type(item) is not list or len(item) != length or type(item[0]) is not bool
                or type(item[1]) not in (int, float) or not 0 <= item[1] <= GEOMETRY_BOUNDS
                or (length == 3 and type(item[2]) is not bool)):
            return False
    return True


def frame_matches(frame, radius):
    width, height, border = frame["frame_width"], frame["frame_height"], frame["border"]
    mask = max(0, min(radius, (width - 2 * border) / 2, (height - border) / 2))
    return (0 < width <= frame["width"] and 0 < height <= frame["height"]
            and frame["radius"] == radius and frame["mask"] == mask
            and frame["visual"] is (radius > 0 or border > 0))

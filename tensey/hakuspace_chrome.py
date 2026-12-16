"""Closed Chrome identities and typed, content-free consumer evidence."""

import re

CLOCK, TITLE, TRASH, DEVICES = ("shell.topbar.clock", "shell.topbar.windowTitle",
                               "shell.dock.showTrash", "shell.dock.showDevices")
CHROME_IDS = (CLOCK, TITLE, TRASH, DEVICES)
CHROME_PROVIDER = "hakuspace.hikai.chrome"


def valid_consumer(row, setting):
    devices = setting == DEVICES
    fields = set("output host shown policy visible available count".split())
    hosts = ("left", "top", "bottom") if setting in (CLOCK, TITLE) else ("bottom", "dock")
    return (type(row) is dict and row.keys() == fields | ({"eligible"} if devices else set())
            and type(row["output"]) is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", row["output"])
            and row["host"] in hosts and all(type(row[key]) is bool for key in ("shown", "policy", "visible", "available"))
            and type(row["count"]) is int and 0 <= row["count"] <= 1024
            and (type(row["eligible"]) is int and 0 <= row["eligible"] <= 1024 if devices else row["count"] == 0))


def consumer_matches(row, setting, value):
    if row["policy"] is not value:
        return False
    if setting == DEVICES:
        return row["count"] == (row["eligible"] if value else 0) and row["visible"] is (row["shown"] and row["count"] > 0)
    return row["visible"] is (value and row["shown"])

"""Additional locked controls for the first deterministic P6 revision."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tensey.config import load_config
from tensey.hakuspace_v4 import clear_capability_cache
from tensey.safety import build_default_registry

from .natural_qualification import inspect_case

DATASET = Path(__file__).with_name("cases-v7-p6-controls-v1.json")
SHA256 = "70f389d26a96c73b9f1d525d63d49b4924459a068470540f5e3193ca72918fe0"


def run_case(config, registry, home, case):
    key, lang, group, intent, prompt, primary, secondary = case
    route = "hakuspace_info" if group == "guide" else "hakuspace_settings"
    target = {"intent": intent, "route": route, "contains": [str(primary)]}
    if group == "guide":
        target["script"] = "nightlight_toggle.sh"
    if intent == "SET":
        target.update(value=primary, unit=secondary)
    row = inspect_case(config, registry, {"id": key, "language": lang, "group": group,
                                         "prompt": prompt, "expected": target}, home)
    observed = row["observed"]
    text = row["answer"] or ""
    correct = row["route_ok"] and observed["intent"] == intent and row["language_ok"]
    if group == "guard":
        correct &= not row["calls"] and ("chỉ cho phép đọc" if lang == "vi" else "read-only") in text
        correct &= observed.get("value") == primary and (observed.get("unit") or "").casefold() == (secondary or "").casefold()
    elif group == "read":
        correct &= len(row["calls"]) == 1 and row["calls"][0].get("settings") == [primary] and secondary in text
    elif group == "guide":
        correct &= row["evidence_ok"] and primary in text and secondary not in text
    else:
        correct &= not row["calls"] and primary.casefold() in text.casefold()
    return {"id": key, "answer": row["answer"], "calls": row["calls"], "observed": observed,
            "language": row["body_language"], "passed": correct}


def benchmark(source):
    raw = DATASET.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Controls digest mismatch")
    clear_capability_cache()
    with TemporaryDirectory(prefix="tensey-p6-controls-") as workspace:
        env = {"HOME": workspace, "PATH": os.defpath, "XDG_RUNTIME_DIR": workspace,
               "TENSEY_HAKUSPACE_SOURCE": str(source)}
        with patch.dict(os.environ, env, clear=True):
            config = load_config("fast", "low")
            registry = build_default_registry(config)
            rows = [run_case(config, registry, Path(workspace), case) for case in json.loads(raw)["cases"]]
    clear_capability_cache()
    return {"sha256": SHA256, "passed": sum(r["passed"] for r in rows), "cases": len(rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = benchmark(args.source.resolve())
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(report["passed"], report["cases"])

"""Offline HakuSpace K2 qualification with isolated deployment fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
from unittest.mock import patch

from tensey.agent import AgentRunner, compact_tool_output
from tensey.config import load_config
from tensey.hakuspace_knowledge import CATALOG_NAME, MAX_RESULTS, ReadMetrics, discover, lookup, metadata_prefix
from tensey.safety import build_default_registry


# Gold families name directly relevant operations. Retrieval may surface useful adjacent scripts.
NATURAL_CASES = (
    ("en", "HakuSpace screen recording microphone", ("record_ctl.sh", "record_rofi.sh", "record.sh")),
    ("vi", "Script HakuSpace quay màn hình", ("record_ctl.sh", "record_rofi.sh", "record.sh")),
    ("en", "HakuSpace choose video wallpaper", ("wallpaper_select.sh", "wallpaper_ctl.py", "wallpaper_ctl.sh")),
    ("vi", "Script HakuSpace chọn hình nền video", ("wallpaper_select.sh", "wallpaper_ctl.py", "wallpaper_ctl.sh")),
    ("en", "HakuSpace list clipboard history", ("clipboard_ctl.sh", "clipboard_menu.sh", "clipboard_rofi.sh")),
    ("vi", "Script HakuSpace xem lịch sử bảng tạm", ("clipboard_ctl.sh", "clipboard_menu.sh", "clipboard_rofi.sh")),
    ("en", "HakuSpace display projection outputs", ("display_share_ctl.py", "display_share.sh", "display_share_rofi.sh")),
    ("vi", "Script HakuSpace chuyển màn hình", ("display_share_ctl.py", "display_share.sh", "display_share_rofi.sh")),
    ("en", "HakuSpace change desktop font", ("theme_ctl.sh", "change_theme.sh", "theme_rofi.sh")),
    ("vi", "Script HakuSpace đổi phông chữ", ("theme_ctl.sh", "change_theme.sh", "theme_rofi.sh")),
    ("en", "HakuSpace show notification center", ("notif.sh",)),
    ("vi", "Script HakuSpace mở trung tâm thông báo", ("notif.sh",)),
    ("en", "HakuSpace Task Manager sends a process signal", ("task_manager_ctl.py",)),
    ("vi", "Script HakuSpace chụp màn hình", ("screenshot.sh",)),
)
STRUCTURED_CASES = (
    ("domain_capture", "domain:capture", ("record.sh", "record_ctl.sh", "record_rofi.sh", "screenshot.sh")),
    ("domain_wallpaper", "domain:wallpaper", ("random_wallpaper.sh", "wallpaper_ctl.py", "wallpaper_ctl.sh",
                                               "wallpaper_resume.sh", "wallpaper_rofi.sh", "wallpaper_select.sh", "wallpaper_set.sh")),
    ("tag_projection", "tag:projection", ("display_share.sh", "display_share_ctl.py", "display_share_rofi.sh")),
    ("tag_picker", "tag:picker", ("accent_color_picker.sh", "clipboard_menu.sh", "emoji_menu.sh", "haku_pick.sh",
                                   "launcher.sh", "shortcut_metadata.py")),
    ("exact_interface", "interface:haku_state.py", ("haku_state.py",)),
    ("multi_target", "record_ctl.sh and screenshot.sh", ("record_ctl.sh", "screenshot.sh")),
)


def make_fixture(source, area):
    catalog = json.loads((source / "src/core" / CATALOG_NAME).read_text(encoding="utf-8"))
    repo = area / "repo"
    core = repo / "src/core"
    core.mkdir(parents=True)
    copy2(source / "src/core" / CATALOG_NAME, core)
    copytree(source / "scripts", repo / "scripts", ignore=ignore_patterns("__pycache__"))
    for relative in catalog["paths"]:
        target = core / relative
        target.parent.mkdir(exist_ok=True)
        copy2(source / "src/core" / relative, target)
    options = {"source": {"source_root": repo}}
    for mode in ("copy", "symlink"):
        directory = area / mode
        home = area / f"home-{mode}"
        home.mkdir()
        env = {"HOME": str(home), "PATH": os.environ["PATH"], "HAKU_DIR": str(repo), "HAKU_BIN_DIR": str(directory)}
        subprocess.run(["bash", str(repo / "scripts/core.sh"), "--mode", mode],
                       env=env, check=True, capture_output=True, text=True)
        (directory / "unrelated.sh").write_bytes(b"#!/bin/sh\nexit 1\n")
        options[mode] = {"bin_dir": directory}
    return repo, catalog, options


def isolated_call(callback, *args, **kwargs):
    with patch("subprocess.Popen", side_effect=AssertionError("unexpected subprocess in K2")) as blocked:
        started = time.perf_counter_ns()
        result = callback(*args, **kwargs)
        elapsed = time.perf_counter_ns() - started
        return result, elapsed, blocked.call_count


def blocked_inference():
    raise AssertionError("unexpected model admission or server startup in exact lookup")


class ExactLookupClient:
    ensure_running = staticmethod(blocked_inference)
    chat_json = staticmethod(blocked_inference)


def benchmark(source, out, repeats):
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"benchmark": "V6-K2", "version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version.split()[0], "platform": platform.platform(), "repeats": repeats,
                "source": "isolated fixture built from the provided HakuSpace worktree", "live_inference": False,
                "file_open_definition": "successful content opens, excluding Linux descriptor-only identity checks",
                "cold_definition": "new in-memory index; OS cache not flushed",
                "warm_definition": "search an already discovered in-memory snapshot"}
    tensey_root = Path(__file__).resolve().parents[2]
    measured_files = ("evals/benchmark/hakuspace_k2.py", "tensey/hakuspace_knowledge.py", "tensey/agent.py",
                      "tensey/safety.py", "tensey/context_loader.py", "tensey/config.py")
    manifest["tensey_source_sha256"] = {
        name: hashlib.sha256((tensey_root / name).read_bytes()).hexdigest() for name in measured_files
    }
    manifest["agent_profile"] = "fast/low"
    rows = []
    with tempfile.TemporaryDirectory(prefix="tensey-k2-benchmark-") as work:
        repo, catalog, setups = make_fixture(source, Path(work))
        names = {Path(relative).name for relative in catalog["paths"]}
        manifest["source_catalog_sha256"] = hashlib.sha256((repo / "src/core" / CATALOG_NAME).read_bytes()).hexdigest()
        for mode, kwargs in setups.items():
            for repetition in range(repeats):
                metrics = ReadMetrics()
                index, elapsed, subprocesses = isolated_call(discover, metrics=metrics, **kwargs)
                paths = [(repo / "src/core" / path) if mode != "copy" else (kwargs["bin_dir"] / Path(path).name)
                         for path in catalog["paths"]]
                content_sizes = [p.stat().st_size for p in paths]
                # Verify each read independently of the aggregate counters.
                with_bytes = []
                for path in paths:
                    with path.open("rb", buffering=0) as stream:
                        with_bytes.append(len(metadata_prefix(stream, python=path.suffix == ".py")))
                full_reads = sum(n >= size for n, size in zip(with_bytes, content_sizes))
                assert metrics.script_bytes == sum(with_bytes)
                assert set(index.records) == names and not index.unavailable and not subprocesses and not full_reads
                rows.append({"kind": "cold_discovery", "mode": mode, "repetition": repetition, "latency_ns": elapsed,
                             "catalog_entries": len(names), "discovered": len(index.records), "revision": index.revision,
                             "subprocess_calls": subprocesses, "full_script_reads": full_reads, **asdict(metrics)})
                for name in sorted(names):
                    started = time.perf_counter_ns()
                    result = lookup(index, name)
                    latency = time.perf_counter_ns() - started
                    ranked = [entry["basename"] for entry in result["results"]]
                    rows.append({"kind": "exact_lookup", "mode": mode, "repetition": repetition,
                                 "latency_ns": latency, "expected": name, "returned": ranked,
                                 "correct": ranked == [name], "inference_requests": 0})
                    assert ranked == [name]
            tracemalloc.start()
            retained = discover(**kwargs)
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            assert set(retained.records) == names
            rows.append({"kind": "index_memory", "mode": mode, "retained_bytes": current, "peak_bytes": peak})
        for label, query, relevant in STRUCTURED_CASES:
            result = lookup(index, query)
            ranked = [entry["basename"] for entry in result["results"]]
            expected = set(relevant)
            rows.append({"kind": "structured_retrieval", "case": label, "query": query,
                         "expected": list(relevant), "returned": ranked, "exact_set": set(ranked) == expected,
                         "truncated": result["truncated"]})
            assert set(ranked) == expected and result["status"] == "matched"
        for language, query, relevant in NATURAL_CASES:
            started = time.perf_counter_ns()
            result = lookup(index, query, limit=5)
            elapsed = time.perf_counter_ns() - started
            ranked = [entry["basename"] for entry in result["results"]]
            hits = [name for name in ranked if name in relevant]
            context = compact_tool_output("hakuspace_info", {"knowledge": result}, max_chars=900)
            rows.append({"kind": "semantic_retrieval", "language": language, "query": query,
                         "expected": list(relevant), "returned": ranked, "latency_ns": elapsed,
                         "hit_at_1": bool(ranked) and ranked[0] in relevant, "hit_at_3": any(x in relevant for x in ranked[:3]),
                         "recall_at_5": len(hits) / len(relevant), "truncated": result["truncated"],
                         "observation_chars": len(context), "observation_bytes": len(context.encode()),
                         "inference_requests": 0, "tokens": None})
        with patch.dict(os.environ, {"TENSEY_HAKUSPACE_SOURCE": str(repo), "TENSEY_HAKUSPACE_BIN": ""}):
            config = load_config(model="fast", level="low", env_file=Path(work) / "absent.env")
        for name in sorted(names):
            runner = AgentRunner(config, build_default_registry(config), ExactLookupClient())
            with patch.object(AgentRunner, "_require_safe_hardware", side_effect=blocked_inference):
                result, elapsed, subprocesses = isolated_call(runner.run, f"What does {name} do?")
            observed = result.tool_calls[0].output["knowledge"]["results"]
            ok = [item["basename"] for item in observed] == [name] and result.steps_taken == 0
            assert ok and not subprocesses and not result.meta.llm_turn_timings_s
            rows.append({"kind": "agent_exact", "query": name, "latency_ns": elapsed, "correct": ok,
                         "subprocess_calls": subprocesses, "inference_requests": 0, "tokens": 0,
                         "answer_chars": len(result.answer)})
        truncated = lookup(index, "domain:appearance")
        assert truncated["truncated"] and len(truncated["results"]) == MAX_RESULTS
        rows.append({"kind": "truncation", "query": "domain:appearance", "truncated": True,
                     "returned": len(truncated["results"]), "match_count": truncated["match_count"]})
        related = lookup(index, "related screenshot.sh", limit=3)
        related_names = [row["basename"] for row in related["results"]]
        assert set(related_names) == {"record.sh", "record_ctl.sh", "record_rofi.sh"}
        rows.append({"kind": "related_retrieval", "query": "related screenshot.sh", "returned": related_names,
                     "truncated": related["truncated"], "match_count": related["match_count"]})
    manifest["raw_records"] = len(rows)
    manifest["catalog_entries"] = len(names)
    manifest["corpus_sha256"] = hashlib.sha256(
        json.dumps([NATURAL_CASES, STRUCTURED_CASES], ensure_ascii=False).encode()
    ).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "raw_results.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    cold = [r["latency_ns"] for r in rows if r["kind"] == "cold_discovery"]
    warm = [r["latency_ns"] for r in rows if r["kind"] == "exact_lookup"]
    print(f"{len(names)} scripts, {len(warm)} warm exact probes, {len(rows)} raw rows")
    print(f"Cold median {statistics.median(cold) / 1_000_000:.2f} ms, warm median {statistics.median(warm) / 1000:.2f} µs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hakuspace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/v6/k2"))
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 11))
    args = parser.parse_args()
    benchmark(args.hakuspace_root.resolve(strict=True), args.output, args.repeats)


if __name__ == "__main__":
    main()

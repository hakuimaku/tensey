"""Run optional local benchmarks and regenerate reports."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

from tensey.config import VALID_LEVELS
from tensey.models import MODEL_SELECTORS

from .report import generate_report, read_rows
from .runner import load_cases, make_manifest, run_jobs, workload


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "agent", "chat", "conversation", "context", "matrix"), default="smoke")
    parser.add_argument("--model", choices=MODEL_SELECTORS)
    parser.add_argument("--level", choices=VALID_LEVELS)
    parser.add_argument("--language", choices=("en", "vi"))
    parser.add_argument("--case", action="append", help="Only run these case IDs")
    parser.add_argument("--tier", choices=("smoke", "standard", "extended"))
    parser.add_argument("--repetitions", type=positive)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cases", type=positive, help="Stop after this many tasks in this invocation")
    parser.add_argument("--max-seconds", type=positive, help="Time budget checked between tasks")
    parser.add_argument("--wait-ready", type=positive, default=1, help="Seconds to wait for hardware admission on startup")
    parser.add_argument("--context-8192", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    tier = args.tier or ("smoke" if args.phase == "smoke" else "standard")
    args.tier = tier
    args.repetitions = args.repetitions or {"smoke": 1, "standard": 3, "extended": 5}[tier]
    try:
        if args.report:
            with (args.report / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                summary = generate_report(args.report)
            print(json.dumps({"directory": str(args.report), "recorded": summary["recorded"]}))
            return 0
        jobs = workload(args, load_cases())
        manifest = make_manifest(args, jobs)
        if args.dry_run:
            print(json.dumps({**manifest, "task_count": len(jobs)}, ensure_ascii=False, indent=2))
            return 0
        out = args.resume or args.output_dir / manifest["run_id"]
        if not args.resume:
            out.mkdir(parents=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.resume:
                old = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                for field in ("phase", "seed", "workload", "cases_sha256", "profiles", "models", "llama_cpp_version", "source_sha256"):
                    if old.get(field) != manifest.get(field):
                        raise ValueError(f"Resume settings differ from manifest: {field}")
                manifest = old
            else:
                (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            completed = {row["key"] for row in read_rows(out / "raw_results.jsonl", repair_tail=True)}
            try:
                run_jobs(args, manifest, jobs, out, completed)
            finally:
                summary = generate_report(out)
        print(json.dumps({"directory": str(out), "recorded": summary["recorded"], "planned": summary["planned"]}))
        if args.phase == "smoke" and summary["overall"]["inference_calls"] == 0:
            return 2
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Benchmark error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

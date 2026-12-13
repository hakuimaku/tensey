"""Run optional local benchmarks and regenerate reports."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

from tensey.config import VALID_LEVELS
from tensey.models import MODEL_SELECTORS

from .journal import JOURNAL_NAME
from .report import generate_report, read_rows
from .runner import DATASETS, load_cases, make_manifest, run_jobs, workload


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "agent", "chat", "conversation", "context", "matrix",
                                            "stability", "scaling", "profile"), default="smoke")
    parser.add_argument("--dataset", choices=DATASETS, default="v4")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", choices=MODEL_SELECTORS)
    models.add_argument("--all-models", action="store_true", help="Run each model at the selected level in sequence")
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
    parser.add_argument("--controlled", action="store_true", help="Use the common P1.2 profile for a matrix run")
    factors = parser.add_mutually_exclusive_group()
    factors.add_argument("--context-size", choices=(2048, 3072, 4096, 6144, 8192), type=int,
                         help="Select one allocated context for scaling or profile screening")
    parser.add_argument("--turns", choices=(20, 50, 100), type=int, help="Conversation length for stability trials")
    factors.add_argument("--chat-cap", type=positive, help="Benchmark-only Chat cap for stability or profile screening")
    factors.add_argument("--agent-cap", type=positive, help="Benchmark-only initial Agent cap for profile screening")
    factors.add_argument("--threads", type=positive, help="Benchmark-only thread count for profile screening")
    parser.add_argument("--server-mode", choices=("fresh", "reused"), default="reused")
    parser.add_argument("--no-prompt-cache", action="store_true")
    parser.add_argument("--stop-on-resource", action="store_true", help="Checkpoint and stop after a resource guard failure")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.controlled and (args.phase != "matrix" or args.level not in (None, "medium") or not args.model):
        parser.error("--controlled requires a matrix run with a single model at medium")
    if args.phase in ("stability", "scaling") and (args.dataset == "v4" or not args.model):
        parser.error("Resource trials require the refined dataset and a single model")
    if args.phase != "stability" and args.turns:
        parser.error("--turns applies to stability trials")
    if args.phase not in ("stability", "profile") and args.chat_cap:
        parser.error("--chat-cap applies to stability and profile trials")
    if args.phase not in ("scaling", "profile") and args.context_size:
        parser.error("--context-size applies to scaling and profile trials")
    if args.phase != "profile" and (args.agent_cap or args.threads):
        parser.error("--agent-cap and --threads apply to profile trials")
    if args.context_size == 8192 and not args.context_8192:
        parser.error("Select --context-8192 to enable an 8192-token trial")
    if args.phase == "profile":
        if args.dataset == "v4" or not args.model or args.level not in (None, "medium") or not args.case:
            parser.error("Profile screening requires a refined dataset, one model at medium and explicit cases")
        args.stop_on_resource = True
    tier = args.tier or ("smoke" if args.phase == "smoke" else "standard")
    args.tier = tier
    args.repetitions = args.repetitions or (1 if args.dataset != "v4" else {"smoke": 1, "standard": 3, "extended": 5}[tier])
    try:
        if args.report:
            with (args.report / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                summary = generate_report(args.report)
            print(json.dumps({"directory": str(args.report), "recorded": summary["recorded"]}))
            return 0
        jobs = workload(args, load_cases(DATASETS[args.dataset]))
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
                if old.get("dataset", "v4") != args.dataset:
                    raise ValueError("Resume settings differ from manifest: dataset")
                for field in ("phase", "seed", "workload", "cases_sha256", "profiles", "models", "llama_cpp_version",
                              "source_sha256", "experiment"):
                    if old.get(field) != manifest.get(field):
                        raise ValueError(f"Resume settings differ from manifest: {field}")
                manifest = old
            else:
                (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            completed = {row["key"] for row in read_rows(out / "raw_results.jsonl", repair_tail=True)}
            completed.update(event["key"] for event in read_rows(out / JOURNAL_NAME, repair_tail=True, unique_keys=False)
                             if event["event"] == "case_started")
            try:
                run_jobs(args, manifest, jobs, out, completed)
            finally:
                summary = generate_report(out)
        print(json.dumps({"directory": str(out), "recorded": summary["recorded"], "planned": summary["planned"]}))
        if args.phase in ("smoke", "profile") and summary["overall"]["inference_calls"] == 0:
            return 2
        if args.stop_on_resource and summary["overall"]["guard"]["hits"]:
            return 2
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Benchmark error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

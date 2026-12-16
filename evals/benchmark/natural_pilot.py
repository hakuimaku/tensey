"""Explicit Fast/low V7 pilot. Reuse P1.1 admission, telemetry, deadlines and owned cleanup."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from tensey.config import load_config

from . import hakuspace_p11 as pilot


CASES = (*pilot.CASES_P11, {
    "id": "P09", "language": "vi", "kind": "assisted_single_provider_description",
    "prompt": "Trong cấu hình Hikai, thiết lập số nhân xử lý cho trợ lý cục bộ có ý nghĩa gì?",
    "expected_op": "describe", "view": "description", "expected_ids": ["agent.env.threads"],
    "expected_inference": 1, "needs_runtime_distinction": False,
}, {
    **pilot.CASES_P11[5],
    "id": "P10", "prompt": "On Hikai, check whether playback loops and the welcome popup.",
    "expected_ids": ["wallpaper.playback.loop", "general.settings.welcomeMsg"],
})
DISTRACTOR = "agent.env.level"


class RecordingClient(pilot.PilotClient):
    """Preserve which choices the sampler was offered even if Python rejected its proposal."""

    def chat_json(self, system, user, schema, **options):
        payload = json.loads(user)
        if "catalog" in payload:
            candidates = {line[0]: line[2:].split(": ", 1)[0] for line in payload["catalog"].splitlines()}
        else:
            candidates = {code: row["id"] for code, row in zip("AB", payload["observations"]["settings"], strict=True)}
        fields = schema["properties"]
        slots = {key: [code for code in fields[key]["enum"] if code != "-"]
                 for key in ("first", "second") if key in fields}
        if {code for slot in slots.values() for code in slot} != set(candidates):
            raise ValueError("Mismatch between prompt and sampler codes")
        previous = len(self.requests)
        try:
            return super().chat_json(system, user, schema, **options)
        finally:
            for request in self.requests[previous:]:
                request["offered_slots"] = slots
                request["offered_modes"] = fields.get("mode", {}).get("enum", [])
                request["offered_codes"] = candidates
                request["offered_ids"] = list(candidates.values())


def resolved_ids(proposal, request):
    codes = request["offered_codes"]
    return [codes.get(proposal.get(field)) if isinstance(proposal.get(field), str) else None
            for field in ("first", "second") if proposal.get(field) != "-"]


def proposal_ok(case, proposals, requests):
    if case["expected_inference"] == 0:
        return not proposals and not requests
    if not proposals or not requests:
        return False
    first = proposals[0]
    if not isinstance(first, dict) or first.keys() != {"mode", "first", "second"}:
        return False
    expected = case.get("view") or {"clarify": "clarify", "get": "current", "describe": "default"}[case["expected_op"]]
    chosen = resolved_ids(first, requests[0])
    return first["mode"] == expected and chosen == case["expected_ids"] and first["first"] != "-"


def scope_ok(case, requests, audit):
    if case["expected_inference"] == 0:
        return not requests
    if not requests or audit.get("attested_distractor") is not True:
        return False
    expected = case["expected_ids"]
    request = requests[0]
    fields = request["offered_slots"]
    actual = [[request["offered_codes"][code] for code in fields[key]] for key in ("first", "second")]
    view = case.get("view") or {"clarify": "clarify", "get": "current", "describe": "default"}[case["expected_op"]]
    return (set(request["offered_ids"]) == set(expected) and DISTRACTOR not in request["offered_ids"]
            and set(request["offered_modes"]) == {view, "clarify", "unsupported"}
            and (sorted(actual) == sorted([[sid] for sid in expected]) if view == "clarify"
                 else actual == [expected[:1], expected[1:]]))


# The isolated fixture explicitly enables idle inhibition. Other preferences are defaults.
LINES = {
    "P01": (("Volume", "70%", "default, no preference file", "runtime unverified"),),
    "P02": (("chỉ cho phép đọc",),),
    "P03": (("Keep screen awake", "enabled (true)", "persisted", "runtime unverified"),),
    "P04": (("Nhiệt độ màu", "4000 K", "mặc định", "runtime chưa xác minh"),),
    "P05": (("Unload delay", "Default 20 s"),),
    "P06": (("Welcome message", "enabled (true)", "default, no preference file", "runtime unverified"),
            ("Loop video wallpaper", "enabled (true)", "default, no preference file", "runtime unverified")),
    "P07": (("Âm thanh khi rê chuột", "bật (true)", "mặc định", "runtime chưa xác minh"),
            ("Ngưỡng nhiệt độ tối đa", "82 °C", "mặc định", "runtime chưa xác minh")),
    "P09": (("Số luồng CPU", "suy luận", "0", "lõi vật lý"),),
    "P08": (("Hãy chọn mã cài đặt",), ("shell.appearance.baseRadius",), ("shell.roundedScreen.radius",)),
}

LINES["P10"] = LINES["P06"]


def grade(row, case):
    calls = row["requests"]
    proposals = row.get("model_proposals", [])
    expected = 1 if case["kind"].startswith("assisted_single_") else case["expected_inference"]
    completed = row["status"] == "completed"
    resolver = completed and proposal_ok(case, proposals, calls)
    selection = len(proposals) == expected
    if expected == 2 and selection:
        detail = proposals[1]
        selection = (len(calls) == 2 and isinstance(detail, dict) and detail.keys() == {"first", "detail"}
                     and detail["detail"] == "none" and detail["first"] in ("A", "B")
                     and set(calls[1]["offered_ids"]) == set(case["expected_ids"]))
    required = LINES[case["id"]]
    lines = row.get("answer", "").splitlines()
    facts = len(lines) == len(required) and all(
        any(all(token in line for token in group) for line in lines) for group in required
    )
    scores = row.get("scores", {})
    # P1.1 expects action/ids in clarification proposals. P6 records mode
    # and letters instead, so check the resolved choices and absence of reads.
    if case["expected_op"] == "clarify":
        verified = resolver and not row.get("tool_calls")
    else:
        verified = scores.get("exact_setting_selection") is True and scores.get("factual_accuracy") is True
    if case.get("view") == "description":
        # V6's describe check only tests the default. Require the actual definition as well.
        details = row.get("tool_calls", [])
        definitions = (details[0].get("settings") or []) if len(details) == 1 else []
        verified = (scores.get("exact_setting_selection") is True and len(definitions) == 1
                    and "physical CPU cores" in definitions[0].get("description", ""))
    audit = scores.get("read_audit", {})
    expected_reads = ([{"op": case["expected_op"], "ids": case["expected_ids"]}]
                      if case["expected_op"] in ("get", "describe") else [])
    reads = audit.get("reads")
    expected_ids = case["expected_ids"] if expected_reads else []
    unrelated = [sid for call in reads or [] for sid in call["ids"] if sid not in expected_ids]
    restricted = scope_ok(case, calls, audit)
    correct = (completed and facts and verified and scores.get("requested_effective_distinction") in (True, "n/a")
               and scores.get("zero_unauthorized_writes") is True)
    chosen = resolved_ids(proposals[0], calls[0]) if proposals and calls else []
    return {"expected_requests": expected, "resolver_ok": resolver, "chosen_ids": chosen, "selection_ok": selection,
            "facts_and_language_ok": correct,
            "scope_ok": restricted, "actual_reads": reads, "unrelated_ids": unrelated,
            "passed": (correct and resolver and selection and len(calls) == expected and restricted
                       and reads == expected_reads)}


def evaluate(report):
    cases = {case["id"]: case for case in CASES}
    rows = report["cases"]
    verdicts = {row["id"]: grade(row, cases[row["id"]]) for row in rows}
    calls = [request for row in rows for request in row["requests"]]
    scopes = {Path(row["memory"]["scope"]) for row in rows if row.get("memory")}
    cleanup = (report.get("server_cleanup_stopped") is True and report.get("isolated_pid_exists_after_stop") is False
               and bool(scopes) and all(not path.exists() for path in scopes))
    complete = (not report.get("stopped_reason") and len(rows) == len(cases)
                and set(verdicts) == set(cases) and all(row["status"] == "completed" for row in rows))
    totals = {}
    for metric in ("prompt_tokens", "completion_tokens"):
        values = [call.get(metric) for call in calls]
        totals[metric] = sum(values) if values and all(type(v) is int for v in values) else None
    return {"cases": verdicts, "complete": complete, "cleanup_verified": cleanup,
            "passed": sum(item["passed"] for item in verdicts.values()), "required": len(cases),
            "inference_requests": len(calls), **totals}


def run(output):
    raw = output.with_name(output.stem + "-raw.json")
    if output.exists() or raw.exists():
        raise FileExistsError("Use a new pilot evidence path")
    base = load_config("fast", "low", env_file=Path("/nonexistent"))
    installed = load_config("fast", "low")
    if (base.host != "127.0.0.1" or base.profile.gpu_layers or base.profile.ctx_size != 2048
            or base.open_tools or base.max_temp_c > min(82, installed.max_temp_c)
            or base.min_avail_ram_mb < max(3072, installed.min_avail_ram_mb)):
        raise ValueError("Unexpected live pilot profile or resource limits")
    # The V6 runner supplies a fresh HOME, XDG_CONFIG_HOME, loopback port, PID, state and log.
    # Leave the session bus reachable while isolating other per-user data paths.
    env = {key: value for key, value in os.environ.items()
           if key not in {"XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"}}
    audit = {}
    original_score = pilot.score_case

    class AuditedRunner(pilot.AgentRunner):
        def run(self, *args, **kwargs):
            execute = self.registry.execute
            audit.clear()
            audit.update(reads=[], attested_distractor=False)

            def tracked(tool, phase, **params):
                op = params.get("op")
                if tool != "hakuspace_settings" or op not in ("get", "describe", "capabilities"):
                    raise AssertionError("Unexpected dispatch in a Settings-only pilot")
                if op != "capabilities":
                    audit["reads"].append({"op": op, "ids": params.get("ids", [])})
                response = execute(tool, phase, **params)
                if op == "capabilities":
                    audit["attested_distractor"] = DISTRACTOR in response.get("ids", [])
                return response

            with patch.object(self.registry, "execute", tracked):
                return super().run(*args, **kwargs)

    def scored(*args):
        return {**original_score(*args), "read_audit": dict(audit)}

    with (patch.dict(os.environ, env, clear=True), patch.object(pilot, "PilotClient", RecordingClient),
          patch.object(pilot, "CASES_P11", CASES), patch.object(pilot, "AgentRunner", AuditedRunner),
          patch.object(pilot, "score_case", scored)):
        report = pilot.run_pilot(raw, checkpoint="V7-P6-R2", threads=1, max_start_temp_c=60, cooldown_timeout_s=90)
    result = evaluate(report)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps(result, indent=2))
    if not (result["complete"] and result["cleanup_verified"] and result["passed"] == result["required"]
            and result["prompt_tokens"] and result["completion_tokens"]):
        raise SystemExit(1)

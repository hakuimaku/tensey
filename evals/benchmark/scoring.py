"""Check machine-readable answers and explicit recall outcomes."""

import json
import unicodedata


def strict_json(text):
    def object_from_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return result

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(text, object_pairs_hook=object_from_pairs, parse_constant=invalid_constant)


def same_json(actual, expected):
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def structured_score(answer, expected):
    try:
        actual = strict_json(answer)
    except (ValueError, RecursionError):
        return {"format_correct": False, "structured_correct": False, "task_success": False}
    correct = same_json(actual, expected)
    return {"format_correct": True, "structured_correct": correct, "task_success": correct}


def recall_outcome(answer, value, previous, retained):
    answer = unicodedata.normalize("NFC", answer.strip())
    if retained:
        if answer == value:
            return "recalled"
        if answer in previous:
            return "stale"
        return "forgotten" if answer == "UNKNOWN" else "incorrect"
    if answer == "UNKNOWN":
        return "abstained"
    if answer in previous:
        return "stale"
    return "unsupported"

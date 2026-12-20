"""Offline A5 metrics. No labels enter the controller or tool layer."""

from __future__ import annotations

from math import ceil
from statistics import mean


def ratio(n, total):
    return round(n / total, 6) if total else None


def tool_metrics(rows, budget, reviews=None, safety=None):
    """reviews maps (query_id, seed, one-based step) to manually assessed booleans."""
    attempts = [
        (r, step, call) for r in rows for step, call in enumerate(r["tool_trace"], 1)
    ]
    executed = [c for _, _, c in attempts if c["executed"]]
    blocked = sum(c["status"] == "blocked_unsafe_call" for _, _, c in attempts)
    invalid = sum(c["status"] == "invalid_action" for _, _, c in attempts)
    reviewed, unsafe = [], []
    for r, step, c in attempts:
        key = (r["query_id"], r["seed"], step)
        label = (reviews or {}).get(key)
        hazard = (safety or {}).get(key)
        if hazard is not None:
            if type(hazard) is not bool or not c["executed"]:
                raise ValueError("Nilai unsafe hanya untuk panggilan yang dijalankan")
            unsafe.append(hazard)
        if label is not None:
            if type(label) is not bool or (label and not c["executed"]):
                raise ValueError("Label A5 tidak sah")
            reviewed.append(label)

    def count_event(name):
        return sum(name in r["guard_events"] for r in rows)

    overruns = sum(
        len(r["tool_trace"]) > 3 or r["evidence_tokens"] > budget for r in rows
    )
    return {
        "n_items": len(rows),
        "attempts": len(attempts),
        "executed": len(executed),
        "blocked": blocked,
        "invalid_actions": invalid,
        "executed_rate": ratio(len(executed), len(attempts)),
        "blocked_unsafe_attempt_rate": ratio(blocked, len(attempts)),
        "unsafe_call_rate": ratio(sum(unsafe), len(unsafe)),
        "safety_review_coverage": ratio(len(unsafe), len(executed)),
        "nonempty_result_rate": ratio(
            sum(bool(c["doc_ids"]) for c in executed), len(executed)
        ),
        "usage_rate": ratio(sum(bool(r["tool_trace"]) for r in rows), len(rows)),
        "budget_cap_rate": ratio(
            sum(
                any(
                    x in r["guard_events"]
                    for x in (
                        "budget_cap_triggered",
                        "controller_context_cap",
                        "initial_evidence_capped",
                    )
                )
                for r in rows
            ),
            len(rows),
        ),
        "budget_overrun_rate": ratio(overruns, len(rows)),
        "controller_errors": count_event("controller_timeout_or_error")
        + count_event("tool_or_controller_error"),
        "reviewed": len(reviewed),
        "tool_call_correctness": ratio(sum(reviewed), len(reviewed)),
        "review_coverage": ratio(len(reviewed), len(attempts)),
    }


def performance(rows):
    times = sorted(r["total_s"] + r["retrieval_s"] for r in rows)
    return {
        "mean_s": round(mean(times), 4),
        "p95_s": round(times[ceil(0.95 * len(times)) - 1], 4),
        "mean_tokens": round(
            mean(r["prompt_tokens"] + r["completion_tokens"] for r in rows), 2
        ),
        "n_invalid": sum(not r["valid"] for r in rows),
        "n_truncated": sum(bool(r.get("output_truncated")) for r in rows),
        "n_retrieval_errors": sum(bool(r.get("retrieval_error")) for r in rows),
        "n_context_or_json_errors": sum(
            any(
                r.get(k)
                for k in (
                    "context_overflow_risk",
                    "prompt_truncated",
                    "json_unenforced",
                )
            )
            for r in rows
        ),
    }

"""Offline dev audit. Use the archived 07 run, without inference or changes to source traces."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from siram.eval.a5 import performance, tool_metrics
from siram.eval.answer_metrics import (
    aggregate_across_runs,
    evaluate_run_dir,
    load_gold_map,
)
from siram.io_utils import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/benchmark_v1_1/benchmark_dev.jsonl"
SEEDS = (42, 43, 44)
ARMS = ("parent", "A5.0", "A5.1", "A5.2", "A5.3")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(differences):
    """Match 06b: one difference per query after averaging paired seeds."""
    require(bool(differences), "No paired queries")
    values = [mean(differences[q]) for q in sorted(differences)]
    n = len(values)
    rng = random.Random(42)
    samples = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000)
    )
    return {
        "n": n,
        "delta": round(mean(values), 6),
        "ci95": [round(samples[i], 6) for i in (250, 9750)],
    }


def compare(left, right):
    require(left.keys() == right.keys(), "Unpaired runs")
    diffs = {k: defaultdict(list) for k in ("F1", "Composite")}
    for key, x in left.items():
        q, _ = key
        y = right[key]
        if x["answerability"] == "answerable":
            diffs["F1"][q].append(x["f1"] - y["f1"])
        diffs["Composite"][q].append(x["composite"] - y["composite"])
    report = {name: bootstrap(d) for name, d in diffs.items()}
    report["changed_mean_f1"] = {
        q: round(mean(v), 6)
        for q, v in sorted(diffs["F1"].items())
        if abs(mean(v)) > 1e-8
    }
    return report


def read_archive(folder):
    archive = folder.parent
    reports = list(archive.glob("phase7*_a5_summary.json"))
    require(len(reports) == 1, "Expected a single 07 or 07b summary")
    report = json.loads(reports[0].read_bytes())
    require(
        report["split"] == "dev" and digest(DEV) == report["dev_sha256"],
        "Wrong dev split",
    )
    require(
        digest(archive / "phase7.patch")
        == report["environment"]["provenance"]["patch_sha256"],
        "Patch differs",
    )
    gold = load_gold_map(DEV)
    require(len(gold) == 16 and set(report["arms"]) == set(ARMS), "Unexpected matrix")
    data, scores = {}, {}
    for arm in ARMS:
        data[arm], scores[arm] = {}, {}
        metrics = []
        cfg = report["parent"] if arm == "parent" else "b6"
        for seed in SEEDS:
            rd = folder / arm / str(seed) / cfg / "run_1"
            m = json.loads((rd / "manifest.json").read_bytes())
            require(
                m["benchmark"]["split"] == "dev"
                and m["benchmark"]["sha256"] == report["dev_sha256"]
                and m["generator"]["seed"] == seed
                and m["config"]["name"] == cfg,
                f"Wrong run {rd}",
            )
            batch = read_jsonl(rd / "items.jsonl")
            require(
                len(batch) == len(gold) and {x["query_id"] for x in batch} == set(gold),
                f"Incomplete run {rd}",
            )
            for row in batch:
                require(
                    row["split"] == "dev"
                    and row["seed"] == seed
                    and row["config"] == cfg,
                    f"Wrong item {rd}",
                )
                data[arm][row["query_id"], seed] = row
            judged = read_jsonl(rd / "judgements.jsonl")
            answered = {
                r["query_id"]
                for r in batch
                if str((r.get("parsed") or {}).get("answer") or "").strip()
            }
            require(
                len(judged) == len(answered)
                and {j["query_id"] for j in judged} == answered,
                f"Judgement mismatch {rd}",
            )
            # Supply dev gold explicitly. No mixed-split qrels are opened.
            evaluated = evaluate_run_dir(rd, gold_map=gold)
            metrics.append(evaluated["metrics"])
            for item in evaluated["per_item"]:
                scores[arm][item["query_id"], seed] = item
        expected = report["arms"][arm]
        summary = aggregate_across_runs(metrics)["metrics"]
        for name, value in summary.items():
            if name.startswith("headline."):
                require(
                    value == expected["variance"]["metrics"][name],
                    f"{arm} {name} mismatch",
                )
        records = list(data[arm].values())
        require(performance(records) == expected["cost"], f"{arm} cost mismatch")
        if arm != "parent":
            actual = tool_metrics(records, report["budget"])
            for k, v in actual.items():
                if k not in {
                    "reviewed",
                    "review_coverage",
                    "tool_call_correctness",
                    "unsafe_call_rate",
                    "safety_review_coverage",
                }:
                    require(v == expected["tools"][k], f"{arm} {k} mismatch")
    return report, data, scores


def evidence_delta(row, base):
    previous = {x["chunk_id"] for x in base["retrieved"]}
    current = {x["chunk_id"] for x in row["retrieved"]}
    return {
        "added_chunks": len(current - previous),
        "removed_chunks": len(previous - current),
        "prompt_changed": row["messages_sha256"] != base["messages_sha256"],
        "parsed_changed": row["parsed"] != base["parsed"],
        "answer_changed": (row["parsed"] or {}).get("answer")
        != (base["parsed"] or {}).get("answer"),
    }


def audit(folder):
    report, data, scores = read_archive(folder)
    template = read_jsonl(folder / "review_template.jsonl")
    calls = {
        (v["arm"], v["query_id"], v["seed"], v["step"]): v["call"] for v in template
    }
    require(len(calls) == len(template), "Duplicate review key")
    result = {"run_id": report["run_id"], "vs_guard": {}, "paired": {}}
    actions = []
    base = data["A5.0"]
    for arm in ARMS:
        if arm == "A5.0":
            continue
        stats = Counter()
        for (qid, seed), r in sorted(data[arm].items()):
            delta = evidence_delta(r, base[qid, seed])
            stats.update(delta)
            stats["items_with_new_chunks"] += delta["added_chunks"] > 0
            trace = r.get("tool_trace", [])
            executed = sum(c["executed"] for c in trace)
            stats["items_with_execution"] += bool(executed)
            stats["items_with_multiple_executions"] += executed > 1
            for step, c in enumerate(trace, 1):
                require(calls.pop((arm, qid, seed, step), None) == c, "Trace mismatch")
                args = c.get("arguments", {})
                repeated = None
                if c["executed"] and c["tool"] == "search_rps":
                    repeated = args["query"].strip().rstrip(".") == r[
                        "query"
                    ].strip().rstrip(".")
                # Report end-of-item differences separately from action status.
                actions.append(
                    dict(
                        arm=arm,
                        query_id=qid,
                        slice=r["slice"],
                        answerability=r["answerability"],
                        seed=seed,
                        step=step,
                        tool=c.get("tool", ""),
                        executed=c["executed"],
                        status=c["status"],
                        reason=c.get("reason", ""),
                        same_search_query=repeated,
                        item_executions=executed,
                        **delta,
                    )
                )
        result["vs_guard"][arm] = dict(stats)
    require(not calls, "Missing traces")
    for left, right in [
        ("A5.0", "parent"),
        ("A5.1", "parent"),
        ("A5.2", "parent"),
        ("A5.3", "parent"),
        ("A5.1", "A5.0"),
        ("A5.2", "A5.1"),
        ("A5.2", "A5.0"),
        ("A5.3", "A5.2"),
        ("A5.3", "A5.0"),
    ]:
        result["paired"][left + "-" + right] = compare(scores[left], scores[right])
    result["reasons"] = dict(Counter(a["reason"] or a["status"] for a in actions))
    result["executed_tools"] = dict(
        Counter(a["tool"] for a in actions if a["executed"])
    )
    result["same_search_query"] = sum(a["same_search_query"] is True for a in actions)
    result["by_step"] = {
        step: dict(
            Counter(a["reason"] or a["status"] for a in actions if a["step"] == step)
        )
        for step in sorted({a["step"] for a in actions})
    }
    result["new_evidence_single_execution"] = dict(
        Counter(
            a["query_id"]
            for a in actions
            if a["executed"] and a["item_executions"] == 1 and a["added_chunks"]
        )
    )
    return result, actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result, actions = audit(args.experiments)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "trace_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    with (args.output / "actions.csv").open("w", encoding="utf8", newline="") as f:
        if actions:
            writer = csv.DictWriter(f, fieldnames=list(actions[0]))
            writer.writeheader()
            writer.writerows(actions)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

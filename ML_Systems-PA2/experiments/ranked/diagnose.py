"""Compare native request outcomes for two ranked experiment arms on explicit seeds."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from score_rubric import _p95


MODELS = {"small": "8b", "medium": "70b", "large": "400b"}
TRAFFIC = {"steady": "sustained", "shift": "shift"}
OUTCOMES = ("passed", "ttft_only", "itl_only", "both")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_native(directory, model, traffic, seed):
    runs = sorted(directory.glob("native-*"))
    require(len(runs) == 1, f"Expected one native run in {directory}, found {len(runs)}")
    run = runs[0]
    summary = json.loads((run / "summary.json").read_bytes())
    require(summary.get("complete") is True and len(summary["cases"]) == 1,
            f"Missing complete single-case summary in {run}")
    row = summary["cases"][0]
    require(row["status"] == "complete" and row["timing_cache_used"] is False,
            f"Expected complete native measurement in {run}")
    folders = sorted(run.glob("01-*"))
    require(len(folders) == 1, f"Expected one case directory in {run}")
    folder = folders[0]
    input_bytes = (folder / "input.json").read_bytes()
    digest = sha256(input_bytes).hexdigest()
    require(digest == row["input_sha256"], f"Input checksum mismatch in {folder}")
    workload = json.loads(input_bytes)
    record = json.loads((folder / "record.json").read_bytes())
    manifest = json.loads((run / "run.json").read_bytes())
    policy_digest = sha256((run / "student.py").read_bytes()).hexdigest()
    require(manifest["policy_sha256"] == policy_digest, f"Policy checksum mismatch in {run}")
    require(record["status"] == "complete" and record["metrics"]["complete"] is True,
            f"Incomplete record in {folder}")
    for metadata in (record["case"], workload):
        require((metadata["model_size"], metadata["family"], str(metadata["seed"])) ==
                (MODELS[model], TRAFFIC[traffic], str(seed)),
                f"Model, traffic or seed mismatch in {folder}")
    require(record["case"]["id"] == workload["id"] == row["case"],
            f"Case ID mismatch in {folder}")

    inputs = {q["id"]: q for q in workload["requests"]}
    results = {}
    classes = {}
    by_class = {}
    final_ns = 0
    require(len(inputs) == len(workload["requests"]) == record["metrics"]["request_count"],
            f"Input request count mismatch in {folder}")
    for q in record["requests"]:
        request_id = q["id"]
        require(request_id not in results and request_id in inputs,
                f"Duplicate or unexpected request {request_id} in {folder}")
        require(all(q.get(k) == v for k, v in inputs[request_id].items()),
                f"Request input differs for {request_id} in {folder}")
        stamps = q["token_times_ns"]
        require(q["complete"] is True and len(stamps) == q["output_tokens"] > 0 and
                stamps[0] > q["arrival_ns"] and all(b > a for a, b in zip(stamps, stamps[1:])),
                f"Incomplete token evidence for {request_id} in {folder}")
        late_first = stamps[0] - q["arrival_ns"] > q["ttft_goal_ns"]
        late_gap = _p95([b - a for a, b in zip(stamps, stamps[1:])]) > q["itl_goal_ns"]
        outcome = (("passed", "itl_only"), ("ttft_only", "both"))[late_first][late_gap]
        require(q["slo_met"] == (outcome == "passed"), f"SLO mismatch for {request_id} in {folder}")
        results[request_id] = outcome
        classes[request_id] = q["class"]
        by_class.setdefault(q["class"], Counter())[outcome] += 1
        final_ns = max(final_ns, stamps[-1])
    require(results.keys() == inputs.keys(), f"Missing requests in {folder}")
    totals = {k: (v.total(), v["passed"]) for k, v in by_class.items()}
    official = {k: (v["count"], v["passed"]) for k, v in row["per_class"].items()}
    require(totals == official, f"Request outcomes disagree with the official score in {folder}")
    drain_s = (final_ns - max(q["arrival_ns"] for q in inputs.values())) / 1e9
    require(abs(row["drain_s"] - drain_s) < 1e-9, f"Drain mismatch in {folder}")
    return digest, row["native_binary_sha256"], policy_digest, drain_s, results, classes


def compare(root, baseline, candidate, models, traffic, seeds):
    totals = {}
    cases = []
    policies = {}
    for model in models:
        for condition in traffic:
            label = model + ("-shift" if condition == "shift" else "")
            groups = {}
            for seed in seeds:
                pair = []
                for arm in (baseline, candidate):
                    evidence = load_native(root / arm / f"{label}-{seed}", model, condition, seed)
                    require(policies.setdefault(arm, evidence[2]) == evidence[2],
                            f"Policy changed within arm {arm}")
                    pair.append(evidence)
                lhs, rhs = pair
                require(lhs[:2] == rhs[:2], f"Different workload or simulator for {label}, seed {seed}")
                require(lhs[5] == rhs[5], f"Unaligned request classes for {label}, seed {seed}")
                recovered, regressed = [], []
                for request_id, category in lhs[5].items():
                    before, after = lhs[4][request_id], rhs[4][request_id]
                    counts = groups.setdefault(category, {
                        "baseline": dict.fromkeys(OUTCOMES, 0), "candidate": dict.fromkeys(OUTCOMES, 0),
                        "recovered": 0, "regressed": 0})
                    counts["baseline"][before] += 1
                    counts["candidate"][after] += 1
                    change = {"request": request_id, "class": category}
                    if before != "passed" and after == "passed":
                        recovered.append(dict(change, previous_failure=before))
                        counts["recovered"] += 1
                    elif before == "passed" and after != "passed":
                        regressed.append(dict(change, new_failure=after))
                        counts["regressed"] += 1
                cases.append({"model": model, "traffic": condition, "seed": seed,
                              "input_sha256": lhs[0], "drain_s": {"baseline": lhs[3], "candidate": rhs[3]},
                              "recovered": recovered, "regressed": regressed})
            totals.setdefault(model, {})[condition] = groups
    return {"baseline": baseline, "candidate": candidate, "policy_sha256": policies,
            "totals": totals, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--baseline", default="base")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--traffic", nargs="+", choices=TRAFFIC, default=list(TRAFFIC))
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()
    for values in (args.seeds, args.models, args.traffic):
        if len(set(values)) != len(values):
            parser.error("Duplicate seeds, models or traffic values")
    try:
        result = compare(args.measurements, args.baseline, args.candidate, args.models, args.traffic, args.seeds)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Incomplete or inconsistent evidence: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

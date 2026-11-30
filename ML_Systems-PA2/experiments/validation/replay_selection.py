"""Replay measured public decisions to audit combined policy equivalence.

Uses the official isolated worker and public observation filter. Recorded
private simulator fields never reach the student callback. This is behavioral
verification on saved native runs, not a new performance measurement.

Example: python3 experiments/validation/replay_selection.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tp_bridge import PlannerClient, check_source, load_case, summary


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout(plan):
    return [(instance.id, instance.tp, tuple(instance.gpus)) for instance in plan.instances]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=ROOT / "student.py")
    parser.add_argument("--selection", type=Path, default=ROOT / "experiments/selection.json")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/validation/final_review.json")
    parser.add_argument("--holdout-run", action="append", default=[], metavar="MODEL=DIRECTORY",
                        help="Add all recorded cases in a selected small/medium/large holdout run.")
    args = parser.parse_args(argv)
    policy = args.policy.resolve()
    selection = json.loads(args.selection.read_text())
    source_sha = sha(policy)
    if source_sha != selection["submission_sha256"]:
        raise ValueError("Submission hash does not match selection.json")
    check_source(policy.read_text(encoding="utf-8-sig"))
    for key in ("small", "medium", "large"):
        if sha(ROOT / selection[key]["source"]) != selection[key]["sha256"]:
            raise ValueError(f"Selected component {key} changed since selection")

    tracked_changes = subprocess.check_output(
        ["git", "diff", "--name-only", "--", str(ROOT)], text=True, cwd=ROOT).splitlines()
    unexpected_changes = [path for path in tracked_changes if path != "ML_Systems-PA2/student.py"]
    if unexpected_changes:
        raise ValueError(f"Provided tracked files changed: {unexpected_changes}")

    records = []
    order = ("small", "large", "medium", "small-shift", "large-shift", "medium-shift")
    for name in order:
        model = name.split("-")[0]
        component = selection[model]
        matching = []
        for result_path in (ROOT / "results").glob(f"run-*/{name}/summary.json"):
            result = json.loads(result_path.read_text())
            if (result.get("status") == "complete"
                    and result.get("policy_sha256") == component["sha256"]):
                matching.append(result_path)
        if not matching:
            raise ValueError(f"No complete public native record for selected {name} component")
        records.append((name, model, sorted(matching)[-1].with_name("record.json"), "public"))

    model_keys = {"small": "8b", "medium": "70b", "large": "400b"}
    for value in args.holdout_run:
        model, folder = value.split("=", 1)
        if model not in model_keys:
            parser.error(f"Unknown holdout model {model!r}")
        run_dir = Path(folder).resolve()
        if sha(run_dir / "student.py") != selection[model]["sha256"]:
            raise ValueError(f"Holdout policy does not match selected {model} component")
        before = len(records)
        for record_path in sorted(run_dir.glob("*/record.json")):
            case = load_case(record_path.with_name("input.json"))
            if case["model_size"] != model_keys[model]:
                continue
            status = json.loads(record_path.with_name("summary.json").read_text())["status"]
            if status != "complete":
                raise ValueError(f"Holdout record is incomplete: {record_path}")
            records.append((case["id"], model, record_path, "independent-holdout"))
        if len(records) == before:
            raise ValueError(f"No complete {model} record found in {run_dir}")
    if len({row[0] for row in records}) != len(records):
        raise ValueError("Duplicate cases supplied for replay")

    reviewed = []
    # Reuse the combined worker deliberately: verify model switches reset its
    # dispatch and that its deterministic bounded cache does not change choices.
    with PlannerClient(policy) as combined:
        for name, model, record_path, dataset in records:
            component = selection[model]
            record = json.loads(record_path.read_text())
            case = load_case(record_path.with_name("input.json"))
            observed = summary(case)
            combined_plan = combined.build_plan(observed)
            recorded_layout = [(row["id"], row["tp"], tuple(row["gpus"]))
                               for row in record["deployment"]["instances"]]
            if layout(combined_plan) != recorded_layout:
                raise AssertionError(f"Combined layout differs from measured layout for {name}")
            with PlannerClient(ROOT / component["source"]) as original:
                if layout(original.build_plan(observed)) != layout(combined_plan):
                    raise AssertionError(f"Component and combined layouts differ for {name}")
                for decision in record["routing_decisions"]:
                    snapshot = decision["snapshot"]
                    expected = decision["replica_id"]
                    original_choice = original.route_request(snapshot)
                    combined_choice = combined.route_request(snapshot)
                    if original_choice != expected or combined_choice != expected:
                        raise AssertionError(
                            f"{name}/{decision['request_id']}: measured {expected}, "
                            f"component {original_choice}, combined {combined_choice}")
            reviewed.append({"case": name, "dataset": dataset, "decisions": len(record["routing_decisions"]),
                             "record": str(record_path.relative_to(ROOT)),
                             "record_sha256": sha(record_path),
                             "component_sha256": component["sha256"], "matched": True})
    if sha(policy) != source_sha:
        raise ValueError("Submission changed while it was reviewed")
    report = {
        "passed": True, "submission_sha256": source_sha,
        "official_source_check": "passed",
        "provided_tracked_files_unchanged": True,
        "tracked_file_baseline": "Git index (repository has no HEAD commit).",
        "combined_worker_reused_across_models": True,
        "cases": reviewed,
        "routing_decisions": sum(row["decisions"] for row in reviewed),
        "scope": "Exact layout and routing replay from selected components' complete native records; no new timing measurement.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

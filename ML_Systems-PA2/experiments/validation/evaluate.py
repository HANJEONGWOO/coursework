"""Evaluate supplied or generated cases through the unmodified native PA2 path.

Examples, from ML_Systems-PA2:
  python3 experiments/validation/evaluate.py --policy student.py --cases experiments/validation/cases/*-s202.json --check
  python3 experiments/validation/evaluate.py --policy student.py --cases experiments/validation/cases/*-s202.json

Every run preserves the policy, case, native record and official summary.
No estimated timings, timing cache, or alternative scorer are introduced.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from _runtime import find_installation
from score_rubric import aggregate, case_from_summary
from tp_bridge import (check_submission, failed_check, issue_for, load_case,
                       run_submission, summarize_record)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--cases", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/validation/results")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    policy = args.policy.resolve()
    source = policy.read_bytes()
    cases = [(path.resolve(), load_case(path.resolve())) for path in args.cases]
    identities = [(c["model_size"], c["family"], str(c["seed"])) for _, c in cases]
    if len(identities) != len(set(identities)):
        parser.error("Cases must have unique model, traffic and seed combinations.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = args.output.resolve() / f"{'check' if args.check else 'native'}-{stamp}-{uuid4().hex[:6]}"
    run_dir.mkdir(parents=True)
    snapshot = run_dir / "student.py"
    snapshot.write_bytes(source)
    scratch = run_dir / "scratch"
    scratch.mkdir()
    tempfile.tempdir = str(scratch)
    write_json(run_dir / "run.json", {
        "policy_source": str(policy), "policy_sha256": hashlib.sha256(source).hexdigest(),
        "case_files": [str(path) for path, _ in cases], "check_only": args.check,
        "execution": "tp_bridge.run_submission then tp_bridge.summarize_record; native ASTRA only",
    })
    runtime, results, scores = None, [], []
    for index, (path, case) in enumerate(cases, 1):
        folder = run_dir / f"{index:02d}-{path.stem}"
        folder.mkdir()
        (folder / "input.json").write_bytes(path.read_bytes())
        print(f"[{index}/{len(cases)}] {case['id']}", flush=True)
        result = {"case": case["id"], "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        try:
            checked = check_submission(case, snapshot)
            write_json(folder / "check.json", checked)
            issue = failed_check(checked)
            if issue:
                result.update(status="failed_check", issue=issue)
            elif args.check:
                result.update(status="valid", note="Native-free plan and basic route validation only.")
            else:
                if runtime is None:
                    runtime = find_installation()
                record = run_submission(case, snapshot, runtime, folder / "native", capture_graphs=False)
                summary = summarize_record(record)
                write_json(folder / "record.json", record)
                write_json(folder / "official_summary.json", summary)
                learning = summary["learning_score"]
                scores.append(case_from_summary(learning, model=case["model_size"],
                    traffic=case["family"], seed=str(case["seed"])))
                result.update(status="complete", score=learning["automated_score_100"],
                              drain_s=learning["actual_drain_ns"] / 1e9,
                              per_class=learning["per_class"], wall_time_s=record["wall_time_s"],
                              native_binary_sha256=summary["native_binary_sha256"],
                              timing_cache_used=summary["timing_cache_used"])
        except Exception as error:
            result.update(status="error", issue=issue_for(error))
        results.append(result)
        write_json(folder / "summary.json", result)
        write_json(run_dir / "summary.json", {"cases": results})
        print(json.dumps(result, ensure_ascii=False), flush=True)
    complete = all(row["status"] in {"valid", "complete"} for row in results)
    report = {"cases": results, "complete": complete}
    if complete and not args.check:
        seeds = sorted({key[2] for key in identities})
        expected = {(model, traffic, seed) for model in ("8b", "70b", "400b")
                    for traffic in ("sustained", "shift") for seed in seeds}
        if set(identities) == expected:
            report["overall"] = aggregate(scores, expected_seeds=seeds,
                expected_models=("8b", "70b", "400b"), expected_traffic=("sustained", "shift"))
        else:
            report["overall_note"] = "Partial condition set; no overall performance score reported."
    write_json(run_dir / "summary.json", report)
    print(f"Saved {run_dir}", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())

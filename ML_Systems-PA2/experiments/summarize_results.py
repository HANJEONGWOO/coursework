"""Collect measured evidence and aggregate independent component validation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from score_rubric import aggregate, case_from_summary


def read(path):
    return json.loads(path.read_text())


def public_suite(folder):
    report = read(folder / "summary.json")
    if not all(case["status"] == "complete" for case in report["cases"]):
        raise ValueError("Public suite must be complete")
    return {"run": str(folder.relative_to(ROOT)),
            "policy_sha256": read(folder / "run.json")["policy_sha256"],
            "overall": report["overall_score"],
            "cases": {case["case"]: {
                "score": case["learning_score"]["automated_score_100"],
                "drain_s": case["learning_score"]["actual_drain_ns"] / 1e9,
                "passed": {name: [row["passed"], row["count"]]
                           for name, row in case["learning_score"]["per_class"].items()},
                "timing_cache_used": case["timing_cache_used"],
            } for case in report["cases"]}}


def independent_scores(folder, models, seed):
    scores, evidence = [], []
    for path in sorted(folder.glob("*/official_summary.json")):
        case = read(path.parent / "input.json")
        if case["model_size"] not in models or str(case["seed"]) != seed:
            continue
        measured = read(path)
        if measured["status"] != "complete" or measured["timing_cache_used"]:
            raise ValueError("Require complete native measurements without a timing cache")
        learning = measured["learning_score"]
        scores.append(case_from_summary(learning, model=case["model_size"],
            traffic=case["family"], seed=seed))
        evidence.append({"model": case["model_size"], "traffic": case["family"],
                         "score": learning["automated_score_100"],
                         "summary": str(path.relative_to(ROOT)),
                         "policy_sha256": read(folder / "run.json")["policy_sha256"]})
    return scores, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--holdout-baseline", type=Path, required=True)
    parser.add_argument("--holdout-small", type=Path, required=True)
    parser.add_argument("--holdout-large", type=Path, required=True)
    args = parser.parse_args()
    baseline = public_suite(args.baseline.resolve())
    final = public_suite(args.final.resolve())
    current_sha = hashlib.sha256((ROOT / "student.py").read_bytes()).hexdigest()
    if final["policy_sha256"] != current_sha:
        raise ValueError("Final public suite did not use the current student.py")
    base_scores, base_evidence = independent_scores(
        args.holdout_baseline.resolve(), {"8b", "70b", "400b"}, "202")
    selected, selected_evidence = [], []
    for folder, models in ((args.holdout_small, {"8b"}),
                           (args.holdout_baseline, {"70b"}),
                           (args.holdout_large, {"400b"})):
        scores, evidence = independent_scores(folder.resolve(), models, "202")
        selected.extend(scores)
        selected_evidence.extend(evidence)
    options = dict(expected_seeds=["202"], expected_models=("8b", "70b", "400b"),
                   expected_traffic=("sustained", "shift"))
    result = {"public": {"baseline": baseline, "final": final,
                          "delta": final["overall"]["raw_score"] - baseline["overall"]["raw_score"]},
              "independent_seed202": {
                  "baseline": aggregate(base_scores, **options),
                  "selected_components": aggregate(selected, **options),
                  "baseline_evidence": base_evidence,
                  "selected_evidence": selected_evidence,
                  "scope": "Native measurements of frozen per-model policies, combined with the official aggregator. Integration equivalence is separately replay-checked; this is not a fresh native run of the integrated file.",
              },
              "submission_sha256": current_sha}
    output = ROOT / "experiments/comparison.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Public: {baseline['overall']['raw_score']:.8f} -> {final['overall']['raw_score']:.8f}")
    holdout = result["independent_seed202"]
    print(f"Independent: {holdout['baseline']['raw_score']:.8f} -> {holdout['selected_components']['raw_score']:.8f}")
    print(output)


if __name__ == "__main__":
    main()

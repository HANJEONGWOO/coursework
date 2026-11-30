"""Native-free, isolated-worker routing contract probes beyond run.py --check.

This checks return validity on empty, singleton, noncontiguous candidate sets,
mixed prefill/decode progress and queues larger than eight. It does not prove
performance or predict ASTRA time. Every resident uses only public API fields.

Example: python3 experiments/validation/probe_policy.py --policy student.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tp_bridge import PlannerClient, load_case, summary


def request(identity, prompt, maximum, generated=0):
    return {"id": identity, "prompt_tokens": prompt,
            "max_output_tokens": maximum, "generated_tokens": generated}


def probe(policy):
    distribution = json.loads((ROOT / "public/distribution.json").read_text())
    rows = []
    for model, case_name in (("8b", "small"), ("70b", "medium"), ("400b", "large")):
        case = load_case(ROOT / "public/cases" / f"{case_name}.json")
        shapes = [(p, m) for category in ("chat", "rag", "long")
                  for p in distribution["prompts"][category]
                  for m in distribution["caps"][category]]
        for mode in ("empty", "progress", "crowded"):
            # A fresh process per scenario also checks normal case isolation.
            with PlannerClient(policy) as client:
                plan = client.build_plan(summary(case))
                replica_ids = list(range(len(plan.instances)))
                candidate_sets = [replica_ids, [replica_ids[-1]], replica_ids[1::2] or replica_ids]
                for index, (prompt, maximum) in enumerate(shapes):
                    replicas = []
                    for replica_id, spec in enumerate(plan.instances):
                        residents = []
                        if mode == "progress":
                            residents = [request(f"resident-{replica_id}",
                                512 if replica_id % 2 else 8192, 128 if replica_id % 2 else 256,
                                31 if replica_id % 2 else 0)]
                        elif mode == "crowded":
                            residents = [request(f"resident-{replica_id}-{i}", 256, 64,
                                                 (0, 1, 8, 15, 31)[i % 5]) for i in range(9)]
                        replicas.append({"id": replica_id, "gpus": list(spec.gpus), "residents": residents})
                    for candidates in candidate_sets:
                        incoming = request(f"probe-{mode}-{index}-{len(rows)}", prompt, maximum)
                        payload = {"request": incoming,
                                   "state": {"now_ms": float(index * 100),
                                             "replicas": replicas, "candidate_ids": candidates}}
                        choice = client._call("route", [payload])
                        if type(choice) is not int or choice not in candidates:
                            raise AssertionError(f"{model}/{mode}: {choice!r} not in {candidates}")
                        rows.append({"model": model, "scenario": mode, "prompt": prompt,
                                     "max_output": maximum, "candidates": candidates, "chosen": choice})
    return {"passed": True, "routing_calls": len(rows),
            "scope": "Synthetic callback contract probes, not timing or physically simulated schedules.",
            "checks": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = probe(args.policy.resolve())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {result['routing_calls']} isolated-worker callback probes across three models.")
    print(result["scope"])


if __name__ == "__main__":
    main()

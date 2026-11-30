"""Generate reproducible synthetic holdouts from the published probability laws.

This is an independent generator, not the unpublished instructor generator.
Its seeds do not claim to reproduce the instructor's same-numbered seeds.
The policy never imports this module or reads the generated traces.

Example (run from ML_Systems-PA2):
  python3 experiments/validation/generate_holdouts.py --seeds 202 303
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GENERATOR_VERSION = "pa2-independent-distribution-holdout-v1"
MODEL_CASES = {"8b": "small", "70b": "medium", "400b": "large"}
CLASSES = ("chat", "rag", "long")


def rng(distribution, seed, family, stream):
    material = f"{distribution['version']}|{seed}|{family}|{stream}"
    return random.Random(int.from_bytes(hashlib.sha256(material.encode()).digest(), "big"))


def generate_case(distribution, seed, model, family):
    """Sample only published distributions; forecast contains prior means only."""
    streams = {name: rng(distribution, seed, family, name)
               for name in ("conditions", "classes", "shapes", "outputs", "arrivals")}
    epochs = distribution["scored_strata"][family]["epochs"]
    count_key = ("large_model_requests_per_epoch_inclusive" if model == "400b"
                 else "requests_per_epoch_inclusive")
    output_key = ("large_model_actual_output_inclusive_by_class" if model == "400b"
                  else "actual_output_inclusive_by_class")
    count_range = distribution[count_key]
    output_ranges = distribution[output_key]
    nominal_gap = distribution["nominal_arrival_gap_ns_by_model"][model]
    concentration = distribution["class_dirichlet_concentration"]
    conditions, arrivals = streams["conditions"], streams["arrivals"]
    requests, next_arrival = [], 0

    for gap_multiplier, means in epochs:
        count = conditions.randint(*count_range)
        latent = [conditions.gammavariate(concentration * p, 1.0) for p in means]
        probabilities = [weight / sum(latent) for weight in latent]
        gap = nominal_gap * gap_multiplier * conditions.uniform(*distribution["gap_error_uniform"])
        remaining = count
        while remaining:
            cohort = min(remaining, arrivals.choice(distribution["cohort_uniform"]))
            for _ in range(cohort):
                category = streams["classes"].choices(CLASSES, weights=probabilities, k=1)[0]
                prompt = streams["shapes"].choice(distribution["prompts"][category])
                maximum = streams["shapes"].choice(distribution["caps"][category])
                goal = distribution["slos_by_model"][model][category]
                requests.append({
                    "id": f"q{len(requests):04d}", "arrival_ns": next_arrival,
                    "prompt_tokens": prompt, "max_output_tokens": maximum,
                    "output_tokens": streams["outputs"].randint(*output_ranges[category]),
                    "ttft_goal_ns": goal["ttft_ns"], "itl_goal_ns": goal["p95_itl_ns"],
                    "class": category,
                })
            remaining -= cohort
            next_arrival += max(1, round(cohort * gap * arrivals.uniform(
                *distribution["cohort_gap_jitter_uniform"])))

    prior = {name: sum(epoch[1][index] for epoch in epochs) / len(epochs)
             for index, name in enumerate(CLASSES)}
    expected_count = sum(count_range) / 2
    length_mix = [
        {"prompt_tokens": prompt, "max_output_tokens": maximum,
         "fraction": prior[name] / (len(distribution["prompts"][name]) * len(distribution["caps"][name]))}
        for name in CLASSES for prompt in distribution["prompts"][name]
        for maximum in distribution["caps"][name]
    ]
    mean_gap = nominal_gap * sum(epoch[0] for epoch in epochs) / len(epochs)
    return {
        "schema": "pa2-fixed-cluster-v6-async-dispatch",
        "id": f"independent_holdout_{model}_{family}_s{seed}",
        "family": family, "model_size": model, "network": "standard",
        "seed": seed, "split": "independent-holdout", "tier": "learning-v3",
        "model": distribution["models"][model],
        "hardware": distribution["hardware_base"],
        "slo": distribution["slos_by_model"][model],
        "allowed_batches": [1, 2, 4, 8, 16],
        "forecast": {
            "expected_request_count": expected_count * len(epochs),
            "request_count_range": [value * len(epochs) for value in count_range],
            "class_probabilities": prior,
            "epochs": [
                {"expected_requests": expected_count, "expected_gap_ns": nominal_gap * gap_scale,
                 "class_probabilities": dict(zip(CLASSES, means))}
                for gap_scale, means in epochs
            ],
            "mean_arrival_gap_ns": mean_gap,
            "forecast_arrival_rate_requests_per_s": 1e9 / mean_gap,
            "length_mix": length_mix,
            "actual_output_ranges": output_ranges,
        },
        "requests": requests,
        "generation": {
            "generator": GENERATOR_VERSION, "distribution_version": distribution["version"],
            "scope": "Independent synthetic holdout, not an instructor grading trace.",
            "rng": "SHA256(version|seed|family|stream) as big-endian integer to Python Random; model excluded.",
            "arrivals": "Epoch-local cohorts clipped at epoch ends; next gap uses the preceding actual cohort size.",
        },
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[202, 303])
    parser.add_argument("--models", choices=tuple(MODEL_CASES), nargs="+", default=list(MODEL_CASES))
    parser.add_argument("--traffic", choices=("sustained", "shift"), nargs="+", default=["sustained", "shift"])
    parser.add_argument("--output", type=Path, default=HERE / "cases")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique seeds.")
    distribution_path = ROOT / "public/distribution.json"
    raw = distribution_path.read_bytes()
    distribution = json.loads(raw)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for model in args.models:
            for family in args.traffic:
                case = generate_case(distribution, seed, model, family)
                filename = f"{MODEL_CASES[model]}{'-shift' if family == 'shift' else ''}-s{seed}.json"
                path = output / filename
                write_json(path, case)
                rows.append({"file": filename, "id": case["id"], "model": model,
                             "traffic": family, "seed": seed, "request_count": len(case["requests"]),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    write_json(output / "manifest.json", {
        "generator": GENERATOR_VERSION,
        "distribution_sha256": hashlib.sha256(raw).hexdigest(),
        "scope": "Independent synthetic holdouts sampled from public laws; official hidden seeds are unavailable.",
        "cases": rows,
    })
    print(f"Generated {len(rows)} independent cases in {output}")


if __name__ == "__main__":
    main()

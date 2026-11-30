"""Reproducible public-case experiments; all measurements use native ASTRA."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LAYOUTS = {
    "tp1": [1] * 32,
    "tp2": [2] * 16,
    "tp4": [4] * 8,
    "tp8": [8] * 4,
    "mix14": [4] * 4 + [1] * 16,
    "mix12": [2] * 8 + [1] * 16,
    "mix24": [4] * 4 + [2] * 8,
    "mix124": [4] * 4 + [2] * 4 + [1] * 8,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layouts", nargs="+", default=list(LAYOUTS))
    parser.add_argument("--decode-weight", type=float, default=0.25)
    parser.add_argument("--interference-weight", type=float, default=1.0)
    parser.add_argument("--protect-pending", action="store_true")
    args = parser.parse_args()
    template = (HERE / "cost_router.py").read_text()
    results = []
    for name in args.layouts:
        tag = f"{name}_d{args.decode_weight:g}_i{args.interference_weight:g}"
        if args.protect_pending:
            tag += "_pending"
        source = template.replace("WIDTHS = [2] * 16", f"WIDTHS = {LAYOUTS[name]!r}")
        source = source.replace("DECODE_WEIGHT = 0.25", f"DECODE_WEIGHT = {args.decode_weight!r}")
        source = source.replace("INTERFERENCE_WEIGHT = 1.0", f"INTERFERENCE_WEIGHT = {args.interference_weight!r}")
        if args.protect_pending:
            source = source.replace("for q in decoding)\n        padding", "for q in replica.residents)\n        padding")
        policy = HERE / f"{tag}.py"
        policy.write_text(source)
        for case in ("small", "small-shift"):
            proc = subprocess.run([sys.executable, "run.py", "--case", case,
                                   "--policy", str(policy)], cwd=ROOT,
                                  capture_output=True, text=True)
            lines = proc.stdout.splitlines()
            saved = [line.removeprefix("Saved this run: ") for line in lines
                     if line.startswith("Saved this run: ")]
            if proc.returncode or not saved:
                print(proc.stdout, proc.stderr, flush=True)
                raise RuntimeError(f"Native run failed: {tag}/{case}")
            folder = Path(saved[-1])
            summary = json.loads((folder / "summary.json").read_text())
            score = summary["learning_score"]
            row = {"policy": str(policy.relative_to(ROOT)), "case": case,
                   "score": score["automated_score_100"],
                   "service": score["service_fraction"],
                   "drain_s": score["actual_drain_ns"] / 1e9,
                   "classes": {k: [v["passed"], v["count"]] for k, v in score["per_class"].items()},
                   "run": str(folder.relative_to(ROOT))}
            results.append(row)
            print(json.dumps(row), flush=True)
            with (HERE / "measurements.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
    return results


if __name__ == "__main__":
    main()

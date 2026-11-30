"""Run reproducible medium policy variants with the official native runner."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--cases", nargs="+", default=["medium", "medium-shift"])
    args = parser.parse_args()
    for policy in args.policies:
        path = HERE / policy
        for case in args.cases:
            started = time.monotonic()
            result = subprocess.run(
                [sys.executable, "run.py", "--case", case, "--policy", str(path)],
                cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(result.stdout, flush=True)
            line = next((s for s in result.stdout.splitlines() if s.startswith("Saved this run: ")), None)
            row = {"policy": policy, "case": case, "returncode": result.returncode,
                   "elapsed_s": time.monotonic() - started}
            if line:
                folder = Path(line.removeprefix("Saved this run: "))
                summary = json.loads((folder / case / "summary.json").read_text())
                row.update(run=str(folder), status=summary["status"])
                if summary["status"] == "complete":
                    score = summary["learning_score"]
                    row.update(score=score["automated_score_100"], drain_s=score["actual_drain_ns"] / 1e9,
                               classes={k: {key:v[key] for key in ("count", "passed", "score_sum")}
                                        for k,v in score["per_class"].items()})
            with (HERE / "results.jsonl").open("a") as out:
                out.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

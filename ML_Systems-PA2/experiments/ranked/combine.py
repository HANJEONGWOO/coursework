"""Freeze independently selected model policies into one student.py.

Reads the committed experiment sources and the baseline in protocol.json.
Copies model blocks verbatim, including their helpers, decorators, constants
and build_plan reset hooks. The shared imports and dispatch must be identical.
"""
import argparse
import ast
import builtins
import hashlib
import json
from pathlib import Path
import subprocess
import symtable
import tempfile


PROJECT = Path(__file__).resolve().parents[2]
ARMS = {
    "small": ("08", "09", "13", "13b", "16"),
    "medium": ("01", "02", "03", "04", "05", "05b", "06", "07", "11", "12"),
    "large": ("10", "14", "15"),
}
VARIANTS = {
    "05b": "student_tp4x2.py",
    "13b": "experiments/small/mixed_28tp1_2tp2.py",
}


def committed_source(ref, relative):
    full_path = (Path("ML_Systems-PA2") / relative).as_posix()
    return subprocess.check_output(
        ["git", "-C", str(PROJECT), "show", f"{ref}:{full_path}"]
    ).decode("utf-8")


def split_source(source):
    """Return exact per-model text and the AST of shared executable code."""
    pieces = {model: [] for model in ARMS}
    shared = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.FunctionDef):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            name = ""
        model = next((key for key in ARMS if name.startswith(f"_{key}_")), None)
        if model is None:
            shared.append(node)
        else:
            pieces[model].append(node)

    lines = source.splitlines(keepends=True)
    blocks = {}
    for model, nodes in pieces.items():
        if not nodes:
            raise ValueError(f"Missing {model} model block")
        names = {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
        if not {f"_{model}_route", f"_{model}_build_plan"} <= names:
            raise ValueError(f"Incomplete {model} policy")
        starts = [min([n.lineno, *[d.lineno for d in getattr(n, "decorator_list", ())]]) for n in nodes]
        start, stop = min(starts) - 1, max(n.end_lineno for n in nodes)
        block = "".join(lines[start:stop]).rstrip("\n")
        if [ast.dump(n) for n in ast.parse(block).body] != [ast.dump(n) for n in nodes]:
            raise ValueError(f"Interleaved {model} block cannot be extracted safely")
        blocks[model] = block

    # A shared-code change, even a new dependency or reset hook, requires review.
    shared_ast = [ast.dump(n) for n in shared]
    return blocks, shared, shared_ast


def check_scope(model, block, imports):
    """Every global in a model's functions must resolve within its own block or imports."""
    table = symtable.symtable(block, model, "exec")
    bindings = {symbol.get_name() for symbol in table.get_symbols() if symbol.is_assigned()}
    allowed = set(dir(builtins)) | imports | bindings
    pending = [table]
    while pending:
        scope = pending.pop()
        for symbol in scope.get_symbols():
            if symbol.is_global() and symbol.is_referenced() and symbol.get_name() not in allowed:
                raise ValueError(f"{model} has an external dependency on {symbol.get_name()}")
        pending.extend(scope.get_children())


def combine(lab, selected):
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    baseline = committed_source(protocol["base_commit"], "student.py")
    baseline_blocks, shared, shared_ast = split_source(baseline)
    imports = {alias.asname or alias.name for node in shared if isinstance(node, ast.ImportFrom)
               for alias in node.names}
    blocks = baseline_blocks.copy()
    evidence = {}
    for model, arm in selected.items():
        source = baseline
        if arm != "base":
            if arm not in ARMS[model]:
                raise ValueError(f"Invalid {model} arm {arm!r}")
            matches = list(lab.glob(f"{arm[:2]}-*/.git"))
            if len(matches) != 1:
                raise ValueError(f"Expected one worktree for {arm}, found {matches}")
            worktree = matches[0].parent
            branch = f"refs/heads/pa2/experiment-{worktree.name}"
            relative = VARIANTS.get(arm, "student.py")
            source = committed_source(branch, relative)
            if (worktree / "ML_Systems-PA2" / relative).read_bytes() != source.encode():
                raise ValueError(f"Working policy differs from committed {branch}:{relative}")
            parts, _, candidate_shared = split_source(source)
            if candidate_shared != shared_ast or any(parts[m] != baseline_blocks[m] for m in ARMS if m != model):
                raise ValueError(f"Experiment {arm} modified shared code or another model")
            blocks[model] = parts[model]
        evidence[model] = {"arm": arm, "source_sha256": hashlib.sha256(source.encode()).hexdigest()}

    # Arm 06 reuses the public output-length expectation in the 8B section.
    # Prove that it is the same self-contained function seen by its own run.
    shared_helpers = set()
    if any(isinstance(n, ast.Name) and n.id == "_small_remaining"
           for n in ast.walk(ast.parse(blocks["medium"]))):
        def remaining_node(block):
            return next(n for n in ast.parse(block).body
                        if isinstance(n, ast.FunctionDef) and n.name == "_small_remaining")
        original = remaining_node(baseline_blocks["small"])
        selected_helper = remaining_node(blocks["small"])
        if ast.dump(original) != ast.dump(selected_helper):
            raise ValueError("70B helper _small_remaining changed in the selected 8B arm")
        check_scope("shared _small_remaining", ast.unparse(selected_helper), set())
        shared_helpers.add("_small_remaining")
    for model, block in blocks.items():
        check_scope(model, block, imports | (shared_helpers if model == "medium" else set()))

    combined = baseline
    for model in ARMS:
        if combined.count(baseline_blocks[model]) != 1:
            raise ValueError(f"Ambiguous baseline block for {model}")
        combined = combined.replace(baseline_blocks[model], blocks[model], 1)
    if any(arm != "base" for arm in selected.values()):
        # The original prose describes baseline-only behavior.
        lines = combined.splitlines(keepends=True)
        doc = ast.parse(combined).body[0]
        lines[doc.lineno - 1:doc.end_lineno] = ['"""PA2 model-specific request routing and tensor-parallel layouts."""\n']
        combined = "".join(lines)
    final_blocks, _, final_shared = split_source(combined)
    if final_blocks != blocks or final_shared != shared_ast:
        raise ValueError("Assembled policy no longer matches the selected model blocks")
    return combined, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    for model, arms in ARMS.items():
        parser.add_argument(f"--{model}", required=True, choices=("base", *arms))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, evidence = combine(args.lab.resolve(), {m: getattr(args, m) for m in ARMS})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as tmp:
        tmp.write(source)
    staged = Path(tmp.name)
    staged.chmod((args.output.stat().st_mode & 0o777) if args.output.exists() else 0o644)
    staged.replace(args.output)
    print(json.dumps({"models": evidence, "file_sha256": hashlib.sha256(source.encode()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()

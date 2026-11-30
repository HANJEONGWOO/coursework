"""Inline measured model policies into the one-file student submission.

Only symbol names change. Each selected build_plan/route implementation and
its constants remain intact, so native measurements can be compared directly.
This offline tool is never imported by student.py.
"""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import tokenize


def inline(path, prefix):
    original = path.read_text()
    tree = ast.parse(original)
    symbols = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                symbols.update(item.id for item in ast.walk(target) if isinstance(item, ast.Name))
    mapping = {name: f"_{prefix}_{name.lstrip('_')}" for name in symbols}
    imports, omitted = [], set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
            omitted.update(range(node.lineno, node.end_lineno + 1))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            omitted.update(range(node.lineno, node.end_lineno + 1))
    definitions = "".join(line for number, line in enumerate(original.splitlines(keepends=True), 1)
                          if number not in omitted)
    tokens = tokenize.generate_tokens(io.StringIO(definitions).readline)
    renamed = [token._replace(string=mapping.get(token.string, token.string))
               if token.type == tokenize.NAME else token for token in tokens]
    return imports, tokenize.untokenize(renamed).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("small", "medium", "large"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("student.py"))
    args = parser.parse_args()
    imports, body, evidence = {}, [], {}
    for prefix in ("small", "medium", "large"):
        path = getattr(args, prefix)
        required, definitions = inline(path, prefix)
        for node in required:
            imports[ast.dump(node)] = node
        body.append(definitions)
        evidence[prefix] = {"source": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    description = '''"""PA2: causal routing with model-specific queue and interference policies.

8B uses many narrow replicas and protects ongoing token generation.
70B estimates padded prefill queues and expected remaining decode work.
400B isolates long-context work from the short-request service queue.
All decisions use only documented observations and published constants.
"""'''
    if args.medium.resolve() == Path(__file__).resolve().parent / "baseline/student.py":
        description = description.replace(
            "70B estimates padded prefill queues and expected remaining decode work.",
            "70B retains the reference policy after independent validation.")
    header = ast.parse(description).body
    dispatch = ast.parse('''
_selected_route = None


def build_plan(spec):
    """Build a fixed layout and reset the selected model's online state."""
    global _selected_route
    if spec.model == "8b":
        _selected_route = _small_route
        return _small_build_plan(spec)
    if spec.model == "70b":
        _selected_route = _medium_route
        return _medium_build_plan(spec)
    if spec.model == "400b":
        _selected_route = _large_route
        return _large_build_plan(spec)
    raise ValueError("Unsupported model")


def route(request, state):
    """Return an integer ID from the runner's feasible candidates."""
    return _selected_route(request, state)
''').body
    sections = [ast.unparse(node) for node in header]
    sections.append("\n".join(ast.unparse(node) for node in imports.values()))
    sections.extend(body)
    sections.extend(ast.unparse(node) for node in dispatch)
    source = "\n\n\n".join(sections) + "\n"
    ast.parse(source)
    args.output.write_text(source)
    evidence["submission_sha256"] = hashlib.sha256(source.encode()).hexdigest()
    (Path(__file__).resolve().parent / "selection.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Wrote {args.output}: {len(source.splitlines())} lines")


if __name__ == "__main__":
    main()

"""Measure ownership using the production Python sources of a coordinated checkout set."""

import argparse
import ast
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sources(root):
    # Intentionally omit docs, migrations, UI launch scripts, vendored wheels and tests.
    locations = [
        "aclarai/components/src/aclarai",
        "aclarai/shared/aclarai_shared",
        "aclarai/services/*/aclarai_*",
        "aclarai_claimify/aclarai_claimify",
        "aclarai-*/src/aclarai_*",
        "aclarai-hindsight/server/src/aclarai_hindsight_server",
    ]
    for pattern in locations:
        for base in sorted(root.glob(pattern)):
            if base.is_dir():
                for file in sorted(base.rglob("*.py")):
                    if "tests" not in file.relative_to(base).parts:
                        yield file.relative_to(root)


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            yield node.module
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.args[0].value


def audit(root: Path) -> dict:
    lines: defaultdict[str, int] = defaultdict(int)
    modules: defaultdict[str, int] = defaultdict(int)
    edges = defaultdict(set)
    copies = defaultdict(list)
    duplicates = defaultdict(list)
    reverse = []
    for relative in sources(root):
        owner = relative.parts[0]
        text = (root / relative).read_text(encoding="utf-8")
        lines[owner] += len(text.splitlines())
        modules[owner] += 1
        tree = ast.parse(text, filename=str(relative))
        for name in imports(tree):
            top = name.split(".", 1)[0]
            if top == "aclarai" or top.startswith("aclarai_"):
                edges[owner].add(top)
                if owner != "aclarai" and top in {
                    "aclarai",
                    "aclarai_shared",
                    "aclarai_core",
                    "aclarai_ui",
                    "aclarai_scheduler",
                    "aclarai_vault_watcher",
                }:
                    reverse.append((str(relative), name))
        if len(text.splitlines()) >= 10:
            copies[hashlib.sha256(text.encode()).hexdigest()].append(str(relative))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            body = node.body[1:] if ast.get_docstring(node) is not None else node.body
            if (
                not body
                or (body[-1].end_lineno or body[-1].lineno) - body[0].lineno + 1 < 8
            ):
                continue
            # Compare actual executable statements including identifiers and constants,
            # ignoring formatting, comments, function names, signatures and docstrings.
            canonical = "\n".join(ast.dump(s) for s in body)
            duplicates[hashlib.sha256(canonical.encode()).hexdigest()].append(
                f"{relative}:{node.lineno} {node.name}"
            )

    def across(index: dict[str, list[str]]) -> list[list[str]]:
        return [v for v in index.values() if len({s.split("/", 1)[0] for s in v}) > 1]

    return {
        "modules": dict(modules),
        "lines": dict(lines),
        "first_party_imports": {key: sorted(vals) for key, vals in edges.items()},
        "imports_from_host": sorted(reverse),
        "identical_modules": across(copies),
        "identical_function_bodies": across(duplicates),
        "within_repository_candidates": [
            v
            for v in duplicates.values()
            if len(v) > 1 and len({s.split("/", 1)[0] for s in v}) == 1
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="parent of the nine clean sources")
    args = parser.parse_args()
    data = audit(args.root)
    if len(data["modules"]) != 9:
        raise SystemExit("incomplete set of repositories")
    print(json.dumps(data, indent=2, sort_keys=True))

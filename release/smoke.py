"""Independent, non-spending client checks outside source trees with fresh virtual environments."""

import argparse
import hashlib
import html
import json
import os
import re
import subprocess
import tempfile
import venv
from pathlib import Path

PROFILES = ("default", "neo4j", "extraction", "full")


def simple_index(wheels, root):
    """PEP 503 pages exercise normal name resolution with no editable or direct installs."""
    projects: dict[Path, list[str]] = {}
    for directory in wheels:
        for wheel in directory.glob("*.whl"):
            name = re.sub(r"[-_.]+", "-", wheel.name.split("-")[0]).lower()
            project = root / name
            project.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            projects.setdefault(project, []).append(
                f'<a href="{html.escape(wheel.resolve().as_uri())}#sha256={digest}">{wheel.name}</a>'
            )
    for project, links in projects.items():
        (project / "index.html").write_text(
            "<!doctype html>\n" + "\n".join(sorted(links))
        )


def check(mode, tmp, installer):
    root = tmp / mode
    root.mkdir()
    env_root = root / "environment"
    venv.EnvBuilder(with_pip=True).create(env_root)
    cli = env_root / "bin" / "aclarai"
    python = env_root / "bin" / "python"
    env = {
        "HOME": str(root),
        "TMPDIR": str(root),
        "PATH": os.defpath,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_NO_INPUT": "1",
    }

    def run(*args, rc=0) -> str:
        p = subprocess.run(
            args,
            env=env,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if p.returncode != rc:
            raise RuntimeError(
                f"{mode} unexpected exit {p.returncode} for {args[0]}\n"
                f"{p.stderr[-1600:]}\n{p.stdout[-1200:]}"
            )
        return p.stdout

    run(
        python,
        "-I",
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--only-binary=:all:",
        *installer,
    )
    run(python, "-I", "-m", "pip", "check")
    versions = json.loads(
        run(
            python,
            "-I",
            "-c",
            """
from importlib.metadata import distributions
import json, pathlib, sys
items = {}
for d in distributions():
    name = d.metadata['Name'].lower().replace('_', '-')
    if name.startswith('aclarai'):
        assert not d.read_text('direct_url.json'), name
        assert pathlib.Path(d.locate_file('')).resolve().is_relative_to(sys.prefix)
    items[name] = d.version
assert not {'hindsight-api-slim', 'aclarai-hindsight-server', 'torch', 'llama-index', 'dspy',
            'openai', 'pika', 'aclarai-shared', 'aclarai-monorepo'} & items.keys()
print(json.dumps(items))
""",
        )
    )
    graph = mode in {"neo4j", "full"}
    extraction = mode in {"extraction", "full"}
    expected = {
        "aclarai",
        "aclarai-contracts",
        "aclarai-reasoning",
        "aclarai-editor",
        "aclarai-obsidian",
        "aclarai-hindsight",
    }
    if graph:
        expected.add("aclarai-neo4j")
    if extraction:
        expected.update(("aclarai-import", "aclarai-claimify"))
    assert {n for n in versions if n.startswith("aclarai")} == expected
    if mode == "default":
        assert set(versions) - {"pip", "setuptools", "wheel"} == expected
    assert ("neo4j" in versions) == graph
    assert ("pydantic" in versions) == extraction
    options = ["--backend", "neo4j"] if graph else []
    illustration = json.loads(run(cli, "estimate", "--example"))
    assert (
        illustration["authorized_usd"] == "0.00" and illustration["eligible_calls"] == 1
    )
    assert not (root / ".aclarai").exists()
    result = json.loads(run(cli, "init", "--non-interactive", *options))
    assert result["initialized"]
    required = ["--require", mode] if mode != "default" else []
    offline = json.loads(run(cli, "doctor", "--offline", *required))
    assert offline["ok"] and not offline["ready"]
    assert all(offline["components"][n] == "ok" for n in expected)
    assert json.loads(run(cli, "doctor", rc=2))["connection"] == "credential_required"
    assert (
        json.loads(run(cli, "status", "--verify-history"))["history_sources_verified"]
        == 0
    )
    assert json.loads(run(cli, "status"))["paused"] is False
    if extraction:
        run(
            python,
            "-I",
            "-c",
            """
from aclarai.raw import import_source
from aclarai_contracts import Scope
from aclarai_claimify.adapter import chunks
doc = import_source(Scope('neo4j', 'trial'), 'experiment', 'The synthetic trial finished.', 'paper')
assert chunks(doc)[0].text == 'The synthetic trial finished.'
import json
class Completion:
    responses = iter([
        {'selected': True, 'confidence': 0.9},
        {'disambiguated_text': 'The synthetic trial finished.', 'confidence': 0.9},
        {'claim_candidates': [{'text': 'The synthetic trial finished.', 'is_atomic': True,
                               'is_self_contained': True, 'is_verifiable': True, 'confidence': 0.9}]},
    ])
    def complete(self, _prompt, **_params):
        return json.dumps(next(self.responses))
model = Completion()
result = import_source(doc.ref.scope, 'experiment', doc.passages[0].text, 'paper',
    extraction={'engine': 'completion', 'selection_llm': model, 'disambiguation_llm': model,
                'decomposition_llm': model})
assert result.status.value == 'complete' and result.items[0].kind == 'candidate'
assert result.items[0].metadata['claimify']['original'] == doc.passages[0].text
""",
        )
    print(
        json.dumps(
            {
                "profile": mode,
                "version": run(cli, "--version").strip(),
                "packages": versions,
                "init": "ok",
                "doctor": "offline",
                "credential_check": "blocked",
                "pip_check": "ok",
            },
            sort_keys=True,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--wheel-dir", type=Path, nargs="+", help="create an isolated local index"
    )
    group.add_argument("--kit", type=Path, help="extracted, verified offline kit")
    parser.add_argument("--profile", choices=PROFILES, action="append")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("checks require Python without optimization")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        if args.wheel_dir:
            simple_index(args.wheel_dir, root / "simple")
        for mode in args.profile or PROFILES:
            if args.kit:
                kit = args.kit.resolve()
                installer = [
                    "--no-index",
                    "--find-links",
                    str(kit / "wheels"),
                    "--require-hashes",
                    "-r",
                    str(kit / "requirements" / f"{mode}.txt"),
                ]
            else:
                name = "aclarai" if mode == "default" else f"aclarai[{mode}]"
                installer = ["--index-url", (root / "simple").as_uri(), name]
            check(mode, root, installer)


if __name__ == "__main__":
    main()

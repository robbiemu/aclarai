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

PROFILES = (
    "default",
    "hindsight",
    "neo4j",
    "extraction",
    "full",
    "importers",
    "claimify",
)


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
    hindsight = mode in {"hindsight", "full"}
    graph = mode in {"neo4j", "full"}
    extraction = mode in {"extraction", "claimify", "full"}
    expected = {
        "aclarai",
        "aclarai-contracts",
        "aclarai-reasoning",
        "aclarai-editor",
        "aclarai-obsidian",
        "aclarai-import",
    }
    if hindsight:
        expected.add("aclarai-hindsight")
    if graph:
        expected.add("aclarai-neo4j")
    if extraction:
        expected.add("aclarai-claimify")
    assert {n for n in versions if n.startswith("aclarai")} == expected
    if mode in {"default", "importers", "hindsight"}:
        assert set(versions) - {"pip", "setuptools", "wheel"} == expected
    assert ("neo4j" in versions) == graph
    assert ("pydantic" in versions) == extraction
    illustration = json.loads(run(cli, "estimate", "--example"))
    assert (
        illustration["authorized_usd"] == "0.00" and illustration["eligible_calls"] == 1
    )
    assert not (root / ".aclarai").exists()
    result = json.loads(run(cli, "init"))
    assert result["initialized"] and result["backend"] == "chats"
    local = json.loads((root / ".aclarai/profile.json").read_bytes())
    assert local["scope"] == {"provider": "chats", "workspace": "local", "tags": []}
    assert local["connection"] == {} and not local["incorporation"]
    check_mode = {"claimify": "extraction", "importers": "default"}.get(mode, mode)
    required = ["--require", check_mode] if check_mode != "default" else []
    offline = json.loads(run(cli, "doctor", "--offline", *required))
    assert offline["ok"] and offline["ready"] and offline["connection"] == "local"
    assert all(offline["components"][n] == "ok" for n in expected)
    assert json.loads(run(cli, "doctor"))["ready"]
    sample = root / "garden.json"
    assert json.loads(run(cli, "example", "--output", sample.name))["created"]
    run(cli, "example", "--output", sample.name, rc=2)
    assert json.loads(sample.read_bytes()) == json.loads(run(cli, "example"))
    assert json.loads(run(cli, "preview", sample))["new"] == 2
    result = json.loads(run(cli, "import", sample))
    assert result["turns"] == 5 and result["topics"] == 1
    assert json.loads(run(cli, "status"))["revision"] == result["revision"]
    assert json.loads(run(cli, "publish", "--vault", "Vault"))["changed"]
    target = root / "Vault/aclarai"
    assert (target / "Index.md").read_bytes() == (
        root / ".aclarai" / result["preview"]
    ).read_bytes()
    pages = list(target.glob("*.md"))
    assert len(pages) == 11 and len(list(target.glob("Topic-rain-garden-*.md"))) == 1
    assert (result["summaries"], result["concepts"], result["subjects"]) == (1, 3, 1)
    overview = next(target.glob("Subject-*.md")).read_text()
    assert "## Common threads" in overview and "Concept-" in overview
    abstract = next(target.glob("Summary-*.md")).read_text()
    assert "#turn-3" in abstract and "west lawn" in abstract and "measuring" in abstract
    for page in pages:
        body = page.read_text(encoding="utf-8")
        assert "discarded draft" not in body
        for name, anchor in re.findall(r"\]\(([^)#]+)(?:#([^)]+))?\)", body):
            assert (target / name).is_file()
            if anchor:
                assert (
                    "## " + anchor
                    in (target / name).read_text(encoding="utf-8").lower()
                )
    assert json.loads(run(cli, "import", sample))["unchanged"] == 2
    assert not json.loads(run(cli, "publish", "--vault", "Vault"))["changed"]
    for backend, installed in (("hindsight", hindsight), ("neo4j", graph)):
        if installed:
            args = ["--profile", f"reader-{backend}/profile.json"]
            assert (
                json.loads(
                    run(cli, *args, "init", "--non-interactive", "--backend", backend)
                )["backend"]
                == backend
            )
            assert json.loads(run(cli, *args, "doctor", "--offline"))["ok"]
            assert (
                json.loads(run(cli, *args, "doctor", rc=2))["connection"]
                == "credential_required"
            )
            run(
                python,
                "-I",
                "-B",
                Path(__file__).with_name("installed_readers.py").resolve(),
                backend,
            )
        else:
            assert not json.loads(
                run(cli, "doctor", "--offline", "--require", backend, rc=2)
            )["ok"]
    if not hindsight:
        run(
            cli,
            "--profile",
            "absent/profile.json",
            "init",
            "--non-interactive",
            "--backend",
            "hindsight",
            rc=2,
        )
        assert not (root / "absent").exists()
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
                "doctor": "local",
                "chat_to_vault": "ok",
                "reader_simulation": [
                    n
                    for n, present in (("neo4j", graph), ("hindsight", hindsight))
                    if present
                ],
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

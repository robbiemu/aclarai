"""Render repository workflows and locks from one version map and pinned dependencies.

Use --check to detect drift. Render and commit leaves before their consumers.
No publication, upload or tag operations are performed here.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from textwrap import indent

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
PACKAGES = json.loads(
    (HERE.parent / "components/src/aclarai/compatibility.json").read_bytes()
)["distributions"]
CLIENT = "aclarai"
SERVER = "aclarai-hindsight-server"
CONTRACTS = "aclarai-contracts"
ORDER = [
    CONTRACTS,
    "aclarai-import",
    "aclarai-claimify",
    "aclarai-reasoning",
    "aclarai-hindsight",
    "aclarai-neo4j",
    "aclarai-obsidian",
    "aclarai-editor",
    CLIENT,
]


def required(name: str) -> list[str]:
    if name == CLIENT:
        return ORDER[:-1]
    if name == CONTRACTS:
        return []
    return [CONTRACTS, "aclarai-reasoning"] if name == "aclarai-editor" else [CONTRACTS]


def tools() -> dict:
    return dict(json.loads((HERE / "locks/actions.json").read_bytes()))


def action(name: str) -> str:
    tag, sha = tools()[name]
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError(f"invalid revision for {name}")
    return f"@{sha}  # {tag}"


def artifact(name: str) -> str:
    return f"{name.replace('-', '_')}-{PACKAGES[name]['version']}"


def tests(name: str) -> str:
    pins = (HERE / "locks/test.txt").read_text().splitlines()
    for key, package in json.loads((HERE / "locks/client.json").read_bytes()).items():
        if not (
            name == CLIENT
            or (name == "aclarai-reasoning" and key == "pyyaml")
            or (name == "aclarai-neo4j" and package["profile"] == "neo4j")
            or (name == "aclarai-claimify" and package["profile"] == "extraction")
        ):
            continue
        hashes = sorted(w["sha256"] for w in package["wheels"].values())
        pins.append(
            key
            + "=="
            + package["version"]
            + "".join(f" --hash=sha256:{h}" for h in hashes)
        )
    return "\n".join(sorted(pins)) + "\n"


def render(name: str, records: dict) -> str:
    repo = PACKAGES[name]["repo"]
    tag = PACKAGES[name]["tag"]
    outputs = [name, SERVER] if name == "aclarai-hindsight" else [name]
    root = "project/components" if name == CLIENT else "project"
    upload = (HERE / "templates/registry.yml.in").read_text()
    registries = []
    for package in outputs:
        # PyPI scopes a token to every project matching the asserted identity.
        # Different environments separate the two packages built by Hindsight.
        guard = f" && inputs.package == '{package}'" if len(outputs) > 1 else ""
        base = artifact(package)
        selection = f"{package}) cp payload/{base}-py3-none-any.whl payload/{base}.tar.gz dist/ ;;"
        for registry, endpoint in (
            ("testpypi", "test.pypi.org"),
            ("pypi", "upload.pypi.org"),
        ):
            environment = registry + ("-server" if package == SERVER else "")
            registries.append(
                upload.replace("@@SELECT@@", indent(selection, " " * 12))
                .replace("@@DESTINATION@@", registry)
                .replace("@@ENVIRONMENT@@", environment)
                .replace("@@GUARD@@", guard)
                .replace("@@URL@@", f"repository-url: https://{endpoint}/legacy/")
            )
    deps = []
    builds = []
    for package in required(name):
        rec = records[package]
        if (
            not re.fullmatch("[a-f0-9]{40}", rec["commit"])
            or rec["repo"] != PACKAGES[package]["repo"]
        ):
            raise ValueError("invalid source map")
        deps.append(f"""- uses: actions/checkout{action("actions/checkout")}
  with:
    repository: robbiemu/{rec["repo"]}
    ref: {rec["commit"]}
    path: inputs/{package}
    persist-credentials: false""")
        builds.append(f'"$py" -I -m build --no-isolation -o wheels inputs/{package}')
    if name == CLIENT:
        builds.append(
            '"$py" -I -m build --no-isolation -o wheels inputs/aclarai-hindsight/server'
        )
    pack = [f'"$py" -I -m build --no-isolation -o payload {root}']
    if SERVER in outputs:
        pack.append('"$py" -I -m build --no-isolation -o payload project/server')
    values = {
        "CHECKOUT": action("actions/checkout"),
        "SETUP": action("actions/setup-python"),
        "UPLOAD": action("actions/upload-artifact"),
        "DOWNLOAD": action("actions/download-artifact"),
        "ATTEST": action("actions/attest"),
        "PUBLISH": action("pypa/gh-action-pypi-publish"),
        "PACKAGES": ", ".join(outputs),
        "REPOSITORY": repo,
        "TAG": tag,
        "DEPENDENCIES": indent("\n".join(deps), " " * 6),
        "PROJECT": root,
        "TARGET": name
        + ("[contracts]" if name == "aclarai-claimify" else "")
        + "=="
        + PACKAGES[name]["version"],
        "BUILD": indent("\n".join(builds + pack), " " * 10),
        "REBUILD": indent(
            "\n".join(pack).replace("-o payload ", "-o rebuilt "), " " * 10
        ),
        "EXTRA_TESTS": "",
        "KIT": "",
    }
    if name == CLIENT:
        values["EXTRA_TESTS"] = indent(
            """- name: Check all profiles through the local index
  run: |
    python -I -B project/release/smoke.py --wheel-dir wheels
    cp payload/*.tar.gz wheels/
    "$RUNNER_TEMP/build/bin/python" -I -B project/release/validate.py --directory wheels --check-revisions
    source "$RUNNER_TEMP/installed/bin/activate"
    python -I -m pip install --no-index --find-links wheels 'aclarai[full]'
    python -I -m pip check
    cd "$RUNNER_TEMP"
    python -I -m pytest -q -p no:cacheprovider tests/test_raw_extraction.py""",
            " " * 6,
        )
        values["KIT"] = indent(
            """python -I -B project/release/check_hindsight.py --disposable --wheels wheels
python -I project/release/bundle.py fetch --cache cache
python -I project/release/bundle.py assemble --cache cache --wheels wheels --output payload --commit "$GITHUB_SHA"
python -I -m zipfile -e payload/*-offline.zip "$RUNNER_TEMP/kit"
python -I -B "$RUNNER_TEMP/kit/verify.py"
python -I -B project/release/smoke.py --kit "$RUNNER_TEMP/kit" """.strip(),
            " " * 10,
        )
    text = (HERE / "templates/release.yml.in").read_text()
    text = text.replace("@@REGISTRIES@@", "\n".join(registries))
    for key, value in values.items():
        text = text.replace(f"@@{key}@@", value)
    if "@@" in text:
        raise ValueError("unfilled workflow variable")
    return text


def legacy_action(records: dict) -> str:
    """Build the private service inputs from the same immutable pins as the client."""
    steps = []
    commands = []
    for name in required(CLIENT):
        if name == "aclarai-hindsight":
            continue
        row = records[name]
        if (
            not re.fullmatch("[a-f0-9]{40}", row["commit"])
            or row["repo"] != PACKAGES[name]["repo"]
        ):
            raise ValueError(f"invalid legacy dependency {name}")
        steps.append(f"""- uses: actions/checkout{action("actions/checkout")}
  with:
    repository: robbiemu/{row["repo"]}
    ref: {row["commit"]}
    path: .release-inputs/{name}
    persist-credentials: false""")
        commands.append(
            f'"$py" -I -m build --no-isolation -o "$RUNNER_TEMP/wheels" .release-inputs/{name}'
        )
    return (
        (HERE / "templates/legacy.yml.in")
        .read_text()
        .replace("@@SETUP@@", action("actions/setup-python"))
        .replace("@@DEPENDENCIES@@", indent("\n".join(steps), " " * 4))
        .replace("@@BUILD@@", indent("\n".join(commands), " " * 8))
    )


def record(directory: Path) -> dict:
    sources = json.loads((directory.parent / "sources.json").read_bytes())
    records = {}
    for name, info in PACKAGES.items():
        if name == CLIENT:
            continue
        repo = WORKSPACE / info["repo"]
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=repo):
            raise ValueError(f"commit changes in {repo.name} first")
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=repo
        ).strip()
        if sources.get(repo.name) != sha:
            raise ValueError(
                f"dependency archives were built from a different revision of {repo.name}"
            )
        row = {**{k: info[k] for k in ("repo", "version")}, "commit": sha}
        for key, ext in (("wheel", "-py3-none-any.whl"), ("sdist", ".tar.gz")):
            row[key + "_sha256"] = hashlib.sha256(
                (directory / (artifact(name) + ext)).read_bytes()
            ).hexdigest()
        records[name] = row
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        type=Path,
        help="newly built dependency wheels and sdists from clean committed sources",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="use freshly committed dependency HEADs instead of the previous map when rendering components",
    )
    parser.add_argument("--only", choices=ORDER, nargs="+")
    args = parser.parse_args()
    revisions = HERE / "revisions.json"
    records = json.loads(revisions.read_bytes()) if revisions.exists() else {}
    if args.refresh:
        if args.record or not args.only or CLIENT in args.only:
            parser.error("use --refresh --only with component names, before --record")
        records = {}
    if args.record:
        records = record(args.record)
    outputs = {}
    if args.record:
        outputs[revisions] = json.dumps(records, indent=2, sort_keys=True) + "\n"
    for name in args.only or ORDER:
        repo = WORKSPACE / PACKAGES[name]["repo"]
        for child in required(name):
            if child not in records:
                local = WORKSPACE / PACKAGES[child]["repo"]
                if subprocess.check_output(["git", "status", "--porcelain"], cwd=local):
                    raise ValueError(f"commit {child} before generating {name}")
                records[child] = {
                    "repo": local.name,
                    "commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=local, text=True
                    ).strip(),
                }
        common = repo / ".github" / "release"
        outputs[repo / ".github/workflows/release.yml"] = render(name, records)
        outputs[common / "build.txt"] = (HERE / "locks/build.txt").read_text()
        outputs[common / "test.txt"] = tests(name)
        notes = (
            repo / ("release/NOTES.md" if name == CLIENT else "CHANGELOG.md")
        ).read_text()
        outputs[common / "notes.md"] = notes
        if name == CLIENT:
            outputs[repo / ".github/actions/legacy/action.yml"] = legacy_action(records)
    for file, body in outputs.items():
        if file.exists() and file.read_text() == body:
            continue
        if args.check:
            raise SystemExit(f"stale release input {file.relative_to(WORKSPACE)}")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(body, encoding="utf-8")
        file.chmod(0o644)
        print(file.relative_to(WORKSPACE))


if __name__ == "__main__":
    main()

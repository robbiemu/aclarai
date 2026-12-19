"""Build a coordinated local candidate from Git objects without publishing it.

Use a fresh CPython 3.12.15 environment with release/locks/build.txt. The
dependency pass uses committed component HEADs. The full pass uses the
supplied host commit and the exact component revisions recorded inside it.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
PROJECTS = {
    "aclarai",
    "aclarai-contracts",
    "aclarai-import",
    "aclarai_claimify",
    "aclarai-reasoning",
    "aclarai-obsidian",
    "aclarai-neo4j",
    "aclarai-hindsight",
    "aclarai-editor",
}


def export_source(parent: Path, repo: str, revision: str) -> str:
    if repo not in PROJECTS or not re.fullmatch("HEAD|[a-f0-9]{40}", revision):
        raise ValueError("unexpected source")
    checkout = HOST.parent / repo
    if not (checkout / ".git").exists():
        raise ValueError(f"missing local checkout for {repo}")
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"],
        cwd=checkout,
        text=True,
    ).strip()
    if not re.fullmatch("[a-f0-9]{40}", sha) or revision not in ("HEAD", sha):
        raise ValueError(f"unresolved revision in {repo}")
    target = parent / repo
    target.mkdir()
    with tempfile.TemporaryFile() as out:
        subprocess.run(
            ["git", "archive", "--format=tar", sha],
            cwd=checkout,
            stdout=out,
            check=True,
        )
        out.seek(0)
        with tarfile.open(fileobj=out) as tar:
            tar.extractall(target, filter="data")
    return sha


def controls(folder: Path) -> str:
    rows = []
    for path in sorted(folder.iterdir()):
        if (
            not path.is_file()
            or path.is_symlink()
            or not re.fullmatch(r"[a-zA-Z0-9._-]+", path.name)
        ):
            raise ValueError("unsafe release file")
        rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    checksums = "".join(rows).encode("ascii")
    (folder / "SHA256SUMS").write_bytes(checksums)
    return hashlib.sha256(checksums).hexdigest()


def build(root: Path, output: Path, commit: str | None, cache: Path | None) -> None:
    sources = {}
    project = HOST
    if commit:
        sources["aclarai"] = export_source(root, "aclarai", commit)
        project = root / "aclarai"
    tools = project / "release"
    manifest = json.loads(
        (project / "components/src/aclarai/compatibility.json").read_bytes()
    )
    revisions = json.loads((tools / "revisions.json").read_bytes()) if commit else {}
    env = dict(
        os.environ,
        SOURCE_DATE_EPOCH="1735689600",
        PYTHONDONTWRITEBYTECODE="1",
        PIP_NO_INDEX="1",
    )
    output.mkdir(mode=0o700, parents=True)
    dist = output / "dist"
    dist.mkdir()
    payloads = output / "repositories"

    def execute(*args) -> None:
        subprocess.run(
            [sys.executable, "-I", "-B", *args], cwd=root, env=env, check=True
        )

    for name, spec in manifest["distributions"].items():
        if not commit and name == "aclarai":
            continue
        repo = spec["repo"]
        if repo not in sources:
            sources[repo] = export_source(
                root, repo, revisions[name]["commit"] if commit else "HEAD"
            )
        if commit and name != "aclarai" and sources[repo] != revisions[name]["commit"]:
            raise ValueError("one repository has two different revisions")
        if spec["path"] not in (".", "components", "server"):
            raise ValueError("invalid package path")
        execute("-m", "build", "--no-isolation", "-o", dist, root / repo / spec["path"])
        stem = name.replace("-", "_") + "-" + spec["version"]
        for ext in (".tar.gz", "-py3-none-any.whl"):
            file = dist / (stem + ext)
            if not file.is_file() or file.is_symlink():
                raise ValueError(f"missing regular archive {name}")
            if commit:
                folder = payloads / repo
                folder.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, folder / file.name)
    if set(sources) != (PROJECTS if commit else PROJECTS - {"aclarai"}):
        raise ValueError("incomplete checkout inventory")
    (output / "sources.json").write_text(
        json.dumps(sources, indent=2, sort_keys=True) + "\n"
    )
    if commit:
        if cache is None:
            raise ValueError("full build requires the third-party wheel cache")
        execute(tools / "validate.py", "--directory", dist, "--check-revisions")
        execute(
            tools / "bundle.py",
            "assemble",
            "--wheels",
            dist,
            "--cache",
            cache,
            "--output",
            payloads / "aclarai",
            "--commit",
            commit,
        )
        for repo, sha in sorted(sources.items()):
            folder = payloads / repo
            shutil.copyfile(
                root / repo / ".github/release/notes.md", folder / "RELEASE.md"
            )
            print(repo, sha, controls(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--dependencies",
        action="store_true",
        help="build only the committed component HEADs",
    )
    group.add_argument("--commit", help="exact approved 40-character host revision")
    parser.add_argument(
        "--cache", type=Path, help="verified third-party wheels for a full build"
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="a new private directory outside the checkouts",
    )
    args = parser.parse_args()
    if sys.version_info[:3] != (3, 12, 15):
        parser.error("the coordinated archive builder requires CPython 3.12.15")
    if args.commit is not None and (
        not re.fullmatch("[a-f0-9]{40}", args.commit) or args.cache is None
    ):
        parser.error("full builds require a 40-character commit and --cache")
    destination = args.output.resolve()
    if any(destination.is_relative_to(HOST.parent / p) for p in PROJECTS):
        parser.error("build outside source trees")
    with tempfile.TemporaryDirectory() as work:
        build(
            Path(work).resolve(),
            destination,
            args.commit,
            args.cache.resolve() if args.cache else None,
        )

"""Fail closed on packaging drift, bad archives and unexpected first-party dependencies."""

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import re
import stat
import tarfile
import zipfile
from email.message import Message
from email.parser import BytesParser
from graphlib import TopologicalSorter
from pathlib import Path, PurePosixPath

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

HERE = Path(__file__).resolve().parent
SPEC = json.loads(
    (HERE.parent / "components/src/aclarai/compatibility.json").read_bytes()
)
NAMES = SPEC["distributions"]
LICENSES = {"LICENSE", "COPYING", "NOTICE"}


def check(predicate, reason):
    if not predicate:
        raise ValueError(reason)


def safe_path(path):
    p = PurePosixPath(path)
    check(
        not p.is_absolute()
        and str(p) == path
        and "\\" not in path
        and not any(
            part in ("..", "__pycache__", ".git", ".DS_Store")
            or part.startswith(".env")
            for part in p.parts
        )
        and not p.name.endswith((".pyc", ".pyo", ".pem", ".key", ".backup", ".sqlite")),
        f"unexpected member {path}",
    )


def validate_sdist(
    path: Path, folder: str, wheel: dict[str, bytes]
) -> dict[str, bytes]:
    files = {}
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            safe_path(member.name)
            if member.isdir():
                continue
            check(
                member.isfile()
                and member.name.startswith(folder + "/")
                and member.size < 8 * 1024 * 1024,
                "invalid source member",
            )
            name = member.name[len(folder) + 1 :]
            check(name not in files, f"duplicate source {name}")
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError(f"unreadable source {name}")
            with stream:
                files[name] = stream.read()
    check(
        LICENSES | {"README.md", "CHANGELOG.md", "pyproject.toml", "PKG-INFO"}
        <= files.keys(),
        f"incomplete sdist {folder}",
    )
    for filename, content in wheel.items():
        if ".dist-info/" in filename:
            continue
        check(
            content == files.get("src/" + filename, files.get(filename)),
            f"sdist and wheel differ at {filename}",
        )
    return files


def validate_wheel(path: Path, name: str) -> tuple[dict[str, bytes], Message]:
    package = name.replace("-", "_")
    info = package + "-" + NAMES[name]["version"] + ".dist-info/"
    contents = {}
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            filename = item.filename
            safe_path(filename)
            check(
                not stat.S_ISLNK(item.external_attr >> 16)
                and item.file_size < 8 * 1024 * 1024
                and filename not in contents
                and filename.startswith((package + "/", info))
                and "tests" not in PurePosixPath(filename).parts,
                f"unexpected wheel member {filename}",
            )
            contents[filename] = archive.read(item)
    record = info + "RECORD"
    seen = set()
    for filename, encoded, size in csv.reader(io.StringIO(contents[record].decode())):
        check(filename not in seen, "duplicate RECORD row")
        seen.add(filename)
        check(filename in contents, "extraneous RECORD entry")
        if filename == record:
            check(not encoded and not size, "invalid RECORD self-reference")
            continue
        body = contents[filename]
        actual = (
            base64.urlsafe_b64encode(hashlib.sha256(body).digest())
            .rstrip(b"=")
            .decode()
        )
        check(
            encoded == "sha256=" + actual and size == str(len(body)),
            f"wrong RECORD row {filename}",
        )
    check(seen == contents.keys(), "unrecorded file")
    metadata = BytesParser().parsebytes(contents[info + "METADATA"])
    check(
        metadata["Name"] == name and metadata["Version"] == NAMES[name]["version"],
        f"wrong metadata {name}",
    )
    check(
        metadata["License-Expression"] == "LGPL-3.0-only"
        and set(metadata.get_all("License-File", [])) == LICENSES
        and all(info + "licenses/" + n in contents for n in LICENSES),
        f"license drift {name}",
    )
    check(
        metadata["Requires-Python"]
        == (">=3.9" if package == "aclarai_claimify" else ">=3.11"),
        f"Python compatibility drift {name}",
    )
    return contents, metadata


def dependencies(name: str, metadata: Message) -> set[str]:
    extras = set(metadata.get_all("Provides-Extra", []))
    edges: set[str] = set()
    runtime = set()
    by_extra: dict[str, set[str]] = {extra: set() for extra in extras}
    for item in metadata.get_all("Requires-Dist", []):
        req = Requirement(item)
        dep = canonicalize_name(req.name)
        check(not req.url, f"direct dependency {item}")
        if dep == "aclarai" or dep.startswith("aclarai-"):
            check(
                dep in NAMES and str(req.specifier) == "==" + NAMES[dep]["version"],
                f"uncoordinated requirement {item}",
            )
            if dep != name:
                edges.add(dep)
            else:
                check(
                    req.extras and req.extras <= extras and req.marker,
                    f"self-dependency {name}",
                )
        if not req.marker or req.marker.evaluate({"extra": ""}):
            runtime.add(dep)
        for extra in extras:
            if not req.marker or req.marker.evaluate({"extra": extra}):
                by_extra[extra].add(dep)
    if name in SPEC["profiles"]["default"]:
        check(runtime <= set(SPEC["profiles"]["default"]), "heavy default installation")
    if name == "aclarai":
        profiles = SPEC["profiles"]
        check(
            runtime == set(profiles["default"]) - {"aclarai"},
            "default does not match manifest",
        )
        for key in ("neo4j", "extraction", "full"):
            added = (
                set(profiles["neo4j"] + profiles["extraction"])
                if key == "full"
                else set(profiles[key])
            )
            check(by_extra[key] == runtime | added, f"incorrect extra {key}")
    if name not in SPEC["administrator_only"]:
        check(
            not (edges & set(SPEC["administrator_only"])), "implicit server dependency"
        )
    if name != "aclarai":
        check("aclarai" not in edges, f"{name} requires the host")
    return edges


def validate(directory, clients_only=False, check_revisions=False):
    graph = {}
    revisions = {}
    if check_revisions:
        check(not clients_only, "full archives required to check revisions")
        revisions = json.loads((HERE / "revisions.json").read_bytes())
        check(set(revisions) == NAMES.keys() - {"aclarai"}, "invalid revision map")
    for name, spec in NAMES.items():
        if clients_only and name in SPEC["administrator_only"]:
            continue
        prefix = name.replace("-", "_") + "-" + spec["version"]
        if check_revisions and name != "aclarai":
            record = revisions[name]
            check(
                re.fullmatch(r"[0-9a-f]{40}", record["commit"])
                and record["repo"] == spec["repo"]
                and record["version"] == spec["version"],
                f"source mapping differs for {name}",
            )
            for field, suffix in (("sdist", ".tar.gz"), ("wheel", "-py3-none-any.whl")):
                path = directory / (prefix + suffix)
                check(
                    path.is_file() and not path.is_symlink(),
                    "expected a regular archive",
                )
                check(
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    == record[field + "_sha256"],
                    f"unapproved {field} for {name}",
                )
        contents, metadata = validate_wheel(
            directory / (prefix + "-py3-none-any.whl"), name
        )
        graph[name] = dependencies(name, metadata)
        if not clients_only:
            sources = validate_sdist(directory / (prefix + ".tar.gz"), prefix, contents)
            for filename, body in sources.items():
                if filename.endswith((".py", ".toml", ".md", ".yaml", ".json")):
                    check(
                        not re.search(
                            rb"(/Users/[A-Za-z0-9_. -]+/|/private/tmp/|/home/[A-Za-z0-9_. -]+/|(?:sk|ghp)[-_][A-Za-z0-9]{24,})",
                            body,
                        ),
                        f"check source for private material in {name}/{filename}",
                    )
        for path, body in contents.items():
            if not path.endswith(".py"):
                continue
            tree = ast.parse(body, path)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    imports = [node.module]
                elif isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                else:
                    continue
                for module in imports:
                    top = module.split(".", 1)[0]
                    if top == "aclarai" or top.startswith("aclarai_"):
                        dep = canonicalize_name(top)
                        check(
                            dep == name or dep in graph[name],
                            f"undeclared component import {name}/{path} -> {module}",
                        )
    ordered = list(TopologicalSorter(graph).static_order())
    check(set(ordered) == graph.keys(), "incomplete dependency set")
    print(
        f"Verified {len(graph)} distributions, exact first-party pins, client profiles and acyclic imports"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument(
        "--clients-only",
        action="store_true",
        help="only inspect the nine client wheels",
    )
    parser.add_argument(
        "--check-revisions",
        action="store_true",
        help="require exact committed dependency archives",
    )
    options = parser.parse_args()
    validate(options.directory, options.clients_only, options.check_revisions)

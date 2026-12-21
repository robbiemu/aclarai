"""Rebuild the offline client kit from approved wheels. Python 3.11+, standard library."""

import argparse
import hashlib
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
CLIENT = HERE.parent / "components" / "src" / "aclarai"
LOCK = HERE / "locks" / "client.json"


def load(path: Path) -> dict:
    return dict(json.loads(path.read_bytes()))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_file(path: Path, expected: str) -> bytes:
    require(
        path.is_file() and not path.is_symlink(), f"missing regular file {path.name}"
    )
    payload = path.read_bytes()
    require(digest(payload) == expected, f"wrong SHA-256 for {path.name}")
    return payload


def fetch(cache):
    """Only this explicit subcommand downloads public, pinned third-party wheels."""
    cache.mkdir(parents=True, exist_ok=True)

    def download(pair):
        name, record = pair
        url = urlsplit(record["url"])
        require(
            url.scheme == "https"
            and url.netloc == "files.pythonhosted.org"
            and not url.query
            and not url.fragment
            and url.path.rsplit("/", 1)[-1] == name
            and Path(name).name == name
            and name.endswith(".whl"),
            f"unsafe wheel URL for {name}",
        )
        path = cache / name
        if path.exists():
            verify_file(path, record["sha256"])
            return
        connection = HTTPSConnection("files.pythonhosted.org", timeout=60)
        try:
            connection.request("GET", url.path)
            with connection.getresponse() as response:
                require(response.status == 200, f"unexpected HTTP status for {name}")
                body = response.read(32 * 1024 * 1024 + 1)
                require(len(body) <= 32 * 1024 * 1024, f"oversized wheel {name}")
        finally:
            connection.close()
        require(digest(body) == record["sha256"], f"wrong download digest for {name}")
        with path.open("xb") as target:
            target.write(body)

    wheels = [pair for entry in load(LOCK).values() for pair in entry["wheels"].items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, wheels))
    print(f"Verified {len(wheels)} third-party wheels")


def requirement(name, version, hashes, extra="") -> str:
    return f"{name}{extra}=={version}" + "".join(
        f" --hash=sha256:{h}" for h in sorted(hashes)
    )


def user_guides() -> dict[str, bytes]:
    """Preserve relative links when the offline guide becomes the kit's README."""
    sources = {
        "README.md": "release/OFFLINE.md",
        "docs/chat-exports.md": "docs/chat-exports.md",
        "docs/migration.md": "docs/migration.md",
        "components/README.md": "components/README.md",
        "components/SPENDING.md": "components/SPENDING.md",
        "components/SYNC.md": "components/SYNC.md",
        "components/estimate.example.json": "components/estimate.example.json",
    }
    guides = {}
    for name, source in sources.items():
        text = (HERE.parent / source).read_text(encoding="utf-8")
        if name == "README.md":
            text = text.replace("](../", "](")
        elif name == "docs/chat-exports.md":
            text = text.replace(
                "#try-two-conversations", "#install-and-try-the-default-client"
            )
        elif name == "docs/migration.md":
            text = text.replace("../release/OFFLINE.md", "../README.md").replace(
                "../release/README.md",
                "https://github.com/robbiemu/aclarai/blob/main/release/README.md",
            )
        elif name == "components/README.md":
            text = (
                text.replace(
                    "https://github.com/robbiemu/aclarai/blob/main/components/SPENDING.md",
                    "SPENDING.md",
                )
                .replace(
                    "https://github.com/robbiemu/aclarai/blob/main/components/SYNC.md",
                    "SYNC.md",
                )
                .replace(
                    "[project documentation](https://github.com/robbiemu/aclarai)",
                    "[chat documentation](../docs/chat-exports.md)",
                )
            )
        guides[name] = text.encode("utf-8")
    return guides


def assemble(wheels, cache, output, commit):
    """No registry resolution or build is allowed during assembly."""
    manifest = load(CLIENT / "compatibility.json")
    revisions = load(HERE / "revisions.json")
    packages = manifest["distributions"]
    release = packages["aclarai"]["version"]
    require(re.fullmatch("[0-9a-f]{40}", commit), "need an exact source revision")
    require(set(revisions) == set(packages) - {"aclarai"}, "dependency map mismatch")
    contents = {}
    pins = {}
    for name, spec in packages.items():
        filename = f"{name.replace('-', '_')}-{spec['version']}-py3-none-any.whl"
        if name == "aclarai":
            source = wheels / filename
            require(source.is_file() and not source.is_symlink(), "missing host wheel")
            data = source.read_bytes()
            with zipfile.ZipFile(source) as zf:
                require(
                    json.loads(zf.read("aclarai/compatibility.json")) == manifest,
                    "different manifest in host wheel",
                )
            spec.update(commit=commit, wheel_sha256=digest(data))
        else:
            recorded = revisions[name]
            require(
                re.fullmatch("[0-9a-f]{40}", recorded["commit"])
                and recorded["version"] == spec["version"]
                and recorded["repo"] == spec["repo"],
                f"wrong revision for {name}",
            )
            spec.update(recorded)
            if name in manifest["administrator_only"]:
                continue
            data = verify_file(wheels / filename, spec["wheel_sha256"])
        contents["wheels/" + filename] = data
        pins[name] = requirement(
            name,
            spec["version"],
            [digest(data)],
            "[contracts]" if name == "aclarai-claimify" else "",
        )

    locked = load(LOCK)
    for name, item in locked.items():
        hashes = []
        for filename, record in item["wheels"].items():
            require(
                Path(filename).name == filename and filename.endswith(".whl"),
                "invalid dependency path",
            )
            contents["wheels/" + filename] = verify_file(
                cache / filename, record["sha256"]
            )
            hashes.append(record["sha256"])
        pins[name] = requirement(name, item["version"], hashes)

    profiles = manifest["profiles"]
    for mode in (*profiles, "full", *manifest["aliases"]):
        canonical = manifest["aliases"].get(mode, mode)
        selected = {"default", canonical} if mode != "full" else set(profiles)
        names = {n for key in selected for n in profiles[key]}
        names.update(
            k for k, package in locked.items() if package["profile"] in selected
        )
        lines = [pins[k] for k in sorted(names)]
        if mode != "default":
            lines[0] = lines[0].replace("aclarai==", f"aclarai[{mode}]==", 1)
        contents[f"requirements/{mode}.txt"] = ("\n".join(lines) + "\n").encode()

    contents["compatibility.json"] = encoded(manifest)
    contents["third-party.json"] = encoded(locked)
    contents.update(user_guides())
    contents["verify.py"] = (HERE / "verify_offline.py").read_bytes()
    checks = {k: digest(v) for k, v in contents.items()}
    contents["integrity.json"] = encoded(
        {"schema": 1, "release": release, "sha256": checks}
    )
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"aclarai-{release}-offline.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as zf:
        for name, data in sorted(contents.items()):
            info = zipfile.ZipInfo(name, (2025, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            zf.writestr(info, data)
    with (output / "compatibility.json").open("xb") as file:
        file.write(contents["compatibility.json"])
    print(f"{digest(archive.read_bytes())}  {archive.name}")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="cmd", required=True)
    download = actions.add_parser("fetch")
    download.add_argument("--cache", required=True, type=Path)
    build = actions.add_parser("assemble")
    for arg in ("wheels", "cache", "output"):
        build.add_argument(f"--{arg}", type=Path, required=True)
    build.add_argument("--commit", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "fetch":
        fetch(args.cache)
    else:
        assemble(args.wheels, args.cache, args.output, args.commit)


if __name__ == "__main__":
    main(sys.argv[1:])

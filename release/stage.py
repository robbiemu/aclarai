"""Prepare hash-checked local wheels for legacy services, without contacting a registry."""

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stage(source):
    target = HERE / "vendor"
    records = json.loads((HERE / "revisions.json").read_bytes())
    lock = tomllib.loads((HERE.parent / "uv.lock").read_text(encoding="utf-8"))
    paths = {}
    for pkg in lock["package"]:
        if pkg["source"].get("registry") != "release/vendor":
            continue
        release = records[pkg["name"]]
        filename = (
            f"{pkg['name'].replace('-', '_')}-{release['version']}-py3-none-any.whl"
        )
        if (
            pkg["wheels"] != [{"path": filename}]
            or pkg["version"] != release["version"]
        ):
            raise ValueError(f"unexpected lock for {pkg['name']}")
        paths[filename] = release["wheel_sha256"]

    def read(directory: Path, file: str) -> bytes:
        path = directory / file
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing regular wheel {file}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != paths[file]:
            raise ValueError(f"wrong checksum for {file}")
        return data

    if not paths or target.is_symlink():
        raise ValueError("invalid legacy wheelhouse")
    if source is not None:
        prepared = {file: read(source, file) for file in paths}
        target.mkdir(exist_ok=True)
        for file, data in prepared.items():
            if not (target / file).exists():
                with (target / file).open("xb") as dest:
                    dest.write(data)
    if {p.name for p in target.iterdir()} != paths.keys():
        raise ValueError(
            "missing or extra legacy wheels, use a clean staging directory"
        )
    for file in paths:
        read(target, file)
    print(f"Verified {len(paths)} legacy wheels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", nargs="?", type=Path, help="wheels directory from verified kit"
    )
    stage(parser.parse_args().source)

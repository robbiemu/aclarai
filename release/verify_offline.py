"""Check the complete extracted kit after verifying the release archive itself."""

import hashlib
import json
from pathlib import Path


def verify(root):
    manifest = root / "integrity.json"
    if manifest.is_symlink():
        raise ValueError("invalid manifest")
    data = json.loads(manifest.read_bytes())
    if data["schema"] != 1:
        raise ValueError("unsupported integrity schema")
    expected = data["sha256"]
    found = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("unexpected symlink")
        if path.is_dir() or path == manifest:
            continue
        if not path.is_file():
            raise ValueError("unexpected special file")
        with path.open("rb") as source:
            found[path.relative_to(root).as_posix()] = hashlib.file_digest(
                source, "sha256"
            ).hexdigest()
    if found != expected:
        raise ValueError("missing, altered or unexpected files")
    print(f"Verified {len(found)} files in aclarai {data['release']}")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)

"""Immutable review bundles for a private workspace, with a replaceable link index."""

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from aclarai_obsidian import atomic_file, basename, canonical, digest

from .profile import private_directory
from .workflow import KINDS, Held, fingerprint

PAGE = re.compile(r"ref-[a-f0-9]{32}\.md")
HEADING = "# aclarai private drafts\n\n<!-- managed:aclarai-incremental-v1 -->\n"
SUSPENDED = HEADING + "\nReview links are suspended pending a verified scan.\n"
MAX_INPUT = 131_072
MAX_OUTPUT = 1_048_576


class OutputTooLarge(Held):
    """A rendering constraint, distinct from a source or receipt denial."""

    def __init__(self, size: int):
        super().__init__("output_too_large")
        self.size = size


def check_minimum_size(payload) -> None:
    # Each local group has a synthesis, subject and topic. This lower
    # bound is independent of turn boundaries. Check the exact rendered
    # headers, titles, bodies and optional concept before writing anything.
    refs = tuple(e.ref for e in payload)
    minimum = 3 * (len(canonical(refs).encode()) + len("citations: \n"))
    if minimum > MAX_OUTPUT:
        raise OutputTooLarge(minimum)


def private_file(path: Path, limit: int) -> bytes:
    st = path.lstat()
    if (
        not path.is_file()
        or path.resolve() != path
        or st.st_nlink != 1
        or st.st_uid != os.getuid()
        or st.st_mode & 0o077
        or st.st_size > limit
    ):
        raise Held("unsafe private file")
    with os.fdopen(
        os.open(path, os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK), "rb"
    ) as stream:
        if not os.path.samestat(st, os.fstat(stream.fileno())):
            raise Held("changed private file")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise Held("private file too large")
    return data


def directory(path: Path, *, create=False):
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    if not private_directory(path):
        raise Held("private directory required")


def write_index(state, text):
    directory(state)
    path = state / "Drafts.md"
    old = None
    if os.path.lexists(path):
        old = private_file(path, 128 * 1024**2).decode()
        if not old.startswith(HEADING):
            raise Held("unmanaged index")
    if old != text:
        directory(state / "stage", create=True)
        atomic_file(state, path, text, old)


def suspend(state):
    if os.path.lexists(state / "Drafts.md"):
        write_index(state, SUSPENDED)


def _folder(root: Path, key, rev) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", key) or not re.fullmatch("[0-9a-f]{64}", rev):
        raise Held("invalid draft reference")
    return root / "drafts" / f"{key}-{rev}"


def inspect(root, key, rev, expected=None) -> dict[str, Any]:
    path = _folder(root, key, rev)
    directory(path.parent)
    directory(path)
    record: dict[str, Any] = json.loads(private_file(path / "receipt.json", 4096))
    if (
        set(record) != {"key", "revision", "files"}
        or record["key"] != key
        or record["revision"] != rev
        or not isinstance(record["files"], dict)
        or not 1 <= len(record["files"]) <= 4
        or {entry.name for entry in path.iterdir()}
        != set(record["files"]) | {"receipt.json"}
        or (expected is not None and fingerprint(record) != expected)
    ):
        raise Held("draft receipt mismatch")
    for name, detail in record["files"].items():
        if (
            not PAGE.fullmatch(name)
            or not isinstance(detail, list)
            or len(detail) != 2
            or detail[0] not in KINDS
        ):
            raise Held("invalid draft file")
        if digest(private_file(path / name, MAX_OUTPUT).decode()) != detail[1]:
            raise Held("edited draft")
    return record


def _markdown(scope, pages) -> dict[str, tuple[str, str]]:
    docs = {}
    for page in pages:
        if (
            page.kind not in KINDS
            or page.origin != "derived"
            or not page.citations
            or not page.body.strip()
            or not page.title.strip()
            or re.search(r"(?i)https?://|<script|\]\(|!\[\[|\[\[generated:", page.body)
        ):
            raise Held("invalid local page")
        stem = basename(scope, page)
        header = {
            "id": stem,
            "title": page.title,
            "kind": page.kind,
            "origin": page.origin,
            "draft": True,
            "tags": sorted(set(page.tags) | {"hindsight-generated"}),
            "body_sha256": digest(page.body),
            "citations": page.citations,
        }
        text = (
            "---\n"
            + "".join(f"{k}: {canonical(v)}\n" for k, v in header.items())
            + "---\n\n# "
            + page.title
            + "\n\n"
            + page.body
            + "\n"
        )
        docs[stem + ".md"] = (page.kind, text)
    if not 1 <= len(docs) == len(pages) <= 4:
        raise Held("invalid draft set")
    size = sum(len(s.encode()) for _, s in docs.values())
    if size > MAX_OUTPUT:
        raise OutputTooLarge(size)
    return docs


def verify_legacy(root, key, rev, receipt, payload):
    """Check the old private group's citations without adopting its prose."""
    expected = {canonical(e.ref) for e in payload}
    folder = _folder(root, key, rev)
    for filename in receipt["files"]:
        text = private_file(folder / filename, MAX_OUTPUT).decode()
        header, marker, _ = text.partition("\n---\n\n")
        lines = [s[11:] for s in header.splitlines() if s.startswith("citations: ")]
        if not marker or len(lines) != 1:
            raise Held("missing prior draft citations")
        refs = json.loads(lines[0])
        if len(refs) != len(expected) or {canonical(r) for r in refs} != expected:
            raise Held("prior draft citations changed")


def _sync(folder):
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, text):
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
    ) as stream:
        stream.write(text.encode())
        stream.flush()
        os.fsync(stream.fileno())


def inspect_intent(root, key, rev, expected) -> tuple[Path, dict[str, Any]]:
    """Verify one pinned bundle on either side of the final rename, without moving it."""
    staging = root / "stage"
    target, pending = _folder(root, key, rev), _folder(staging, key, rev)
    if not isinstance(expected, str):
        raise Held("missing intent digest")
    if os.path.lexists(staging):
        directory(staging)
    for folder in (target.parent, pending.parent):
        if os.path.lexists(folder):
            directory(folder)
    published = os.path.lexists(target)
    if os.path.lexists(pending) == published:
        raise Held("missing or duplicate prepared bundle")
    location = root if published else staging
    try:
        return location, inspect(location, key, rev, expected)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        raise Held("unverified existing draft") from exc


def stage(
    root,
    scope,
    key,
    rev,
    payload,
    render,
    *,
    expected: str | None,
    pin,
    retain,
    multipart=False,
) -> str:
    target = _folder(root, key, rev)
    staging = root / "stage"
    pending = _folder(staging, key, rev)
    directory(staging)
    directory(target.parent, create=True)
    directory(pending.parent, create=True)
    if expected is not None:
        # Only an independently checkpointed receipt can recover either
        # side of the final rename. The folder cannot vouch for itself.
        location, _ = inspect_intent(root, key, rev, expected)
        if location == root:
            return expected
    else:
        if os.path.lexists(target) or os.path.lexists(pending):
            raise Held("unowned draft")
        expected = _prepare(
            root, pending, scope, key, rev, payload, render, retain, multipart
        )
        pin(expected)
    if os.path.lexists(target):
        raise Held("concurrent draft change")
    pending.rename(target)
    _sync(target.parent)
    _sync(pending.parent)
    return expected


def _prepare(
    root, pending, scope, key, rev, payload, render, retain, multipart=False
) -> str:
    # Multi-part sources were checked before each bounded render.
    if not multipart and len(canonical([key, payload]).encode()) > MAX_INPUT:
        raise Held("oversized renderer input")
    try:
        files = _markdown(scope, render(key, payload))
    except OutputTooLarge:
        raise
    except (KeyError, ValueError, OverflowError) as exc:
        raise Held("local renderer rejected evidence") from exc
    retain()
    manifest = {"key": key, "revision": rev, "files": {}}
    with tempfile.TemporaryDirectory(dir=root, prefix=".building-") as tmp:
        bundle = Path(tmp) / "draft"
        directory(bundle, create=True)
        for name, (kind, text) in files.items():
            _write(bundle / name, text)
            manifest["files"][name] = [kind, digest(text)]
        _write(bundle / "receipt.json", canonical(manifest))
        _sync(bundle)
        if os.path.lexists(pending):
            raise Held("concurrent draft change")
        bundle.rename(pending)
        _sync(pending.parent)
    return fingerprint(manifest)


def links(key, rev, record) -> str:
    folder = f"drafts/{key}-{rev}"
    pages = [
        f"[{kind.capitalize()}]({folder}/{name})"
        for name, (kind, _) in sorted(record["files"].items())
    ]
    return " · ".join(pages)

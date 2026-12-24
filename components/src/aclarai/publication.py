"""Review and install a complete set of generated references in a new folder."""

from __future__ import annotations

import fcntl
import json
import os
import re
import stat
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from aclarai_contracts import Page
from aclarai_obsidian import (
    GENERATED,
    atomic_file,
    canonical,
    delivery,
    digest,
    publish_library,
    render,
)

from .batches import Readings, assisted_pages
from .profile import Profile, intact, private_directory, within
from .workflow import Held, Workspace, check_scratch, revision, scan, token, work

# Only links emitted by the resolver within this set may survive.
_LINK = re.compile(r"(?<!!)\[\[(ref-[a-f0-9]{32})\|([^\[\]<>\x00-\x1f|\x60]+)\]\]")
_ACTIVE = re.compile(
    r"[\[\]<>\x00\x60]|\{\{|\}\}|\b(?:javascript|data|obsidian|file|vbscript|https?|ftp|mailto):(?=\S)"
    r"|(?:^|\s)!(?:\[|https?://)|(?m:^\s*(?:~~~|%%|---)\s*$)",
    re.IGNORECASE,
)


def _links(page: Page, references: set[str]) -> None:
    def check(match: re.Match[str]) -> str:
        if match[1] + ".md" not in references:
            raise Held("missing generated link")
        return match[2]

    if (
        _ACTIVE.search(_LINK.sub(check, page.body))
        or _ACTIVE.search(page.title)
        or any(_ACTIVE.search(tag) for tag in page.tags)
        or any(
            _ACTIVE.search(label)
            for ref in page.citations
            for label in (
                ref.scope.workspace,
                *ref.scope.tags,
                ref.source_id,
                ref.unit_id,
                ref.revision,
            )
        )
        or any("\n" in s or "\r" in s for s in (page.title, *page.tags))
    ):
        raise Held("review active markup before delivery")


def _workspace(profile: Profile) -> None:
    if profile.scope.provider != "hindsight" or profile.incorporation is not False:
        raise Held("use a separate Hindsight workspace with incorporation disabled")


@contextmanager
def locked(profile: Profile, vault: Path, *, undo: bool):
    """Serialize with local writers without recovering an unrelated scratch edit."""
    _workspace(profile)
    if (
        not vault.is_absolute()
        or vault.resolve() != vault
        or not private_directory(profile.state)
        or any(
            within(vault, root) or within(root, vault)
            for root in (profile.state, profile.vault)
        )
    ):
        raise Held("use a separate physical destination and existing private state")
    space = Workspace(profile)
    # Only a previously settled workspace can have a delivery to review.
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(space.state / "lock", flags), "r+b") as handle:
        info = os.fstat(handle.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.getuid()
        ):
            raise Held("unsafe workspace lock")
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not undo:
            check_scratch(profile)
            if any(space.state.glob("edit-*.json")):
                raise Held("use a generated-only workspace without editorial journals")
            space.data = space.read()
        yield space


def _settled(space: Workspace) -> None:
    data = space.data
    if (
        data["phase"] != "settled"
        or data["remaining"]
        or data["holds"]
        or data["applied"]
        or data["pending"]
        or data.get("intents")
        or data.get("retired")
        or data.get("superseded")
        or any(row["pending"] for row in data.get("lineage", {}).values())
        or os.path.lexists(space.stop)
    ):
        raise Held("settle the isolated workspace and resolve holds first")


def _checkpoint_title(path: Path) -> str:
    """Read only the original display name. The caller checks all bytes and the receipt."""
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as stream:
        meta = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(meta.st_mode)
            or meta.st_uid != os.getuid()
            or meta.st_nlink != 1
        ):
            raise Held("unsafe stock reference")
        stream.readline(8)
        stream.readline(90)
        field = stream.readline(65536)
        if not field.startswith(b"title: ") or not field.endswith(b"\n"):
            raise Held("unrecognized stock reference")
        title = json.loads(field[7:])
        if not isinstance(title, str):
            raise Held("invalid stock title")
        return title


def _older_graph_header(page: Page, data: bytes) -> bytes:
    """Up to 0.3.0, all providers used the Hindsight exclusion marker."""

    def tags(marker: str) -> bytes:
        labels: str = canonical(sorted(set(page.tags) | {marker}))
        return b"\ntags: " + labels.encode() + b"\n"

    return data.replace(tags("aclarai-generated"), tags("hindsight-generated"), 1)


def _pages(
    space: Workspace, inventory, readings: Readings, *, tasks=None, scratch=False
) -> tuple[dict[str, bytes], dict[str, int]]:
    private = space.data.get("private_references", False)
    root = space.state if private else space.p.vault
    source = root / ("references" if private else GENERATED)
    if (
        source.resolve() != source
        or not source.is_dir()
        or not source.is_relative_to(root)
    ):
        raise Held("unsafe generated directory")
    if tasks is None:
        tasks = dict(work(inventory))
    completed = space.data["completed"]
    if (
        not tasks
        or tasks.keys() != completed.keys()
        or not readings.keys() <= tasks.keys()
    ):
        raise Held("incomplete or obsolete output set")
    groups = []
    originals = []
    expected = set()
    for key, payload in tasks.items():
        entry = completed[key]
        if entry["revision"] != revision(payload):
            raise Held("stale output revision")
        local = space.references(key, payload, resolve_links=False)
        # A prior private group can contain a source-wide omission warning.
        # Verify those bytes against both the receipt and the file, but build
        # the current collection only from the new population-aware reading.
        checkpoint = space.link_pages(local)
        if not isinstance(payload, Page):
            name, data = render(space.p.scope, checkpoint[0])
            if entry["files"].get(name[:-3]) != digest(data.decode()):
                prior = space.reason.prior_omission_checkpoint(payload, group_id=key)
                if prior:
                    checkpoint = space.link_pages(prior)
        hashes = {}
        for page in checkpoint:
            name, data = render(space.p.scope, page)
            # A provider rename leaves the inventory fingerprint and stored
            # display title alone. Check the exact bytes of that version.
            if page.origin == "stock" and entry["files"].get(name[:-3]) != digest(
                data.decode()
            ):
                page = replace(page, title=_checkpoint_title(source / name))
                local = (page,)
                name, data = render(space.p.scope, page)
            if (
                not private
                and space.p.scope.provider == "neo4j"
                and entry["files"].get(name[:-3]) != digest(data.decode())
            ):
                # Check only the exact old rendering against the checkpoint
                # and the file. Leave incoming links and original bytes intact.
                data = _older_graph_header(page, data)
            hashes[name[:-3]] = digest(data.decode())
            expected.add(name)
            if not intact(source / name, data):
                raise Held("local generated page changed")
        if hashes != entry["files"] or len(hashes) != len(checkpoint):
            raise Held("changed checkpoint or duplicate page")
        selected = local
        if key in readings:
            selected = assisted_pages(space, key, payload, local, readings[key])
            if [(p.id, p.kind, p.citations, p.tags) for p in selected] != [
                (p.id, p.kind, p.citations, p.tags) for p in local
            ]:
                raise Held("reading changed page provenance")
        if not scratch:
            # Source bodies (including stock Pages) may only refer to their
            # original neighborhood. Only consolidation may join groups.
            targets = {stem + ".md" for stem in hashes}
            for page in space.link_pages(selected):
                _links(page, targets)
        originals.append(local)
        groups.append(selected)
    if {item.name for item in source.iterdir()} != expected:
        raise Held("unexpected file in generated directory")

    def assemble(items) -> tuple[dict[str, bytes], dict[str, int]]:
        library = space.reason.consolidate_references(inventory.evidence, tuple(items))
        pages = space.link_pages(library)
        output = dict(render(space.p.scope, page) for page in pages)
        if len(pages) != len(output):
            raise Held("colliding generated pages")
        if not scratch:
            targets = set(output)
            for page in pages:
                _links(page, targets)
        return output, dict(Counter(page.kind for page in pages))

    result, counts = assemble(groups)
    if not scratch:
        initial = assemble(originals)[0] if readings else result
        if private:
            if (
                publish_library(space.p.vault, initial, space.state, dry_run=True)[
                    "action"
                ]
                != "unchanged"
            ):
                raise Held("settle the local library before delivery")
        elif space.data.get("library"):
            _review_copy(space.state, _library_key(initial), initial, create=False)
    return result, counts


def _library_key(pages: dict[str, bytes]) -> str:
    key: str = digest(
        "".join(name + digest(pages[name].decode()) for name in sorted(pages))
    )
    return key


def verify_library(space: Workspace, inventory) -> None:
    """Do not apply approved links to a missing, stale or edited scratch view."""
    pages, _ = _pages(space, inventory, {}, scratch=True)
    if (
        publish_library(space.p.vault, pages, space.state, dry_run=True)["action"]
        != "unchanged"
    ):
        raise Held("reader collection changed since review")


def refresh_library(space: Workspace, inventory, tasks) -> None:
    """Replace only a fully reconciled view. Keep old scratch links and receipts valid."""
    pages, _ = _pages(space, inventory, {}, tasks=tasks, scratch=True)
    if space.data.get("private_references"):
        publish_library(space.p.vault, pages, space.state)
        space.data["library"] = GENERATED
    else:
        # Earlier releases used the visible directory for checkpoints. Never
        # take it over or move a reference that may have incoming editor links.
        key = _library_key(pages)
        _review_copy(space.state, key, pages, create=True)
        space.data["library"] = "previews/" + key


def _private(path: Path, *, create: bool) -> None:
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    if not private_directory(path):
        raise Held("missing or unsafe private delivery directory")


def _review_copy(state: Path, approval: str, pages: dict[str, bytes], *, create: bool):
    """Keep inspectable, exact bytes outside the vault. Never repair edited copies."""
    root = state / "previews"
    _private(root, create=create)
    review = root / approval
    _private(review, create=create)
    for name, content in pages.items():
        target = review / name
        if create and not os.path.lexists(target):
            atomic_file(state, target, content.decode(), None)
        if not intact(target, content):
            raise Held("preview absent or edited, review again")
    if {item.name for item in review.iterdir()} != pages.keys():
        raise Held("unexpected preview content")


def publish(
    space: Workspace,
    reader,
    vault: Path,
    relative: str,
    *,
    policy: Path | None = None,
    approve: str | None = None,
) -> dict:
    """Run under the workspace lock. Never modify an existing destination."""
    _workspace(space.p)
    _settled(space)
    space.status(verify_history=True)
    inventory = space._live_inventory(reader)
    readings = {}
    if policy is not None:
        from .budget import validated_readings

        readings = validated_readings(space.p, inventory, space.p.external(policy))
    pages, kinds = _pages(space, inventory, readings)
    receipt = space.state / "delivery"
    _private(receipt, create=approve is None)
    result = delivery.plan(vault, relative, pages, receipt)
    if approve is not None and approve != result["approval"]:
        raise Held("delivery approval no longer matches")
    _review_copy(space.state, result["approval"], pages, create=approve is None)
    if token(scan(reader, space.p.scope)) != space.data[
        "checkpoint"
    ] or os.path.lexists(space.stop):
        raise Held("inventory changed or delivery stopped")
    if approve is not None:
        result = delivery.apply(vault, relative, pages, receipt, approve)
    return {
        **result,
        "kinds": kinds,
        "assisted_groups": len(readings),
        "local_groups": len(space.data["completed"]) - len(readings),
    }


def withdraw(space: Workspace, vault: Path, relative: str, approve: str) -> dict:
    """No provider or model access. Use only the exact original delivery receipt."""
    _workspace(space.p)
    return delivery.rollback(vault, relative, space.state / "delivery", approve)

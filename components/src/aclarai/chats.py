"""Local exports are documents, never a remote knowledge or model connection."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

from aclarai_contracts import ChatDigest, Document, Page, from_dict
from aclarai_obsidian import atomic_file, canonical, digest

from .profile import Profile, component, in_vault, private_directory, within
from .publication import _review_copy
from .workflow import Held, check_scratch, fingerprint


def example() -> list[dict]:
    """A small mapped export with an earlier answer outside the selected branch."""

    def turn(parent: str | None, role: str, text: str) -> dict:
        return {
            "parent": parent,
            "message": {
                "author": {"role": role},
                "content": {"content_type": "text", "parts": [text]},
            },
        }

    return [
        {
            "id": "sample-site",
            "title": "Choosing a site",
            "current_node": "c",
            "mapping": {
                "a": turn(
                    None, "user", "Where could a rain garden fit in our schoolyard?"
                ),
                "b": turn(
                    "a",
                    "assistant",
                    "Compare the west lawn with the low spot by the path.",
                ),
                "old": turn("a", "assistant", "A discarded draft."),
                "c": turn(
                    "b",
                    "user",
                    "We chose the west lawn because it is clear of the footpath.",
                ),
            },
        },
        {
            "id": "sample-test",
            "title": "Testing drainage",
            "current_node": "b",
            "mapping": {
                "a": turn(
                    None, "user", "How should we test drainage for the rain garden?"
                ),
                "b": turn(
                    "a",
                    "assistant",
                    "Measure how far the water level drops in one hour. Record the soil conditions too.",
                ),
            },
        },
    ]


def _input(path: Path, p: Profile) -> bytes:
    if (
        path.resolve() != path
        or in_vault(path.parent)
        or within(path, p.state)
        or within(path, p.vault)
        or not stat.S_ISREG(path.lstat().st_mode)
    ):
        raise Held(
            "select an ordinary export outside the workspace state and any vault"
        )
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise Held("select a regular export without links")
        data = stream.read()
        after = os.fstat(stream.fileno())
        if (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (
            len(data),
            after.st_mtime_ns,
            after.st_ctime_ns,
        ) or not os.path.samestat(after, path.lstat()):
            raise Held("export changed during import")
        return data


def _parse(
    p: Profile, files: list[str]
) -> tuple[dict[str, Document], list[str], list[dict]]:
    parser = component("import", "parse_chats")
    incoming: dict[str, Document] = {}
    hashes = []
    unsupported = []
    for number, file in enumerate(files, 1):
        path = Path(file).absolute()
        try:
            raw = _input(path, p)
            docs, skipped = parser.parse_chats(p.scope, raw, path.name)
        except Held:
            raise
        except OSError:
            raise Held(f"cannot read export {number}") from None
        except (ValueError, RecursionError):
            raise Held(
                f"invalid export {number}, check UTF-8, format and unique IDs"
            ) from None
        hashes.append(hashlib.sha256(raw).hexdigest())
        if skipped:
            unsupported.append({"file": number, "records": skipped})
        for doc in docs:
            if incoming.setdefault(doc.ref.source_id, doc) != doc:
                raise Held(
                    "conflicting revisions in this batch, select one per conversation"
                )
    return incoming, hashes, unsupported


@contextmanager
def _locked(p):
    if not private_directory(p.state) or not private_directory(p.vault):
        raise Held("restore the original private state and scratch directories")
    fd = os.open(p.state, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        check_scratch(p)
        if (p.state / "progress.json").exists():
            raise Held("use a separate workspace for chat exports")
        yield
    finally:
        os.close(fd)


def _read(path: Path) -> str:
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_mode & 0o077
        or info.st_nlink != 1
        or info.st_uid != os.getuid()
    ):
        raise Held("unsafe chat checkpoint")
    return path.read_bytes().decode()


def _current(p: Profile) -> tuple[str | None, dict[str, Document]]:
    path = p.state / "current"
    if not os.path.lexists(path):
        if any(p.state.glob("collection-*.json")):
            raise Held("missing chat checkpoint, restore from backup")
        return None, {}
    head = _read(path)
    if head == "empty":
        return None, {}
    if not re.fullmatch("[a-f0-9]{64}", head):
        raise Held("invalid chat checkpoint")
    content = _read(p.state / f"collection-{head}.json")
    if digest(content) != head:
        raise Held("changed chat checkpoint")
    record = json.loads(content)
    docs = from_dict(tuple[Document, ...], record["documents"])
    current = {doc.ref.source_id: doc for doc in docs}
    if (
        record["schema"] != 1
        or not docs
        or len(current) != len(docs)
        or any(doc.ref.scope != p.scope for doc in docs)
    ):
        raise Held("chat checkpoint does not match this workspace")
    return head, current


def _import(p, head, documents, hashes, unsupported, preview, pages) -> str:
    record = canonical(
        {
            "schema": 1,
            "previous": head,
            "inputs": hashes,
            "unsupported": unsupported,
            "documents": tuple(documents[k] for k in sorted(documents)),
        }
    )
    key: str = digest(record)
    path = p.state / f"collection-{key}.json"
    check_scratch(p, bind=True)
    _review_copy(p.vault, preview, pages, create=True)
    pointer = p.state / "current"
    if head is None and not os.path.lexists(pointer):
        # A crash before the first commit must remain distinguishable from
        # a lost pointer after a later import.
        atomic_file(p.state, pointer, "empty", None)
    if os.path.lexists(path):
        if _read(path) != record:
            raise Held("chat revision conflict")
    else:
        atomic_file(p.state, path, record, None)
    atomic_file(p.state, pointer, key, head or "empty")
    return key


def _preview_key(pages: dict[str, bytes]) -> str:
    return fingerprint(
        {n: hashlib.sha256(data).hexdigest() for n, data in pages.items()}
    )


def _render(
    documents: dict[str, Document],
) -> tuple[tuple[ChatDigest, ...], tuple[Page, ...], str, dict[str, bytes]]:
    reason = component("reasoning", "summarize_chats", "synthesize_chats")
    renderer = component("obsidian", "render_chats", "publish_chats")
    chats = reason.summarize_chats(tuple(documents.values()))
    library = reason.synthesize_chats(chats)
    pages = renderer.render_chats(chats, library=library)
    return chats, library, _preview_key(pages), pages


def run(p: Profile, args) -> dict:
    """Keep reader and spending commands out of a local chat workspace."""
    cmd = args.command
    if cmd not in {"preview", "import", "publish", "status", "review"}:
        raise Held("local chats support preview, import, status, review and publish")
    if cmd == "status" and args.verify_history:
        raise Held("evidence history requires the Hindsight reader")
    with _locked(p):
        head, current = _current(p)
        if cmd in {"import", "preview"} and args.files:
            incoming, hashes, unsupported = _parse(p, args.files)
            changed = {
                k for k in incoming.keys() & current.keys() if incoming[k] != current[k]
            }
            report = {
                "new": len(incoming.keys() - current.keys()),
                "revised": len(changed),
                "unchanged": len((incoming.keys() & current.keys()) - changed),
                "unsupported": unsupported,
            }
            if cmd == "preview":
                return report
            if not incoming:
                return {**report, "held": "no supported conversations"}
            if unsupported and not args.skip_unsupported:
                return {
                    **report,
                    "held": "check unsupported records or use --skip-unsupported",
                }
            if changed and not args.update:
                return {
                    **report,
                    "held": "review changed conversations, then use --update",
                }
            current.update(incoming)
        else:
            report = {}
        if not current:
            if cmd == "publish":
                raise Held("import conversations before publishing")
            return {
                "phase": "new",
                "conversations": 0,
                "next": "Run aclarai import FILE. For the sample use aclarai import garden-example.json.",
            }
        chats, library, key, pages = _render(current)
        if cmd == "import" and (report["new"] or report["revised"]):
            head = _import(p, head, current, hashes, unsupported, key, pages)
        elif library and not os.path.lexists(p.vault / "previews" / key):
            # Upgrade a verified 0.4.0 preview without touching its files or
            # replacing the user's published copy. Never repair an edited preview.
            legacy = component("obsidian", "render_chats").render_chats(chats)
            old = _preview_key(legacy)
            if not os.path.lexists(p.vault / "previews" / old):
                raise Held("missing collection preview, restore from backup")
            _review_copy(p.vault, old, legacy, create=False)
            if cmd == "status":
                return {
                    "phase": "upgrade_available",
                    "revision": head,
                    "conversations": len(current),
                    "pages": len(legacy),
                    "preview": f"scratch/previews/{old}/Index.md",
                    "next": "Run aclarai review to prepare summaries, concepts and subjects.",
                }
            if cmd == "publish":
                raise Held(
                    "run aclarai review before publishing the upgraded collection"
                )
            _review_copy(p.vault, key, pages, create=True)
        else:
            _review_copy(p.vault, key, pages, create=False)
        report.update(
            phase="ready",
            conversations=len(current),
            turns=sum(len(doc.passages) for doc in current.values()),
            pages=len(pages),
            summaries=sum(x.kind == "synthesis" for x in library),
            concepts=sum(x.kind == "concept" for x in library),
            subjects=sum(x.kind == "subject" for x in library),
            topics=sum(name.startswith("Topic-") for name in pages),
            revision=head,
            preview=f"scratch/previews/{key}/Index.md",
        )
        if cmd == "publish":
            if args.draft is not None:
                from .synthesis import reviewed_draft

                if not head:
                    raise Held("no current chat collection")
                library = reviewed_draft(p, args.draft, head, key, chats, library)
                report.update(
                    preview=f"scratch/previews/{args.draft}/Index.md", draft=args.draft
                )
            vault = Path(args.vault).absolute()
            if in_vault(vault.parent):
                raise Held("select the vault root instead of a folder inside it")
            if any(within(vault, d) or within(d, vault) for d in (p.state, p.vault)):
                raise Held("keep the output vault separate from scratch and state")
            publisher = component("obsidian", "publish_chats")
            report.update(
                publisher.publish_chats(
                    vault, chats, p.state, dry_run=args.dry_run, library=library
                )
            )
        else:
            report["next"] = (
                "Review the preview beside your profile, then run aclarai publish --vault Vault."
            )
        return report

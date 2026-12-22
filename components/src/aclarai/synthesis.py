"""Explicit, bounded chat writing. Existing imports and reader profiles never opt in."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import Path

from aclarai_contracts import Page
from aclarai_obsidian import atomic_file, canonical, digest

from .chats import _current, _locked, _preview_key, _read, _render
from .profile import Profile, component
from .publication import _review_copy
from .workflow import Held


def prepare_draft(
    profile: str | Path, *, complete: Callable[[str], str], limit: int
) -> dict[str, object]:
    """Use a trusted, explicitly supplied writer. The caller controls cost and transport.

    A prompt includes source text and speakers. The caller must authorize that
    disclosure. No model access occurs in review, publication or replay.
    """
    p = Profile.load(profile)
    if p.scope.provider != "chats":
        raise Held("use the separate reviewed reader workflow")
    with _locked(p):
        head, documents = _current(p)
        if not head:
            raise Held("import conversations before requesting drafts")
        chats, local, base, original = _render(documents)
        _review_copy(p.vault, base, original, create=False)
        responses = []

        def record(prompt: str) -> str:
            value = complete(prompt)
            if not isinstance(value, str):
                raise Held("expected a text response")
            responses.append(value)
            return value

        pages = component("reasoning", "write_chats").write_chats(
            chats, local, complete=record, limit=limit
        )
        output = component("obsidian", "render_chats").render_chats(
            chats, library=pages
        )
        content = canonical(
            {
                "revision": head,
                "base": base,
                "responses": responses,
                "rendered": _preview_key(output),
            }
        )
        approval = digest(content)
        private = p.state / f"draft-{approval}.json"
        if not os.path.lexists(private):
            atomic_file(p.state, private, content, None)
        if _read(private) != content:
            raise Held("changed draft")
        _review_copy(p.vault, approval, output, create=True)
        return {
            "approval": approval,
            "preview": f"scratch/previews/{approval}/Index.md",
            "calls": len(responses),
            "pages": len(output),
            "revision": head,
        }


def reviewed_draft(
    p: Profile, approval: str, head: str, base: str, chats, local
) -> tuple[Page, ...]:
    if not re.fullmatch("[a-f0-9]{64}", approval):
        raise Held("use a reviewed draft digest")
    raw = _read(p.state / f"draft-{approval}.json")
    if digest(raw) != approval:
        raise Held("changed writing approval")
    record = json.loads(raw)
    if (
        record["revision"] != head
        or record["base"] != base
        or len(record["responses"]) != len(local)
    ):
        raise Held("draft does not match this collection")
    responses = iter(record["responses"])
    pages: tuple[Page, ...] = component("reasoning", "write_chats").write_chats(
        chats, local, complete=lambda _: next(responses), limit=len(local)
    )
    output = component("obsidian", "render_chats").render_chats(chats, library=pages)
    if _preview_key(output) != record["rendered"]:
        raise Held("draft no longer renders as reviewed")
    _review_copy(p.vault, approval, output, create=False)
    return pages

"""One foreground publisher. Hindsight notifications are wake-ups only."""

from __future__ import annotations

import os
import re
from pathlib import Path
from time import monotonic, sleep

from . import drafts
from .event_queue import Inbox, inbox
from .handoff import Handoff, independent
from .incremental import exclusive
from .onboarding import SetupError
from .profile import component, within
from .sync import Session, _read, step
from .webhook import listen

DAY = 24 * 60 * 60
COALESCE = 1.0
PAUSED = {"phase": "paused", "current": False, "external_calls": 0, "external_spend": 0}


def _key(session: Session) -> bytes:
    path = independent(session.args.webhook_secret_file)
    profile = session.profile
    inputs = [session.path]
    if isinstance(profile, Handoff):
        inputs.extend(
            Path(profile.settings[k]) for k in ("manifest", "binding", "token_file")
        )
    else:
        profile.external(path)
        inputs.append(Path(profile.connection["token_file"]))
        if session.campaign:
            inputs.append(session.campaign_path)
    if (
        within(path, session.state)
        or within(path, session.vault)
        or any(within(path, p) for p in inputs)
    ):
        raise SetupError("use_a_separate_webhook_secret")
    secret = drafts.private_file(path, 1026).removesuffix(b"\n").removesuffix(b"\r")
    if not re.fullmatch(rb"[!-~]{32,1024}", secret):
        raise SetupError("invalid_webhook_secret_file")
    return secret


def _running(session: Session) -> bool:
    if os.path.lexists(session.stop):
        return False
    if _read(session.auth) != session.binding:
        raise SetupError("restart_after_sync_approval_change")
    return True


def _wait(session: Session, queue: Inbox, daily: float, retry: float) -> str:
    """Only local stop and approval checks while idle. No reader polling."""
    due = monotonic() + retry if retry else daily
    reason = "retry" if retry else "daily"
    while _running(session):
        now = monotonic()
        if now >= due:
            return reason
        delay = min(1.0, due - now)
        if reason != "daily":
            sleep(delay)
        elif queue.wake.wait(delay):
            # Bound the wait from the first notification even in a steady stream.
            due = min(daily, monotonic() + COALESCE)
            reason = "event"
    return "paused"


def consume(session: Session, queue: Inbox, emit) -> dict[str, object]:
    """Only settle events visible before a verified, complete scan began."""
    trigger = "startup"
    daily = monotonic() + DAY
    retry = 0
    cycles = 0
    while _running(session):
        through, pending = queue.snapshot()
        started = monotonic()
        # At the next turn boundary let a newly arrived source join the rotation.
        session.args.incoming = queue.wake.is_set
        result = step(session.args, session.path, session.state, session.binding)
        phase = result["phase"]
        if phase in ("current", "partial") and result.get("enabled"):
            # A screened partial view can be committed with ineligible groups.
            # Their counts remain visible. Redelivery cannot change eligibility.
            queue.complete(through)
            if started >= daily:
                daily = started + DAY
        result.update(trigger=trigger, events=pending)
        cycles += 1
        if phase in ("held", "paused") or (
            session.args.cycles and cycles >= session.args.cycles
        ):
            return result
        emit(result)
        if phase == "catching_up":
            trigger = "catching_up"
            continue
        retry = min(300, max(2, 2 * retry)) if phase == "retry" else 0
        trigger = _wait(session, queue, daily, retry)
        if trigger == "paused":
            break
    return PAUSED.copy()


def serve(args, path: Path, state: Path, emit) -> dict[str, object]:
    with exclusive(state):
        session = Session(args, path, state)
        if not _running(session):
            return PAUSED.copy()
        session.prepare()
        session.check()
        secret = _key(session)
        scope = session.profile.scope
        pages = not isinstance(
            session.profile, Handoff
        ) and session.profile.connection.get("pages", True)
        verify = component("hindsight", "verify_completion").verify_completion
    trigger = "retain.completed" if args.on_retain else "consolidation.completed"
    with inbox(session.root) as queue:

        def deliver(body: bytes, signature: str):
            receipt = verify(
                body,
                signature,
                secret=secret,
                bank=scope.workspace,
                trigger=trigger,
                pages=pages,
            )
            if receipt is not None:
                if not _running(session):
                    raise RuntimeError("listener paused")
                queue.accept(receipt)

        with listen(args.webhook_port, deliver):
            return consume(session, queue, emit)

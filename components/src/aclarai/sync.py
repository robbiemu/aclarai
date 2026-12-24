"""Opt-in, foreground Hindsight publication. Never follow an unapproved path."""

from __future__ import annotations

import contextlib
import math
import os
import time
from pathlib import Path
from time import time as wall_time
from typing import Any

from aclarai_contracts import Scope
from aclarai_obsidian import (
    Conflict,
    atomic_file,
    canonical,
    publish_updates,
    render_updates,
    update_target,
)

from . import drafts
from .batches import Readings, batch_status
from .handoff import Handoff, independent, load
from .incremental import checked_handoff, exclusive, screened_reader
from .onboarding import SetupError
from .profile import Profile, within
from .publication import _library_key, _review_copy, _workspace
from .sync_library import ReaderUpdates, ScreenedUpdates
from .workflow import Held, check_scratch, fingerprint


class _SourceRecheckFailed(RuntimeError):
    """Keep source failures distinct from publication's file validation errors."""


def _record(data) -> str:
    text: str = canonical({"data": data, "checksum": fingerprint(data)})
    return text


def _read(path) -> dict[str, Any]:
    record = load(path)
    if canonical(record) != _record(record["data"]):
        raise Held("damaged sync binding")
    data: dict[str, Any] = record["data"]
    return data


def _location(path, state) -> dict[str, object]:
    return {"schema": 1, "profile": str(path), "state": str(state)}


def _pin(path, state):
    # The locator only authorizes looking for the independent receipt. A bad
    # profile must never redirect a running publisher to a different bank.
    locator = path.with_name("." + path.name + ".updates")
    if os.path.lexists(locator):
        if _read(locator) != _location(path, state):
            raise Held("profile locator changed")
    else:
        with os.fdopen(
            os.open(locator, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as file:
            file.write(_record(_location(path, state)).encode())
            file.flush()
            os.fsync(file.fileno())


def _locate(path, args) -> Path:
    independent(path.parent)
    locator = path.with_name("." + path.name + ".updates")
    if os.path.lexists(locator):
        data = _read(locator)
        state = independent(data["state"])
        if data != _location(path, state):
            raise Held("invalid sync locator")
        return state
    if args.run:
        raise SetupError("sync_requires_an_approved_preview")
    if args.status or args.revoke:
        raise SetupError("no_sync_approval")
    independent(path)
    if args.screened:
        return Handoff.read(path).state
    profile = Profile.load(path)
    _workspace(profile)
    profile.validate_connection()
    drafts.directory(profile.state, create=True)
    return profile.state


class Session:
    """One locked pass. Nothing in the vault supplies evidence or approval."""

    def __init__(self, args, path, state):
        self.args = args
        self.path = path
        self.state = state
        self.stop = state / "STOP"
        self.root = state / "updates"
        self.vault = Path(args.vault)
        drafts.directory(self.root, create=not (args.run or args.status or args.revoke))
        self.auth = self.root / "authorization.json"
        self.binding: dict = _read(self.auth) if os.path.lexists(self.auth) else {}
        self.campaign = None
        if self.binding and (
            self.binding["destination"] != fingerprint(str(self.vault))
            or self.binding["profile"] != str(self.path)
            or self.binding["screened"] != args.screened
        ):
            raise SetupError("use_the_original_sync_profile_and_vault")
        if args.run and not self.active:
            raise SetupError("sync_requires_an_approved_preview")
        if args.revoke:
            if not self.binding:
                raise SetupError("no_sync_approval")
            # Cancelling authority is a local decision. Damage or loss of the
            # remote folder must never leave permission to publish in force.
            self.target = self.binding["target"]
            return
        self.target = update_target(self.vault)
        if self.binding and self.binding["target"] != self.target:
            raise Conflict("vault identity changed")
        if within(state, self.vault) or within(self.vault, state):
            raise Held("keep the destination outside the workspace")

    @property
    def active(self) -> bool:
        return bool(self.binding and self.binding["status"] == "approved")

    def _save(self, data):
        old = _record(self.binding) if self.binding else None
        atomic_file(self.root, self.auth, _record(data), old)
        self.binding = data

    def _profile(self) -> Profile | Handoff:
        independent(self.path)
        if self.args.screened:
            return checked_handoff(self.path, self.state)
        profile = Profile.load(self.path)
        _workspace(profile)
        profile.validate_connection()
        check_scratch(profile)
        if (
            profile.state != self.state
            or within(profile.vault, self.vault)
            or within(self.vault, profile.vault)
        ):
            raise Held("profile state or scratch changed")
        return profile

    def _identity(self, profile) -> str:
        return fingerprint(
            [
                "sync-v1",
                str(self.path),
                self.target,
                profile.identity
                if self.args.screened
                else [
                    profile.scope,
                    str(profile.vault),
                    str(profile.state),
                    profile.connection,
                    profile.incorporation,
                ],
                fingerprint(self.campaign) if self.campaign else None,
            ]
        )

    def _running(self):
        if os.path.lexists(self.stop):
            raise Held("updates paused")

    def check(self):
        self._running()
        if self._identity(self._profile()) != self.identity:
            raise Held("sync profile changed")
        if self.binding and _read(self.auth) != self.binding:
            raise Held("approval changed")
        if self.args.run and _locate(self.path, self.args) != self.state:
            raise Held("workspace locator changed")
        if self.campaign and load(self.campaign_path, 64 * 1024**2) != self.campaign:
            raise Held("campaign changed")

    def readings(self, inv) -> Readings:
        if not self.campaign:
            return {}
        if not isinstance(self.profile, Profile):
            raise Held("no API campaign in screened mode")
        from .budget import matching_readings

        return matching_readings(self.profile, inv, self.campaign)

    def _install(self, pages, *, dry=True, guard=None) -> dict[str, Any]:
        return publish_updates(
            self.vault,
            pages,
            self.root,
            target=self.target,
            dry_run=dry,
            guard=guard,
            refresh_only=self.active or self.args.run or self.args.revoke and not dry,
        )

    def revoke(self) -> dict[str, object]:
        if self.binding["status"] != "revoked":
            self._save({**self.binding, "status": "revoked"})
        try:
            return self.offline(revoke=True)
        except (OSError, ValueError):
            return {
                "phase": "revoked",
                "current": False,
                "enabled": False,
                "held": 1,
                "reason": "withdrawal_unverified_check_folder_and_receipts",
            }

    def _visibility(
        self, *, staged=None, suspended=False, refreshed=False
    ) -> dict[str, Any]:
        """One replaceable progress snapshot, never an authorization source."""
        path = self.root / "refresh.json"
        previous = None
        info: dict[str, Any] = {}
        try:
            if os.path.lexists(path):
                saved = _read(path)
                previous = _record(saved)
                if saved["target"] == self.target:
                    info = saved
            if staged is not None:
                info = {
                    "target": self.target,
                    "staged": staged,
                    "last_refresh": int(wall_time())
                    if refreshed
                    else info.get("last_refresh"),
                }
                if previous != _record(info):
                    atomic_file(self.root, path, _record(info), previous)
        except (ValueError, OSError, TypeError, KeyError):
            # Missing diagnostics must never block a withdrawal.
            info = {}
        count = staged if staged is not None else info.get("staged")
        return {
            "staged": count,
            "published": 0 if suspended else count,
            "awaiting_publication": count if suspended else 0,
            "last_refresh": info.get("last_refresh"),
        }

    def offline(self, *, suspend=False, revoke=False) -> dict[str, object]:
        """A missing receipt must never grant ownership of a folder."""
        empty = render_updates(Scope("hindsight", "updates"), (), suspended=True)
        report = self._install(empty)
        missing = report["action"] == "create"
        if missing and (self.active or revoke):
            raise Conflict("approved folder or receipt missing")
        if (suspend or revoke) and not missing and self.binding:
            if suspend:
                self._running()
            report = self._install(
                empty, dry=False, guard=self._running if suspend else None
            )
        suspended = missing or report["action"] == "unchanged" or suspend or revoke
        return {
            **self._visibility(suspended=suspended),
            "phase": "revoked" if revoke else "status",
            "enabled": self.active,
            "current": False,
            "suspended": suspended,
            "changed": report["changed"],
            "index": report["index"],
        }

    def catching_up(self, summary) -> dict[str, object]:
        if self.args.run:
            self.offline(suspend=True)
            summary.update(
                self._visibility(staged=summary["staged"], suspended=True),
                suspended=True,
            )
        return {**summary, "phase": "catching_up", "current": False}

    def finish(self, version, pages, kinds, summary, verify) -> dict[str, object]:
        self.check()
        report = self._install(pages)
        if self.active and report["action"] == "create":
            raise Conflict("approved folder missing")
        approval = fingerprint([self.identity, version, _library_key(pages)])
        result = {**summary, **report, "kinds": kinds, "current": False}
        if not self.args.run:
            if self.args.approve is not None and self.args.approve != approval:
                raise SetupError("sync_preview_changed_review_again")
            _review_copy(self.root, approval, pages, create=self.args.approve is None)
            verify()
            if self.args.approve is None:
                return {**result, "phase": "preview", "approval": approval}
            _pin(self.path, self.state)
            self._save(
                {
                    "status": "pending",
                    "profile": str(self.path),
                    "target": self.target,
                    "destination": fingerprint(str(self.vault)),
                    "screened": self.args.screened,
                    "identity": self.identity,
                    "approval": approval,
                    "campaign": str(self.campaign_path) if self.campaign else None,
                }
            )
        elif report["action"] == "unchanged":
            verify()

        def recheck():
            # The publisher classifies ValueError and OSError as destination
            # conflicts. A changing source should retry on the next poll.
            try:
                verify()
            except Exception as exc:
                raise _SourceRecheckFailed from exc

        try:
            result.update(self._install(pages, dry=False, guard=recheck))
        except _SourceRecheckFailed as exc:
            raise Held("source recheck failed during publication") from exc
        if not self.args.run:
            self._save({**self.binding, "status": "approved"})
        partial = any(
            summary.get(k) for k in ("missing", "held", "blocked", "deferred")
        )
        return {
            **result,
            **self._visibility(staged=summary["staged"], refreshed=True),
            "phase": "partial" if partial else "current",
            "enabled": True,
            "current": not partial,
            "suspended": False,
        }

    def prepare(self):
        """Bind the approved source before opening a reader or event listener."""
        self.profile = self._profile()
        campaign = (
            self.binding["campaign"] if self.args.run else self.args.reviewed_campaign
        )
        if campaign:
            if isinstance(self.profile, Handoff):
                raise Held("no API campaign in screened mode")
            self.campaign_path = self.profile.external(Path(campaign).absolute())
            self.campaign = load(self.campaign_path, 64 * 1024**2)
            if not self.campaign:
                raise Held("empty campaign")
        self.identity = self._identity(self.profile)
        if self.args.run and self.binding["identity"] != self.identity:
            raise Held("sync authorization changed")

    def reconcile(self) -> dict[str, object]:
        if self.args.revoke:
            return self.revoke()
        if self.args.status:
            from .event_queue import counts

            return {
                **self.offline(),
                **counts(self.root),
                "batching": batch_status(
                    self.state, getattr(self.args, "facts_per_batch", None)
                ),
            }
        if os.path.lexists(self.stop):
            return {"phase": "paused", "current": False}
        try:
            self.prepare()
            if isinstance(self.profile, Handoff):
                space = ScreenedUpdates(self, self.profile)
                space.data = space.read()
                return space.cycle(screened_reader(space), self.args.batch)
            with self.profile.connect() as reader:
                return ReaderUpdates(self).cycle(reader, self.args.batch)
        except Exception:
            if self.args.screened:
                with contextlib.suppress(OSError, ValueError):
                    drafts.suspend(self.state)
            if os.path.lexists(self.stop):
                return {"phase": "paused", "current": False}
            if self.args.run and self.active:
                self.offline(suspend=True)
            raise


def _pass(args, path, state, binding=None) -> dict[str, object]:
    with exclusive(state):
        try:
            session = Session(args, path, state)
            if binding is not None and session.binding != binding:
                raise SetupError("restart_after_sync_approval_change")
            return session.reconcile()
        except (Held, Conflict):
            if args.run and os.path.lexists(state / "STOP"):
                return {"phase": "paused", "current": False}
            raise


def step(args, path, state, binding=None) -> dict[str, object]:
    try:
        status = _pass(args, path, state, binding)
    except BlockingIOError:
        status = {"phase": "retry", "reason": "busy", "current": False}
    except Conflict:
        status = {
            "phase": "held",
            "reason": "check_folder_and_receipts",
            "current": False,
        }
    except SetupError:
        raise
    except Exception:
        status = {
            "phase": "retry",
            "reason": "check_source_profile_and_state",
            "current": False,
        }
    return {**status, "external_calls": 0, "external_spend": 0}


def execute(args, emit) -> dict[str, object]:
    port = getattr(args, "webhook_port", None)
    secret = getattr(args, "webhook_secret_file", None)
    if (
        (args.follow and not args.run)
        or (
            port is not None
            and (
                not args.run
                or args.follow
                or not secret
                or not 1 <= port <= 65535
                or args.interval is not None
            )
        )
        or (port is None and (secret is not None or getattr(args, "on_retain", False)))
        or (
            args.reviewed_campaign
            and (args.screened or args.run or args.status or args.revoke)
        )
        or not 1 <= args.batch <= (32 if args.screened else 512)
        or not 1 <= args.seconds <= 360
        or args.cycles < 0
        or (
            args.interval is not None
            and (not math.isfinite(args.interval) or args.interval < 1)
        )
    ):
        raise SetupError("invalid_sync_controls_see_help")
    path = Path(args.profile).absolute()
    state = _locate(path, args)
    cycles = 0
    try:
        if port is not None:
            from .events import serve

            try:
                return serve(args, path, state, emit)
            except BlockingIOError as exc:
                raise SetupError("sync_workspace_or_listener_busy") from exc
        while True:
            result = step(args, path, state)
            cycles += 1
            if (
                result["phase"] in {"paused", "held"}
                or (args.cycles and cycles >= args.cycles)
                or (not args.follow and result["phase"] != "catching_up")
            ):
                return result
            emit(result)
            if result["phase"] != "catching_up":
                until = time.monotonic() + (args.interval or 60)
                while time.monotonic() < until and not os.path.lexists(state / "STOP"):
                    time.sleep(max(0, min(0.25, until - time.monotonic())))
    except KeyboardInterrupt:
        return {
            "phase": "paused",
            "current": False,
            "external_calls": 0,
            "external_spend": 0,
        }

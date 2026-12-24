"""Campaign identity, durable reservations and recovery for optional synthesis."""

from __future__ import annotations

import fcntl
import math
import os
import re
import secrets
import sqlite3
import stat
import time
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

from .api_policy import (
    INPUT,
    MAX_OUTPUT,
    OUTPUT,
    input_bound,
    reserve_cost,
    validate_response,
)
from .profile import Profile, private_directory
from .workflow import Held, check_workspace_lock, fingerprint

if TYPE_CHECKING:
    from .budget import _Manifest

# Only a new, exclusively created file gets this schema. Older and damaged
# ledgers must be reconciled separately, even if they appear to be empty.
_SCHEMA = (
    "CREATE TABLE identity(id INTEGER PRIMARY KEY CHECK(id=1), nonce TEXT NOT NULL)",
    """CREATE TABLE campaign(
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), digest TEXT NOT NULL, binding TEXT NOT NULL,
        next REAL NOT NULL CHECK(next>=0), job_count INTEGER NOT NULL CHECK(job_count>=0))""",
    """CREATE TABLE jobs(
        id TEXT PRIMARY KEY NOT NULL, state TEXT NOT NULL
            CHECK(state IN ('unknown','blocked','throttled','done')),
        charge INTEGER NOT NULL CHECK(charge>=0),
        attempts INTEGER NOT NULL CHECK(attempts BETWEEN 1 AND 3),
        flight TEXT NOT NULL UNIQUE, input_cap INTEGER NOT NULL,
        ready REAL NOT NULL DEFAULT 0,
        input_tokens INTEGER, output_tokens INTEGER, result TEXT,
        provider_receipt TEXT UNIQUE, result_digest TEXT,
        validated INTEGER NOT NULL DEFAULT 0 CHECK(validated IN (0,1)),
        CHECK((state='throttled')=(charge=0)),
        CHECK((state='done')=(result IS NOT NULL)),
        CHECK((state='done')=(provider_receipt IS NOT NULL)),
        CHECK((state='done')=(result_digest IS NOT NULL)),
        CHECK(validated=0 OR state='done'))""",
)


def _file_id(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if (
        not private_directory(path.parent)
        or not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or info.st_mode & 0o077
    ):
        raise Held("unsafe campaign ledger")
    return info.st_dev, info.st_ino


@contextmanager
def _witness_dir(state: Path, *, initialize=False):
    """Never follow a replacement directory or read witness contents."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        parent = os.open(state, flags)
        try:
            name = "spending-witnesses"
            if initialize:
                with suppress(FileExistsError):
                    os.mkdir(name, mode=0o700, dir_fd=parent)
                os.fsync(parent)
            directory = os.open(name, flags, dir_fd=parent)
            try:
                info = os.fstat(directory)
                if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
                    raise Held("unsafe dispatch witness directory")
                yield directory
            finally:
                os.close(directory)
        finally:
            os.close(parent)
    except OSError:
        raise Held("missing or unsafe dispatch witness") from None


def _witnesses(state: Path, expected: set[str], *, initialize=False) -> None:
    with _witness_dir(state, initialize=initialize) as directory:
        if set(os.listdir(directory)) != expected:
            raise Held("dispatch witnesses disagree with ledger")
        for name in expected:
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o400
                or info.st_nlink != 1
                or info.st_size
            ):
                raise Held("unsafe dispatch witness")


@contextmanager
def estimate_lock(profile: Profile):
    """Serialize the ledger bind and split hint even outside a Workspace."""
    profile.state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not private_directory(profile.state):
        raise Held("private state directory required")
    path = profile.state / "estimate.lock"
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Held("another estimate is in progress") from None
        check_workspace_lock(path, fd)
        yield
    finally:
        os.close(fd)


def bind(profile: Profile, manifest: _Manifest, *, initialize=False) -> _Manifest:
    """Bind an estimate or check it against an existing campaign without dispatch."""
    if initialize:
        profile.state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(
        Ledger(
            profile.state / "spending.sqlite",
            manifest,
            _bind=True,
            _initialize=initialize,
        )
    ):
        return manifest


class UnreservedPlanChanged(Held):
    """The caller may estimate a replacement but cannot reuse the approval."""


class Ledger:
    """One flight per campaign. Unknown bills retain the full reservation."""

    @classmethod
    def for_run(cls, profile: Profile, manifest) -> Ledger:
        """Bind in place and retain the verified handle throughout approval and use."""
        return cls(profile.state / "spending.sqlite", manifest, _bind=True)

    def __init__(self, path, manifest, *, _bind=False, _initialize=False):
        fields = {k: v for k, v in manifest.items() if k != "digest"}
        if fingerprint(fields) != manifest.get("digest"):
            raise Held("manifest changed")
        bare = not _bind and "campaign" not in manifest
        self.simulated = manifest.get("transport") == "simulation"
        if not self.simulated and (bare or manifest.get("transport") != "openai"):
            raise Held("a bound campaign is required")
        policy = manifest["policy"]
        rate = policy["max_requests_per_minute"]
        ceiling = policy["ceiling_usd"]
        if (
            type(rate) is not int
            or not 1 <= rate <= 60
            or not isinstance(ceiling, str)
            or not re.fullmatch(r"[0-9]{1,6}\.[0-9]{2}", ceiling)
        ):
            raise Held("invalid spending policy")
        self.effort = policy.get("reasoning_effort", "none")
        self.limit = int(ceiling.replace(".", "")) * 10_000_000
        self.period = 60 / rate
        self.jobs = frozenset(manifest["requests"])
        self.bare = bare
        self.prompt_hashes = dict(manifest.get("prompt_hashes", {}))
        self.bounds = dict(manifest.get("input_bounds", {}))
        if (
            len(self.jobs) != len(manifest["requests"])
            or (not self.simulated or "prompt_hashes" in manifest)
            and self.prompt_hashes.keys() != self.jobs
            or (not self.simulated or "input_bounds" in manifest)
            and self.bounds.keys() != self.jobs
            or any(type(b) is not int or b <= 0 for b in self.bounds.values())
        ):
            raise Held("missing approved prompt policy")
        self._verified: tuple[int, int] | None = None
        self._flight: str | None = None
        self.path = Path(path)
        if not private_directory(self.path.parent):
            raise Held("private campaign directory required")
        try:
            # Bare, simulation-only fixtures can use temporary ledgers. A real
            # campaign is created only by an explicit initializing estimate.
            fresh = (_initialize or bare) and not os.path.lexists(self.path)
            if fresh:
                if "campaign" in manifest:
                    raise Held("missing campaign ledger")
                if not bare:
                    _witnesses(self.path.parent, set(), initialize=True)
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                os.close(os.open(self.path, flags, 0o600))
            self.file_id = _file_id(self.path)
            self.db = sqlite3.connect(
                self.path.as_uri() + "?mode=rw", uri=True, isolation_level=None
            )
            try:
                self.db.execute("PRAGMA synchronous=FULL")
                with self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    self._verify_file()
                    self._bind(fields, fresh, bare, _initialize)
                manifest.update(fields, digest=self.digest)
            except BaseException:
                self.close()
                raise
        except (OSError, sqlite3.Error):
            raise Held("missing or invalid campaign ledger") from None

    def _bind(self, fields, fresh, bare, initialize):
        if fresh:
            for sql in _SCHEMA:
                self.db.execute(sql)
            self.db.execute(
                "INSERT INTO identity VALUES(1,?)", (secrets.token_hex(24),)
            )
        else:
            schema = self.db.execute(
                "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL"
            )
            if {row[0] for row in schema} != set(_SCHEMA) or self.db.execute(
                "PRAGMA quick_check"
            ).fetchall() != [("ok",)]:
                raise Held("unrecognized or damaged campaign ledger")

        identity = self.db.execute("SELECT nonce FROM identity WHERE id=1").fetchone()
        if (
            not identity
            or not isinstance(identity[0], str)
            or not re.fullmatch("[0-9a-f]{48}", identity[0])
        ):
            raise Held("missing campaign identity")
        self.nonce: str = identity[0]

        def binding(digest: str) -> str:
            return fingerprint([str(self.path), self.file_id, self.nonce, digest])

        if not bare:
            campaign = fingerprint([str(self.path), self.file_id, self.nonce])
            if fields.setdefault("campaign", campaign) != campaign:
                raise Held("campaign identity changed")
        self.digest = fingerprint(fields)
        if fresh:
            self.db.execute(
                "INSERT INTO campaign VALUES(1,?,?,0,0)",
                (self.digest, binding(self.digest)),
            )
        else:
            row = self.db.execute(
                "SELECT digest,binding,next,job_count FROM campaign WHERE singleton=1"
            ).fetchone()
            if (
                not row
                or row[1] != binding(row[0])
                or row[3] != self.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            ):
                raise Held("missing campaign or incomplete accounting")
            if row[0] != self.digest:
                if row[2:] != (0, 0):
                    raise Held("campaign scope, rates or inputs changed")
                if not initialize:
                    raise UnreservedPlanChanged(
                        "campaign scope, rates or inputs changed"
                    )
                # Even going from A to B and back to A invalidates A's approval.
                self.nonce = secrets.token_hex(24)
                fields["campaign"] = fingerprint(
                    [str(self.path), self.file_id, self.nonce]
                )
                self.digest = fingerprint(fields)
                self.db.execute("UPDATE identity SET nonce=?", (self.nonce,))
                self.db.execute(
                    "UPDATE campaign SET digest=?,binding=?",
                    (self.digest, binding(self.digest)),
                )

        self._audit(full=True)

    def _record(self, marker: str) -> None:
        # Append before the SQL commit. A crash between the two leaves a
        # conspicuous mismatch, never a refundable or retryable reservation.
        if self.simulated:
            return
        with _witness_dir(self.path.parent) as directory:
            flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL
            fd = os.open(marker, flags, 0o400, dir_fd=directory)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            os.fsync(directory)

    def _stamp(self) -> tuple[int, int]:
        version = self.db.execute("PRAGMA data_version").fetchone()[0]
        return self.db.total_changes, version

    def _audit(self, *, full=False, replay=None) -> float:
        current = self.db.execute(
            """SELECT next FROM campaign,identity WHERE digest=? AND nonce=?
               AND binding=? AND job_count=(SELECT COUNT(*) FROM jobs)""",
            (
                self.digest,
                self.nonce,
                fingerprint([str(self.path), self.file_id, self.nonce, self.digest]),
            ),
        ).fetchone()
        if not current:
            raise Held("campaign or ledger changed")
        # Rehash all text on open, review and outside writes. Otherwise load
        # only the requested replay, while checking all accounting metadata.
        full = full or self._verified != self._stamp()
        expected: set[str] = set()
        done: set[str] = set()
        latest = 0.0
        for row in self.db.execute(
            """SELECT id,state,flight,attempts,input_cap,ready,charge,input_tokens,
                      output_tokens,provider_receipt,result_digest,validated,
                      CASE WHEN ? OR id=? THEN result END FROM jobs""",
            (full, replay),
        ):
            (
                job,
                state,
                flight,
                attempts,
                cap,
                ready,
                charge,
                src,
                out,
                receipt,
                integrity,
                valid,
                result,
            ) = row
            if (
                job not in self.jobs
                or type(attempts) is not int
                or not 1 <= attempts <= (3 if self.simulated else 1)
                or type(charge) is not int
                or type(cap) is not int
                or cap <= 0
                or self.bounds.get(job, cap) != cap
                or type(ready) is not float
                or not math.isfinite(ready)
                or (ready != 0 if state == "unknown" else ready < self.period)
                or not isinstance(flight, str)
                or not re.fullmatch("[0-9a-f]{32}", flight)
            ):
                raise Held("invalid reservation or rate")
            latest = max(latest, ready)
            if state == "done":
                if (
                    type(src) is not int
                    or not 0 < src <= cap
                    or type(out) is not int
                    or not 0 < out <= MAX_OUTPUT
                    or charge != src * INPUT + out * OUTPUT
                    or not isinstance(receipt, str)
                    or not re.fullmatch("[0-9a-f]{64}", receipt)
                    or (full or job == replay)
                    and (
                        not isinstance(result, str)
                        or not result.strip()
                        or fingerprint(
                            [self.digest, job, charge, src, out, receipt, result]
                        )
                        != integrity
                    )
                ):
                    raise Held("changed campaign receipt")
                done.add(job)
            elif (
                any(v is not None for v in (src, out, receipt, integrity))
                or (state == "throttled" and (not self.simulated or charge != 0))
                or (
                    state != "throttled" and charge != cap * INPUT + MAX_OUTPUT * OUTPUT
                )
            ):
                raise Held("invalid unresolved charge")
            if not self.simulated:
                expected.add(fingerprint([self.digest, job, flight, cap]))
                if state != "unknown":
                    expected.add(
                        fingerprint([self.digest, job, flight, state, ready, integrity])
                    )
                if valid:
                    expected.add(
                        fingerprint([self.digest, job, "validated", integrity])
                    )
        if current[0] != latest or self.total() > self.limit:
            raise Held("campaign pacing or ceiling changed")
        if not self.bare:
            _witnesses(self.path.parent, expected)
        if not self.simulated:
            drafts = {
                n.removesuffix(".draft.json")
                for n in os.listdir(self.path.parent)
                if n.endswith(".draft.json")
            }
            if drafts - done:
                raise Held("orphan campaign draft")
        return latest

    @contextmanager
    def _checked(self, **audit):
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self._verify_file()
                yield self._audit(**audit)
                self._verified = self._stamp()
        except (sqlite3.Error, OSError):
            raise Held("campaign accounting unavailable") from None

    def close(self) -> None:
        self.db.close()

    def _verify_file(self) -> None:
        if _file_id(self.path) != self.file_id:
            raise Held("campaign ledger replaced")

    def check_path(self) -> None:
        """Recheck both the file and the outstanding reservation after preflight."""
        if self._flight:
            with self._checked():
                self._pending(self._flight)
        else:
            try:
                self._verify_file()
            except OSError:
                raise Held("missing campaign ledger") from None

    def _pending(self, flight: str) -> None:
        if not self.db.execute(
            "SELECT 1 FROM jobs WHERE state='unknown' AND flight=?", (flight,)
        ).fetchone():
            raise Held("reservation lost")

    def total(self) -> int:
        total: int = self.db.execute(
            "SELECT COALESCE(SUM(charge),0) FROM jobs"
        ).fetchone()[0]
        return total

    def validated(self, job: str) -> None:
        """Mark only after the separate citation and draft checks succeeded."""
        with self._checked(replay=job):
            row = self.db.execute(
                "SELECT validated,result_digest FROM jobs WHERE id=? AND state='done'",
                (job,),
            ).fetchone()
            if not row:
                raise Held("no settled result to validate")
            if not row[0]:
                self.db.execute("UPDATE jobs SET validated=1 WHERE id=?", (job,))
                self._record(fingerprint([self.digest, job, "validated", row[1]]))

    def canary_ready(self, job: str) -> bool:
        with self._checked(replay=job):
            return (
                self.db.execute(
                    "SELECT 1 FROM jobs WHERE id=? AND state='done' AND validated=1",
                    (job,),
                ).fetchone()
                is not None
            )

    def canary_receipt(self, job: str) -> str:
        with self._checked(replay=job):
            row = self.db.execute(
                "SELECT result_digest FROM jobs WHERE id=? AND state='done' AND validated=1",
                (job,),
            ).fetchone()
            if not row:
                raise Held("validated canary required")
            return fingerprint([self.digest, row[0]])

    def reviewed_results(self) -> dict[str, str]:
        """Read only a fully validated campaign. This cannot reserve or dispatch."""
        with self._checked(full=True):
            results = dict(
                self.db.execute(
                    "SELECT id, result FROM jobs WHERE state='done' AND validated=1"
                )
            )
            if self.simulated or not self.jobs or results.keys() != self.jobs:
                raise Held("complete validated API campaign required")
            return results

    def reserve(self, job: str, prompt: str, now: float) -> tuple[str | None, float]:
        bound = input_bound(prompt)
        if (
            job not in self.jobs
            or (self.prompt_hashes and self.prompt_hashes[job] != fingerprint(prompt))
            or self.bounds.get(job, bound) != bound
        ):
            raise Held("job or prompt outside campaign")
        with self._checked(replay=job) as earliest:
            row = self.db.execute(
                "SELECT state,attempts,result FROM jobs WHERE id=?", (job,)
            ).fetchone()
            if row and row[0] == "done":
                return row[2], 0
            if self.db.execute(
                "SELECT 1 FROM jobs WHERE state IN ('unknown','blocked')"
            ).fetchone():
                raise Held("reconcile outstanding charge or billing stop before retry")
            if row and row[1] >= 3:
                raise Held("throttle retry limit")
            if earliest > now:
                return None, earliest - now
            cap = reserve_cost(prompt)
            if self.total() + cap > self.limit:
                raise Held("spending ceiling")
            flight = secrets.token_hex(16)
            if row:
                self.db.execute(
                    "UPDATE jobs SET state='unknown', charge=?, attempts=attempts+1,flight=?,input_cap=?,ready=0 WHERE id=?",
                    (cap, flight, bound, job),
                )
                self.db.execute(
                    "UPDATE campaign SET next=(SELECT MAX(ready) FROM jobs)"
                )
            else:
                self.db.execute(
                    "INSERT INTO jobs(id,state,charge,attempts,flight,input_cap) VALUES(?,'unknown',?,1,?,?)",
                    (job, cap, flight, bound),
                )
                self.db.execute("UPDATE campaign SET job_count=job_count+1")
            self._record(fingerprint([self.digest, job, flight, bound]))
            self._flight = flight
            return None, 0

    def invoke(self, job, prompt, send, stop, clock=time.time, sleep=time.sleep) -> str:
        self.last_input_tokens = 0
        while True:
            if os.path.lexists(stop):
                raise Held("stopped")
            cached, wait = self.reserve(job, prompt, clock())
            if cached is not None:
                return cached
            if wait:
                sleep(min(wait, 1))
                continue
            flight = self._flight
            try:
                if not flight or os.path.lexists(stop):
                    raise Held("stopped or missing reservation")
                self.check_path()
                status, body = send(prompt)
                with self._checked():
                    self._pending(flight)
                    ready = float(clock() + self.period)
                    self.db.execute("UPDATE campaign SET next=?", (ready,))
                    state, integrity = "blocked", None
                    if (
                        self.simulated
                        and status == 429
                        and body == {"error": {"code": "rate_limit_exceeded"}}
                    ):
                        state = "throttled"
                        update = self.db.execute(
                            "UPDATE jobs SET charge=0,state='throttled',ready=? WHERE id=? AND state='unknown' AND flight=?",
                            (ready, job, flight),
                        )
                    elif status == 200:
                        answer, src, out, charge = validate_response(
                            body, prompt, self.effort
                        )
                        provider_id = body.get("id")
                        if self.simulated and provider_id is None:
                            provider_id = "simulation-" + job
                        if type(provider_id) is not str or not re.fullmatch(
                            r"[a-zA-Z0-9_-]{1,256}", provider_id
                        ):
                            raise Held("missing provider receipt")
                        receipt = fingerprint(provider_id)
                        integrity = fingerprint(
                            [self.digest, job, charge, src, out, receipt, answer]
                        )
                        state = "done"
                        update = self.db.execute(
                            """UPDATE jobs SET charge=?,state='done',input_tokens=?,
                               output_tokens=?,result=?,provider_receipt=?,result_digest=?,ready=?
                               WHERE id=? AND state='unknown' AND flight=?""",
                            (
                                charge,
                                src,
                                out,
                                answer,
                                receipt,
                                integrity,
                                ready,
                                job,
                                flight,
                            ),
                        )
                    else:
                        update = self.db.execute(
                            "UPDATE jobs SET state='blocked',ready=? WHERE id=? AND state='unknown' AND flight=?",
                            (ready, job, flight),
                        )
                    if update.rowcount != 1:
                        raise Held("lost reservation")
                    if state == "throttled":
                        continue
                    self._record(
                        fingerprint([self.digest, job, flight, state, ready, integrity])
                    )
                    if state == "done":
                        self.last_input_tokens = src
                        return answer
            except Exception:
                raise Held(
                    "dispatch held; inspect local ledger before resuming"
                ) from None
            finally:
                self._flight = None
            raise Held("provider refused request; reconcile before resuming")

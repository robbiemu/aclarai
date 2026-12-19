"""Optional provider-only synthesis. The estimate path has no API or secret access."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from aclarai_contracts import Evidence, Inventory, Ref, Scope, to_dict
from aclarai_obsidian import canonical

from .profile import Profile, component
from .workflow import Held, fingerprint, revision, scan, token, work

# Integer nanodollars per token. Reconfirm the chosen rates before any approval.
MODEL = "gpt-5-mini"
INPUT = 250
OUTPUT = 2000
MAX_OUTPUT = 1024
FIELDS = ["text", "conditions"]
SCREEN = re.compile(
    r"(?i)https?://|\b\S+@\S+\.\S+|\[\[|<!--|(?:password|secret|api[_ -]?key|bearer|token)\s*[:= ]|sk-[a-z0-9_-]{10,}|hindsight-generated|(?:/Users/|/home/)"
)
SAMPLE = {
    "model": MODEL,
    "ceiling_usd": "1.00",
    "max_requests_per_minute": 6,
    "required_tag": "synthetic",
}


class _Manifest(TypedDict):
    scope: dict[str, object]
    snapshot: str
    policy: dict[str, object]
    fields: list[str]
    exclusions: dict[str, int]
    model: str
    eligible_calls: int
    requests: list[str]
    canary: list[str]
    max_concurrency: int
    max_throttle_retries: int
    input_tokens_estimate: int
    output_tokens_estimate: int
    input_tokens_reserved: int
    output_tokens_reserved: int
    price_usd_per_million: dict[str, float]
    estimated_usd_range: list[str]
    ceiling_usd: str
    authorized_usd: str
    human_screening_required: bool
    digest: NotRequired[str]
    campaign: NotRequired[str]


_Tasks = dict[str, tuple[str, tuple[Evidence, ...], str]]


def _policy(plan) -> int:
    if set(plan) != set(SAMPLE) or plan["model"] != MODEL:
        raise Held("unrecognized model or policy")
    if not isinstance(plan["required_tag"], str) or not plan["required_tag"].strip():
        raise Held("select one explicit egress eligibility tag")
    if (
        type(plan["max_requests_per_minute"]) is not int
        or not 1 <= plan["max_requests_per_minute"] <= 60
    ):
        raise Held("invalid rate")
    if not re.fullmatch(r"[0-9]{1,6}\.\d{2}", plan["ceiling_usd"]):
        raise Held("use a nonnegative dollar amount with cents")
    return int(plan["ceiling_usd"].replace(".", "")) * 10_000_000


def _keyed_prompt(records: tuple[Evidence, ...]) -> str | None:
    # Reuse the exact model prompt. Only the two screened strings and ordinal
    # positions enter the API request, never source references or editor data.
    prompts: list[str] = []

    class Captured(Exception):
        pass

    def capture(text: str) -> None:
        prompts.append(text)
        raise Captured

    try:
        component("reasoning", "synthesize").synthesize(records, model=capture)
    except Captured:
        return (
            "Use three distinct statements. Start the test with an action verb such as "
            "Compare, Measure, Repeat or Vary. Specify the intervention and what to observe.\n"
            + prompts[0]
        )
    except ValueError:
        return None
    return None


def prepare(inv: Inventory, plan) -> tuple[_Manifest, _Tasks]:
    limit = _policy(plan)
    if inv.scope.provider != "hindsight" or not inv.complete:
        raise Held("requires verified Hindsight evidence")
    tasks: _Tasks = {}
    excluded: dict[str, int] = {}

    def exclude(reason: str) -> None:
        excluded[reason] = excluded.get(reason, 0) + 1

    for name, records in work(inv):
        if not name.startswith("source/"):
            exclude("already derived or stock")
            continue
        # work() yields Pages only under the page/ prefix.
        records = cast(tuple[Evidence, ...], records)
        if not all(
            e.valid
            and e.kind == "fact"
            and "hindsight-generated" not in e.tags
            and e.ref.scope == inv.scope
            and plan["required_tag"] in e.tags
            for e in records
        ):
            exclude("source missing explicit eligibility tag")
            continue
        if any(SCREEN.search(getattr(e, f)) for f in FIELDS for e in records):
            exclude("possible sensitive data or embedded link")
            continue
        prompt = _keyed_prompt(records)
        if not prompt:
            exclude("insufficient or oversized input")
            continue
        job = fingerprint([name, revision(records), prompt, MODEL, MAX_OUTPUT])
        tasks[job] = (name, records, prompt)
    sizes = [len(p.encode()) for _, _, p in tasks.values()]
    likely = sum(math.ceil(n / 3) + 32 for n in sizes)
    upper = sum(n + 1024 for n in sizes)
    count = len(sizes)

    def usd(n: int) -> str:
        return f"{n / 1e9:.9f}"

    manifest: _Manifest = {
        "scope": to_dict(inv.scope),
        "snapshot": token(inv),
        "policy": plan,
        "fields": FIELDS,
        "exclusions": excluded,
        "model": MODEL,
        "eligible_calls": count,
        "requests": sorted(tasks),
        "canary": sorted(tasks)[:1],
        "max_concurrency": 1,
        "max_throttle_retries": 2,
        "input_tokens_estimate": likely,
        "output_tokens_estimate": count * 384,
        "input_tokens_reserved": upper,
        "output_tokens_reserved": count * MAX_OUTPUT,
        "price_usd_per_million": {"input": INPUT / 1000, "output": OUTPUT / 1000},
        "estimated_usd_range": [
            usd(likely * INPUT + count * 384 * OUTPUT),
            usd(upper * INPUT + count * MAX_OUTPUT * OUTPUT),
        ],
        "ceiling_usd": usd(limit),
        "authorized_usd": "0.00",
        "human_screening_required": True,
    }
    manifest["digest"] = fingerprint(manifest)
    return manifest, tasks


def estimate(profile: Profile, reader, plan: Path) -> _Manifest:
    manifest, _ = prepare(scan(reader, profile.scope), json.loads(plan.read_bytes()))
    return bind(profile, manifest, initialize=True)


def bind(profile: Profile, manifest: _Manifest, *, initialize=False) -> _Manifest:
    state = profile.state
    if initialize:
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = state / "spending.sqlite"
    if (
        not state.is_dir()
        or state.resolve() != state
        or state.stat().st_mode & 0o077
        or state.stat().st_uid != os.getuid()
        or path.is_symlink()
        or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1))
        or not initialize
        and not path.exists()
    ):
        raise Held("missing or unsafe campaign ledger")
    db = sqlite3.connect(path)
    try:
        if initialize:
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS identity(id INTEGER PRIMARY KEY CHECK (id=1), nonce TEXT)"
                )
                db.execute(
                    "INSERT OR IGNORE INTO identity VALUES(1,hex(randomblob(24)))"
                )
        row = db.execute("SELECT nonce FROM identity WHERE id=1").fetchone()
        if not row:
            raise Held("missing campaign identity")
        manifest["campaign"] = fingerprint([str(path), row[0]])
        manifest.pop("digest")
        manifest["digest"] = fingerprint(manifest)
        return manifest
    except sqlite3.Error:
        raise Held("invalid campaign ledger") from None
    finally:
        db.close()


def _request(prompt: str, key_file: Path) -> tuple[int, object]:
    """Single attempt. No redirects, proxy environment, retries or tools."""

    info = key_file.lstat()
    if (
        not key_file.is_absolute()
        or not key_file.is_file()
        or key_file.is_symlink()
        or info.st_mode & 0o077
        or info.st_uid != os.getuid()
    ):
        raise Held("unsafe secret reference")
    conn = http.client.HTTPSConnection("api.openai.com", timeout=60)
    try:
        body = {
            "model": MODEL,
            "input": prompt,
            "store": False,
            "max_output_tokens": MAX_OUTPUT,
            "reasoning": {"effort": "minimal"},
            "text": {"format": {"type": "json_object"}},
        }
        conn.request(
            "POST",
            "/v1/responses",
            canonical(body).encode(),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + key_file.read_text().strip(),
            },
        )
        response = conn.getresponse()
        return response.status, json.loads(response.read(1_000_000))
    finally:
        conn.close()


class Ledger:
    """One database per approved campaign. Unsettled dispatches retain their reservation."""

    def __init__(self, path, manifest):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.limit = _policy(manifest["policy"])
        self.period = 60 / manifest["policy"]["max_requests_per_minute"]
        self.db.executescript("""
          PRAGMA synchronous=FULL;
          CREATE TABLE IF NOT EXISTS campaign(singleton INTEGER PRIMARY KEY CHECK(singleton=1), digest TEXT, next REAL);
          CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, state TEXT, charge INTEGER, attempts INTEGER,
             input_tokens INTEGER, output_tokens INTEGER, result TEXT);
        """)
        self.db.execute(
            "INSERT OR IGNORE INTO campaign VALUES(1,?,0)", (manifest["digest"],)
        )
        if (
            self.db.execute("SELECT digest FROM campaign").fetchone()[0]
            != manifest["digest"]
        ):
            raise Held("campaign scope, rates or inputs changed")

    def close(self) -> None:
        self.db.close()

    def total(self) -> int:
        total: int = self.db.execute(
            "SELECT COALESCE(SUM(charge),0) FROM jobs"
        ).fetchone()[0]
        return total

    def reserve(self, job: str, prompt: str, now: float) -> tuple[str | None, float]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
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
            wait = self.db.execute("SELECT next FROM campaign").fetchone()[0] - now
            if wait > 0:
                return None, wait
            cap = (len(prompt.encode()) + 1024) * INPUT + MAX_OUTPUT * OUTPUT
            if self.total() + cap > self.limit:
                raise Held("spending ceiling")
            self.db.execute(
                "INSERT OR REPLACE INTO jobs VALUES(?, 'unknown', ?, ?, NULL,NULL,NULL)",
                (job, cap, 1 if not row else row[1] + 1),
            )
            self.db.execute("UPDATE campaign SET next=?", (now + self.period,))
            return None, 0
        finally:
            self.db.commit()

    def invoke(self, job, prompt, send, stop, clock=time.time, sleep=time.sleep) -> str:
        while True:
            if stop.exists():
                raise Held("stopped")
            cached, wait = self.reserve(job, prompt, clock())
            if cached is not None:
                return cached
            if wait:
                sleep(min(wait, 1))
                continue
            try:
                status, body = send(prompt)
                if (
                    status == 429
                    and "usage" not in body
                    and "output" not in body
                    and body.get("error", {}).get("code") == "rate_limit_exceeded"
                ):
                    self.db.execute(
                        "UPDATE jobs SET charge=0,state='throttled' WHERE id=?", (job,)
                    )
                    continue
                if status != 200:
                    self.db.execute(
                        "UPDATE jobs SET state='blocked' WHERE id=?", (job,)
                    )
                    raise Held("provider refused request")
                usage = body["usage"]
                src, out = usage["input_tokens"], usage["output_tokens"]
                if (
                    type(src) is not int
                    or type(out) is not int
                    or not 0 < src <= len(prompt.encode()) + 1024
                    or not 0 < out <= MAX_OUTPUT
                    or usage.get("total_tokens", src + out) != src + out
                    or body["status"] != "completed"
                ):
                    raise Held("ambiguous usage or incomplete response")
                (answer,) = [
                    p["text"]
                    for m in body["output"]
                    if m["type"] == "message"
                    for p in m["content"]
                    if p["type"] == "output_text"
                ]
                if not isinstance(answer, str) or not answer:
                    raise Held("empty response")
                self.db.execute(
                    "UPDATE jobs SET charge=?,state='done',input_tokens=?,output_tokens=?,result=? WHERE id=?",
                    (src * INPUT + out * OUTPUT, src, out, answer, job),
                )
                return answer
            except Exception:
                # Errors are deliberately opaque. A timeout can still have been billed.
                raise Held(
                    "dispatch held; inspect local ledger before resuming"
                ) from None


def check_draft(result: str) -> None:
    """Hold vacuous drafts before the canary can unlock further dispatches.

    This conservative screen does not establish factual correctness. A person
    still needs to inspect the actual observation and the suggested experiment.
    """
    reading = json.loads(result)
    sections = [
        reading[key].strip().casefold().rstrip(".")
        for key in ("interpretation", "uncertainty", "test")
    ]
    if len(set(sections)) != len(sections) or not re.match(
        r"(?:adapt|add|alter|assign|audit|blind|change|check|collect|compare|conduct|control|count|disable|enable|evaluate|examine|exclude|hold|include|inject|introduce|isolate|log|match|measure|monitor|observe|omit|randomi[sz]e|record|remove|repeat|replace|replicate|rerun|run|sample|simulate|split|test|track|vary|verify|withhold)\b",
        sections[-1],
    ):
        raise Held(
            "draft lacks a distinct, action-led test; inspect the recorded result"
        )


def run_approved(
    profile, reader, plan, approval, key_file, stage, *, transport=None
) -> dict[str, int]:
    """Explicit future canary or bulk. No publication or private-note input here."""
    manifest, tasks = prepare(scan(reader, profile.scope), plan)
    bind(profile, manifest)
    try:
        profile.external(key_file)
    except ValueError:
        raise Held("unsafe secret reference") from None
    expected = {
        "manifest": manifest["digest"],
        "stage": stage,
        "fields": FIELDS,
        "scope": manifest["scope"],
        "model": MODEL,
        "ceiling_usd": plan["ceiling_usd"],
        "screened": True,
    }
    if stage not in {"canary", "bulk"} or canonical(expected) != canonical(approval):
        raise Held("separate matching signed-off scope and spending decision required")
    if not tasks:
        raise Held("no eligible material")
    state = profile.state

    ledger = Ledger(state / "spending.sqlite", manifest)
    try:
        jobs = manifest["canary"] if stage == "canary" else manifest["requests"]
        if (
            stage == "bulk"
            and not ledger.db.execute(
                "SELECT 1 FROM jobs WHERE state='done' AND id=?",
                (manifest["canary"][0],),
            ).fetchone()
        ):
            raise Held("check completed canary first")

        def dispatch(text: str) -> tuple[int, object]:
            # Also revalidate after any delay, including explicit throttle retries.
            if (
                token(scan(reader, profile.scope)) != manifest["snapshot"]
                or (state / "STOP").exists()
            ):
                raise Held("scope changed or campaign stopped")
            profile.external(key_file)
            if transport is not None:
                response: tuple[int, object] = transport(text)
                return response
            return _request(text, key_file)

        for job in jobs:
            name, records, prompt = tasks[job]
            if token(scan(reader, profile.scope)) != manifest["snapshot"]:
                raise Held("scope changed; reconcile campaign")
            result = ledger.invoke(
                job,
                prompt,
                dispatch,
                state / "STOP",
            )
            drafts = component("reasoning", "synthesize").synthesize(
                records, group_id=name, model=lambda _, reading=result: reading
            )
            check_draft(result)
            # Local candidates only. The reviewed workflow must confirm currentness before use.
            from aclarai_obsidian import atomic_file

            target = state / (job + ".draft.json")
            atomic_file(
                state,
                target,
                canonical(drafts),
                target.read_text() if target.exists() else None,
            )
        return {"completed": len(jobs), "accounted_nanodollars": ledger.total()}
    finally:
        ledger.close()


def example() -> _Manifest:
    """A local illustration with no profile, credentials, database or API access."""
    scope = Scope("hindsight", "synthetic-preview", ("synthetic",))
    sample = Evidence(
        Ref(scope, "example", "one", "1"),
        "A display stayed green because silent sensors were missing from the count.",
        tags=scope.tags,
    )
    return prepare(Inventory(scope, (sample,)), SAMPLE)[0]


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))

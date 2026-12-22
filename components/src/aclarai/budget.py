"""Optional provider-only synthesis. The estimate path has no API or secret access."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import stat
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

from aclarai_contracts import Evidence, Inventory, Ref, Scope, to_dict
from aclarai_obsidian import canonical

from .api_policy import (
    INPUT,
    MAX_OUTPUT,
    MODEL,
    OUTPUT,
    input_bound,
    request_settings,
    reserve_cost,
)
from .profile import Profile, component, intact
from .spending import Ledger, bind
from .workflow import Held, fingerprint, revision, scan, token, work

FIELDS = ["text", "conditions"]
SCREEN = re.compile(
    r"(?i)https?://|\b\S+@\S+\.\S+|\[\[|<!--|(?:password|secret|api[_ -]?key|bearer|token)\s*[:= ]|sk-[a-z0-9_-]{10,}|(?:hindsight|aclarai)-generated|(?:/Users/|/home/)"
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
    request_settings: dict[str, object]
    transport: str
    canary_reserved_usd: str
    fits_ceiling: bool
    eligible_calls: int
    requests: list[str]
    prompt_hashes: dict[str, str]
    input_bounds: dict[str, int]
    inventory_holds: int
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
    if (
        not isinstance(plan, dict)
        or set(plan) - {"reasoning_effort"} != set(SAMPLE)
        or plan["model"] != MODEL
        or plan.get("reasoning_effort", "none") not in ("none", "low")
    ):
        raise Held("unrecognized model or policy")
    if not isinstance(plan["required_tag"], str) or not plan["required_tag"].strip():
        raise Held("select one explicit egress eligibility tag")
    if (
        type(plan["max_requests_per_minute"]) is not int
        or not 1 <= plan["max_requests_per_minute"] <= 60
    ):
        raise Held("invalid rate")
    if not isinstance(plan["ceiling_usd"], str) or not re.fullmatch(
        r"[0-9]{1,6}\.[0-9]{2}", plan["ceiling_usd"]
    ):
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


def prepare(
    inv: Inventory, plan, *, simulation: bool = False
) -> tuple[_Manifest, _Tasks]:
    limit = _policy(plan)
    if type(simulation) is not bool:
        raise Held("invalid transport")
    options = request_settings(plan.get("reasoning_effort", "none"))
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
            and not {"hindsight-generated", "aclarai-generated"}.intersection(e.tags)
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
        job = fingerprint([name, revision(records), prompt, options])
        tasks[job] = (name, records, prompt)
    sizes = [len(p.encode()) for _, _, p in tasks.values()]
    likely = sum(math.ceil(n / 3) + 32 for n in sizes)
    upper = sum(input_bound(job[-1]) for job in tasks.values())
    reserved = sum(reserve_cost(job[-1]) for job in tasks.values())
    count = len(sizes)

    def usd(n: int) -> str:
        return f"{n / 1e9:.9f}"

    manifest: _Manifest = {
        "scope": to_dict(inv.scope),
        "snapshot": token(inv),
        "policy": dict(plan),
        "fields": list(FIELDS),
        "exclusions": excluded,
        "model": MODEL,
        "request_settings": options,
        "transport": "simulation" if simulation else "openai",
        "canary_reserved_usd": usd(reserve_cost(tasks[min(tasks)][-1]) if tasks else 0),
        "fits_ceiling": reserved <= limit,
        "eligible_calls": count,
        "requests": sorted(tasks),
        "prompt_hashes": {
            job: fingerprint(text) for job, (_, _, text) in tasks.items()
        },
        "input_bounds": {job: input_bound(text) for job, (_, _, text) in tasks.items()},
        "inventory_holds": len(inv.holds),
        "canary": sorted(tasks)[:1],
        "max_concurrency": 1,
        "max_throttle_retries": 2 if simulation else 0,
        "input_tokens_estimate": likely,
        "output_tokens_estimate": count * 384,
        "input_tokens_reserved": upper,
        "output_tokens_reserved": count * MAX_OUTPUT,
        "price_usd_per_million": {"input": INPUT / 1000, "output": OUTPUT / 1000},
        "estimated_usd_range": [
            usd(likely * INPUT + count * 384 * OUTPUT),
            usd(reserved),
        ],
        "ceiling_usd": plan["ceiling_usd"],
        "authorized_usd": "0.00",
        "human_screening_required": True,
    }
    manifest["digest"] = fingerprint(manifest)
    return manifest, tasks


def summary(profile: Profile, reader, plan: Path) -> dict[str, object]:
    """Count a selected scope. No campaign state, secret lookup or remote inference."""
    policy = _strict_json(plan.read_bytes())
    _policy(policy)
    inventory = scan(reader, profile.scope)
    if token(scan(reader, profile.scope)) != token(inventory):
        raise Held("inventory changed during estimate")
    manifest, _ = prepare(inventory, policy)
    # Allowlist. Never log the policy tag, bank, private identifiers, hashes,
    # transport details, excerpts, source-derived headings or exclusion samples.
    return {
        "facts": sum(e.kind == "fact" for e in inventory.evidence),
        "observations": sum(e.kind == "observation" for e in inventory.evidence),
        "stock_pages": len(inventory.pages),
        "source_groups": sum(name.startswith("source/") for name, _ in work(inventory)),
        "held_records": len(inventory.holds),
        "model": MODEL,
        "eligible_calls": manifest["eligible_calls"],
        "exclusions": manifest["exclusions"],
        "input_tokens_estimate": manifest["input_tokens_estimate"],
        "output_tokens_estimate": manifest["output_tokens_estimate"],
        "input_tokens_reserved": manifest["input_tokens_reserved"],
        "output_tokens_reserved": manifest["output_tokens_reserved"],
        "canary_reserved_usd": manifest["canary_reserved_usd"],
        "estimated_usd_range": manifest["estimated_usd_range"],
        "fits_ceiling": manifest["fits_ceiling"],
        "ceiling_usd": manifest["ceiling_usd"],
        "authorized_usd": "0.00",
    }


def estimate(
    profile: Profile, reader, plan: Path, *, simulation: bool = False
) -> _Manifest:
    """Never opens an API credential. Require two matching authorized inventories."""
    policy = _strict_json(plan.read_bytes())
    _policy(policy)
    inventory = scan(reader, profile.scope)
    if token(scan(reader, profile.scope)) != token(inventory):
        raise Held("inventory changed during estimate")
    manifest, _ = prepare(inventory, policy, simulation=simulation)
    return bind(profile, manifest, initialize=True)


@dataclass(frozen=True)
class ProjectKey:
    """Trusted runtime reference. The loader takes no arguments and returns no metadata."""

    alias: str
    load: Callable[[], str] = field(repr=False)

    def binding(self) -> str:
        if (
            not isinstance(self.alias, str)
            or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", self.alias)
            or self.alias.startswith("sk-")
            or not callable(self.load)
        ):
            raise Held("invalid project key reference")
        return fingerprint(["project-key", self.alias])


def _reference(profile: Profile, key_file: Path | ProjectKey) -> None:
    """The provider's own reader file must never be used as a payment credential."""
    if isinstance(key_file, ProjectKey):
        key_file.binding()
        return
    profile.external(key_file)
    for setting in ("token_file", "password_file"):
        if name := profile.connection.get(setting):
            source = Path(name)
            if key_file == source or (
                source.exists() and key_file.exists() and source.samefile(key_file)
            ):
                raise Held("use a separate OpenAI project credential")


def _key_id(path: Path, info: os.stat_result) -> str:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or info.st_mode & 0o077
        or not 0 < info.st_size <= 8192
    ):
        raise Held("unsafe secret reference")
    return fingerprint(
        [
            str(path),
            info.st_dev,
            info.st_ino,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_size,
        ]
    )


def _reference_id(key_file: Path | ProjectKey) -> str:
    if isinstance(key_file, ProjectKey):
        return key_file.binding()
    return _key_id(key_file, key_file.lstat())


def _read_key(key_file: Path | ProjectKey, reference: str | None = None) -> str:
    if isinstance(key_file, ProjectKey):
        if reference != key_file.binding():
            raise Held("changed project key reference")
        try:
            secret = key_file.load()
        except Exception:
            raise Held("project key unavailable") from None
        if not isinstance(secret, str) or not re.fullmatch(
            r"sk-(?!admin-)[a-zA-Z0-9._-]{20,500}", secret
        ):
            raise Held("expected a project key")
        return secret
    if not key_file.is_absolute() or key_file.resolve() != key_file:
        raise Held("unsafe secret reference")
    try:
        with os.fdopen(
            os.open(key_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as stream:
            info = os.fstat(stream.fileno())
            opened = _key_id(key_file, info)
            if reference is not None and reference != opened:
                raise Held("provider reference changed")
            key = stream.read(8193)
            if opened != _key_id(key_file, os.fstat(stream.fileno())):
                raise Held("provider reference changed")
        if len(key) != info.st_size or not re.fullmatch(
            rb"sk-proj-[a-zA-Z0-9_-]{20,}(?:\r?\n)?", key
        ):
            raise Held("invalid credential format")
        return key.decode("ascii").rstrip()
    except OSError:
        raise Held("credential unavailable") from None


def _strict_json(message: str | bytes) -> Any:
    def unique(pairs) -> dict:
        obj = dict(pairs)
        if len(pairs) != len(obj):
            raise Held("ambiguous provider response")
        return obj

    def reject(_value):
        raise Held("nonfinite value in provider response")

    return json.loads(message, object_pairs_hook=unique, parse_constant=reject)


def _request(
    prompt: str,
    key_file: Path | ProjectKey,
    reference: str | None = None,
    effort: str = "none",
) -> tuple[int, object]:
    """Single attempt. No redirects, environment proxy, implicit cache writes or tools."""
    input_bound(prompt)
    body = canonical(dict(request_settings(effort), input=prompt)).encode()
    key = _read_key(key_file, reference)
    conn = http.client.HTTPSConnection("api.openai.com", timeout=60)
    try:
        conn.request(
            "POST",
            "/v1/responses",
            body,
            {"Content-Type": "application/json", "Authorization": "Bearer " + key},
        )
        response = conn.getresponse()
        raw = response.read(1_000_001)
        if len(raw) > 1_000_000:
            raise Held("oversized provider response")

        return response.status, _strict_json(raw)
    finally:
        conn.close()


def check_draft(result: str) -> None:
    """Hold vacuous drafts before the canary can unlock further dispatches.

    This conservative screen does not establish factual correctness. A person
    still needs to inspect the actual observation and the suggested experiment.
    """
    reading = _strict_json(result)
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


def _drafts(records, name: str, result: str) -> bytes:
    pages = component("reasoning", "synthesize").synthesize(
        records, group_id=name, model=lambda _: result
    )
    check_draft(result)
    draft: str = canonical(pages)
    return draft.encode("utf-8")


def validated_readings(
    profile: Profile, inventory: Inventory, policy_path: Path
) -> dict[str, str]:
    """Recheck all returned readings against the current campaign and private drafts."""
    manifest, tasks = prepare(inventory, _strict_json(policy_path.read_bytes()))
    with closing(Ledger.for_run(profile, manifest)) as ledger:
        results = ledger.reviewed_results()
    readings: dict[str, str] = {}
    for job, (name, records, _) in tasks.items():
        result = results[job]
        if not intact(
            profile.state / (job + ".draft.json"), _drafts(records, name, result)
        ):
            raise Held("draft changed, review locally")
        readings[name] = result
    return readings


def matching_readings(
    profile: Profile, inventory: Inventory, manifest: _Manifest
) -> dict[str, str]:
    """Reuse individual, unchanged jobs from one fully reviewed campaign.

    The *original* manifest must still bind to its ledger. Recomputing the job
    IDs under that exact policy pins the group, evidence, prompt and settings.
    A new snapshot can subtract or add groups without transferring an approval.
    This path has no dispatch, key lookup or budget initialization.
    """
    if (
        manifest.get("scope") != to_dict(profile.scope)
        or inventory.scope != profile.scope
        or not manifest.get("campaign")
        or manifest.get("transport") != "openai"
        or manifest.get("model") != MODEL
    ):
        raise Held("expected the original reviewed campaign for this scope")
    with closing(Ledger.for_run(profile, manifest.copy())) as ledger:
        reviewed = ledger.reviewed_results()
    _, tasks = prepare(inventory, manifest["policy"])
    readings = {}
    for job in reviewed.keys() & tasks.keys():
        name, records, prompt = tasks[job]
        value = reviewed[job]
        if manifest["prompt_hashes"][job] != fingerprint(prompt) or not intact(
            profile.state / (job + ".draft.json"), _drafts(records, name, value)
        ):
            raise Held("matching campaign draft changed")
        readings[name] = value
    return readings


def run_approved(
    profile, reader, plan, approval, key_file, stage, *, transport=None
) -> dict[str, int | str]:
    """Explicit future canary or bulk. No publication or private-note input here."""
    manifest, tasks = prepare(
        scan(reader, profile.scope), plan, simulation=transport is not None
    )
    if manifest["inventory_holds"]:
        raise Held("reconcile inventory holds before spending")
    try:
        _reference(profile, key_file)
    except ValueError:
        raise Held("unsafe secret reference") from None
    if not tasks:
        raise Held("no eligible material")

    state = profile.state
    with closing(Ledger.for_run(profile, manifest)) as ledger:
        expected = {
            "manifest": manifest["digest"],
            "stage": stage,
            "fields": FIELDS,
            "scope": manifest["scope"],
            "model": MODEL,
            "ceiling_usd": plan["ceiling_usd"],
            "screened": True,
        }
        if stage == "bulk" and transport is None:
            expected["canary_receipt"] = ledger.canary_receipt(manifest["canary"][0])
        if stage not in {"canary", "bulk"} or canonical(expected) != canonical(
            approval
        ):
            raise Held(
                "separate matching signed-off scope and spending decision required"
            )
        jobs = manifest["canary"] if stage == "canary" else manifest["requests"]
        if stage == "bulk" and not ledger.canary_ready(manifest["canary"][0]):
            raise Held("check completed canary first")

        key_id: str | None = None

        def dispatch(text: str) -> tuple[int, object]:
            # Also revalidate after any delay, including explicit throttle retries.
            if token(scan(reader, profile.scope)) != manifest[
                "snapshot"
            ] or os.path.lexists(state / "STOP"):
                raise Held("scope changed or campaign stopped")
            _reference(profile, key_file)
            if key_id is not None and key_id != _reference_id(key_file):
                raise Held("provider reference changed")
            ledger.check_path()
            effort = plan.get("reasoning_effort", "none")
            if request_settings(effort) != manifest["request_settings"]:
                raise Held("request policy changed")
            if transport is not None:
                response: tuple[int, object] = transport(text)
                return response
            return _request(text, key_file, key_id, effort)

        for job in jobs:
            name, records, prompt = tasks[job]
            if token(scan(reader, profile.scope)) != manifest["snapshot"]:
                raise Held("scope changed; reconcile campaign")
            if os.path.lexists(state / "STOP"):
                raise Held("campaign stopped")
            if transport is None and key_id is None and not ledger.canary_ready(job):
                from aclarai_obsidian import atomic_file

                try:
                    key_id = _reference_id(key_file)
                except OSError:
                    raise Held("credential unavailable") from None
                # Validate on an opened descriptor before creating a binding
                # or reserving a flight. Read again immediately before dispatch.
                _read_key(key_file, key_id)
                account = state / "spending-reference"
                if not os.path.lexists(account):
                    if ledger.total() != 0:
                        raise Held("missing provider reference binding")
                    atomic_file(state, account, key_id, None)
                if not intact(account, key_id.encode()):
                    raise Held("provider reference changed, reconcile campaign")
            result = ledger.invoke(
                job,
                prompt,
                dispatch,
                state / "STOP",
            )
            encoded = _drafts(records, name, result)
            # Local candidates only. Verify again before reviewed delivery.
            from aclarai_obsidian import atomic_file

            target = state / (job + ".draft.json")
            if not os.path.lexists(target) and not ledger.canary_ready(job):
                atomic_file(state, target, encoded.decode(), None)
            if not intact(target, encoded):
                raise Held("draft changed, review locally")
            ledger.validated(job)
        receipt: dict[str, int | str] = {
            "completed": len(jobs),
            "accounted_nanodollars": ledger.total(),
        }
        if stage == "canary" and transport is None:
            receipt["canary_receipt"] = ledger.canary_receipt(manifest["canary"][0])
        return receipt


def example() -> _Manifest:
    """A local illustration with no profile, credentials, database or API access."""
    scope = Scope("hindsight", "synthetic-preview", ("synthetic",))
    sample = Evidence(
        Ref(scope, "example", "one", "1"),
        "A display stayed green because silent sensors were missing from the count.",
        tags=scope.tags,
    )
    return prepare(Inventory(scope, (sample,)), SAMPLE, simulation=True)[0]


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))

"""Private incremental profile and frozen campaign verification. No service access."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Self
from urllib.parse import urlsplit

from aclarai_contracts import Scope

from .drafts import private_file
from .profile import component, in_vault
from .workflow import Held, InventoryReader, fingerprint

HEX = re.compile("[a-f0-9]{64}")
KEYS = {
    "schema",
    "state",
    "bank",
    "base_url",
    "token_file",
    "policy_sha256",
    "manifest",
    "binding",
    "campaign",
}


def _unique(pairs) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Held("duplicate key")
    return result


def load(path, limit=64 * 1024) -> Any:
    return json.loads(private_file(path, limit), object_pairs_hook=_unique)


def independent(value) -> Path:
    path = Path(value)
    if not path.is_absolute() or path.resolve() != path or in_vault(path):
        raise Held("expected physical private path outside notes")
    return path


class _ScreeningProvider(Protocol):
    def screened(
        self, policy_sha256, journal, previous, persist
    ) -> InventoryReader: ...


@dataclass(frozen=True)
class Handoff:
    path: Path
    state: Path
    scope: Scope
    settings: dict
    jobs: frozenset[str]
    cutoff: float
    identity: str

    @classmethod
    def read(cls, path) -> Self:
        cfg = load(independent(path))
        if set(cfg) != KEYS or type(cfg["schema"]) is not int or cfg["schema"] != 1:
            raise Held("unknown incremental profile")
        state = independent(cfg["state"])
        scope = Scope("hindsight", cfg["bank"])
        paths = [independent(cfg[k]) for k in ("manifest", "binding", "token_file")]
        if urlsplit(cfg["base_url"]).scheme == "unix":
            paths.append(independent(urlsplit(cfg["base_url"]).path))
        paths.append(Path(path))
        if len(set(paths)) != len(paths) or any(p.is_relative_to(state) for p in paths):
            raise Held("expected separate private inputs")
        pin = cfg["campaign"]
        if (
            not HEX.fullmatch(cfg["policy_sha256"])
            or set(pin) != {"count", "sha256", "cutoff"}
            or not HEX.fullmatch(pin["sha256"])
            or type(pin["count"]) is not int
            or pin["count"] <= 0
            or type(pin["cutoff"]) not in (int, float)
            or not math.isfinite(pin["cutoff"])
            or pin["cutoff"] <= 0
        ):
            raise Held("invalid campaign pin")
        bound = load(paths[1])
        manifest = load(paths[0], 64 * 1024**2)
        if (
            bound != {"manifest": pin["sha256"]}
            or fingerprint(manifest) != pin["sha256"]
            or manifest["version"] != "named-groups.v1"
            or manifest["mode"] != "both"
            or manifest["bank"] != fingerprint(["both", scope.workspace])
        ):
            raise Held("wrong baseline")
        rows = manifest["jobs"]
        if (
            type(rows) is not list
            or len(rows) != pin["count"]
            or type(manifest["counts"]["requests"]) is not int
            or manifest["counts"]["requests"] != len(rows)
            or any(
                type(r) is not list
                or len(r) != 4
                or not HEX.fullmatch(r[0])
                or r[1] not in ("source", "cross")
                for r in rows
            )
        ):
            raise Held("incomplete historical manifest")
        jobs = frozenset(r[0] for r in rows)
        if len(jobs) != len(rows):
            raise Held("duplicate historical request")
        profile = cls(
            Path(path),
            state,
            scope,
            cfg,
            jobs,
            pin["cutoff"],
            fingerprint(["screened-v1", str(path), cfg]),
        )
        profile.provider()  # Validate endpoint syntax without opening a socket or reading a token.
        return profile

    def provider(self) -> _ScreeningProvider:
        reader: _ScreeningProvider = component(
            "hindsight", "HindsightProvider"
        ).HindsightProvider(
            self.scope,
            pages=False,
            base_url=self.settings["base_url"],
            token_file=self.settings["token_file"],
            timeout=180,
        )
        return reader

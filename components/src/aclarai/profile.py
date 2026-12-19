"""Select capabilities before accessing either private notes or a knowledge source."""

import importlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from aclarai_contracts import API_VERSION, Scope, from_dict


def component(name, *required):
    module = importlib.import_module("aclarai_" + name)
    if getattr(module, "API_VERSION", None) != API_VERSION or any(
        not callable(getattr(module, k, None)) for k in required
    ):
        raise ValueError("incompatible component " + name)
    return module


@dataclass(frozen=True)
class Profile:
    scope: Scope
    vault: Path
    state: Path
    connection: dict
    incorporation: bool = True

    @classmethod
    def load(cls, filename):
        obj = json.loads(Path(filename).read_bytes())
        if set(obj) - {"scope", "vault", "state", "connection", "incorporation"}:
            raise ValueError("unknown profile setting")
        scope = from_dict(Scope, obj["scope"])
        if scope.provider not in {"hindsight", "neo4j"}:
            raise ValueError("unknown authority")
        vault, state = (Path(obj[k]) for k in ("vault", "state"))
        if (
            not all(p.is_absolute() and p.resolve() == p for p in (state, vault))
            or not (vault / ".aclarai-scratch").is_file()
            or (vault / ".obsidian").exists()
            or state.is_relative_to(vault)
            or vault.is_relative_to(state)
        ):
            raise ValueError("use absolute independent scratch and state paths")
        if type(obj.get("incorporation", True)) is not bool:
            raise ValueError("invalid incorporation flag")
        return cls(
            scope, vault, state, obj["connection"], obj.get("incorporation", True)
        )

    def external(self, path):
        ref = Path(path)
        if (
            not ref.is_absolute()
            or ref.resolve() != ref
            or ref.is_relative_to(self.vault)
            or ref.is_relative_to(self.state)
            or (ref.exists() and ref.stat().st_nlink != 1)
        ):
            raise ValueError("unsafe local reference")
        return ref

    @contextmanager
    def connect(self):
        options = self.connection.copy()
        for key in ("token_file", "password_file"):
            if key in options:
                self.external(options[key])
        if self.scope.provider == "hindsight":
            module = component("hindsight", "HindsightProvider", "EvidenceJournal")
            provider = module.HindsightProvider(self.scope, **options)
        else:
            module = component("neo4j", "Provider")
            token = Path(options.pop("password_file"))
            if (
                token.is_symlink()
                or not token.is_file()
                or token.stat().st_mode & 0o077
                or token.stat().st_uid != os.getuid()
            ):
                raise ValueError("invalid password reference")
            auth = (options.pop("user"), token.read_text().strip())
            provider = module.Provider(self.scope, auth=auth, **options)
        try:
            if not all(
                callable(getattr(provider, k, None))
                for k in (
                    "inventory",
                    "resolve_evidence",
                    "find_candidates",
                    "related_to",
                    "evidence_for",
                    "proposed_tests",
                )
            ):
                raise ValueError("missing knowledge capability")
            yield provider
        finally:
            if hasattr(provider, "close"):
                provider.close()

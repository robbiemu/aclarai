"""Select capabilities before accessing either private notes or a knowledge source."""

import importlib
import json
import math
import os
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from urllib.parse import urlsplit

from aclarai_contracts import API_VERSION, Scope, from_dict


def in_vault(path: Path) -> bool:
    return ".obsidian" in path.parts or any(
        os.path.lexists(p / ".obsidian") for p in (path, *path.parents)
    )


def within(path: Path, root: Path) -> bool:
    """Check physical ancestry too, including case aliases on folded volumes."""
    if path.is_relative_to(root):
        return True
    try:
        expected = root.stat()
    except FileNotFoundError:
        return False
    for entry in (path, *path.parents):
        try:
            if os.path.samestat(entry.stat(), expected):
                return True
        except FileNotFoundError:
            continue
    return False


def private_directory(path: Path) -> bool:
    """Require an accessible, private physical directory without changing it."""
    try:
        info = path.lstat()
        return (
            stat.S_ISDIR(info.st_mode)
            and path.resolve() == path
            and info.st_uid == os.getuid()
            and info.st_mode & 0o777 == 0o700
            and os.access(path, os.R_OK | os.W_OK | os.X_OK)
        )
    except OSError:
        return False


def intact(path: Path, expected: bytes) -> bool:
    try:
        with os.fdopen(
            os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as stream:
            meta = os.fstat(stream.fileno())
            return (
                stat.S_ISREG(meta.st_mode)
                and meta.st_uid == os.getuid()
                and meta.st_nlink == 1
                and meta.st_size == len(expected)
                and stream.read(len(expected) + 1) == expected
            )
    except OSError:
        return False


def component(name: str, *required: str) -> ModuleType:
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
    def load(cls, filename: str | Path) -> "Profile":
        obj = json.loads(Path(filename).read_bytes())
        if set(obj) - {"scope", "vault", "state", "connection", "incorporation"}:
            raise ValueError("unknown profile setting")
        scope = from_dict(Scope, obj["scope"])
        if scope.provider not in {"chats", "hindsight", "neo4j"}:
            raise ValueError("unknown authority")
        if scope.provider == "chats" and (
            scope.tags
            or obj["connection"] != {}
            or obj.get("incorporation") is not False
        ):
            raise ValueError("invalid local chat profile")
        vault, state = (Path(obj[k]) for k in ("vault", "state"))
        if (
            not all(p.is_absolute() and p.resolve() == p for p in (state, vault))
            or not (vault / ".aclarai-scratch").is_file()
            or (vault / ".aclarai-scratch").is_symlink()
            or in_vault(vault)
            or in_vault(state)
            or (state.exists() and not state.is_dir())
            or within(state, vault)
            or within(vault, state)
        ):
            raise ValueError("use absolute independent scratch and state paths")
        if type(obj.get("incorporation", True)) is not bool:
            raise ValueError("invalid incorporation flag")
        return cls(
            scope, vault, state, obj["connection"], obj.get("incorporation", True)
        )

    def external(self, path: str | Path) -> Path:
        ref = Path(path)
        if (
            not ref.is_absolute()
            or ref.resolve() != ref
            or within(ref, self.vault)
            or within(ref, self.state)
            or in_vault(ref.parent)
            or (ref.exists() and ref.stat().st_nlink != 1)
        ):
            raise ValueError("unsafe local reference")
        return ref

    def validate_connection(self) -> Path | None:
        """Validate references and options without opening credentials or a socket."""
        options = self.connection
        if not isinstance(options, dict):
            raise ValueError("invalid connection")
        if self.scope.provider == "chats":
            if options or self.scope.tags or self.incorporation:
                raise ValueError("chat imports have no reader settings")
            return None
        if self.scope.provider == "hindsight":
            if (
                type(options.get("batch_size", 100)) is not int
                or type(options.get("timeout", 10)) not in (float, int)
                or not math.isfinite(options.get("timeout", 10))
            ):
                raise ValueError("invalid limits")
            component("hindsight", "HindsightProvider").HindsightProvider(
                self.scope, **options
            )
            url = urlsplit(options["base_url"])
            if url.scheme == "unix":
                self.external(url.path)
            return self.external(options["token_file"])
        if set(options) - {"password_file", "uri", "database", "user"}:
            raise ValueError("unknown graph setting")
        uri = urlsplit(options["uri"])
        if (
            uri.scheme
            not in {"bolt", "neo4j", "bolt+s", "neo4j+s", "bolt+ssc", "neo4j+ssc"}
            or not uri.hostname
            or uri.username is not None
            or uri.password is not None
            or uri.port == 0
            or uri.query
            or (
                uri.hostname not in {"127.0.0.1", "::1", "localhost"}
                and uri.scheme not in {"bolt+s", "neo4j+s"}
            )
            or uri.fragment
            or uri.path not in ("", "/")
            or not all(
                isinstance(s, str) and s.strip()
                for s in (options["user"], options.get("database", "neo4j"))
            )
        ):
            raise ValueError("invalid graph connection")
        return self.external(options["password_file"])

    @contextmanager
    def connect(self, *, diagnostic=False):
        token = self.validate_connection()
        if token is None:
            raise ValueError("local imports have no remote reader")
        options = self.connection.copy()
        if self.scope.provider == "hindsight":
            module = component("hindsight", "HindsightProvider", "EvidenceJournal")
            if diagnostic:
                options["timeout"] = min(options.get("timeout", 10), 5)
            provider = module.HindsightProvider(self.scope, **options)
        else:
            module = component("neo4j", "Provider")
            options.pop("password_file")
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(token, flags), "rb") as stream:
                info = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_mode & 0o077
                    or info.st_nlink != 1
                    or info.st_uid != os.getuid()
                    or not 0 < info.st_size <= 8192
                ):
                    raise ValueError("invalid password reference")
                password = stream.read(8193).strip()
            if not password or len(password) > 8192:
                raise ValueError("invalid password")
            auth = (options.pop("user"), password.decode())
            provider = module.Provider(
                self.scope, auth=auth, diagnostic=diagnostic, **options
            )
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

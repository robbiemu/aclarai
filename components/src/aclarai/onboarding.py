"""Private scratch initialization and read-only diagnostics. No provider imports at startup."""

import importlib
import json
import os
import stat
import sys
from importlib import metadata, resources
from pathlib import Path


def compatibility() -> dict:
    data = resources.files("aclarai").joinpath("compatibility.json").read_bytes()
    return dict(json.loads(data))


class SetupError(Exception):
    """Only fixed diagnostic codes belong in this exception."""


def check_installation() -> None:
    """Hold installed commands before using a mixed or shadowed environment."""
    try:
        metadata.distribution("aclarai-workspace")
    except metadata.PackageNotFoundError:
        pass
    else:
        raise SetupError("conflicting_legacy_host_use_a_fresh_environment")
    try:
        metadata.distribution("aclarai")
    except metadata.PackageNotFoundError:
        # Source-tree development keeps the API-level capability checks.
        return
    manifest = compatibility()
    required = manifest["profiles"]["default"]
    for name, spec in manifest["distributions"].items():
        if name in manifest["administrator_only"]:
            continue
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            if name in required:
                raise SetupError("missing_component_run_doctor") from None
        else:
            if actual != spec["version"]:
                raise SetupError("incompatible_component_run_doctor")


def add_commands(commands):
    init = commands.add_parser("init", help="create a new private scratch workspace")
    init.add_argument(
        "--non-interactive", action="store_true", help="use flags and local defaults"
    )
    init.add_argument(
        "--backend",
        choices=["chats", "hindsight", "neo4j"],
        default="chats",
        help="local chat exports (default) or an explicitly installed reader",
    )
    init.add_argument("--bank", "--workspace", help="authorized bank or partition name")
    init.add_argument(
        "--tag", action="append", help="required source tag, repeat as needed"
    )
    init.add_argument(
        "--no-incorporation",
        action="store_true",
        help="disable local paragraph proposals",
    )
    hs = init.add_argument_group("Hindsight")
    hs.add_argument(
        "--base-url", help="unix:///absolute/socket or http://127.0.0.1:PORT"
    )
    hs.add_argument(
        "--diagnostic-limit",
        type=int,
        help="Hindsight list limit for doctor (1-100, default 1)",
    )
    hs.add_argument("--token-file", help="absolute path to a private reader token file")
    hs.add_argument(
        "--no-pages",
        action="store_true",
        help="use facts and observations without stock Pages",
    )
    hs.add_argument(
        "--extension", action="store_true", help="enable scoped relationship queries"
    )
    graph = init.add_argument_group("Neo4j")
    graph.add_argument("--uri", help="loopback Bolt or verified TLS URI")
    graph.add_argument("--user", help="read-only database user")
    graph.add_argument("--database")
    graph.add_argument(
        "--password-file", help="absolute path to a private reader password file"
    )
    check = commands.add_parser(
        "doctor", help="check versions, configuration and read access"
    )
    check.add_argument(
        "--offline",
        action="store_true",
        help="static checks only, allow missing credentials",
    )
    check.add_argument(
        "--require",
        choices=["hindsight", "neo4j", "extraction", "full"],
        help="require the selected extra even if the profile does not use it",
    )


def initialize(args) -> dict:
    from aclarai_contracts import Scope, to_dict

    from .profile import Profile, in_vault

    guided = not args.non_interactive and sys.stdin.isatty()

    def value(flag: str | None, caption: str, default: str) -> str:
        if flag is not None:
            return flag
        if guided:
            return input(f"{caption} [{default}] ").strip() or default
        return default

    def enabled(prompt: str, default: bool) -> bool:
        response = value(None, prompt + " (yes/no)", "yes" if default else "no").lower()
        if response not in {"y", "yes", "n", "no"}:
            raise SetupError("expected_yes_or_no")
        return response.startswith("y")

    filename = Path(args.profile).absolute()
    root = filename.parent
    if os.path.lexists(root):
        raise SetupError("workspace_exists")
    if (
        root.resolve() != root
        or ".obsidian" in root.parts
        or not root.parent.is_dir()
        or in_vault(root.parent)
        or filename.name in {"state", "scratch", ".", "..", ".obsidian"}
    ):
        raise SetupError("unsafe_workspace")
    backend = args.backend
    tags: list[str]
    if backend == "chats":
        if (
            any(
                v is not None
                for v in (
                    args.bank,
                    args.tag,
                    args.base_url,
                    args.token_file,
                    args.diagnostic_limit,
                    args.uri,
                    args.database,
                    args.user,
                    args.password_file,
                )
            )
            or args.no_pages
            or args.extension
        ):
            raise SetupError("reader_options_require_explicit_backend")
        bank, tags = "local", []
    else:
        bank = value(args.bank, "Authorized bank or partition", "scratch")
        tags = args.tag or [
            s.strip()
            for s in value(None, "Required tags, comma separated", "").split(",")
            if s.strip()
        ]
    scope = Scope(backend, bank, tuple(tags))
    if backend != "chats":
        private = Path.home() / ".config" / "aclarai"
    connection: dict = {}
    if backend == "hindsight":
        if any(
            v is not None
            for v in (args.uri, args.user, args.database, args.password_file)
        ):
            raise SetupError("use_hindsight_options")
        connection = {
            "base_url": value(
                args.base_url,
                "Local Hindsight reader endpoint",
                f"unix://{private}/hindsight.sock",
            ),
            "token_file": value(
                args.token_file, "Reader token file path", str(private / "reader.token")
            ),
            "pages": not args.no_pages and enabled("Check stock Pages", True),
            "extension": args.extension
            or enabled(
                "Query an administrator-installed relationship extension", False
            ),
        }
        if args.diagnostic_limit is not None:
            connection["diagnostic_limit"] = args.diagnostic_limit
    elif backend == "neo4j":
        if (
            args.diagnostic_limit is not None
            or args.base_url is not None
            or args.token_file is not None
            or args.no_pages
            or args.extension
        ):
            raise SetupError("use_neo4j_options")
        connection = {
            "uri": value(args.uri, "Neo4j endpoint", "bolt://127.0.0.1:7687"),
            "database": value(args.database, "Database", "neo4j"),
            "user": value(args.user, "Reader username", "aclarai_reader"),
            "password_file": value(
                args.password_file,
                "Reader password file path",
                str(private / "neo4j.password"),
            ),
        }
    elif backend != "chats":
        raise SetupError("unknown_backend")

    incorporate = (
        backend != "chats"
        and not args.no_incorporation
        and enabled("Prepare local paragraph edits for review", True)
    )
    p = Profile(scope, root / "scratch", root / "state", connection, incorporate)
    try:
        ref = p.validate_connection()
        if ref is not None and ref.is_relative_to(root):
            raise ValueError("internal credential")
    except ModuleNotFoundError:
        raise SetupError(f"install_aclarai[{backend}]") from None
    except Exception:
        raise SetupError("invalid_connection_or_credential_path") from None

    # Only create fresh paths. Never adopt, clean or mark a pre-existing notes directory.
    config = {
        "scope": to_dict(scope),
        "vault": str(p.vault),
        "state": str(p.state),
        "connection": connection,
        "incorporation": incorporate,
    }
    root.mkdir(mode=0o700)
    p.vault.mkdir(mode=0o700)
    p.state.mkdir(mode=0o700)
    (p.vault / ".aclarai-scratch").touch(mode=0o600, exist_ok=False)
    with open(filename, "x", encoding="utf-8", opener=_private_file) as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")
    return {
        "initialized": True,
        "backend": backend,
        "incorporation": incorporate,
        "next": (
            "Run aclarai doctor. For a trial, run aclarai example --output garden-example.json."
            if backend == "chats"
            else "Run doctor --offline, then configure a private reader file before doctor."
        ),
    }


def _private_file(filename: str, flags: int) -> int:
    return os.open(filename, flags, mode=0o600)


def _components(manifest: dict, required: set[str]) -> dict[str, str]:
    """Do not import a package that has the wrong version."""
    checks = {}
    for group in manifest["profiles"].values():
        for name in group:
            spec = manifest["distributions"][name]
            try:
                if metadata.version(name) != spec["version"]:
                    checks[name] = "incompatible"
                    continue
                if name not in required:
                    checks[name] = "installed"
                    continue
                module = importlib.import_module(spec["module"])
                valid = (
                    name == "aclarai"
                    or getattr(module, "API_VERSION", None) == manifest["api"]
                ) and all(
                    callable(getattr(module, key, None)) for key in spec["callables"]
                )
                if name in {"aclarai-neo4j", "aclarai-hindsight"}:
                    valid = valid and callable(
                        getattr(
                            getattr(module, spec["callables"][0]),
                            "check_connection",
                            None,
                        )
                    )
                checks[name] = "ok" if valid else "incompatible"
            except metadata.PackageNotFoundError:
                checks[name] = "missing"
            except Exception:
                checks[name] = "unavailable"
    return checks


def _credential(path: Path) -> str:
    try:
        attr = path.lstat()
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unsafe"
    if (
        attr.st_mode & 0o077
        or attr.st_uid != os.getuid()
        or attr.st_nlink != 1
        or not stat.S_ISREG(attr.st_mode)
        or not 0 < attr.st_size <= 8192
        or not os.access(path, os.R_OK)
    ):
        return "unsafe"
    return "present"


def diagnose(args) -> dict:
    """Report codes only. Never read notes, create a Workspace, or expose a remote response."""
    manifest = compatibility()
    profiles = manifest["profiles"]
    required = set(profiles["default"])
    for extra in ("hindsight", "neo4j", "extraction"):
        if args.require in (extra, "full"):
            required.update(profiles[extra])
    from .profile import Profile, private_directory

    try:
        p = Profile.load(args.profile)
    except FileNotFoundError:
        p = None
        problem = "missing"
    except Exception:
        p = None
        problem = "invalid"
    if p and p.scope.provider != "chats":
        required.update(profiles[p.scope.provider])
    components = _components(manifest, required)
    report = {
        "ready": False,
        "ok": False,
        "components": components,
        "connection": "not_checked",
        "profile": "not_checked",
        "release": manifest["distributions"]["aclarai"]["version"],
        "next": "Install the matching aclarai release and required extras in a fresh environment. Run pip check.",
    }
    try:
        check_installation()
    except SetupError as exc:
        report["installation"] = str(exc)
        return report
    if p is not None:
        report["backend"] = p.scope.provider
        if (
            p.scope.provider != "chats"
            and components["aclarai-" + p.scope.provider] != "ok"
        ):
            report["next"] = (
                f"Install the matching aclarai[{p.scope.provider}] release and run pip check."
            )
            return report
    if any(components[n] != "ok" for n in required) or any(
        value in {"incompatible", "unavailable"} for value in components.values()
    ):
        return report
    if p is None and problem == "missing":
        report.update(
            profile="missing", next="Run aclarai init or select an existing --profile."
        )
        return report
    try:
        from .workflow import check_scratch

        if p is None:
            raise ValueError("invalid profile")
        credential = p.validate_connection()
    except Exception:
        report.update(
            profile="invalid",
            next="Check the profile, independent scratch paths and reader references.",
        )
        return report

    if not private_directory(p.state):
        report.update(
            profile="unsafe_state",
            next="Check the original private state directory, its owner and mode 0700. Restore missing state from a verified backup.",
        )
        return report
    try:
        check_scratch(p)
        if credential is None and not private_directory(p.vault):
            raise ValueError("private chat scratch required")
    except (ValueError, OSError):
        report.update(
            profile="unsafe_scratch",
            next="Check the original scratch binding, permissions and shared filesystem with state.",
        )
        return report
    report["profile"] = "ok"
    if credential is None:
        report.update(
            ok=True,
            ready=True,
            connection="local",
            credential="not_required",
            next="Run aclarai import FILE. For a sample use aclarai example --output garden-example.json.",
        )
        return report
    report["credential"] = _credential(credential)
    if report["credential"] == "unsafe" or (
        report["credential"] != "present" and not args.offline
    ):
        report.update(
            connection="credential_required",
            next="Supply a private reader file outside scratch and state, owned by you with mode 0600.",
        )
        return report
    if args.offline:
        report.update(
            ok=True, next="Configure reader access and run doctor without --offline."
        )
        return report
    try:
        with p.connect(diagnostic=True) as provider:
            statuses = provider.check_connection()
        report["capabilities"] = {k: s.value for k, s in statuses.items()}
        if not statuses or any(s.value != "complete" for s in statuses.values()):
            report.update(
                connection="failed",
                next="Check reader grants, scope and enabled service capabilities.",
            )
            return report
    except Exception:
        report.update(
            connection="unavailable",
            next="Check the endpoint, service status and reader access.",
        )
        return report
    report.update(
        ok=True,
        ready=True,
        connection="ok",
        next="Run preview to validate the full inventory.",
    )
    return report

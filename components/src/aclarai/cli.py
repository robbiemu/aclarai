import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from .onboarding import (
    SetupError,
    add_commands,
    check_installation,
    compatibility,
    diagnose,
    initialize,
)


def _facts_option(parser):
    def size(raw: str) -> str | int:
        if raw == "auto":
            return raw
        if raw.isascii() and raw.isdigit() and 1 <= int(raw) <= 128:
            return int(raw)
        raise argparse.ArgumentTypeError("expected auto or 1–128")

    parser.add_argument(
        "--facts-per-batch",
        type=size,
        metavar="auto|N",
        help="local synthesis turn size (default adaptive, override 1–128)",
    )


def emit(value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True), flush=True)


def run(args) -> object:
    if args.command not in {"doctor", "stop", "incremental"}:
        check_installation()
    if args.command == "incremental":
        from .incremental import execute

        return execute(args)
    if args.command == "sync":
        from .sync import execute as sync

        return sync(args, emit)
    if args.command == "init":
        return initialize(args)
    if args.command == "example":
        from .chats import example as chat_example
        from .profile import in_vault

        sample = chat_example()
        if args.output is None:
            return sample
        target = Path(args.output)
        if (
            target.name != args.output
            or target.suffix.lower() != ".json"
            or in_vault(Path.cwd())
        ):
            raise SetupError("choose_a_json_filename_outside_any_vault")
        try:
            with target.open("x", encoding="utf-8") as stream:
                json.dump(sample, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        except FileExistsError:
            raise SetupError("sample_file_exists_choose_a_new_name") from None
        return {"created": True, "conversations": len(sample)}
    if args.command == "estimate" and args.example:
        if args.summary:
            raise SetupError("summary_requires_a_plan")
        from .budget import example

        return example()
    if args.command == "doctor":
        return diagnose(args)

    from .profile import Profile
    from .workflow import Workspace, preview

    p = Profile.load(args.profile)
    cmd = args.command
    if p.scope.provider == "chats":
        from .chats import run as chat_command

        return chat_command(p, args)
    if cmd in {"import", "publish"} or (cmd == "preview" and args.files):
        raise SetupError("use_a_separate_chat_workspace")
    if p.scope.provider != "hindsight" and cmd in {"estimate", "lineage", "relate"}:
        raise SetupError("requires_hindsight_capability")
    if cmd == "preview":
        with p.connect() as reader:
            return preview(reader, p.scope)
    if cmd == "estimate":
        from .budget import estimate, summary

        with p.connect() as reader:
            if args.summary:
                return summary(p, reader, p.external(Path(args.plan).absolute()))
            return estimate(p, reader, Path(args.plan))
    if cmd in {"delivery-plan", "deliver", "withdraw"}:
        from .publication import locked, publish, withdraw

        vault = Path(args.vault)
        with locked(p, vault, undo=cmd == "withdraw") as space:
            if cmd == "withdraw":
                return withdraw(space, vault, args.folder, args.approve)
            with p.connect() as reader:
                return publish(
                    space,
                    reader,
                    vault,
                    args.folder,
                    policy=Path(args.api_plan).absolute() if args.api_plan else None,
                    approve=args.approve if cmd == "deliver" else None,
                )
    space = Workspace(p)
    if cmd == "status":
        return space.status(verify_history=args.verify_history)
    if cmd == "stop":
        space.stop.touch(mode=0o600)
        return space.status()
    if cmd in ("lineage", "relate"):
        with space:
            if cmd == "lineage" and args.resolve is None:
                return space.lineage(args.source)
            with p.connect() as reader:
                if cmd == "lineage":
                    return space.resolve_identity(reader, args.source, args.resolve)
                return space.relate(
                    reader,
                    args.source,
                    args.head,
                    args.relation,
                    args.before,
                    args.after,
                    args.confirm_occurrence,
                    args.base,
                )
    if cmd in ("review", "reject", "rollback", "apply"):
        with space:
            if cmd == "review":
                return space.review()
            if cmd == "reject":
                return space.reject(args.group)
            if cmd == "rollback":
                return space.rollback(args.approval)
            with p.connect() as reader:
                if cmd == "apply":
                    return space.apply(reader, args.approve)
    with p.connect() as reader:
        if args.batch < 1 or args.interval < 0.1 or args.cycles < 0:
            raise ValueError("invalid polling controls")
        if cmd == "resume":
            space.stop.unlink(missing_ok=True)
        if space.stop.exists():
            return space.status()

        def stop(*_):
            space.stop.touch(mode=0o600)

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        follow = cmd == "follow" or args.follow
        attempts = 0
        cycles = 0
        while not space.stop.exists():
            with space:
                result = space.cycle(reader, args.batch)
            cycles += 1
            attempts = attempts + 1 if result["phase"] == "retry" else 0
            if (args.cycles and cycles >= args.cycles) or (
                not follow
                and (result["phase"] not in {"catching_up", "retry"} or attempts >= 3)
            ):
                return result
            emit(result)
            delay = (
                0
                if result["phase"] == "catching_up"
                else min(300, args.interval * 2 ** min(attempts, 6))
            )
            until = time.monotonic() + delay
            while time.monotonic() < until and not space.stop.exists():
                time.sleep(max(0, min(0.2, until - time.monotonic())))
        return space.status()


class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs["allow_abbrev"] = False
        super().__init__(*args, **kwargs)

    def error(self, _message):
        # argparse's default errors may echo a mistyped secret or credential URI.
        self.print_usage(sys.stderr)
        self.exit(
            2,
            "Invalid arguments. See --help and supply only file references for credentials.\n",
        )


def _add_sync(commands):
    cmd = commands.add_parser(
        "sync", help="Hindsight only, preview or maintain an approved Obsidian folder"
    )
    cmd.add_argument(
        "--vault", required=True, help="absolute path to an existing Obsidian vault"
    )
    cmd.add_argument(
        "--screened", action="store_true", help="use an initialized incremental handoff"
    )
    action = cmd.add_mutually_exclusive_group()
    action.add_argument(
        "--approve",
        metavar="DIGEST",
        help="approve the preview and future local refreshes",
    )
    action.add_argument(
        "--run", action="store_true", help="refresh a previously approved folder"
    )
    action.add_argument(
        "--revoke",
        action="store_true",
        help="remove verified references and disable refreshes offline",
    )
    action.add_argument(
        "--status",
        action="store_true",
        help="check local receipts offline after approval",
    )
    cmd.add_argument(
        "--reviewed-campaign",
        metavar="FILE",
        help="ordinary readers only, original bound estimate with validated results",
    )
    _facts_option(cmd)
    cmd.add_argument(
        "--batch", type=int, default=32, help="maximum synthesis turns per pass"
    )
    cmd.add_argument(
        "--seconds",
        type=int,
        default=360,
        help="time limit for starting new groups per pass",
    )
    cmd.add_argument(
        "--cycles",
        type=int,
        default=0,
        help="return after N passes, even during catch-up",
    )
    cadence = cmd.add_mutually_exclusive_group()
    cadence.add_argument(
        "--follow",
        action="store_true",
        help="keep polling in the foreground with --run",
    )
    cadence.add_argument(
        "--webhook-port",
        type=int,
        metavar="PORT",
        help="with --run, accept signed Hindsight events on loopback and reconcile daily",
    )
    cmd.add_argument(
        "--webhook-secret-file",
        metavar="FILE",
        help="private file with the dedicated signing secret for --webhook-port",
    )
    cmd.add_argument(
        "--on-retain",
        action="store_true",
        help="use retain.completed instead of consolidation.completed for event sync",
    )
    cmd.add_argument(
        "--interval",
        type=float,
        default=None,
        help="seconds between checks with --follow (default 60)",
    )


def main() -> int:
    os.umask(0o077)
    parser = _Parser(
        prog="aclarai",
        description="Turn exported AI conversations into linked Markdown. Start with init, import and publish.",
    )
    version = compatibility()["distributions"]["aclarai"]["version"]
    parser.add_argument("--version", action="version", version=f"aclarai {version}")
    parser.add_argument(
        "--profile",
        default=".aclarai/profile.json",
        help="workspace profile (default .aclarai/profile.json)",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    add_commands(commands)
    sample = commands.add_parser("example", help="create a synthetic JSON export")
    sample.add_argument(
        "--output",
        metavar="NAME.json",
        help="create a new file here, otherwise print to stdout",
    )
    preview_cmd = commands.add_parser(
        "preview", help="inspect exports without saving, or inspect a configured reader"
    )
    preview_cmd.add_argument("files", nargs="*", metavar="FILE")
    ingest = commands.add_parser("import", help="import one or more local chat exports")
    ingest.add_argument("files", nargs="+", metavar="FILE")
    ingest.add_argument(
        "--update",
        action="store_true",
        help="accept revisions to existing conversations",
    )
    ingest.add_argument(
        "--skip-unsupported",
        action="store_true",
        help="import complete records and report skipped positions",
    )
    publish = commands.add_parser(
        "publish", help="create or refresh the generated chat folder"
    )
    publish.add_argument(
        "--vault",
        required=True,
        help="new or existing Markdown vault, separate from the workspace",
    )
    publish.add_argument(
        "--dry-run", action="store_true", help="check the target without writing"
    )
    publish.add_argument(
        "--draft",
        metavar="APPROVAL",
        help="publish the exact reviewed model draft for this chat revision",
    )
    commands.add_parser(
        "status", help="inspect the local collection or reader checkpoint"
    ).add_argument(
        "--verify-history",
        action="store_true",
        help="read and validate each local evidence chain from the current checkpoint",
    )
    commands.add_parser(
        "review", help="find the chat preview or review proposed reader edits"
    )
    commands.add_parser("stop", help="reader only, ask the foreground process to stop")
    for name, caption in (
        ("backfill", "reconcile an authorized inventory"),
        ("resume", "clear the stop flag and reconcile"),
        ("follow", "poll in the foreground"),
    ):
        cmd = commands.add_parser(name, help="reader only, " + caption)
        cmd.add_argument("--batch", type=int, default=25)
        cmd.add_argument(
            "--cycles", type=int, default=0, help="return after N reconciliation passes"
        )
        cmd.add_argument("--interval", type=float, default=10)
        cmd.add_argument("--follow", action="store_true")
    _add_sync(commands)
    handoff = commands.add_parser(
        "incremental", help="one screened private reconciliation pass"
    )
    mode = handoff.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--initialize",
        action="store_true",
        help="verify the frozen manifest and initialize new state offline",
    )
    mode.add_argument(
        "--status", action="store_true", help="report local aggregate status only"
    )
    mode.add_argument(
        "--recovery-preview",
        action="store_true",
        help="rehearse screened discovery and estimate new source costs without writing or dispatching",
    )
    mode.add_argument(
        "--mode",
        choices=("track", "drafts"),
        help="track changes or also stage private drafts",
    )
    _facts_option(handoff)
    handoff.add_argument(
        "--batch", type=int, default=32, help="maximum synthesis turns per pass (1–32)"
    )
    handoff.add_argument(
        "--seconds",
        type=int,
        default=360,
        help="stop starting bundles after 1–360 seconds",
    )
    estimate = commands.add_parser(
        "estimate", help="calculate costs without contacting a paid service"
    )
    source = estimate.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", help="private plan for an authorized Hindsight scope")
    source.add_argument(
        "--example",
        action="store_true",
        help="one synthetic item, no connection or profile",
    )
    estimate.add_argument(
        "--summary",
        action="store_true",
        help="only aggregates from two matching reads, no campaign or ledger creation",
    )
    for name, help_text in (
        (
            "delivery-plan",
            "preview a new generated folder from a settled scratch workspace",
        ),
        ("deliver", "install the exact reviewed folder without replacing anything"),
        ("withdraw", "return an unchanged delivered folder to private storage"),
    ):
        destination = commands.add_parser(name, help="Hindsight only, " + help_text)
        destination.add_argument(
            "--vault", required=True, help="absolute destination vault path"
        )
        destination.add_argument(
            "--folder", default="aclarai/Generated", help="new relative folder"
        )
        if name != "delivery-plan":
            destination.add_argument(
                "--approve", required=True, help="exact delivery-plan digest"
            )
        if name != "withdraw":
            destination.add_argument(
                "--api-plan", help="include all validated readings from this policy"
            )
    history = commands.add_parser(
        "lineage", help="Hindsight only, inspect local evidence history"
    )
    history.add_argument("source")
    history.add_argument(
        "--resolve", metavar="ID", help="verify a logical ID against the provider"
    )
    decision = commands.add_parser(
        "relate", help="Hindsight only, record a local evidence decision"
    )
    decision.add_argument("source")
    decision.add_argument("--head", required=True, help="exact reviewed history head")
    decision.add_argument(
        "--base", help="select an earlier open batch by its prior head"
    )
    decision.add_argument(
        "--relation",
        required=True,
        choices=["same", "merge", "split", "correction", "withdrawn"],
    )
    decision.add_argument(
        "--before", required=True, action="append", metavar="OLD_UNIT"
    )
    decision.add_argument("--after", default=[], action="append", metavar="NEW_UNIT")
    decision.add_argument(
        "--confirm-occurrence",
        action="store_true",
        help="attest that both facts refer to the exact same source occurrence",
    )
    commands.add_parser(
        "reject", help="reader only, decline an edit group"
    ).add_argument("group")
    commands.add_parser(
        "apply", help="reader only, accept a reviewed edit group"
    ).add_argument("--approve", required=True)
    commands.add_parser(
        "rollback", help="reader only, undo approved edits"
    ).add_argument("approval")
    args = parser.parse_args()
    if getattr(args, "recovery_preview", False):
        from .sizing import MAX_MODEL

        if isinstance(args.facts_per_batch, int) and args.facts_per_batch > MAX_MODEL:
            parser.exit(
                2,
                f"--recovery-preview expects --facts-per-batch auto or 1–{MAX_MODEL}\n",
            )
    try:
        if args.command == "doctor":
            import logging
            import warnings

            # Drivers can log connection details even if their caller handles errors.
            previous = logging.root.manager.disable
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    logging.disable(logging.CRITICAL)
                    result = run(args)
            finally:
                logging.disable(previous)
        else:
            result = run(args)
        emit(result)
        if args.command == "doctor":
            return 0 if isinstance(result, dict) and result["ok"] else 2
        if not isinstance(result, dict):
            return 0
        phase = result.get("phase")
        if phase == "retry":
            return 2
        # A private scan can finish with withheld groups. Incremental reports
        # their count in "held". Sync also signals incomplete publication.
        if args.command == "incremental":
            return 0
        if args.command == "sync" and phase in {"held", "partial"}:
            return 2
        return 2 if result.get("held") else 0
    except Exception as exc:
        # Never echo remote bodies, credentials or private paths.
        reason = type(exc).__name__
        if isinstance(exc, SetupError):
            reason = str(exc)
        elif isinstance(exc, ModuleNotFoundError) and exc.name in {
            "aclarai_hindsight",
            "aclarai_neo4j",
        }:
            reason = f"install_aclarai[{exc.name.removeprefix('aclarai_')}]"
        elif isinstance(exc, FileNotFoundError) and not Path(args.profile).is_file():
            reason = "missing_profile_run_aclarai_init"
        elif (
            args.command not in ("init", "doctor") and "aclarai.workflow" in sys.modules
        ):
            from .workflow import Conflict, Held

            if isinstance(exc, (Held, Conflict)):
                reason = str(exc)
        print(json.dumps({"held": reason}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

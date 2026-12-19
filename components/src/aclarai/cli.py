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


def emit(value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True), flush=True)


def run(args) -> object:
    if args.command not in {"doctor", "stop"}:
        check_installation()
    if args.command == "init":
        return initialize(args)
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


def main() -> int:
    os.umask(0o077)
    parser = _Parser(prog="aclarai")
    version = compatibility()["distributions"]["aclarai"]["version"]
    parser.add_argument("--version", action="version", version=f"aclarai {version}")
    parser.add_argument(
        "--profile",
        default=".aclarai/profile.json",
        help="workspace profile (default .aclarai/profile.json)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_commands(commands)
    commands.add_parser("status").add_argument(
        "--verify-history",
        action="store_true",
        help="read and validate each local evidence chain from the current checkpoint",
    )
    for name in ("preview", "stop", "review"):
        commands.add_parser(name)
    for name in ("backfill", "resume", "follow"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--batch", type=int, default=25)
        cmd.add_argument(
            "--cycles", type=int, default=0, help="return after N reconciliation passes"
        )
        cmd.add_argument("--interval", type=float, default=10)
        cmd.add_argument("--follow", action="store_true")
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
        destination = commands.add_parser(name, help=help_text)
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
    history = commands.add_parser("lineage", help="inspect local evidence history")
    history.add_argument("source")
    history.add_argument(
        "--resolve", metavar="ID", help="verify a logical ID against the provider"
    )
    decision = commands.add_parser("relate", help="record a local evidence decision")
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
    commands.add_parser("reject").add_argument("group")
    commands.add_parser("apply").add_argument("--approve", required=True)
    commands.add_parser("rollback").add_argument("approval")
    args = parser.parse_args()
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
        return 2 if isinstance(result, dict) and result.get("phase") == "retry" else 0
    except Exception as exc:
        # Never echo remote bodies, credentials or private paths.
        reason = type(exc).__name__
        if isinstance(exc, SetupError):
            reason = str(exc)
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

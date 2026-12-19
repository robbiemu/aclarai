import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from .profile import Profile
from .workflow import Workspace, preview


def emit(value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True), flush=True)


def run(args):
    p = Profile.load(args.profile)
    cmd = args.command
    if cmd == "preview":
        with p.connect() as reader:
            return preview(reader, p.scope)
    if cmd == "estimate":
        from .budget import estimate

        with p.connect() as reader:
            return estimate(p, reader, Path(args.plan))
    space = Workspace(p)
    if cmd == "status":
        return space.status()
    if cmd == "stop":
        space.stop.touch(mode=0o600)
        return space.status()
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


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="aclarai")
    parser.add_argument("--profile", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preview", "status", "stop", "review"):
        commands.add_parser(name)
    for name in ("backfill", "resume", "follow"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--batch", type=int, default=25)
        cmd.add_argument(
            "--cycles", type=int, default=0, help="return after N reconciliation passes"
        )
        cmd.add_argument("--interval", type=float, default=10)
        cmd.add_argument("--follow", action="store_true")
    commands.add_parser("estimate").add_argument("--plan", required=True)
    commands.add_parser("reject").add_argument("group")
    commands.add_parser("apply").add_argument("--approve", required=True)
    commands.add_parser("rollback").add_argument("approval")
    args = parser.parse_args()
    try:
        result = run(args)
        emit(result)
        return 2 if isinstance(result, dict) and result.get("phase") == "retry" else 0
    except Exception as exc:
        # Never echo remote bodies, credentials or private paths.
        from .workflow import Conflict, Held

        reason = str(exc) if isinstance(exc, (Held, Conflict)) else type(exc).__name__
        print(json.dumps({"held": reason}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

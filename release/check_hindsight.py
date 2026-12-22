"""Exercise the actual disposable server extension and a separate stock API.

Run after validate.py --check-revisions. Every service, role and database lives
under a temporary root. No external server, workspace or token is accepted.
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = json.loads(
    (HERE.parent / "components/src/aclarai/compatibility.json").read_bytes()
)["distributions"]


def fixtures(directory: Path, tests: Path, name: str, files: set[str]) -> None:
    version = PACKAGES[name]["version"]
    prefix = name.replace("-", "_") + "-" + version
    with tarfile.open(directory / (prefix + ".tar.gz"), "r:gz") as archive:
        for filename in sorted(files):
            item = archive.getmember(f"{prefix}/tests/{filename}")
            if not item.isfile() or item.size > 1_000_000:
                raise ValueError("expected a small test module")
            reader = archive.extractfile(item)
            if reader is None:
                raise ValueError("missing test module")
            with reader, (tests / filename).open("xb") as out:
                out.write(reader.read())


def check(root: Path, wheels: Path, cache: Path | None) -> None:
    tests = root / "tests"
    tests.mkdir()
    fixtures(
        wheels,
        tests,
        "aclarai-hindsight",
        {"disposable.py", "disposable_server.py", "test_disposable.py"},
    )
    fixtures(wheels, tests, "aclarai-hindsight-server", {"test_routes.py"})
    fixtures(
        wheels,
        tests,
        "aclarai",
        {
            "scenarios.py",
            "installed_hindsight.py",
            "installed_events.py",
            "installed_continuity.py",
            "installed_incremental.py",
        },
    )
    env = {
        "HOME": str(root),
        "TMPDIR": str(root),
        "PATH": os.defpath,
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_NO_INPUT": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }

    def run(*args, stage: str | None = None, **options) -> str:
        command = subprocess.run(
            args,
            env=env | options,
            cwd=tests,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=600,
            check=False,
        )
        if command.returncode:
            # Do not forward unreviewed responses or server logs to a public runner.
            step = stage or Path(args[-1]).name
            raise RuntimeError(
                f"{Path(args[0]).name} failed in {step}, rc={command.returncode}"
            )
        return command.stdout

    for role in ("client", "server"):
        home = root / role
        run(sys.executable, "-I", "-m", "venv", home)
        pip = [home / "bin/python", "-I", "-m", "pip"]
        install = [*pip, "install", "--only-binary=:all:", "--no-cache-dir"]
        requested = ["aclarai[hindsight]==" + PACKAGES["aclarai"]["version"]]
        if role == "server":
            origin = (
                ["--no-index", "--find-links", cache]
                if cache
                else ["--index-url", "https://pypi.org/simple"]
            )
            run(
                *install,
                *origin,
                "--require-hashes",
                "-r",
                HERE / "locks/server-test.txt",
            )
            requested.append(
                "aclarai-hindsight-server[test]=="
                + PACKAGES["aclarai-hindsight-server"]["version"]
            )
        run(*install, "--no-index", "--find-links", wheels, *requested)
        run(*pip, "check")
        print(f"Verified {role} environment", flush=True)

    server = root / "server/bin/python"
    cli = root / "client/bin/aclarai"
    summary = run(
        server,
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "test_disposable.py",
        "test_routes.py",
        ACLARAI_TEST_DISPOSABLE="1",
    )
    if "5 passed" not in summary or "skipped" in summary:
        raise RuntimeError("missing server checks")
    print("Disposable provider and extension tests passed", flush=True)
    for command in (
        (server, "-B", tests / "installed_hindsight.py", cli),
        (server, "-B", tests / "installed_incremental.py", cli),
        (server, "-I", "-B", tests / "installed_continuity.py", "--disposable"),
    ):
        stage = Path(command[-2]).name
        result = json.loads(run(*command, stage=stage).strip().splitlines()[-1])
        if not result["cleaned_up"] or any(root.rglob("postmaster.pid")):
            raise RuntimeError("disposable cleanup failed")
        print(f"Verified {stage} and cleanup", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disposable", required=True, action="store_true")
    parser.add_argument("--wheels", required=True, type=Path)
    parser.add_argument(
        "--cache", type=Path, help="locked third-party test wheels for offline installs"
    )
    options = parser.parse_args()
    if not __debug__ or sys.version_info[:2] != (3, 12):
        raise SystemExit("use standard CPython 3.12 with assertions enabled")
    with tempfile.TemporaryDirectory(prefix="acl-") as tmp:
        check(
            Path(tmp).resolve(),
            options.wheels.resolve(),
            options.cache.resolve() if options.cache else None,
        )

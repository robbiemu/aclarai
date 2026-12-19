"""Exercise explicitly selected legacy suites in a clean build tree and scratch home.

Use the frozen private dev environment and hash-checked release/vendor wheels.
The process guard is for trusted synthetic tests. It is not a security sandbox.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import zipfile
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLUGIN_TESTS = [
    "shared/tests/test_plugin_manager_integration.py",
    "services/aclarai-ui/tests/test_import_panel_integration.py",
]


def check_installed() -> None:
    wheels = sorted((HERE / "vendor").glob("*.whl"))
    if not wheels:
        raise RuntimeError("stage verified wheels before testing")
    for wheel in wheels:
        package = wheel.name.split("-")[0]
        dist = distribution(package)
        spec = find_spec(package)
        if (
            spec is None
            or not spec.origin
            or not Path(spec.origin).is_relative_to(sys.prefix)
        ):
            raise RuntimeError(f"{package} is not installed inside the environment")
        with zipfile.ZipFile(wheel) as archive:
            for name in archive.namelist():
                if name.endswith(("/", ".dist-info/RECORD")):
                    continue
                member = dist.locate_file(name)
                if not isinstance(member, Path) or member.read_bytes() != archive.read(
                    name
                ):
                    raise RuntimeError(f"installed content differs from {name}")
        print(package, dist.version, "installed payload verified", flush=True)


def offline(event: str, _args: tuple) -> None:
    if event in {
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.connect",
        "socket.bind",
        "socket.sendto",
        "socket.sendmsg",
    }:
        raise PermissionError("service access disabled")


def disable_db(*_args, **_kwargs) -> None:
    raise PermissionError("native database access disabled")


def exercise(plugins: bool) -> int:
    check_installed()
    sys.addaudithook(offline)
    import pytest

    tests = (
        PLUGIN_TESTS
        if plugins
        else (HERE / "legacy-tests.txt").read_text().splitlines()
    )

    class Isolation:
        @pytest.fixture(autouse=True)
        def restore_env(self):
            snapshot = dict(os.environ)
            yield
            os.environ.clear()
            os.environ.update(snapshot)

        def pytest_collection_finish(self, session) -> None:
            seen = set()
            for item in session.items:
                if item.path.resolve() != Path(item.module.__file__).resolve():
                    raise RuntimeError(f"wrong test module for {item.nodeid}")
                seen.add(item.path.relative_to(ROOT).as_posix())
            if seen != set(tests) or len(session.items) != len(
                {i.nodeid for i in session.items}
            ):
                raise RuntimeError(
                    f"missing or duplicate tests, check {set(tests) ^ seen}"
                )
            print(f"Verified collection of {len(seen)} test modules")

        def pytest_runtest_setup(self, item) -> None:
            if bool(item.get_closest_marker("integration")) != plugins:
                raise RuntimeError(f"unexpected marker for {item.nodeid}")

    with (
        patch("psycopg2.connect", disable_db),
        patch("asyncpg.connect", disable_db),
    ):
        from llama_index.core.embeddings import MockEmbedding

        with patch(
            "llama_index.embeddings.huggingface.HuggingFaceEmbedding",
            return_value=MockEmbedding(embed_dim=384),
        ):
            return int(
                pytest.main(
                    [
                        "-q",
                        "--tb=short",
                        "-rs",
                        "-o",
                        "addopts=--import-mode=importlib",
                        "-p",
                        "no:cacheprovider",
                        "-p",
                        "pytest_asyncio.plugin",
                        "-m",
                        "integration" if plugins else "not integration",
                        *tests,
                    ],
                    plugins=[Isolation()],
                )
            )


def run() -> None:
    for group in ("units", "plugins"):
        with tempfile.TemporaryDirectory() as base:
            scratch = Path(base).resolve()
            (scratch / "vault").mkdir(mode=0o700)
            env = {
                "HOME": str(scratch),
                "TMPDIR": str(scratch),
                "PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
                "VAULT_PATH": str(scratch / "vault"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "GRADIO_ANALYTICS_ENABLED": "False",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
            subprocess.run(
                [sys.executable, "-I", "-B", __file__, group],
                cwd=ROOT,
                env=env,
                check=True,
                timeout=1200,
            )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    elif (
        sys.argv[1:] in (["units"], ["plugins"])
        and os.environ.get("HF_HUB_OFFLINE") == "1"
    ):
        raise SystemExit(exercise(sys.argv[1] == "plugins"))
    else:
        raise SystemExit("run from a clean tree with no arguments")

"""Render every legacy service selection offline. Optional argument: standalone Compose CLI."""

import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INFRA = ("postgres", "neo4j", "rabbitmq")
APPS = {"aclarai-core", "vault-watcher", "scheduler", "aclarai-ui"}


def check_graph(model: dict, local: set[str]) -> None:
    services = model["services"]
    assert set(services) == APPS | local
    volumes = {"postgres": "pg_data", "neo4j": "neo4j_data"}
    assert set(model.get("volumes", {})) == {volumes[s] for s in local & volumes.keys()}
    for name, service in services.items():
        if name in APPS:
            for target in INFRA:
                flag = f"USE_EXTERNAL_{target.upper()}"
                value = "false" if target in local else "true"
                assert service["environment"][flag] == value
        expected = set()
        if name == "aclarai-core":
            expected = local
        elif name in APPS:
            expected = {"aclarai-core"}
            if name == "vault-watcher" and "rabbitmq" in local:
                expected.add("rabbitmq")
        dependencies = service.get("depends_on", {})
        assert set(dependencies) == expected
        for target, edge in dependencies.items():
            condition = "service_healthy" if target == "rabbitmq" else "service_started"
            assert edge["condition"] == condition and edge.get("required", True)


def run(work: Path) -> None:
    shutil.copy(ROOT / "docker-compose.yml", work)
    for service in INFRA:
        shutil.copy(ROOT / f"docker-compose.external-{service}.yml", work)
    manager = work / "scripts/docker-compose-manager.sh"
    manager.parent.mkdir()
    shutil.copy(ROOT / "scripts/docker-compose-manager.sh", manager)
    example = (ROOT / ".env.example").read_text()
    dotenv = work / ".env"
    cli = sys.argv[1] if len(sys.argv) == 2 else shutil.which("docker")
    if not cli:
        raise SystemExit("Docker Compose required")
    env = {
        "HOME": str(work),
        "TMPDIR": str(work),
        "PATH": f"{work}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_HOST": f"unix://{work}/disabled.sock",
        "CLI": str(Path(cli).absolute()),
    }
    shim = work / "docker"
    shim.write_text(
        """#!/bin/sh
[ "$1" = compose ] && [ -z "${DOTENV_SENTINEL+x}" ] || exit 91
case " $* " in *" config "*) ;; *) exit 92 ;; esac
"""
        + ("shift\n" if len(sys.argv) == 2 else "")
        + 'exec "$CLI" "$@"\n'
    )
    shim.chmod(0o700)

    def render(flags: dict[str, str], *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [manager, *extra, "config", "--format", "json"],
            cwd=work,
            env={**env, **flags},
            text=True,
            capture_output=True,
            timeout=30,
        )

    base = example + "\nDOTENV_SENTINEL=private-test-value\n"
    for bits in itertools.product(("false", "true"), repeat=3):
        flags = {
            f"USE_EXTERNAL_{s.upper()}": b for s, b in zip(INFRA, bits, strict=True)
        }
        local = {s for s in INFRA if flags[f"USE_EXTERNAL_{s.upper()}"] == "false"}
        for override in (False, True):
            content = base
            for key, value in flags.items():
                if override:
                    value = "false" if value == "true" else "true"
                content = content.replace(
                    f"{key}=false", f'{key}="{value}" # selection'
                )
            dotenv.write_text(content)
            result = render(flags if override else {})
            assert result.returncode == 0, (bits, override)
            check_graph(json.loads(result.stdout), local)

    defaults = (
        "\n".join(
            line for line in base.splitlines() if not line.startswith("USE_EXTERNAL_")
        )
        + "\n"
    )
    dotenv.write_text(defaults + "USE_EXTERNAL_POSTGRES=true")
    partial = render({"USE_EXTERNAL_RABBITMQ": "true"})
    assert partial.returncode == 0
    check_graph(json.loads(partial.stdout), {"neo4j"})

    for content, flags, extra in (
        (base, {"USE_EXTERNAL_NEO4J": "private-test-value"}, ()),
        (base, {"USE_EXTERNAL_POSTGRES": ""}, ()),
        (base, {"USE_EXTERNAL_UNKNOWN": "true"}, ()),
        (base + "USE_EXTERNAL_NEO4J=true", {}, ()),
        (base + "USE_EXTERNAL_UNKNOWN=true", {}, ()),
        (defaults + "USE_EXTERNAL_POSTGRES", {}, ()),
        (defaults + "USE_EXTERNAL_NEO4J=private-test-value", {}, ()),
        (base + "COMPOSE_FILE=other.yml", {}, ()),
        (base, {"COMPOSE_PROFILES": "postgres"}, ()),
        (base, {}, ("--env-file", "other.env")),
        (base, {}, ("--profile", "postgres")),
    ):
        dotenv.write_text(content)
        result = render(flags, *extra)
        assert result.returncode == 2
        assert "private-test-value" not in result.stdout + result.stderr

    # An ineffective override must fail closed even if Compose accepts it.
    (work / "docker-compose.external-postgres.yml").write_text("services: {}\n")
    assert render({"USE_EXTERNAL_POSTGRES": "true"}).returncode == 2
    (work / "docker-compose.override.yml").write_text("services: {}\n")
    assert render({}).returncode == 2


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory))
    print("Compose service matrix, shell precedence and rejection checks passed")

"""Exercise installed readers through the CLI with synthetic, in-process transports."""

from __future__ import annotations

import io
import json
import os
import socket
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from aclarai import cli
from aclarai_contracts import Evidence, Ref, Scope, to_dict

TEXT = "Adaptive retries improved continuity during brief injected failures."


def hindsight_request(
    _reader, path, params=None, *, body=None, extension=False
) -> dict:
    assert body is None and not extension
    row = {
        "id": "fact",
        "bank_id": "lab",
        "document_id": "study",
        "type": "world",
        "fact_type": "world",
        "state": "valid",
        "text": TEXT,
        "tags": ["approved"],
    }
    if path == "memories/list":
        assert params["tags"] == ("approved",)
        return {**params, "items": [row], "total": 1}
    assert path == "memories/fact"
    return row


class Graph:
    """A single read-only transaction. The real adapter validates its payload."""

    def __init__(self, uri, auth, **_options):
        assert uri == "bolt://127.0.0.1:7687" and auth[1] == "synthetic-reader"

    def close(self):
        pass

    def session(self, *, database) -> nullcontext[Graph]:
        assert database == "neo4j"
        return nullcontext(self)

    def execute_read(self, read) -> Any:
        return read(self)

    def run(self, query, **params) -> list:
        scope = Scope("neo4j", "lab", ("approved",))
        assert json.loads(params["key"]) == to_dict(scope)
        assert query.startswith("MATCH") and "SET" not in query
        if "RETURN p.generation" in query:
            return [[3]]
        item = Evidence(Ref(scope, "study", "fact", "v1"), TEXT, tags=scope.tags)
        payload = json.dumps(to_dict(item))
        if "RETURN e.payload" in query:
            return [[payload]]
        assert "WHERE e.id IN $ids RETURN e" in query
        (key,) = params["ids"]
        assert json.loads(key) == ["study", "fact"]
        return [
            {
                "e": {
                    "id": key,
                    "revision": "v1",
                    "payload": payload,
                    "active": True,
                    "text": TEXT,
                    "tags": ["approved"],
                }
            }
        ]


def exercise(backend, root):
    def run(*args) -> dict:
        output = io.StringIO()
        with patch.object(sys, "argv", ["aclarai", *args]), redirect_stdout(output):
            assert cli.main() == 0, (backend, args[0])
        assert "synthetic-reader" not in output.getvalue()
        value = json.loads(output.getvalue())
        assert isinstance(value, dict)
        return value

    key = root / "synthetic.key"
    key.write_text("synthetic-reader")
    key.chmod(0o600)
    if backend == "hindsight":
        target = "aclarai_hindsight.transport.Transport.request"
        replacement: object = hindsight_request
        flags = ["--token-file", str(key), "--no-pages"]
    else:
        target = "aclarai_neo4j.provider.GraphDatabase.driver"
        replacement = Graph
        flags = ["--password-file", str(key)]
    with patch(target, replacement):
        run(
            "init",
            "--non-interactive",
            "--backend",
            backend,
            "--bank",
            "lab",
            "--tag",
            "approved",
            "--no-incorporation",
            *flags,
        )
        file = root / ".aclarai/profile.json"
        original = file.read_bytes()
        assert run("doctor")["ready"]
        assert run("preview")["evidence"] == 1
        assert run("backfill")["phase"] == "settled"
        assert run("resume")["processed"] == 0
        result = run("status", "--verify-history")
        assert result["completed"] == 1 and not result["holds"]
        assert result["history_sources_verified"] == int(backend == "hindsight")
        pages = list((root / ".aclarai/scratch/Aclarai Generated").glob("*.md"))
        assert len(pages) >= 3 and any(TEXT in p.read_text() for p in pages)
        if backend == "hindsight":
            vault = root / "test-vault"
            (vault / ".obsidian").mkdir(parents=True)
            # Both journeys may share an Obsidian vault, with distinct output trees.
            local = ("--profile", "local/profile.json")
            run(*local, "init")
            assert run("example", "--output", "conversations.json")["created"]
            run(*local, "import", "conversations.json")
            run(*local, "publish", "--vault", str(vault))
            destination = ("--vault", str(vault), "--folder", "Hindsight/Generated")
            approval = run("delivery-plan", *destination)["approval"]
            for cmd in ("deliver", "withdraw"):
                assert run(cmd, *destination, "--approve", approval)["changed"]
                assert not run(*local, "publish", "--vault", str(vault))["changed"]
        assert file.read_bytes() == original


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["hindsight"], ["neo4j"]):
        raise SystemExit("select one test reader")
    os.umask(0o077)
    with (
        TemporaryDirectory() as temp,
        patch.object(socket, "socket", side_effect=AssertionError("network disabled")),
        patch.object(
            socket, "getaddrinfo", side_effect=AssertionError("network disabled")
        ),
    ):
        from contextlib import chdir

        with chdir(temp):
            exercise(sys.argv[1], Path.cwd())

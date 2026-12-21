"""Exercise installed readers through the CLI with synthetic, in-process transports."""

from __future__ import annotations

import io
import json
import os
import re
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


def compare_studies(run, root: Path) -> None:
    """Run the same two studies through a local collection and a simulated bank."""
    first = hindsight_request(None, "memories/fact")
    second = dict(
        first,
        id="b",
        document_id="study-b",
        text="Adaptive retries improved continuity during sustained failures.",
    )
    control = dict(
        first,
        id="c",
        document_id="study-c",
        text="Fixed retries improved throughput under normal conditions.",
    )
    joint = dict(
        first,
        id="derived",
        document_id="overview",
        type="observation",
        fact_type="observation",
        source_memory_ids=["b", "fact"],
        text="This paraphrase is not another result.",
    )
    rows = [first, second]

    def request(
        _reader, path, params=None, *, body=None, extension=False
    ) -> dict[str, Any]:
        assert body is None and not extension
        if path == "memories/list":
            assert params["tags"] == ("approved",)
            return {**params, "items": rows, "total": len(rows)}
        return next(row for row in rows if path == "memories/" + row["id"])

    reader = ("--profile", "comparison/profile.json")

    def library() -> dict[tuple[str, str], tuple[str, str, list[dict[str, Any]]]]:
        assert run(*reader, "resume")["phase"] == "settled"
        folder = root / "comparison/scratch/Aclarai Generated"
        results = {}
        for path in folder.glob("*.md"):
            prefix, text = path.read_text().split("---\n\n", 1)
            fields = {
                k: json.loads(v)
                for k, v in (line.split(": ", 1) for line in prefix.splitlines()[1:])
            }
            assert joint["text"] not in text
            if fields["kind"] in ("subject", "concept") or fields["title"].endswith(
                "across sources"
            ):
                key = fields["kind"], fields["title"]
                assert key not in results
                results[key] = (path.name, text, fields["citations"])
        return results

    with patch("aclarai_hindsight.transport.Transport.request", request):
        run(
            *reader,
            "init",
            "--non-interactive",
            "--backend",
            "hindsight",
            "--bank",
            "lab",
            "--tag",
            "approved",
            "--no-incorporation",
            "--token-file",
            str(root / "synthetic.key"),
            "--no-pages",
        )
        prior = library()
        rows.append(joint)
        combined = library()
        for key in (
            ("concept", "Adaptive retries"),
            ("synthesis", "Adaptive retries across sources"),
        ):
            name, body, citations = combined[key]
            assert (
                prior[key][0] == name
                and "brief injected failures and sustained failures" in body
            )
            assert len(citations) == 2 and {r["unit_id"] for r in citations} == {
                "fact",
                "b",
            }
        rows.append(control)
        updated = library()
        subject = updated["subject", "Retry strategies"][1]
        assert (
            "throughput" in subject and "continuity" in subject and "differ" in subject
        )
        assert len([k for k in updated if k[0] == "concept"]) == 2
        destination = (
            "--vault",
            str(root / "test-vault"),
            "--folder",
            "Comparison",
        )
        plan = run(*reader, "delivery-plan", *destination)
        assert plan["kinds"]["concept"] == 2 and plan["kinds"]["subject"] == 1
        assert run(*reader, "deliver", *destination, "--approve", plan["approval"])[
            "changed"
        ]
        frozen = root / "test-vault/Comparison"
        original = {p.name: p.read_bytes() for p in frozen.iterdir()}
        sync = (*reader, "sync", "--vault", str(root / "test-vault"))
        updates = root / "test-vault/Aclarai Updates"
        preview = run(*sync)
        assert preview["phase"] == "preview" and not updates.exists()
        initial = run(*sync, "--approve", preview["approval"])
        assert initial["current"] and initial["kinds"] == plan["kinds"]
        assert run(*sync, "--run")["processed"] == 0
        revised = second["text"].replace("improved", "did not improve")
        rows[1] = dict(second, text=revised)
        after = library()
        for key in (
            ("synthesis", "Adaptive retries across sources"),
            ("concept", "Adaptive retries"),
        ):
            assert after[key][0] == updated[key][0]
            assert "both results could hold" in after[key][1]
        refresh = run(*sync, "--run", "--follow", "--cycles", "1")
        assert refresh["current"] and refresh["processed"] == 2
        text = "\n".join(p.read_text() for p in updates.iterdir())
        assert "both results could hold" in text and "[[live-" in text
        rows[:] = [first, control]
        assert run(*sync, "--run")["processed"] == 0
        assert not any("sustained failures" in p.read_text() for p in updates.iterdir())
        assert run(*sync, "--revoke")["suspended"]
        assert [p.name for p in updates.iterdir()] == ["Aclarai-Updates.md"]
        assert original == {p.name: p.read_bytes() for p in frozen.iterdir()}
        assert run(*reader, "withdraw", *destination, "--approve", plan["approval"])[
            "changed"
        ]

    path = root / "studies.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": r["id"],
                    "title": r["document_id"],
                    "messages": [{"role": "user", "content": r["text"]}],
                }
                for r in (first, second, control)
            ]
        )
    )
    args = ("--profile", "studies/profile.json")
    run(*args, "init")
    report = run(*args, "import", str(path))
    assert (report["summaries"], report["concepts"], report["subjects"]) == (2, 2, 1)
    run(*args, "publish", "--vault", "StudyVault")
    vault = root / "StudyVault/aclarai"
    (summary,) = (
        f
        for f in vault.glob("Summary-*.md")
        if "# Summary · Adaptive retries" in f.read_text()
    )
    reading = summary.read_text()
    assert "brief injected failures and sustained failures" in reading
    assert len(set(re.findall(r"Chat-[a-f0-9]+\.md#turn-1", reading))) == 2
    assert "differ" in next(vault.glob("Subject-*.md")).read_text()
    path.write_text(path.read_text().replace(second["text"], revised))
    assert run(*args, "import", str(path), "--update")["revised"] == 1
    review = run(*args, "review")
    preview = (root / "studies" / review["preview"]).parent / summary.name
    assert (
        "both results could hold" in preview.read_text()
        and reading == summary.read_text()
    )
    run(*args, "publish", "--vault", "StudyVault")
    assert summary.read_bytes() == preview.read_bytes()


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
            compare_studies(run, root)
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

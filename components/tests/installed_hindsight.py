"""Exercise an installed CLI against the provider's isolated server fixture."""

import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import unquote_plus

from disposable import disposable
from installed_events import live_updates
from scenarios import NOTES, TRIALS


def exercise(server, client):
    root = server.root
    capture = root / "capture"
    sentinel = "private-never-remote-9078"
    options = {
        "cwd": root,
        "env": {"HOME": str(root), "TMPDIR": str(root), "PATH": os.defpath},
        "text": True,
    }
    args = [str(client)]

    def check_private(text):
        for key in ("READ", "WRITE", "NARROW", "OWNER", "HINDSIGHT_API_DATABASE_URL"):
            if server.env[key] in text:
                raise AssertionError("Exposed temporary credential")

    def run(*cmd, code=0, profile=None):
        prefix = args if profile is None else [str(client), "--profile", str(profile)]
        proc = subprocess.run(
            [*prefix, *cmd], capture_output=True, timeout=60, **options
        )
        output = proc.stdout + proc.stderr
        check_private(output)
        if cmd[0] in {"doctor", "init"}:
            for private in (str(root), sentinel, TRIALS[0][1], *NOTES.values()):
                if private in output:
                    raise AssertionError("Diagnostics exposed private data")
        assert proc.returncode == code and not proc.stderr, (cmd[0], proc.returncode)
        return json.loads(proc.stdout)

    def initialize(*flags, profile=None, bank=server.scope.workspace, key="READ"):
        result = run(
            "init",
            "--non-interactive",
            "--backend",
            "hindsight",
            "--bank",
            bank,
            "--tag",
            *server.scope.tags,
            "--base-url",
            server.config["base_url"],
            "--token-file",
            str(root / key),
            *flags,
            profile=profile,
        )
        assert result["initialized"] and result["backend"] == "hindsight"

    trial = server.put(*TRIALS[0])
    server.put(
        "independent", "The committee selected the smaller battery to save space."
    )
    initial = capture.read_bytes()
    initialize()
    workspace = root / ".aclarai"
    vault = workspace / "scratch"
    assert (vault / ".aclarai-scratch").is_file()
    check_private((workspace / "profile.json").read_text())
    for path, text in NOTES.items():
        (vault / path).write_text(text + "\n")
    (vault / f"{sentinel}.md").write_text(sentinel)
    missing = root / "missing" / "profile.json"
    initialize(profile=missing, key="absent")
    assert run("doctor", profile=missing, code=2)["credential"] == "missing"
    offline = run("doctor", "--offline")
    assert offline["ok"] and not offline["ready"]
    if offline["components"]["aclarai-neo4j"] == "missing":
        assert run("doctor", "--require", "full", code=2)["connection"] == "not_checked"
    assert capture.read_bytes() == initial

    snapshot = {p: p.stat().st_mtime_ns for p in workspace.rglob("*")}
    health = run("doctor")
    assert health["ready"] and health["capabilities"] == {
        "memories": "complete",
        "pages": "complete",
    }
    assert snapshot == {p: p.stat().st_mtime_ns for p in workspace.rglob("*")}
    denied = root / "denied" / "profile.json"
    initialize(profile=denied, bank="other")
    failure = run("doctor", profile=denied, code=2)
    assert not failure["ready"] and failure["capabilities"] == {"memories": "denied"}
    extension = root / "extension" / "profile.json"
    initialize("--extension", profile=extension)
    enabled = run("doctor", profile=extension)
    assert enabled["ready"] and enabled["capabilities"] == {
        **health["capabilities"],
        "relationships": "complete",
    }

    assert len(run("preview")["work"]) == 2
    interrupted = run("backfill", "--batch", "1", "--cycles", "1")
    assert interrupted["remaining"] == 1
    assert run("stop")["paused"] and run("backfill")["paused"]
    recovered = run("resume")
    assert recovered["phase"] == "settled", recovered
    (group,) = run("review")
    targets = {e["target"]["path"] for e in group["group"]["edits"]}
    assert targets == {"E2.md", "H2.md", "H1.md"}
    assert "open" in group["diff"] and "rerun" in group["diff"]
    before = {
        f.name: f.read_bytes() for f in (vault / "Aclarai Generated").glob("*.md")
    }
    assert before and any(b'kind: "topic"' in content for content in before.values())
    assert run("backfill")["processed"] == 0
    token = group["approval"]
    with (vault / "H1.md").open("a") as f:
        f.write("\nIndependent margin note.\n")
    originals = {path: (vault / path).read_bytes() for path in NOTES}
    assert run("apply", "--approve", token) == "applied"
    assert {p for p in NOTES if (vault / p).read_bytes() != originals[p]} == targets
    assert run("rollback", token) == "rolled_back"
    assert {p: (vault / p).read_bytes() for p in NOTES} == originals
    with subprocess.Popen(
        [*args, "follow", "--interval", "0.25"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **options,
    ) as proc:

        def next_update():
            if not select.select([proc.stdout], [], [], 40)[0]:
                raise AssertionError("Timed out waiting for follow")
            line = proc.stdout.readline()
            check_private(line)
            return json.loads(line)

        try:
            assert next_update()["phase"] == "settled"
            detail = server.put("E1", "The short outage lasted only two seconds.")
            start = time.monotonic()
            while time.monotonic() - start < 40:
                status = next_update()
                if status["phase"] == "settled" and status["processed"]:
                    break
            assert status["processed"] == 1 and not status["holds"], status
            assert any(
                detail.ref.unit_id.encode() in p.read_bytes()
                for p in (vault / "Aclarai Generated").glob("*.md")
            )
            published = time.monotonic() - start
            assert run("review")
            elapsed = time.monotonic() - start
            run("stop")
            out, err = proc.communicate(timeout=10)
            check_private(out + err)
            assert proc.returncode == 0 and not err
        finally:
            if proc.poll() is None:
                proc.kill()
    after = {f.name: f.read_bytes() for f in (vault / "Aclarai Generated").glob("*.md")}
    assert before.keys() & after.keys()
    changed = [k for k in before if before[k] != after.get(k)]
    assert 0 < len(changed) < len(before)
    assert run("resume")["processed"] == 0
    again = run("review")
    config = root / "fresh" / "profile.json"
    initialize(profile=config)
    fresh = config.parent / "scratch"
    for p in vault.glob("*.md"):
        (fresh / p.name).write_bytes(p.read_bytes())
    args.extend(["--profile", str(config)])
    assert run("backfill")["phase"] == "settled"
    assert again == run("review")
    assert after == {
        f.name: f.read_bytes() for f in (fresh / "Aclarai Generated").glob("*.md")
    }
    server.delete(trial.ref.unit_id)
    withheld = run("backfill")
    assert withheld["phase"] == "held" and "source/E1" in withheld["holds"]
    assert withheld["pending"] == []
    server.delete(detail.ref.unit_id)
    replacement = server.put(
        "E1", TRIALS[0][1] + " The brief outage lasted two seconds."
    )
    result = run("backfill")
    assert result["phase"] == "settled" and len(result["superseded_for_review"]) == 1, (
        result
    )
    (updated,) = run("review")
    assert all(
        e["ref"]["unit_id"] == replacement.ref.unit_id for e in updated["evidence"]
    )
    assert run("backfill")["processed"] == 0
    delivery = root / "delivery" / "profile.json"
    destination = root / "Event Vault"
    (destination / ".obsidian").mkdir(parents=True)
    initialize("--no-incorporation", "--no-pages", profile=delivery)
    sync = ("sync", "--vault", str(destination))
    plan = run(*sync, profile=delivery)
    assert run(*sync, "--approve", plan["approval"], profile=delivery)["current"]
    folder = destination / "Aclarai Updates"
    before_live = {p.name: p.read_bytes() for p in folder.glob("*.md")}
    with live_updates(client, delivery, destination, root) as notify:
        added = server.put(
            "further",
            "Adaptive retries maintained continuity in 24% of the extended trials.",
        )
        updated = notify()
        assert updated["current"] and updated["processed"] == 1
        assert {"subject", "topic", "synthesis"} <= updated["kinds"].keys()
        assert any(added.ref.unit_id in p.read_text() for p in folder.glob("*.md"))
        server.delete(added.ref.unit_id)
        assert notify()["current"]
        assert {p.name: p.read_bytes() for p in folder.glob("*.md")} == before_live
    requests = unquote_plus(capture.read_text())
    check_private(requests)
    assert not any(
        word in requests
        for word in [
            sentinel,
            *NOTES,
            *NOTES.values(),
            "periodic",
            "Independent margin",
        ]
    )
    assert not any(
        route in requests for route in ("/retain", "/recall", "/approve", "/retract")
    )
    # Every other request has an empty body. Only the explicit extension
    # diagnostic may submit a query and it must be independent of notes.
    bodies = [
        body for line in requests.splitlines() if (body := line.partition(" ")[2])
    ]
    (query,) = bodies
    assert json.loads(query) == {
        "authority": json.loads(extension.read_text())["scope"],
        "predicate": "related_to",
        "target": "aclarai-diagnostic",
        "scope": "aclarai-diagnostic",
    }
    return {
        "installed": True,
        "initialized": True,
        "doctor": enabled["capabilities"],
        "denied_bank": True,
        "missing_credential": True,
        "credential_output_clean": True,
        "changed": len(changed),
        "unchanged": len(before) - len(changed),
        "converged": True,
        "seconds_to_updated_page": published,
        "seconds_to_review": elapsed,
        "edits": len(targets),
        "capture_clean": True,
    }


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Pass an installed aclarai CLI and enable Python assertions")
    with disposable() as s:
        result = exercise(s, Path(sys.argv[1]).resolve())
    assert not s.root.exists()
    print(json.dumps(dict(result, cleaned_up=True), sort_keys=True))

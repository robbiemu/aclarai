"""Run with the provider's isolated server environment, passing an installed CLI."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from aclarai_contracts import to_dict
from disposable import disposable
from scenarios import NOTES, TRIALS


def exercise(server, client):
    root = server.root
    config = root / "profile.json"
    vault = root / "scratch"
    vault.mkdir()
    (vault / ".aclarai-scratch").touch()
    for path, text in NOTES.items():
        (vault / path).write_text(text + "\n")
    sentinel = "private-never-remote-9078"
    (vault / f"{sentinel}.md").write_text(sentinel)
    cfg = {
        "vault": str(vault),
        "state": str(root / "local"),
        "scope": to_dict(server.scope),
        "connection": server.config,
    }
    config.write_text(json.dumps(cfg))
    options = {
        "cwd": root,
        "env": {"HOME": str(root), "PATH": os.defpath},
        "text": True,
    }
    args = [str(client), "--profile", str(config)]

    def run(*cmd):
        return json.loads(
            subprocess.check_output(args + list(cmd), timeout=60, **options)
        )

    trial = server.put(*TRIALS[0])
    server.put(
        "independent", "The committee selected the smaller battery to save space."
    )
    assert len(run("preview")["work"]) == 2
    interrupted = run("backfill", "--batch", "1", "--cycles", "1")
    assert interrupted["remaining"] == 1
    assert run("stop")["paused"] and run("backfill")["paused"]
    recovered = run("resume")
    assert recovered["phase"] == "settled", recovered
    (group,) = run("review")
    assert {e["target"]["path"] for e in group["group"]["edits"]} == {
        "E2.md",
        "H2.md",
        "H1.md",
    }
    assert "open" in group["diff"] and "rerun" in group["diff"]
    before = {
        f.name: f.read_bytes() for f in (vault / "Aclarai Generated").glob("*.md")
    }
    assert before and any(b'kind: "topic"' in content for content in before.values())
    assert run("backfill")["processed"] == 0
    token = group["approval"]
    with (vault / "H1.md").open("a") as f:
        f.write("\nIndependent margin note.\n")
    assert run("apply", "--approve", token) == "applied"
    assert run("rollback", token) == "rolled_back"
    assert (vault / "H1.md").read_text().endswith("Independent margin note.\n")
    with subprocess.Popen(
        [*args, "follow", "--interval", "0.25"], stdout=subprocess.PIPE, **options
    ) as proc:
        try:
            assert json.loads(proc.stdout.readline())["phase"] == "settled"
            detail = server.put("E1", "The short outage lasted only two seconds.")
            start = time.monotonic()
            while time.monotonic() - start < 40:
                status = json.loads(proc.stdout.readline())
                if status["phase"] == "settled" and status["processed"]:
                    break
            assert status["processed"] == 1, status
            assert run("review")
            elapsed = time.monotonic() - start
            run("stop")
            assert proc.wait(10) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
    after = {f.name: f.read_bytes() for f in (vault / "Aclarai Generated").glob("*.md")}
    assert before.keys() & after.keys()
    changed = [k for k in before if before[k] != after.get(k)]
    assert 0 < len(changed) < len(before)
    assert run("resume")["processed"] == 0
    again = run("review")
    fresh = root / "fresh"
    fresh.mkdir()
    for p in vault.glob("*.md"):
        (fresh / p.name).write_bytes(p.read_bytes())
    (fresh / ".aclarai-scratch").touch()
    config.write_text(
        json.dumps(dict(cfg, vault=str(fresh), state=str(root / "fresh-state")))
    )
    assert run("backfill")["phase"] == "settled"
    assert again == run("review")
    assert after == {
        f.name: f.read_bytes() for f in (fresh / "Aclarai Generated").glob("*.md")
    }
    server.delete(trial.ref.unit_id)
    assert run("backfill")["pending"] == []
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
    capture = (root / "capture").read_text()
    assert not any(
        word in capture
        for word in [sentinel, "H2.md", "periodic", "E2.md", "Independent margin"]
    )
    assert "/retain" not in capture and "/recall" not in capture
    print(
        json.dumps(
            {
                "installed": True,
                "changed": len(changed),
                "unchanged": len(before) - len(changed),
                "converged": True,
                "seconds_to_review": elapsed,
                "edits": 3,
                "capture_clean": True,
            }
        )
    )


if __name__ == "__main__":
    with disposable() as s:
        exercise(s, Path(sys.argv[1]).resolve())

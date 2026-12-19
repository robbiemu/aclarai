"""Exercise an installed aclarai[neo4j] CLI against an empty disposable database.

Start a fresh authenticated Neo4j Community instance on a private loopback port.
Supply ACLARAI_TEST_BOLT and ACLARAI_TEST_PASSWORD for its temporary neo4j user.
Run python -B components/tests/installed_neo4j.py --disposable in the installed
environment. The fixture creates constraints and records. Discard the instance
afterwards. Never use an existing service, even if it has an empty database.
"""

import hashlib
import json
import logging
import os
import secrets
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from aclarai.profile import Profile
from aclarai_contracts import Evidence, Ref
from aclarai_neo4j import Writer
from aclarai_obsidian import GENERATED
from neo4j import GraphDatabase
from scenarios import NOTES, approved


def graph_state(driver):
    with driver.session(database="neo4j") as session:
        return (
            session.run("MATCH (n) RETURN count(n)").single()[0],
            session.run("SHOW CONSTRAINTS YIELD name RETURN count(name)").single()[0],
            session.run(
                "MATCH (p:AclaraiPartition) RETURN collect(p.generation)"
            ).single()[0],
        )


def pages(vault):
    result = {f.name: f.read_bytes() for f in (vault / GENERATED).glob("*.md")}
    for content in result.values():
        meta, body = content.split(b"---\n\n", 1)
        assert hashlib.sha256(body).hexdigest().encode() in meta
        assert b"approved" in meta and b"hindsight-generated" in meta
    return result


def exercise(root, uri, password, driver):
    empty = graph_state(driver)
    if empty != (0, 0, []):
        raise RuntimeError("A fresh disposable database is required")
    incorrect = secrets.token_hex(30)
    key = root / "reader.key"
    cli = Path(sys.executable).with_name("aclarai")
    workspace = "synthetic-" + secrets.token_hex(10)
    env = {"HOME": str(root), "TMPDIR": str(root), "PATH": os.defpath}

    def run(*args, code=0, name="trial"):
        profile = root / name / "profile.json"
        out = subprocess.run(
            [cli, "--profile", profile, *args],
            text=True,
            cwd=root,
            env=env,
            check=False,
            capture_output=True,
            timeout=60,
        )
        if any(
            s in out.stdout + out.stderr for s in (incorrect, password, str(root), uri)
        ):
            raise AssertionError("CLI disclosed private settings")
        assert out.returncode == code and not out.stderr, (args[0], out.returncode)
        return json.loads(out.stdout)

    def initialize(name):
        result = run(
            "init",
            "--non-interactive",
            "--backend",
            "neo4j",
            "--uri",
            uri,
            "--workspace",
            workspace,
            "--tag",
            "approved",
            "--user",
            "neo4j",
            "--password-file",
            key,
            name=name,
        )
        assert result["initialized"] and result["backend"] == "neo4j"
        config = root / name / "profile.json"
        profile = Profile.load(config)
        assert password not in config.read_text()
        assert profile.scope.workspace == workspace and profile.scope.tags == (
            "approved",
        )
        assert all(
            not (p.stat().st_mode & 0o077)
            for p in (config, config.parent, profile.vault, profile.state)
        )
        return profile

    profile = initialize("trial")
    vault = profile.vault
    offline = run("doctor", "--offline", "--require", "neo4j")
    assert offline["connection"] == "not_checked" and not offline["ready"]
    assert run("doctor", code=2)["connection"] == "credential_required"
    key.write_text(incorrect)
    key.chmod(0o600)
    assert run("doctor", code=2)["capabilities"] == {"partition": "denied"}
    key.write_text(password)
    assert run("doctor", code=2)["capabilities"] == {"partition": "incomplete"}
    assert graph_state(driver) == empty and not list(profile.state.iterdir())

    with Writer(profile.scope, uri, ("neo4j", password)) as writer:
        writer.initialize()
        # Keep E2 local in this editorial fixture. Provider conformance seeds both.
        (trial, _), _ = approved(profile.scope)
        writer.put(trial)
        writer.put(
            Evidence(
                Ref(profile.scope, "battery", "b", "1"),
                "The committee selected the smaller battery to save space.",
                tags=profile.scope.tags,
            )
        )
        before = graph_state(driver)
        ready = run("doctor", "--require", "neo4j")
        assert ready["ready"] and ready["capabilities"] == {"partition": "complete"}
        assert before == graph_state(driver) and not list(profile.state.iterdir())

        for filename, text in NOTES.items():
            (vault / filename).write_text(text + "\n")
        preview = run("preview")
        assert len(preview["work"]) == preview["evidence"] == 2 and not preview["holds"]
        one = run("backfill", "--batch", "1", "--cycles", "1")
        assert one["remaining"] == 1 and one["processed"] == 1
        assert run("stop")["paused"] and run("backfill")["paused"]
        end = run("resume")
        assert end["phase"] == "settled" and end["remaining"] == 0
        (group,) = run("review")
        edits = group["group"]["edits"]
        targets = {"E2.md", "H2.md", "H1.md"}
        assert len(edits) == 3 and {e["target"]["path"] for e in edits} == targets
        assert "open" in group["diff"] and "rerun" in group["diff"]
        original = pages(vault)
        assert all(
            any(b'kind: "' + kind + b'"' in c for c in original.values())
            for kind in [b"topic", b"synthesis"]
        )
        timestamps = {p: p.stat().st_mtime_ns for p in (vault / GENERATED).glob("*.md")}
        assert run("backfill")["processed"] == 0 and run("review") == [group]
        assert pages(vault) == original
        assert all(p.stat().st_mtime_ns == time for p, time in timestamps.items())

        with (vault / "H1.md").open("a") as f:
            f.write("\nIndependent margin note.\n")
        notes = {f.name: f.read_bytes() for f in vault.glob("*.md")}
        assert run("apply", "--approve", group["approval"]) == "applied"
        assert {
            name for name, data in notes.items() if (vault / name).read_bytes() != data
        } == targets
        assert run("rollback", group["approval"]) == "rolled_back"
        assert {f.name: f.read_bytes() for f in vault.glob("*.md")} == notes
        assert before == graph_state(driver)

        update = replace(
            trial,
            ref=replace(trial.ref, revision="2"),
            text=trial.text + " The outage lasted two seconds.",
        )
        writer.put(update, previous_revision="1")
    revised = graph_state(driver)
    status = run("follow", "--cycles", "1")
    assert status["phase"] == "settled" and status["processed"] == 1
    after = pages(vault)
    changed = sum(data != after.get(k) for k, data in original.items())
    assert 0 < changed < len(original)
    assert run("resume")["processed"] == 0
    again = run("review")
    assert len(again) == 1 and len(again[0]["group"]["edits"]) == 3
    assert again[0]["evidence"] and all(
        e["ref"]["revision"] == "2" for e in again[0]["evidence"]
    )
    fresh = initialize("fresh")
    for filename, data in notes.items():
        (fresh.vault / filename).write_bytes(data)
    assert run("backfill", name="fresh")["phase"] == "settled"
    assert pages(fresh.vault) == after and run("review", name="fresh") == again
    assert graph_state(driver) == revised
    return {
        "doctor": ["missing", "denied", "incomplete", "complete"],
        "edits_rolled_back": len(edits),
        "changed": changed,
        "unchanged": len(original) - changed,
        "converged": True,
    }


def main():
    if sys.argv[1:] != ["--disposable"] or not __debug__:
        raise SystemExit("Requires --disposable and enabled Python assertions")
    uri = os.environ.get("ACLARAI_TEST_BOLT", "")
    password = os.environ.get("ACLARAI_TEST_PASSWORD")
    try:
        port = urlsplit(uri).port
    except ValueError:
        port = None
    if not port or uri != f"bolt://127.0.0.1:{port}" or not password:
        raise SystemExit("Requires a disposable authenticated loopback Bolt endpoint")
    logging.getLogger("neo4j").setLevel(logging.ERROR)
    with (
        TemporaryDirectory() as temp,
        GraphDatabase.driver(uri, auth=("neo4j", password)) as driver,
    ):
        result = exercise(Path(temp).resolve(), uri, password, driver)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

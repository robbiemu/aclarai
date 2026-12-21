"""Full chat-to-vault exercises using the command entry point and disposable files."""

import importlib
import json
import os
import socket
import sys
from importlib import metadata

import pytest
from aclarai import chats, cli, onboarding
from aclarai.profile import Profile


@pytest.fixture
def run(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    def forbidden(*_args, **_kwargs):
        pytest.fail("offline chat workflow crossed a reader or model boundary")

    monkeypatch.setattr(Profile, "connect", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr("builtins.input", forbidden)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    versions = onboarding.compatibility()["distributions"]
    monkeypatch.setattr(metadata, "version", lambda name: versions[name]["version"])
    original = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name.startswith(("aclarai_hindsight", "aclarai_neo4j", "aclarai_claimify")):
            forbidden()
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_module)

    def call(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["aclarai", *map(str, args)])
        before = os.umask(0o077)
        try:
            result = cli.main()
        finally:
            os.umask(before)
        output = capsys.readouterr()
        assert result == code, output
        raw = output.out or output.err
        assert str(tmp_path) not in raw and "SENTINEL" not in raw
        return json.loads(raw)

    return call


def save_example(run, root):
    export = root / "conversations.json"
    export.write_text(json.dumps(run("example")))
    return export


def files(root):
    return {
        str(p.relative_to(root)): (p.stat().st_mtime_ns, p.read_bytes())
        for p in root.rglob("*")
        if p.is_file()
    }


def test_example_never_replaces_an_export_or_follows_a_link(run, tmp_path):
    assert run("example", "--output", "garden.json") == {
        "created": True,
        "conversations": 2,
    }
    path = tmp_path / "garden.json"
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_bytes()) == run("example")
    path.write_text("SENTINEL")
    (tmp_path / "link.json").symlink_to(path)
    for name in ("garden.json", "link.json", "../garden.json", "garden.zip"):
        assert run("example", "--output", name, code=2)["held"]
    assert path.read_text() == "SENTINEL"
    (tmp_path / ".obsidian").mkdir()
    assert run("example", "--output", "other.json", code=2)["held"]
    assert not (tmp_path / "other.json").exists()


def test_tutorial_offline_repeats_and_keeps_manual_work(run, tmp_path):
    source = save_example(run, tmp_path)
    assert run("init")["backend"] == "chats"
    root = tmp_path / ".aclarai"
    profile = Profile.load(root / "profile.json")
    assert not profile.incorporation and profile.connection == {}
    assert profile.scope.provider == "chats" and profile.scope.tags == ()
    before = files(root)
    for args in [("doctor",), ("doctor", "--offline")]:
        result = run(*args)
        assert result["ok"] and result["ready"] and result["connection"] == "local"
    assert run("status")["phase"] == "new"
    assert run("preview", source)["new"] == 2
    assert files(root) == before
    imported = run("import", source)
    assert (imported["turns"], imported["pages"], imported["topics"]) == (5, 11, 1)
    assert (imported["summaries"], imported["concepts"], imported["subjects"]) == (
        1,
        3,
        1,
    )
    assert (root / imported["preview"]).is_file()
    assert run("review")["preview"] == imported["preview"]
    before = files(root)
    assert run("import", source)["unchanged"] == 2 and files(root) == before
    dest = tmp_path / "Vault"
    assert run("publish", "--vault", dest, "--dry-run")["action"] == "create"
    assert not dest.exists() and files(root) == before
    result = run("publish", "--vault", "Vault")
    assert result["changed"]
    index = dest / result["index"]
    assert index.read_bytes() == (root / imported["preview"]).read_bytes()
    all_notes = "\n".join(p.read_text() for p in dest.rglob("*.md"))
    assert "rain garden" in all_notes and "discarded draft" not in all_notes
    assert "hindsight" not in all_notes.lower() and "sample-site" not in all_notes
    topic = next(index.parent.glob("Topic-*.md")).read_text()
    assert "We chose the west lawn" in topic and "Measure how far" in topic
    assert "one hour.…" not in topic and topic.count("Later in") == 2
    human = dest / "Notebook.md"
    human.write_text("SENTINEL")
    (dest / ".obsidian").mkdir()
    before = files(dest)
    assert run("publish", "--vault", dest / "aclarai", code=2)["held"]
    assert not run("publish", "--vault", dest)["changed"] and files(dest) == before
    more = tmp_path / "another.txt"
    more.write_text("User: What else belongs in a rain garden?\nAssistant: Flowers.")
    assert run("import", more)["conversations"] == 3
    assert run("publish", "--vault", dest)["action"] == "refresh"
    assert human.read_text() == "SENTINEL"
    index.write_text("SENTINEL")
    assert run("publish", "--vault", dest, code=2)["held"]
    assert index.read_text() == "SENTINEL"


def test_changed_source_is_explicit_and_missing_rows_do_not_delete(run, tmp_path):
    source = save_example(run, tmp_path)
    run("init")
    previous = run("import", source)
    data = json.loads(source.read_bytes())
    data[0]["title"] = "New title"
    source.write_text(json.dumps(data[:1]))
    assert run("preview", source)["revised"] == 1
    assert "--update" in run("import", source, code=2)["held"]
    assert run("status")["revision"] == previous["revision"]
    new = run("import", source, "--update")
    assert new["conversations"] == 2 and new["revision"] != previous["revision"]
    assert (tmp_path / ".aclarai" / previous["preview"]).exists()
    assert run("import", source)["unchanged"] == 1
    assert run("publish", "--vault", "vault")["changed"]
    index = (tmp_path / "vault/aclarai/Index.md").read_text()
    assert "New title" in index and "Testing drainage" in index


def test_reject_partial_archive_and_report_record_positions(run, tmp_path):
    source = save_example(run, tmp_path)
    run("init")
    data = json.loads(source.read_bytes())
    data.insert(
        1, {"id": "SENTINEL", "messages": [{"role": "assistant", "content": []}]}
    )
    source.write_text(json.dumps(data))
    before = files(tmp_path)
    held = run("import", source, code=2)
    assert held["unsupported"] == [{"file": 1, "records": [2]}]
    assert files(tmp_path) == before
    assert run("import", source, "--skip-unsupported")["conversations"] == 2
    source.write_text("SENTINEL")
    assert run("import", source, code=2)["held"]
    assert run("status")["conversations"] == 2


def test_conflicting_files_and_generated_text_are_not_new_evidence(run, tmp_path):
    path = tmp_path / "data.txt"
    other = tmp_path / "sub" / "data.txt"
    other.parent.mkdir()
    path.write_text("User: First")
    other.write_text("User: Second")
    run("init")
    assert run("import", path, other, code=2)["held"]
    assert run("status")["conversations"] == 0
    run("import", path)
    run("publish", "--vault", "Vault")
    assert run("import", "Vault/aclarai/Index.md", code=2)["held"]
    assert run("status")["conversations"] == 1


@pytest.mark.parametrize(
    "args",
    [
        ("--bank", "trial"),
        ("--no-pages",),
        ("--token-file", "SENTINEL"),
        ("--extension",),
        ("--uri", "SENTINEL"),
        ("--tag", "SENTINEL"),
    ],
)
def test_no_implicit_reader_selection(run, tmp_path, args):
    assert (
        run("init", *args, code=2)["held"] == "reader_options_require_explicit_backend"
    )
    assert not (tmp_path / ".aclarai").exists()


@pytest.mark.parametrize(
    "cmd",
    [
        ("estimate", "--plan", "SENTINEL"),
        ("backfill",),
        ("lineage", "SENTINEL"),
        ("delivery-plan", "--vault", "Vault"),
        ("status", "--verify-history"),
        ("follow",),
    ],
)
def test_reader_only_commands_do_not_start_any_work(run, tmp_path, cmd):
    run("init")
    before = files(tmp_path)
    assert run(*cmd, code=2)["held"]
    assert files(tmp_path) == before


def test_cannot_cross_workspace_or_symlink_boundaries(run, tmp_path):
    source = save_example(run, tmp_path)
    run("init")
    link = tmp_path / "link.json"
    link.symlink_to(source)
    assert run("import", link, code=2)["held"]
    run("import", source)
    for dest in (".aclarai/scratch/vault", ".aclarai/state/vault", ".aclarai", "."):
        assert run("publish", "--vault", dest, code=2)["held"]
    profile = tmp_path / ".aclarai/profile.json"
    settings = json.loads(profile.read_bytes())
    settings["connection"] = {"token_file": "SENTINEL"}
    profile.write_text(json.dumps(settings))
    assert run("doctor", code=2)["profile"] == "invalid"
    assert run("import", source, code=2)["held"]


@pytest.mark.parametrize(
    "bad", ["pointer", "collection", "preview", "extra", "missing"]
)
def test_modified_private_receipts_block_publication(run, tmp_path, bad):
    source = save_example(run, tmp_path)
    run("init")
    report = run("import", source)
    root = tmp_path / ".aclarai"
    state = root / "state"
    if bad == "pointer":
        (state / "current").write_text("../invalid")
    if bad == "missing":
        (state / "current").unlink()
    if bad == "collection":
        next(state.glob("collection-*.json")).write_text("SENTINEL")
    if bad == "preview":
        (root / report["preview"]).write_text("SENTINEL")
    if bad == "extra":
        (root / report["preview"]).with_name("extra.md").write_text("SENTINEL")
    assert (
        run("publish", "--vault", "out", code=2)["held"]
        and not (tmp_path / "out").exists()
    )


def test_interrupted_first_commit_resumes(run, tmp_path, monkeypatch):
    source = save_example(run, tmp_path)
    run("init")
    write = chats.atomic_file

    def crash(state, path, text, expected):
        if path.name == "current" and expected == "empty":
            raise OSError("interrupted")
        write(state, path, text, expected)

    with monkeypatch.context() as fault:
        fault.setattr(chats, "atomic_file", crash)
        assert run("import", source, code=2)["held"]
    assert run("import", source)["conversations"] == 2

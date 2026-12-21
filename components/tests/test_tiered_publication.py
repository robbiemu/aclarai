"""Assertions about what a reader can learn and navigate, using synthetic data."""

import json
import re
from dataclasses import replace

import pytest
import test_chat_workflow as chat_tests
from aclarai import publication
from aclarai.workflow import Held, Workspace
from aclarai_obsidian import GENERATED, Conflict, digest
from test_chat_workflow import save_example
from test_independent_workflow import GATE, MONITOR, Reader, profile, record

run = chat_tests.run

A = record(
    "brief", "a", "Adaptive retries improved continuity during brief injected failures."
)
B = record(
    "long", "b", "Adaptive retries improved continuity during sustained failures."
)
C = record(
    "comparison", "c", "Fixed retries improved throughput under normal conditions."
)
OBS = replace(
    record("combined", "o", "This paraphrase is not extra evidence."),
    kind="observation",
    sources=(A.ref, B.ref),
)


def reader_pages(root):
    pages = {}
    texts = {p.stem: p.read_text() for p in root.glob("*.md")}
    for name, text in texts.items():
        front, body = text.split("---\n\n", 1)
        fields = {
            k: json.loads(v)
            for k, v in (s.split(": ", 1) for s in front.splitlines()[1:])
        }
        assert all(stem in texts for stem in re.findall(r"\[\[([^|\]]+)", body))
        assert "[[generated:" not in text
        assert OBS.text not in text
        if fields["kind"] in {"concept", "subject"}:
            key = fields["kind"], fields["title"]
            assert key not in pages
            pages[key] = name, fields["citations"], body
    return pages


def files(directory):
    return {p.name: p.read_bytes() for p in directory.glob("*.md")}


def test_reader_consolidates_across_batches_and_delivers_the_reviewed_set(tmp_path):
    p = replace(profile(tmp_path), incorporation=False)
    target = tmp_path / "output"
    target.mkdir()
    (target / ".obsidian").mkdir()
    folder = p.vault / GENERATED
    with Workspace(p) as ws:
        assert ws.cycle(Reader(A), 1)["phase"] == "settled"
        page = reader_pages(folder)["concept", "Adaptive retries"]
        old = files(folder)
        reader = Reader(B, OBS, A)
        assert ws.cycle(reader, 1)["phase"] == "catching_up"
        assert files(folder) == old
        assert ws.cycle(reader, 1)["phase"] == "settled"
        name, refs, body = reader_pages(folder)["concept", "Adaptive retries"]
        assert page[0] == name and len(refs) == 2
        assert {r["unit_id"] for r in refs} == {"a", "b"}
        assert "brief" in body and "sustained" in body and "Combined evidence" in body
        reader = Reader(A, B, C, OBS)
        assert ws.cycle(reader, 5)["phase"] == "settled"
        overview = reader_pages(folder)
        assert set(overview) == {
            ("concept", "Adaptive retries"),
            ("concept", "Fixed retries"),
            ("subject", "Retry strategies"),
        }
        subject, refs, body = overview["subject", "Retry strategies"]
        assert len(refs) == 3 and "Common threads" in body
        assert "continuity" in body and "throughput" in body and "differ" in body
        assert subject in overview["concept", "Adaptive retries"][2]
        assert (
            overview["concept", "Fixed retries"][0]
            in overview["concept", "Adaptive retries"][2]
        )
        old = files(folder)
        timestamp = folder.stat().st_mtime_ns
        assert ws.cycle(Reader(OBS, C, B, A), 10)["processed"] == 0
        assert files(folder) == old and timestamp == folder.stat().st_mtime_ns
        plan = publication.publish(ws, reader, target, "notes")
        assert plan["kinds"]["concept"] == 2 and plan["kinds"]["subject"] == 1
        receipt = plan["approval"]
        assert files(ws.state / "previews" / receipt) == old
        assert publication.publish(ws, reader, target, "notes", approve=receipt)[
            "changed"
        ]
        assert files(target / "notes") == old
        assert publication.withdraw(ws, target, "notes", receipt)["changed"]


def test_reader_revision_changes_in_place_and_failed_read_preserves_output(tmp_path):
    p = profile(tmp_path)
    folder = p.vault / GENERATED
    with Workspace(p) as ws:
        assert ws.cycle(Reader(A, B), 10)["phase"] == "settled"
        name = reader_pages(folder)["concept", "Adaptive retries"][0]
        revised = replace(
            B,
            ref=replace(B.ref, revision="r2"),
            text="Adaptive retries did not improve continuity during sustained failures.",
        )
        assert ws.cycle(Reader(A, revised), 10)["phase"] == "settled"
        revised_name, refs, body = reader_pages(folder)["concept", "Adaptive retries"]
        assert name == revised_name and "both results could hold" in body
        assert "no such benefit during sustained failures" in body
        assert {r["revision"] for r in refs} == {"r1", "r2"}
        before = files(folder)
        partial = Reader(A)
        partial.current = replace(partial.current, complete=False)
        assert ws.cycle(partial, 10)["phase"] == "retry"
        assert ws.cycle(Reader(A), 10)["phase"] == "held"
        assert files(folder) == before


def test_reader_compares_sources_before_and_after_joint_observation(tmp_path):
    p = profile(tmp_path)
    folder = p.vault / GENERATED
    with Workspace(p) as ws:
        assert ws.cycle(Reader(A, B), 10)["phase"] == "settled"
        (name,) = [
            k
            for k, v in files(folder).items()
            if b'title: "Adaptive retries across sources"' in v
        ]
        body = (folder / name).read_text()
        assert "brief injected failures and sustained failures" in body
        assert len(set(re.findall(r"\[\[(ref-[0-9a-f]+)\|Evidence\]\]", body))) == 2
        count = len(files(folder))
        assert ws.cycle(Reader(OBS, A, B), 10)["phase"] == "settled"
        assert len(files(folder)) == count
        assert "Joint reading" in (folder / name).read_text()
        assert name[:-3] in reader_pages(folder)["concept", "Adaptive retries"][2]


def test_reader_preserves_edits_in_visible_library(tmp_path):
    p = replace(profile(tmp_path), incorporation=False)
    folder = p.vault / GENERATED
    with Workspace(p) as ws:
        assert ws.cycle(Reader(A), 10)["phase"] == "settled"
        note = next(folder.glob("*.md"))
        note.write_text("my manual revision")
        with pytest.raises((Conflict, Held)):
            publication.publish(ws, Reader(A), tmp_path / "out", "notes")
        result = ws.cycle(Reader(A, B), 10)
        assert result["phase"] == "held" and "library" in result["holds"]
        assert note.read_text() == "my manual revision"


def test_missing_library_target_blocks_an_editor_approval(tmp_path):
    p = profile(tmp_path, {"gate": GATE})
    reader = Reader(MONITOR)
    with Workspace(p) as ws:
        assert ws.cycle(reader, 5)["phase"] == "settled"
        (proposal,) = ws.review()
        before = files(p.vault)
        target = next(
            f for f in (p.vault / GENERATED).glob("*.md") if f.stem in proposal["diff"]
        )
        target.write_text("Manual edit")
        with pytest.raises((Conflict, Held)):
            ws.apply(reader, proposal["approval"])
        assert files(p.vault) == before
        assert ws.cycle(reader, 5)["phase"] == "held"
        assert not ws.review()
        assert target.read_text() == "Manual edit"


def test_legacy_scratch_is_never_repurposed(tmp_path):
    p = replace(profile(tmp_path), incorporation=False)
    folder = p.vault / GENERATED
    ws = Workspace(p)
    state = ws.read()
    del state["private_references"]
    ws.file.write_text(json.dumps(state))
    with ws:
        assert ws.cycle(Reader(A, B, OBS), 20)["phase"] == "settled"
        assert len(list(folder.glob("*.md"))) == 12
        before = files(folder)
        report = ws.cycle(Reader(A, B, OBS), 20)
        assert files(folder) == before and report["processed"] == 0
        view = reader_pages(p.state / report["library"])
        assert len(view) == 2 and len(view["concept", "Adaptive retries"][1]) == 2


def test_legacy_graph_reference_accepts_only_the_exact_old_marker(tmp_path):
    scope = replace(A.ref.scope, provider="neo4j", tags=("approved",))
    p = replace(profile(tmp_path), scope=scope, incorporation=False)
    reader = Reader(replace(A, ref=replace(A.ref, scope=scope), tags=scope.tags))
    reader.current = replace(reader.current, scope=scope)
    ws = Workspace(p)
    state = ws.read()
    del state["private_references"]
    ws.file.write_text(json.dumps(state))
    with ws:
        assert ws.cycle(reader, 5)["phase"] == "settled"
        entry = next(iter(ws.data["completed"].values()))
        for stem in entry["files"]:
            f = ws.pub.generated / (stem + ".md")
            older = f.read_text().replace(
                '["aclarai-generated","approved"]', '["approved","hindsight-generated"]'
            )
            assert "hindsight-generated" in older
            f.write_text(older)
            entry["files"][stem] = digest(older)
        before = files(ws.pub.generated)
        report = ws.cycle(reader, 5)
        assert report["phase"] == "settled" and report["processed"] == 0
        assert files(ws.pub.generated) == before
        assert all(
            b"aclarai-generated" in b
            for b in files(ws.state / report["library"]).values()
        )
        # Even a matching checkpoint hash cannot bless a foreign body.
        damaged = older + "unrelated change"
        f.write_text(damaged)
        entry["files"][stem] = digest(damaged)
        assert "library" in ws.cycle(reader, 5)["holds"]
        assert f.read_text() == damaged


def test_a_missing_test_and_a_failed_test_have_different_summaries(run, tmp_path):
    path = tmp_path / "inspection.json"
    turn = {"role": "user", "content": "We did not test the roof coating."}
    chat = {"id": "inspection", "title": "Roof coating", "messages": [turn]}
    path.write_text(json.dumps(chat))
    run("init")
    run("import", path)
    run("publish", "--vault", "Vault")
    folder = tmp_path / "Vault/aclarai"
    (first,) = folder.glob("Summary-*.md")
    before = first.read_text()
    assert "missing evidence" in before and "unsuccessful" not in before
    assert "#turn-1" in before

    turn["content"] = "We tested the roof coating. The test failed."
    path.write_text(json.dumps(chat))
    revised = run("import", path, "--update")
    preview = (tmp_path / ".aclarai" / revised["preview"]).parent
    (second,) = preview.glob("Summary-*.md")
    assert "unsuccessful" in second.read_text() and "#turn-1" in second.read_text()
    assert "missing evidence" not in second.read_text()
    assert first.read_text() == before


def test_collection_review_preserves_prior_preview_and_links(run, tmp_path):
    path = save_example(run, tmp_path)
    run("init")
    initial = run("import", path)
    preview = tmp_path / ".aclarai" / initial["preview"]
    pages = files(preview.parent)
    assert all(
        part in pages["Index.md"]
        for part in (b"## Summaries", b"## Concepts", b"## Subjects")
    )
    summary = next(a.decode() for n, a in pages.items() if n.startswith("Summary-"))
    assert "west lawn" in summary and "footpath" in summary
    assert "suggested measuring" in summary and "one hour" in summary
    assert "discarded draft" not in summary
    assert len(set(re.findall(r"Chat-[a-f0-9]+\.md#turn-\d+", summary))) >= 3
    for body in pages.values():
        for name, anchor in re.findall(r"\]\(([^)#]+)(?:#([^)]+))?\)", body.decode()):
            assert name in pages
            assert not anchor or "## " + anchor in pages[name].decode()
    assert run("publish", "--vault", "Vault")["changed"]
    assert files(tmp_path / "Vault/aclarai") == pages
    raw = json.loads(path.read_bytes())
    raw[1]["mapping"]["c"] = {
        "parent": "b",
        "message": {
            "author": {"role": "user"},
            "content": {
                "content_type": "text",
                "parts": ["We measured a drop of 18 mm in one hour."],
            },
        },
    }
    raw[1]["current_node"] = "c"
    path.write_text(json.dumps(raw))
    revised = run("import", path, "--update")
    updated = files((tmp_path / ".aclarai" / revised["preview"]).parent)
    assert updated.keys() == pages.keys() and updated != pages
    assert files(preview.parent) == pages
    assert any(
        b"18 mm" in body for n, body in updated.items() if n.startswith("Summary-")
    )
    assert files(tmp_path / "Vault/aclarai") == pages
    assert run("publish", "--vault", "Vault")["changed"]
    assert files(tmp_path / "Vault/aclarai") == updated


def test_old_chat_preview_requires_explicit_upgrade(run, tmp_path, monkeypatch):
    import aclarai_reasoning

    path = save_example(run, tmp_path)
    run("init")
    with monkeypatch.context() as patch:
        patch.setattr(aclarai_reasoning, "synthesize_chats", lambda _: ())
        old = run("import", path)
        assert old["pages"] == 6
        run("publish", "--vault", "Vault")
    first = files(tmp_path / "Vault/aclarai")
    status = run("status")
    assert (
        status["phase"] == "upgrade_available" and status["preview"] == old["preview"]
    )
    assert "aclarai review" in run("publish", "--vault", "Vault", code=2)["held"]
    upgrade = run("review")
    assert upgrade["summaries"] == 1 and upgrade["revision"] == old["revision"]
    assert files(tmp_path / "Vault/aclarai") == first
    assert run("publish", "--vault", "Vault")["changed"]
    assert files((tmp_path / ".aclarai" / old["preview"]).parent) == first


def test_writer_review_is_explicit_bounded_and_bound_to_the_revision(run, tmp_path):
    from aclarai.synthesis import prepare_draft

    source = save_example(run, tmp_path)
    run("init")
    local = run("import", source)
    profile_file = tmp_path / ".aclarai/profile.json"
    calls = []

    def reply(prompt):
        calls.append(prompt)
        evidence = json.loads(prompt.split("\n", 1)[1])["passages"]
        assert all(set(item) == {"index", "speaker", "text"} for item in evidence)
        return json.dumps(
            {
                "text": "The proposed check records the change in water level and soil conditions.",
                "sources": [s["index"] for s in evidence],
            }
        )

    with pytest.raises(ValueError):
        prepare_draft(profile_file, complete=reply, limit=4)
    assert calls == []
    drafted = prepare_draft(profile_file, complete=reply, limit=5)
    assert len(calls) == 5
    assert all("discarded draft" not in p and "sample-site" not in p for p in calls)
    approved = drafted["approval"]
    preview = tmp_path / ".aclarai" / drafted["preview"]
    assert preview.is_file() and drafted["preview"] != local["preview"]
    assert run("publish", "--vault", "Assisted", "--draft", approved)["changed"]
    assert files(tmp_path / "Assisted/aclarai") == files(preview.parent)
    run("publish", "--vault", "Original")
    assert not any(
        b"Model-assisted" in blob
        for blob in files(tmp_path / "Original/aclarai").values()
    )
    assert (
        sum(
            b"Model-assisted" in blob
            for blob in files(tmp_path / "Assisted/aclarai").values()
        )
        == 5
    )
    preview.write_text("manual edit")
    assert run("publish", "--vault", "Out", "--draft", approved, code=2)["held"]
    assert not (tmp_path / "Out").exists()
    more = tmp_path / "new.txt"
    more.write_text("User: We decided to replace the lawn.")
    run("import", more)
    assert (
        "collection"
        in run("publish", "--vault", "Out", "--draft", approved, code=2)["held"]
    )
    assert len(calls) == 5

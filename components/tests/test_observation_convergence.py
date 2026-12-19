"""Reconcile changing observation inventories against disposable scratch vaults."""

import json
import re
from dataclasses import replace
from importlib.util import find_spec
from uuid import UUID

import aclarai_obsidian
import pytest
from aclarai.lineage import JournalStore
from aclarai.workflow import Workspace
from aclarai_contracts import Evidence, Inventory, Ref, Scope, to_dict
from aclarai_hindsight import HindsightProvider
from aclarai_obsidian import canonical
from test_independent_workflow import SCOPE, Reader, profile, snapshot


def memory(number, document, text, *sources):
    kind = "observation" if sources else "world"
    return {
        "id": str(UUID(int=number)),
        "bank_id": SCOPE.workspace,
        "document_id": document,
        "text": text,
        "state": "valid",
        "fact_type": kind,
        "type": kind,
        "tags": list(SCOPE.tags),
        "source_memory_ids": [row["id"] for row in sources],
    }


def hindsight(*rows):
    reader = HindsightProvider(
        SCOPE, base_url="http://127.0.0.1:1", token_file="unused", pages=False
    )
    details = {row["id"]: row for row in rows}

    def read(path, **params):
        if path == "memories/list":
            return dict(items=list(rows), total=len(rows), **params)
        assert path.startswith("memories/")
        return details[path.removeprefix("memories/")]

    reader._get = read
    return reader


def check_pages(files, inventory, groups):
    leaves = {
        e.ref.unit_id: to_dict(e.ref) for e in inventory.evidence if not e.sources
    }
    paraphrases = {e.text for e in inventory.evidence if e.sources}
    expected = {tuple(sorted(group)) for group in groups}
    pages = {}
    links = {}
    for name, (raw, _) in files.items():
        header, body = raw.decode().split("---\n\n", 1)
        assert not any(text in body for text in paraphrases)
        meta = dict(line.split(": ", 1) for line in header.splitlines()[1:])
        refs = json.loads(meta["citations"])
        units = tuple(sorted(r["unit_id"] for r in refs))
        assert units in expected
        assert all(r == leaves[r["unit_id"]] for r in refs)
        key = (json.loads(meta["kind"]), units)
        assert key not in pages
        pages[key] = name
        links[name] = re.findall(r"\[\[([^|\]]+)", body)
    assert {units for kind, units in pages if kind == "synthesis"} == expected
    for (_, units), name in pages.items():
        siblings = {n for (_, group), n in pages.items() if group == units} - {name}
        assert links[name] and all(link + ".md" in siblings for link in links[name])


def settle(config, reader, groups, processed):
    inventory = reader.inventory()
    assert inventory.complete and not inventory.holds
    with Workspace(config) as ws, pytest.MonkeyPatch.context() as patch:
        before = snapshot(ws)
        writes = []
        write = aclarai_obsidian.atomic_file

        def track(state, path, text, expected):
            if path.parent == ws.pub.generated:
                writes.append(path.name)
            write(state, path, text, expected)

        patch.setattr(aclarai_obsidian, "atomic_file", track)
        result = ws.cycle(reader, 20)
        assert result["phase"] == "settled" and not result["holds"], result
        assert result["checkpoint"]
        assert result["processed"] == processed
        assert result["completed"] == len(groups)
        after = snapshot(ws)
        changed = [
            n for n, (raw, _) in after.items() if n not in before or before[n][0] != raw
        ]
        assert sorted(writes) == sorted(changed)
        check_pages(after, inventory, groups)
        return result["checkpoint"], after


def compare_rebuild(root, reader, groups, checkpoint, files):
    config = replace(profile(root), scope=reader.inventory().scope)
    rebuilt, fresh = settle(config, reader, groups, len(groups))
    assert rebuilt == checkpoint
    assert {k: v[0] for k, v in fresh.items()} == {k: v[0] for k, v in files.items()}


def test_native_observation_churn_preserves_one_linked_publication(tmp_path):
    a = memory(1, "copper", "A copper sample weighed 10 grams.")
    b = memory(2, "glass", "A glass sample weighed 8 grams.")
    observations = [
        memory(3, None, "Copper weighed more.", a, b),
        memory(4, None, "The glass sample was lighter.", b, a),
    ]
    # Add the observation that sorts first only after the other has been published.
    reader = hindsight(a, b, *observations)
    first, last = sorted(
        observations, key=lambda row: canonical(reader.detail(row["id"]).ref)
    )
    config = profile(tmp_path / "live")
    groups = [(a["id"],), (b["id"],), (a["id"], b["id"])]
    _, initial = settle(config, hindsight(a, b, last), groups, 3)
    both = hindsight(a, b, last, first)
    checkpoint, after = settle(config, both, groups, 0)
    assert after == initial
    compare_rebuild(tmp_path / "both", both, groups, checkpoint, after)
    assert settle(config, hindsight(first, last, b, a), groups, 0) == (
        checkpoint,
        initial,
    )
    for surviving in (last, first):
        reader = hindsight(a, b, surviving)
        checkpoint, after = settle(config, reader, groups, 0)
        assert after == initial
    compare_rebuild(tmp_path / "replacement", reader, groups, checkpoint, after)


def test_equal_text_and_same_documents_can_support_distinct_observations(tmp_path):
    a = memory(1, "trial", "The sample weighed 10 grams.")
    b = memory(2, "trial", a["text"])
    c = memory(3, "control", a["text"])
    ac = memory(4, None, "Trial and control measurements were compared.", a, c)
    bc = memory(5, None, ac["text"], b, c)
    ab = memory(6, None, "Both samples weighed the same.", a, b)
    x, y, z = (row["id"] for row in (a, b, c))
    groups = [(x, y), (z,), (x, z), (y, z)]
    config = profile(tmp_path / "live")
    _, before = settle(config, hindsight(a, b, c, ac, bc), groups, 4)
    _, single = settle(config, hindsight(a, b, c, ac, bc, ab), groups, 0)
    assert single == before

    revised = dict(a, text="The sample weighed 11 grams.")
    reader = hindsight(revised, b, c, ac, bc)
    checkpoint, after = settle(config, reader, groups, 2)
    assert before.keys() == after.keys()
    for name, (raw, _) in before.items():
        if x.encode() in raw:
            assert after[name][0] != raw
        else:
            assert after[name] == before[name]
    compare_rebuild(tmp_path / "fresh", reader, groups, checkpoint, after)


GRAPH = Scope("neo4j", "lab")


def graph_reader(*records):
    reader = Reader()
    reader.current = Inventory(GRAPH, records)
    return reader


def test_nested_observations_cite_unique_current_leaves(tmp_path, monkeypatch):
    if find_spec("aclarai_neo4j") is None:
        # The graph adapter has no history plugin. Keep the host test runnable
        # without installing the optional driver for this in-memory inventory.
        monkeypatch.setattr(JournalStore, "plugin", None)
    a = Evidence(Ref(GRAPH, "copper", "a", "1"), "Copper weighed 10 grams.")
    b = Evidence(Ref(GRAPH, "glass", "b", "1"), "Glass weighed 8 grams.")
    c = Evidence(Ref(GRAPH, "carbon", "c", "1"), "Carbon weighed 6 grams.")

    def observation(unit, *sources):
        return Evidence(
            Ref(GRAPH, "summary", unit, "1"),
            "These samples had different weights.",
            kind="observation",
            sources=tuple(e.ref for e in sources),
        )

    ab = observation("ab", a, b)
    abc = observation("abc", ab, c)
    bc = observation("bc", b, c)
    diamond = observation("diamond", ab, bc)
    config = replace(profile(tmp_path / "live"), scope=GRAPH)
    groups = [("a",), ("b",), ("c",), ("a", "b"), ("a", "b", "c")]
    _, first = settle(config, graph_reader(a, b, c, ab, abc), groups, 5)
    groups.append(("b", "c"))
    # The two paths to b count once. Both shapes support the same three leaves.
    both = graph_reader(abc, diamond, bc, ab, c, b, a)
    _, after = settle(config, both, groups, 1)
    assert first.items() <= after.items()
    reader = graph_reader(diamond, bc, ab, c, b, a)
    checkpoint, remaining = settle(config, reader, groups, 0)
    assert remaining == after
    compare_rebuild(tmp_path / "fresh", reader, groups, checkpoint, after)

    # A still-present intermediate with a different revision cannot stand in
    # for the one pinned by the diamond, even with an identical leaf set.
    newer = replace(ab, ref=replace(ab.ref, revision="2"))
    with Workspace(config) as ws:
        blocked = ws.cycle(graph_reader(a, b, c, newer, bc, diamond), 20)
        assert blocked["phase"] == "retry" and blocked["holds"]
        assert blocked["checkpoint"] == checkpoint
        assert snapshot(ws) == after

"""Compatibility of the legacy generated-summary updater in an isolated directory."""

from unittest.mock import Mock

from aclarai_shared.claim_concept_linking import (
    ClaimConceptLinkResult,
    RelationshipType,
    Tier2MarkdownUpdater,
)
from aclarai_shared.config import PathsConfig, aclaraiConfig


def _link(claim, concept):
    return ClaimConceptLinkResult(
        claim, concept, RelationshipType.MENTIONS_CONCEPT, 0.9
    )


def test_group_links_by_source_and_write_only_once(tmp_path):
    config = aclaraiConfig(
        vault_path=str(tmp_path), paths=PathsConfig(tier2="summaries")
    )
    lookup = Mock()
    lookup.get_claims_source_files.return_value = {
        "a": "doc",
        "b": "doc",
        "c": "missing",
    }
    updater = Tier2MarkdownUpdater(config, lookup)
    page = tmp_path / "summaries" / "nested" / "test.md"
    page.parent.mkdir(parents=True)
    original = "Claim.\n<!-- aclarai:id=doc ver=4 -->\n^doc\n"
    page.write_text(original, encoding="utf-8")
    other = tmp_path / "other.md"
    other.write_text(original, encoding="utf-8")
    links = [
        _link("a", "concept_1"),
        _link("b", "concept_1"),
        _link("c", "concept_2"),
        _link("unmapped", "concept_3"),
    ]
    # Existing counters count linked claims, even when they share a wikilink.
    assert updater.update_files_with_links(links) == {
        "files_processed": 2,
        "files_updated": 1,
        "links_added": 2,
        "errors": [],
    }
    lookup.get_claims_source_files.assert_called_once_with(["a", "b", "c", "unmapped"])
    expected = (
        "Claim.\n<!-- aclarai:id=doc ver=5 -->\n\n\nSee also: [[concept_1]]\n\n^doc\n"
    )
    assert page.read_text(encoding="utf-8") == expected
    assert other.read_text(encoding="utf-8") == original
    assert updater.update_files_with_links(links) == {
        "files_processed": 2,
        "files_updated": 0,
        "links_added": 0,
        "errors": [],
    }
    assert page.read_text(encoding="utf-8") == expected


def test_missing_lookup_and_failed_write(tmp_path, monkeypatch):
    updater = Tier2MarkdownUpdater(aclaraiConfig(vault_path=str(tmp_path)))
    links = [_link("a", "concept_1")]
    assert updater.update_files_with_links(links)["files_processed"] == 0
    updater.neo4j_manager = Mock()
    updater.neo4j_manager.get_claims_source_files.return_value = {"a": "doc"}
    page = updater.tier2_dir / "test.md"
    page.parent.mkdir(parents=True, exist_ok=True)
    original = "Claim.\n<!-- aclarai:id=doc ver=4 -->"
    page.write_text(original, encoding="utf-8")
    monkeypatch.setattr(
        "aclarai_shared.claim_concept_linking.markdown_updater.write_file_atomically",
        Mock(side_effect=OSError("read-only")),
    )
    assert updater.update_files_with_links(links) == {
        "files_processed": 0,
        "files_updated": 0,
        "links_added": 0,
        "errors": ["Failed to update file for doc: read-only"],
    }
    assert page.read_text(encoding="utf-8") == original

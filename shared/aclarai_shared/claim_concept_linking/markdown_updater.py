"""Coordinate legacy claim lookups and generated Tier 2 Markdown updates."""

import logging
from pathlib import Path
from typing import Any

from aclarai_editor.legacy_markdown import add_concept_links, increment_versions
from aclarai_obsidian.legacy_blocks import find_summary

from ..config import aclaraiConfig, load_config
from ..import_system import write_file_atomically
from .models import ClaimConceptLinkResult

logger = logging.getLogger(__name__)


class Tier2MarkdownUpdater:
    """Retain the legacy service configuration, lookup and batch statistics."""

    def __init__(self, config: aclaraiConfig | None = None, neo4j_manager=None):
        self.config = config or load_config()
        self.neo4j_manager = neo4j_manager
        self.vault_path = Path(self.config.vault_path)
        self.tier2_dir = self.vault_path / (
            getattr(self.config.paths, "tier2", None) or ""
        )

    def update_files_with_links(
        self, link_results: list[ClaimConceptLinkResult]
    ) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "files_processed": 0,
            "files_updated": 0,
            "links_added": 0,
            "errors": [],
        }
        for aclarai_id, links in self._group_links_by_file(link_results).items():
            try:
                updated = self._update_single_file(aclarai_id, links)
                stats["files_processed"] += 1
                if updated:
                    stats["files_updated"] += 1
                    stats["links_added"] += len(links)
            except Exception as exc:
                message = f"Failed to update file for {aclarai_id}: {exc}"
                stats["errors"].append(message)
                logger.error("%s", message)
        return stats

    def _group_links_by_file(
        self, link_results: list[ClaimConceptLinkResult]
    ) -> dict[str, list[ClaimConceptLinkResult]]:
        if not self.neo4j_manager:
            logger.warning("No Neo4j manager available for file lookup")
            return {}
        sources = self.neo4j_manager.get_claims_source_files(
            [link.claim_id for link in link_results]
        )
        groups: dict[str, list[ClaimConceptLinkResult]] = {}
        for link in link_results:
            if source := sources.get(link.claim_id):
                groups.setdefault(source, []).append(link)
            else:
                logger.warning("No source file found for claim %s", link.claim_id)
        return groups

    def _update_single_file(
        self, aclarai_id: str, file_links: list[ClaimConceptLinkResult]
    ) -> bool:
        path = self._find_file_by_aclarai_id(aclarai_id)
        if not path:
            logger.warning("Could not find file for aclarai_id: %s", aclarai_id)
            return False
        original = path.read_text(encoding="utf-8")
        updated = self._add_wikilinks_to_content(original, file_links)
        if updated == original:
            return False
        write_file_atomically(path, self._increment_version(updated))
        return True

    def _find_file_by_aclarai_id(self, aclarai_id: str) -> Path | None:
        return find_summary(self.tier2_dir, aclarai_id)

    def _add_wikilinks_to_content(
        self, content: str, file_links: list[ClaimConceptLinkResult]
    ) -> str:
        return add_concept_links(content, (link.concept_id for link in file_links))

    _increment_version = staticmethod(increment_versions)

"""Adapt the legacy score service to local text edits and atomic file writes."""

import logging
from pathlib import Path

from aclarai_editor import legacy_markdown
from aclarai_shared.vault.legacy import try_write_file

logger = logging.getLogger(__name__)


class MarkdownUpdaterService:
    """Keep the existing score service API for legacy generated files only."""

    ACLARAI_ID_PATTERN = legacy_markdown.ACLARAI_ID_PATTERN
    ACLARAI_SCORE_PATTERN_TEMPLATE = legacy_markdown.ACLARAI_SCORE_PATTERN_TEMPLATE
    _atomic_write = staticmethod(try_write_file)
    _find_block_and_update_score = staticmethod(legacy_markdown.update_score)

    def add_or_update_decontextualization_score(
        self, filepath_str: str, block_id: str, score: float | None
    ) -> bool:
        return self.add_or_update_score(
            filepath_str, block_id, "decontextualization_score", score
        )

    def add_or_update_score(
        self,
        filepath_str: str,
        block_id: str,
        score_name: str,
        score: float | None,
    ) -> bool:
        filepath = Path(filepath_str)
        try:
            with open(filepath, "r", encoding="utf-8") as source:
                content = source.read()
        except FileNotFoundError:
            logger.error("Markdown file not found: %s", filepath)
            return False
        except (OSError, UnicodeError):
            logger.exception("Error reading Markdown file %s", filepath)
            return False
        updated, status = self._find_block_and_update_score(
            content, block_id, score_name, score
        )
        if updated is None:
            logger.warning("%s", status)
            return False
        if not self._atomic_write(filepath, updated):
            logger.error("Atomic write failed for %s", filepath)
            return False
        return True

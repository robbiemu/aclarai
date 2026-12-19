"""Adapt legacy concept promotion to the standalone Tier 3 renderer."""

import logging
from pathlib import Path

from aclarai_obsidian.summary_pages import concept_filename, promoted_concept_page

from aclarai_shared.config import aclaraiConfig
from aclarai_shared.graph.models import Concept
from aclarai_shared.import_system import write_file_atomically

logger = logging.getLogger(__name__)


class ConceptFileWriter:
    """Save a promoted concept under the configured legacy Tier 3 path."""

    def __init__(self, config: aclaraiConfig | None = None):
        self.config = config or aclaraiConfig()
        self.concepts_dir = Path(self.config.vault_path) / (
            self.config.paths.tier3 or "concepts"
        )

    _generate_concept_filename = staticmethod(concept_filename)

    def _generate_concept_content(self, concept: Concept) -> str:
        return promoted_concept_page(concept.text, concept.concept_id, concept.version)

    def write_concept_file(self, concept: Concept) -> bool:
        try:
            path = self.concepts_dir / self._generate_concept_filename(concept.text)
            write_file_atomically(path, self._generate_concept_content(concept))
            return True
        except Exception:
            logger.exception("Failed to write concept file for %s", concept.concept_id)
            return False

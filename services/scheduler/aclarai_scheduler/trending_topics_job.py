"""
Trending Topics Job for aclarai scheduler.
This module implements the scheduled job for generating Trending Topics - <date>.md
from concept mention deltas over a configurable time window, following the
architecture from docs/arch/on-linking_claims_to_concepts.md and output format
from docs/arch/on-writing_vault_documents.md.
"""

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple, TypedDict

from aclarai_neo4j.legacy import analytics
from aclarai_obsidian.index_pages import trending_topics_page
from aclarai_shared import load_config
from aclarai_shared.config import TrendingTopicsJobConfig, aclaraiConfig
from aclarai_shared.graph.neo4j_manager import Neo4jGraphManager
from aclarai_shared.vault.legacy import try_write_file

logger = logging.getLogger(__name__)


class TrendingTopicsJobStats(TypedDict):
    """Type definition for job statistics."""

    success: bool
    concepts_analyzed: int
    trending_concepts_selected: int
    file_written: bool
    window_start: str
    window_end: str
    duration: float
    error_details: List[str]


class TrendingTopicsJob:
    """
    Job for generating Trending Topics - <date>.md from concept mention deltas.

    This job:
    1. Connects to Neo4j and tracks timestamps of SUPPORTS_CONCEPT and MENTIONS_CONCEPT edges
    2. Calculates mention deltas for each concept over the configured time window
    3. Selects top N concepts by growth (configurable count or percent)
    4. Generates markdown content following the "Trending Concepts Agent" format
    5. Writes the file atomically to the vault with aclarai:id tracking
    """

    def __init__(
        self,
        config: Optional[aclaraiConfig] = None,
        neo4j_manager: Optional[Neo4jGraphManager] = None,
    ):
        """Initialize trending topics job."""
        self.config = config or load_config(validate=True)
        self.neo4j_manager = neo4j_manager or Neo4jGraphManager(self.config)

        # Get job-specific configuration
        self.job_config: TrendingTopicsJobConfig = (
            self.config.scheduler.jobs.trending_topics
        )

        # Vault path from config
        self.vault_path = Path(self.config.vault_path)

    def _get_time_windows(self) -> Tuple[datetime, datetime, datetime]:
        return analytics.mention_windows(
            datetime.now(timezone.utc), self.job_config.window_days
        )

    def _get_concept_mention_deltas(self) -> List[Tuple[str, int, int, float]]:
        return analytics.mention_deltas(
            self.neo4j_manager,
            *self._get_time_windows(),
            min_mentions=self.job_config.min_mentions,
        )

    def _select_trending_concepts(
        self, concept_deltas: List[Tuple[str, int, int, float]]
    ) -> List[Tuple[str, int, int, float]]:
        return analytics.select_trending(
            concept_deltas, count=self.job_config.count, percent=self.job_config.percent
        )

    def _generate_markdown_content(
        self, trending_concepts: List[Tuple[str, int, int, float]]
    ) -> str:
        current_time, window_start, _ = self._get_time_windows()
        return trending_topics_page(trending_concepts, current_time, window_start)

    def _get_target_file_path(self) -> Path:
        """
        Generate the target file path with current date.

        Returns:
            Path object for the target file
        """
        current_time, _, _ = self._get_time_windows()
        current_date = current_time.strftime("%Y-%m-%d")

        # Replace {date} placeholder in target_file configuration
        target_filename = self.job_config.target_file.format(date=current_date)

        return self.vault_path / target_filename

    def _write_file_atomically(self, content: str, target_path: Path) -> bool:
        return try_write_file(target_path, content)

    def run_job(self) -> TrendingTopicsJobStats:
        """
        Execute the complete trending topics job.

        Returns:
            Dictionary with job statistics and results
        """
        start_time = time.time()
        current_time, window_start, _ = self._get_time_windows()

        stats: TrendingTopicsJobStats = {
            "success": False,
            "concepts_analyzed": 0,
            "trending_concepts_selected": 0,
            "file_written": False,
            "window_start": window_start.isoformat(),
            "window_end": current_time.isoformat(),
            "duration": 0.0,
            "error_details": [],
        }

        logger.info(
            "trending_topics_job.run_job: Starting Trending Topics job",
            extra={
                "service": "aclarai-scheduler",
                "filename.function_name": "trending_topics_job.run_job",
                "window_days": self.job_config.window_days,
                "min_mentions": self.job_config.min_mentions,
                "count": self.job_config.count,
                "percent": self.job_config.percent,
                "window_start": stats["window_start"],
                "window_end": stats["window_end"],
            },
        )

        try:
            # Step 1: Get concept mention deltas
            concept_deltas = self._get_concept_mention_deltas()
            stats["concepts_analyzed"] = len(concept_deltas)

            if not concept_deltas:
                logger.warning(
                    "trending_topics_job.run_job: No concepts found for Trending Topics generation",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "trending_topics_job.run_job",
                    },
                )
                # Still generate file with empty content

            # Step 2: Select trending concepts
            trending_concepts = self._select_trending_concepts(concept_deltas)
            stats["trending_concepts_selected"] = len(trending_concepts)

            # Step 3: Generate markdown content
            markdown_content = self._generate_markdown_content(trending_concepts)

            # Step 4: Write file atomically
            target_path = self._get_target_file_path()
            if self._write_file_atomically(markdown_content, target_path):
                stats["file_written"] = True
                stats["success"] = True
                logger.info(
                    f"trending_topics_job.run_job: Successfully completed Trending Topics job with {len(trending_concepts)} concepts",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "trending_topics_job.run_job",
                        "concepts_analyzed": len(concept_deltas),
                        "trending_concepts": len(trending_concepts),
                        "target_file": str(target_path),
                    },
                )
            else:
                stats["error_details"].append("Failed to write target file")

        except Exception as e:
            error_msg = f"Unexpected error in Trending Topics job: {e}"
            logger.error(
                f"trending_topics_job.run_job: {error_msg}",
                exc_info=True,
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "trending_topics_job.run_job",
                    "error": str(e),
                },
            )
            stats["error_details"].append(error_msg)

        finally:
            stats["duration"] = time.time() - start_time

        return stats

"""
Top Concepts Job for aclarai scheduler.
This module implements the scheduled job for generating Top Concepts.md from
PageRank analysis of (:Concept) nodes in the Neo4j knowledge graph, following
the architecture from docs/arch/idea-neo4J-ineteraction.md and output format
from docs/arch/on-writing_vault_documents.md.
"""

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple, TypedDict

from aclarai_neo4j.legacy import analytics
from aclarai_obsidian.index_pages import top_concepts_page
from aclarai_shared import load_config
from aclarai_shared.config import TopConceptsJobConfig, aclaraiConfig
from aclarai_shared.graph.neo4j_manager import Neo4jGraphManager
from aclarai_shared.vault.legacy import try_write_file

logger = logging.getLogger(__name__)


class TopConceptsJobStats(TypedDict):
    """Type definition for job statistics."""

    success: bool
    concepts_analyzed: int
    top_concepts_selected: int
    file_written: bool
    pagerank_executed: bool
    duration: float
    error_details: List[str]


class TopConceptsJob:
    """
    Job for generating Top Concepts.md from PageRank analysis.

    This job:
    1. Connects to Neo4j and projects a graph of (:Concept) nodes with relationships
    2. Executes PageRank algorithm using Graph Data Science library
    3. Selects top N concepts by PageRank score (configurable count or percent)
    4. Generates markdown content following the "Trending Concepts Agent" format
    5. Writes the file atomically to the vault with aclarai:id tracking
    """

    def __init__(
        self,
        config: Optional[aclaraiConfig] = None,
        neo4j_manager: Optional[Neo4jGraphManager] = None,
    ):
        """Initialize top concepts job."""
        self.config = config or load_config(validate=True)
        self.neo4j_manager = neo4j_manager or Neo4jGraphManager(self.config)

        # Get job-specific configuration
        self.job_config: TopConceptsJobConfig = self.config.scheduler.jobs.top_concepts

        # Vault path from config
        self.vault_path = Path(self.config.vault_path)
        self.target_file_path = self.vault_path / self.job_config.target_file

    def _project_concept_graph(self) -> bool:
        return analytics.project_concept_graph(self.neo4j_manager)

    def _execute_pagerank(self) -> bool:
        return analytics.execute_pagerank(self.neo4j_manager)

    def _get_top_concepts(self) -> List[Tuple[str, float]]:
        return analytics.ranked_concepts(
            self.neo4j_manager,
            count=self.job_config.count,
            percent=self.job_config.percent,
        )

    def _generate_markdown_content(self, concepts: List[Tuple[str, float]]) -> str:
        return top_concepts_page(concepts, datetime.now(timezone.utc))

    def _write_file_atomically(self, content: str) -> bool:
        return try_write_file(self.target_file_path, content)

    def run_job(self) -> TopConceptsJobStats:
        """
        Execute the complete top concepts job.

        Returns:
            Dictionary with job statistics and results
        """
        start_time = time.time()
        stats: TopConceptsJobStats = {
            "success": False,
            "concepts_analyzed": 0,
            "top_concepts_selected": 0,
            "file_written": False,
            "pagerank_executed": False,
            "duration": 0.0,
            "error_details": [],
        }

        logger.info(
            "top_concepts_job.run_job: Starting Top Concepts job",
            extra={
                "service": "aclarai-scheduler",
                "filename.function_name": "top_concepts_job.run_job",
                "target_file": self.job_config.target_file,
                "metric": self.job_config.metric,
                "count": self.job_config.count,
                "percent": self.job_config.percent,
            },
        )

        try:
            # Step 1: Project concept graph for GDS
            if not self._project_concept_graph():
                stats["error_details"].append("Failed to project concept graph")
                return stats

            # Step 2: Execute PageRank algorithm
            if not self._execute_pagerank():
                stats["error_details"].append("Failed to execute PageRank algorithm")
                return stats

            stats["pagerank_executed"] = True

            # Step 3: Get top concepts by PageRank score
            top_concepts = self._get_top_concepts()
            stats["concepts_analyzed"] = len(top_concepts)
            stats["top_concepts_selected"] = len(top_concepts)

            if not top_concepts:
                logger.warning(
                    "top_concepts_job.run_job: No concepts found for Top Concepts generation",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "top_concepts_job.run_job",
                    },
                )
                # Still generate file with empty content

            # Step 4: Generate markdown content
            markdown_content = self._generate_markdown_content(top_concepts)

            # Step 5: Write file atomically
            if self._write_file_atomically(markdown_content):
                stats["file_written"] = True
                stats["success"] = True
                logger.info(
                    f"top_concepts_job.run_job: Successfully completed Top Concepts job with {len(top_concepts)} concepts",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "top_concepts_job.run_job",
                        "concepts_processed": len(top_concepts),
                        "target_file": str(self.target_file_path),
                    },
                )
            else:
                stats["error_details"].append("Failed to write target file")

        except Exception as e:
            error_msg = f"Unexpected error in Top Concepts job: {e}"
            logger.error(
                f"top_concepts_job.run_job: {error_msg}",
                exc_info=True,
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "top_concepts_job.run_job",
                    "error": str(e),
                },
            )
            stats["error_details"].append(error_msg)

        finally:
            analytics.cleanup_pagerank(self.neo4j_manager)
            stats["duration"] = time.time() - start_time

        return stats

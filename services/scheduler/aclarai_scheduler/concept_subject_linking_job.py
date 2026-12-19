"""
Concept Subject Linking Job for aclarai scheduler.
This module implements the scheduled job for linking concepts to their subjects
by adding footer links in [[Concept]] Markdown files pointing to their parent
[[Subject:XYZ]] pages, following the architecture from
docs/arch/on-writing_vault_documents.md.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, TypedDict

from aclarai_editor.legacy_markdown import add_subject_footer, increment_versions
from aclarai_neo4j.legacy import queries as graph_ops
from aclarai_obsidian.legacy_blocks import concept_name as read_concept_name
from aclarai_shared import load_config
from aclarai_shared.config import ConceptSubjectLinkingJobConfig, aclaraiConfig
from aclarai_shared.graph.neo4j_manager import Neo4jGraphManager
from aclarai_shared.import_system import write_file_atomically

from .concept_clustering_job import ConceptClusteringJob

logger = logging.getLogger(__name__)


class ConceptSubjectLinkingJobStats(TypedDict):
    """Type definition for job statistics."""

    success: bool
    concepts_processed: int
    concepts_linked: int
    concepts_skipped: int
    files_updated: int
    neo4j_edges_created: int
    duration: float
    error_details: List[str]


class ConceptSubjectLinkingJob:
    """
    Job for linking concepts to their subjects.

    This job:
    1. Gets cluster assignments from the concept clustering job
    2. Finds all concept files in the vault
    3. For each concept, determines its subject(s) from cluster assignments
    4. Adds footer links to concept files pointing to their subject pages
    5. Increments version numbers using atomic writes
    6. Optionally creates Neo4j graph edges (:Concept)-[:PART_OF]->(:Subject)
    """

    def __init__(
        self,
        config: Optional[aclaraiConfig] = None,
        neo4j_manager: Optional[Neo4jGraphManager] = None,
        concept_clustering_job: Optional[ConceptClusteringJob] = None,
    ):
        """Initialize concept subject linking job."""
        self.config = config or load_config(validate=True)
        self.neo4j_manager = neo4j_manager or Neo4jGraphManager(self.config)
        self.concept_clustering_job = concept_clustering_job or ConceptClusteringJob(
            self.config
        )

        # Get job-specific configuration
        self.job_config: ConceptSubjectLinkingJobConfig = (
            self.config.scheduler.jobs.concept_subject_linking
        )

        # Get vault path
        self.vault_path = Path(self.config.vault_path)
        self.concepts_dir = self.vault_path / "concepts"

    def _get_cluster_assignments(self) -> Optional[Dict[str, int]]:
        """
        Get cluster assignments from the concept clustering job.

        Returns:
            Dictionary mapping concept_name to cluster_id, or None if not available
        """
        try:
            assignments = self.concept_clustering_job.get_cluster_assignments()
            if assignments:
                logger.info(
                    f"concept_subject_linking_job._get_cluster_assignments: Retrieved {len(assignments)} cluster assignments",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "concept_subject_linking_job._get_cluster_assignments",
                        "assignments_count": len(assignments),
                    },
                )
                return assignments
            else:
                logger.warning(
                    "concept_subject_linking_job._get_cluster_assignments: No cluster assignments available",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "concept_subject_linking_job._get_cluster_assignments",
                    },
                )
                return None

        except Exception as e:
            logger.error(
                f"concept_subject_linking_job._get_cluster_assignments: Failed to get cluster assignments: {e}",
                exc_info=True,
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_subject_linking_job._get_cluster_assignments",
                    "error": str(e),
                },
            )
            return None

    def _get_subject_name_by_cluster_id(self, cluster_id: int) -> Optional[str]:
        try:
            return graph_ops.subject_name_for_cluster(self.neo4j_manager, cluster_id)
        except Exception:
            logger.exception("Could not find the subject for cluster %s", cluster_id)
            return None

    def _get_concept_files(self) -> List[Path]:
        """
        Get all concept Markdown files in the vault.

        Returns:
            List of paths to concept files
        """
        try:
            if not self.concepts_dir.exists():
                logger.warning(
                    f"concept_subject_linking_job._get_concept_files: Concepts directory does not exist: {self.concepts_dir}",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "concept_subject_linking_job._get_concept_files",
                        "concepts_dir": str(self.concepts_dir),
                    },
                )
                return []

            concept_files = list(self.concepts_dir.glob("*.md"))
            logger.info(
                f"concept_subject_linking_job._get_concept_files: Found {len(concept_files)} concept files",
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_subject_linking_job._get_concept_files",
                    "files_count": len(concept_files),
                },
            )
            return concept_files

        except Exception as e:
            logger.error(
                f"concept_subject_linking_job._get_concept_files: Failed to get concept files: {e}",
                exc_info=True,
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_subject_linking_job._get_concept_files",
                    "error": str(e),
                },
            )
            return []

    def _extract_concept_name_from_file(self, file_path: Path) -> Optional[str]:
        try:
            return read_concept_name(file_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError):
            logger.exception("Could not read concept metadata in %s", file_path)
            return None

    def _add_subject_footer_links(self, content: str, subject_names: List[str]) -> str:
        return add_subject_footer(
            content, subject_names, self.job_config.footer_section_title
        )

    _increment_version = staticmethod(increment_versions)

    def _update_concept_file(
        self, file_path: Path, concept_name: str, subject_names: List[str]
    ) -> bool:
        try:
            original = file_path.read_text(encoding="utf-8")
            updated = self._add_subject_footer_links(original, subject_names)
            if updated == original:
                return False
            write_file_atomically(file_path, self._increment_version(updated))
            return True
        except Exception:
            logger.exception("Could not update subject links for %s", concept_name)
            return False

    def _create_neo4j_edge(self, concept_name: str, subject_name: str) -> bool:
        try:
            return graph_ops.ensure_subject_link(
                self.neo4j_manager, concept_name, subject_name
            )
        except Exception:
            logger.exception("Could not create the concept-subject link")
            return False

    def run_job(self) -> ConceptSubjectLinkingJobStats:
        """
        Execute the complete concept subject linking job.

        Returns:
            Dictionary with job statistics and results
        """
        start_time = time.time()
        stats: ConceptSubjectLinkingJobStats = {
            "success": False,
            "concepts_processed": 0,
            "concepts_linked": 0,
            "concepts_skipped": 0,
            "files_updated": 0,
            "neo4j_edges_created": 0,
            "duration": 0.0,
            "error_details": [],
        }

        logger.info(
            "concept_subject_linking_job.run_job: Starting concept subject linking job",
            extra={
                "service": "aclarai-scheduler",
                "filename.function_name": "concept_subject_linking_job.run_job",
                "create_neo4j_edges": self.job_config.create_neo4j_edges,
                "batch_size": self.job_config.batch_size,
            },
        )

        try:
            # Step 1: Get cluster assignments
            cluster_assignments = self._get_cluster_assignments()
            if not cluster_assignments:
                logger.warning(
                    "concept_subject_linking_job.run_job: No cluster assignments available",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "concept_subject_linking_job.run_job",
                    },
                )
                stats["error_details"].append("No cluster assignments available")
                return stats

            # Step 2: Get concept files
            concept_files = self._get_concept_files()
            if not concept_files:
                logger.warning(
                    "concept_subject_linking_job.run_job: No concept files found",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "concept_subject_linking_job.run_job",
                    },
                )
                stats["error_details"].append("No concept files found")
                return stats

            # Step 3: Process concept files
            for file_path in concept_files:
                try:
                    stats["concepts_processed"] += 1

                    # Extract concept name
                    concept_name = self._extract_concept_name_from_file(file_path)
                    if not concept_name:
                        stats["concepts_skipped"] += 1
                        continue

                    # Get cluster ID for this concept
                    cluster_id = cluster_assignments.get(concept_name)
                    if cluster_id is None:
                        logger.debug(
                            f"concept_subject_linking_job.run_job: No cluster assignment for concept {concept_name}",
                            extra={
                                "service": "aclarai-scheduler",
                                "filename.function_name": "concept_subject_linking_job.run_job",
                                "concept_name": concept_name,
                            },
                        )
                        stats["concepts_skipped"] += 1
                        continue

                    # Get subject name for this cluster
                    subject_name = self._get_subject_name_by_cluster_id(cluster_id)
                    if not subject_name:
                        stats["concepts_skipped"] += 1
                        continue

                    # Update concept file with subject link
                    if self._update_concept_file(
                        file_path, concept_name, [subject_name]
                    ):
                        stats["files_updated"] += 1
                        stats["concepts_linked"] += 1

                        # Create Neo4j edge if enabled
                        if (
                            self.job_config.create_neo4j_edges
                            and self._create_neo4j_edge(concept_name, subject_name)
                        ):
                            stats["neo4j_edges_created"] += 1
                    else:
                        stats["concepts_skipped"] += 1

                except Exception as e:
                    error_msg = f"Failed to process concept file {file_path}: {e}"
                    logger.error(
                        f"concept_subject_linking_job.run_job: {error_msg}",
                        exc_info=True,
                        extra={
                            "service": "aclarai-scheduler",
                            "filename.function_name": "concept_subject_linking_job.run_job",
                            "file_path": str(file_path),
                            "error": str(e),
                        },
                    )
                    stats["error_details"].append(error_msg)

            # Mark as successful if we processed at least some concepts
            if stats["concepts_processed"] > 0:
                stats["success"] = True

            logger.info(
                "concept_subject_linking_job.run_job: Completed concept subject linking job",
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_subject_linking_job.run_job",
                    "concepts_processed": stats["concepts_processed"],
                    "concepts_linked": stats["concepts_linked"],
                    "concepts_skipped": stats["concepts_skipped"],
                    "files_updated": stats["files_updated"],
                    "neo4j_edges_created": stats["neo4j_edges_created"],
                },
            )

        except Exception as e:
            error_msg = f"Unexpected error in concept subject linking job: {e}"
            logger.error(
                f"concept_subject_linking_job.run_job: {error_msg}",
                exc_info=True,
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_subject_linking_job.run_job",
                    "error": str(e),
                },
            )
            stats["error_details"].append(error_msg)

        finally:
            stats["duration"] = time.time() - start_time

        return stats

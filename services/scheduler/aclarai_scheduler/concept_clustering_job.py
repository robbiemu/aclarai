"""
Concept Clustering Job for aclarai scheduler.
This module implements the scheduled job for grouping related concepts into
thematic clusters using their embeddings, following the architecture from
docs/arch/on-concepts.md and docs/arch/on-vector_stores.md.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, TypedDict

from aclarai_neo4j.legacy import queries as graph_ops
from aclarai_reasoning.clustering import (
    ClusterAssignment,
    cluster_concepts,
    embedding_matrix,
)
from aclarai_shared import load_config
from aclarai_shared.config import ConceptClusteringJobConfig, aclaraiConfig
from aclarai_shared.graph.neo4j_manager import Neo4jGraphManager

if TYPE_CHECKING:
    import numpy as np
    from aclarai_shared.embedding.storage import aclaraiVectorStore

logger = logging.getLogger(__name__)


class ConceptClusteringJobStats(TypedDict):
    """Type definition for job statistics."""

    success: bool
    concepts_processed: int
    clusters_formed: int
    concepts_clustered: int
    concepts_outliers: int
    cache_updated: bool
    duration: float
    error_details: List[str]


class ConceptClusteringJob:
    """
    Job for grouping related concepts into thematic clusters.

    This job:
    1. Retrieves all canonical concepts from Neo4j
    2. Gets their embeddings from the concepts vector store
    3. Uses clustering algorithms (DBSCAN or hierarchical) to form groups
    4. Applies filters (min_concepts, max_concepts, similarity_threshold)
    5. Caches the cluster assignments for the Subject Summary Agent
    """

    def __init__(
        self,
        config: Optional[aclaraiConfig] = None,
        neo4j_manager: Optional[Neo4jGraphManager] = None,
        vector_store: Optional[aclaraiVectorStore] = None,
    ):
        """Initialize concept clustering job."""
        self.config = config or load_config(validate=True)
        self.neo4j_manager = neo4j_manager or Neo4jGraphManager(self.config)
        if vector_store is None:
            from aclarai_shared.embedding.storage import aclaraiVectorStore

            vector_store = aclaraiVectorStore(self.config)
        self.vector_store = vector_store

        # Get job-specific configuration
        self.job_config: ConceptClusteringJobConfig = (
            self.config.scheduler.jobs.concept_clustering
        )

        # Cache for cluster assignments
        self._cluster_cache: Optional[Dict[str, int]] = None
        self._cache_timestamp: Optional[float] = None

    def _get_concept_data(self) -> List[Tuple[str, str]]:
        try:
            return graph_ops.concepts_for_clustering(self.neo4j_manager)
        except Exception:
            logger.exception("Could not retrieve concepts for clustering")
            return []

    def _get_concept_embeddings(
        self, concept_names: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        vectors = (
            self.vector_store.get_embeddings_for_concepts(concept_names)
            if concept_names
            else {}
        )
        return embedding_matrix(concept_names, vectors or {})

    def _perform_clustering(
        self, embeddings: np.ndarray, concept_names: List[str]
    ) -> ClusterAssignment:
        try:
            return cluster_concepts(
                embeddings,
                concept_names,
                algorithm=self.job_config.algorithm,
                similarity_threshold=self.job_config.similarity_threshold,
                min_concepts=self.job_config.min_concepts,
                max_concepts=self.job_config.max_concepts,
            )
        except Exception:
            logger.exception("Concept clustering failed")
            return ClusterAssignment()

    def _update_cache(self, cluster_assignment: ClusterAssignment) -> bool:
        """
        Update the cluster assignment cache.

        Args:
            cluster_assignment: The cluster assignments to cache

        Returns:
            True if cache was updated successfully, False otherwise
        """
        try:
            self._cluster_cache = cluster_assignment.get_cluster_assignments()
            self._cache_timestamp = time.time()

            logger.info(
                f"concept_clustering_job._update_cache: Cache updated with {len(self._cluster_cache)} concept assignments",
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_clustering_job._update_cache",
                    "assignments_count": len(self._cluster_cache),
                    "timestamp": self._cache_timestamp,
                },
            )
            return True

        except Exception as e:
            logger.error(
                f"concept_clustering_job._update_cache: Failed to update cache: {e}",
                exc_info=True,
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_clustering_job._update_cache",
                    "error": str(e),
                },
            )
            return False

    def get_cluster_assignments(self) -> Optional[Dict[str, int]]:
        """
        Get cached cluster assignments for the Subject Summary Agent.

        Returns:
            Dictionary mapping concept_id to cluster_id, or None if cache is empty/expired
        """
        if self._cluster_cache is None or self._cache_timestamp is None:
            logger.debug(
                "concept_clustering_job.get_cluster_assignments: No cached assignments available",
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_clustering_job.get_cluster_assignments",
                },
            )
            return None

        # Check if cache is expired
        cache_age = time.time() - self._cache_timestamp
        if cache_age > self.job_config.cache_ttl:
            logger.debug(
                f"concept_clustering_job.get_cluster_assignments: Cache expired (age: {cache_age}s > ttl: {self.job_config.cache_ttl}s)",
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_clustering_job.get_cluster_assignments",
                    "cache_age": cache_age,
                    "cache_ttl": self.job_config.cache_ttl,
                },
            )
            return None

        return self._cluster_cache.copy()

    def run_job(self) -> ConceptClusteringJobStats:
        """
        Execute the complete concept clustering job.

        Returns:
            Dictionary with job statistics and results
        """
        start_time = time.time()
        stats: ConceptClusteringJobStats = {
            "success": False,
            "concepts_processed": 0,
            "clusters_formed": 0,
            "concepts_clustered": 0,
            "concepts_outliers": 0,
            "cache_updated": False,
            "duration": 0.0,
            "error_details": [],
        }

        logger.info(
            "concept_clustering_job.run_job: Starting concept clustering job",
            extra={
                "service": "aclarai-scheduler",
                "filename.function_name": "concept_clustering_job.run_job",
                "algorithm": self.job_config.algorithm,
                "similarity_threshold": self.job_config.similarity_threshold,
                "min_concepts": self.job_config.min_concepts,
                "max_concepts": self.job_config.max_concepts,
            },
        )

        try:
            # Step 1: Get concept data from Neo4j
            concept_data = self._get_concept_data()
            stats["concepts_processed"] = len(concept_data)

            if not concept_data:
                logger.warning(
                    "concept_clustering_job.run_job: No concepts found for clustering",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "concept_clustering_job.run_job",
                    },
                )
                stats["error_details"].append("No concepts found for clustering")
                return stats

            # Extract concept names
            concept_names = [name for _, name in concept_data]

            # Step 2: Get embeddings for concepts
            embeddings, valid_concept_names = self._get_concept_embeddings(
                concept_names
            )

            if len(embeddings) == 0:
                logger.warning(
                    "concept_clustering_job.run_job: No embeddings found for concepts",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "concept_clustering_job.run_job",
                    },
                )
                stats["error_details"].append("No embeddings found for concepts")
                return stats

            # Step 3: Perform clustering
            cluster_assignment = self._perform_clustering(
                embeddings, valid_concept_names
            )

            # Step 4: Update statistics
            clusters = cluster_assignment.get_clusters()
            stats["clusters_formed"] = len(clusters)
            stats["concepts_clustered"] = sum(
                len(concepts) for concepts in clusters.values()
            )
            stats["concepts_outliers"] = len(cluster_assignment.outliers)

            # Step 5: Update cache
            if self._update_cache(cluster_assignment):
                stats["cache_updated"] = True
                stats["success"] = True

                logger.info(
                    f"concept_clustering_job.run_job: Successfully completed clustering with {stats['clusters_formed']} clusters",
                    extra={
                        "service": "aclarai-scheduler",
                        "filename.function_name": "concept_clustering_job.run_job",
                        "concepts_processed": stats["concepts_processed"],
                        "clusters_formed": stats["clusters_formed"],
                        "concepts_clustered": stats["concepts_clustered"],
                        "concepts_outliers": stats["concepts_outliers"],
                    },
                )
            else:
                stats["error_details"].append("Failed to update cache")

        except Exception as e:
            error_msg = f"Unexpected error in concept clustering job: {e}"
            logger.error(
                f"concept_clustering_job.run_job: {error_msg}",
                exc_info=True,
                extra={
                    "service": "aclarai-scheduler",
                    "filename.function_name": "concept_clustering_job.run_job",
                    "error": str(e),
                },
            )
            stats["error_details"].append(error_msg)

        finally:
            stats["duration"] = time.time() - start_time

        return stats

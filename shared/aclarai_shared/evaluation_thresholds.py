"""Compatibility imports for the quality policy owned by aclarai-reasoning."""

import logging

from aclarai_reasoning.thresholds import compute_geometric_mean as _mean
from aclarai_reasoning.thresholds import (
    meets_quality_threshold,
    should_allow_concept_linking,
    should_allow_vault_promotion,
    should_include_in_summaries,
)

logger = logging.getLogger(__name__)

__all__ = [
    "compute_geometric_mean",
    "meets_quality_threshold",
    "should_allow_concept_linking",
    "should_allow_vault_promotion",
    "should_include_in_summaries",
]


def compute_geometric_mean(
    entailed_score: float | None,
    coverage_score: float | None,
    decontextualization_score: float | None,
) -> float | None:
    """Keep the original logging channel for legacy callers."""
    return _mean(entailed_score, coverage_score, decontextualization_score, log=logger)

"""Dataclass constructors retained for legacy services and positional callers."""

from dataclasses import dataclass, field
from typing import List, Optional

from aclarai_claimify.data_models import (
    CandidateCriteria,
    ContextWindow,
    DecompositionView,
    NodeType,
    ResultView,
    StageModels,
)

__all__ = [
    "NodeType",
    "ClaimifyConfig",
    "ClaimifyContext",
    "SentenceChunk",
    "ClaimCandidate",
    "SelectionResult",
    "DisambiguationResult",
    "DecompositionResult",
    "ClaimifyResult",
]


@dataclass
class SentenceChunk:
    """
    A sentence chunk to be processed by the Claimify pipeline.
    Represents individual sentences extracted from Tier 1 content,
    which serve as input to the Selection stage.
    """

    text: str
    source_id: str  # Original block/document ID
    chunk_id: str  # Unique identifier for this chunk
    sentence_index: int  # Position within the source


@dataclass
class ClaimifyContext(ContextWindow):
    """
    Context window for Claimify processing.
    Contains preceding and following sentences to provide context
    during Selection and Disambiguation stages.
    """

    current_sentence: SentenceChunk
    preceding_sentences: List[SentenceChunk] = field(
        default_factory=list
    )  # p sentences
    following_sentences: List[SentenceChunk] = field(
        default_factory=list
    )  # f sentences


@dataclass
class SelectionResult:
    """Result of the Selection stage."""

    sentence_chunk: SentenceChunk
    is_selected: bool
    confidence: Optional[float] = None
    reasoning: Optional[str] = None
    processing_time: Optional[float] = None
    rewritten_text: Optional[str] = None  # Cleaned sentence text from LLM


@dataclass
class DisambiguationResult:
    """Result of the Disambiguation stage."""

    original_sentence: SentenceChunk
    disambiguated_text: str
    changes_made: List[str] = field(default_factory=list)  # Description of changes
    confidence: Optional[float] = None
    processing_time: Optional[float] = None


@dataclass
class ClaimCandidate(CandidateCriteria):
    """A candidate claim from the Decomposition stage."""

    text: str
    is_atomic: bool
    is_self_contained: bool
    is_verifiable: bool
    confidence: Optional[float] = None
    reasoning: Optional[str] = None


@dataclass
class DecompositionResult(DecompositionView):
    """Result of the Decomposition stage."""

    original_text: str
    claim_candidates: List[ClaimCandidate] = field(default_factory=list)
    processing_time: Optional[float] = None


@dataclass
class ClaimifyResult(ResultView):
    """Complete result of processing a sentence through the Claimify pipeline."""

    original_chunk: SentenceChunk
    context: ClaimifyContext
    selection_result: Optional[SelectionResult] = None
    disambiguation_result: Optional[DisambiguationResult] = None
    decomposition_result: Optional[DecompositionResult] = None
    total_processing_time: Optional[float] = None
    errors: List[str] = field(default_factory=list)


@dataclass
class ClaimifyConfig(StageModels):
    """Configuration for the Claimify pipeline."""

    # Context window parameters
    context_window_p: int = 3  # Previous sentences
    context_window_f: int = 1  # Following sentences
    # Model configuration
    selection_model: Optional[str] = None
    disambiguation_model: Optional[str] = None
    decomposition_model: Optional[str] = None
    default_model: str = "gpt-3.5-turbo"
    # Processing parameters
    max_retries: int = 3
    timeout_seconds: int = 30
    temperature: float = 0.1
    max_tokens: int = 1000
    # Quality thresholds (to be added when threshold evaluation is implemented)
    selection_confidence_threshold: float = 0.5
    disambiguation_confidence_threshold: float = 0.5
    decomposition_confidence_threshold: float = 0.5
    # Logging configuration
    log_decisions: bool = True
    log_transformations: bool = True
    log_timing: bool = True

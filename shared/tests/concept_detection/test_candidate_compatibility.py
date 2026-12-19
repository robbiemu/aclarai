"""Legacy candidate identity, partial extraction and similarity behavior."""

from unittest.mock import Mock

import hnswlib
from aclarai_shared.concept_detection.detector import ConceptDetector
from aclarai_shared.concept_detection.models import ConceptAction
from aclarai_shared.noun_phrase_extraction import ExtractionResult, NounPhraseCandidate
from aclarai_shared.noun_phrase_extraction.concept_candidates_store import (
    ConceptCandidatesVectorStore,
)
from aclarai_shared.noun_phrase_extraction.extractor import NounPhraseExtractor


def test_partial_extraction_preserves_both_status_conventions():
    extractor = object.__new__(NounPhraseExtractor)
    extractor.spacy_model_name = "fixture"
    extractor._fetch_claim_nodes = Mock(
        return_value=[{"id": "c", "node_type": "claim", "text": "Two red lights."}]
    )
    extractor._fetch_summary_nodes = Mock(
        return_value=[{"id": "s", "node_type": "summary", "text": ""}]
    )
    extractor._extract_noun_phrases = Mock(return_value=["red lights", "a"])
    extractor._normalize_phrase = Mock(side_effect=["red light", "a"])
    extractor._store_candidates = Mock()
    result = extractor.extract_from_all_nodes()
    assert result.is_successful
    assert result.failed_extractions == result.successful_extractions == 1
    assert result.total_nodes_processed == 2
    assert result.total_phrases_extracted == 1
    assert result.model_used == "fixture"
    assert result.candidates[0].normalized_text == "red light"
    extractor._store_candidates.assert_called_once_with(result.candidates)
    # The public aggregate has always computed success across *all* nodes.
    assert not ExtractionResult(failed_extractions=1).is_successful


def test_real_cosine_index_ignores_self_and_preserves_candidate_id():
    candidate = NounPhraseCandidate("A" * 56, "signal", "id", "claim", "src", [1, 0])
    store = object.__new__(ConceptCandidatesVectorStore)
    (document,) = store._convert_candidates_to_documents([candidate])
    assert document.doc_id == "claim_id_" + "A" * 50
    assert document.metadata["aclarai_id"] == "src"
    detector = object.__new__(ConceptDetector)
    detector.index = None
    detector.embedding_dim = 2
    detector.id_to_metadata = {}
    detector.next_id = 0
    detector.similarity_threshold = 0.9
    detector.candidates_store = Mock()
    detector.candidates_store.get_candidates_by_status.return_value = [
        {"id": "self", "normalized_text": "signal", "embedding": [1, 0]},
        {"id": "near", "normalized_text": "beacon", "embedding": [1, 0.1]},
        {"id": "no_vector", "normalized_text": "lamp", "embedding": None},
    ]
    result = detector.detect_concept_action(candidate)
    assert isinstance(detector.index, hnswlib.Index)
    assert result.action == ConceptAction.MERGED
    assert result.candidate_id == document.doc_id
    assert [match.matched_candidate_id for match in result.similarity_matches] == [
        "near"
    ]
    assert result.best_match.candidate_id == result.candidate_id
    detector.candidates_store.get_candidates_by_status.return_value = []
    assert detector.build_index_from_candidates(force_rebuild=True) == 0
    assert not detector.id_to_metadata
    assert detector.next_id == 0


def test_candidate_store_embeds_only_missing_rows_and_searches_without_text():
    store = object.__new__(ConceptCandidatesVectorStore)
    store.embedding_generator = Mock()
    batch = store.embedding_generator._embed_texts_batch
    batch.return_value = [[0.3, 0.7]]
    store.vector_index = Mock()
    existing = NounPhraseCandidate("A", "a", "c1", "claim", "b1", [0.4, 0.6])
    pending = NounPhraseCandidate("B", "b", "c2", "claim", "b2")
    assert store.store_candidates([existing, pending]) == 2
    batch.assert_called_once_with(["b"])
    documents = store.vector_index.insert_nodes.call_args.args[0]
    assert [row.embedding for row in documents] == [[0.4, 0.6], [0.3, 0.7]]
    assert documents[1].doc_id == "claim_c2_B"
    query = store.vector_index.as_query_engine
    query.return_value.query.return_value.source_nodes = [
        Mock(node=doc, score=score)
        for score, doc in zip([0.8, 0.6], documents, strict=True)
    ]
    assert store.find_similar_candidates("phrase", 5, 0.8) == [
        (documents[0].metadata, 0.8)
    ]
    query.assert_called_once_with(similarity_top_k=5, response_mode="no_text")


def test_candidate_store_refuses_short_embedding_batch():
    store = object.__new__(ConceptCandidatesVectorStore)
    store.embedding_generator = Mock()
    store.embedding_generator._embed_texts_batch.return_value = []
    store.vector_index = Mock()
    candidate = NounPhraseCandidate("A", "a", "c1", "claim", "b1")
    assert store.store_candidates([candidate]) == 0
    assert candidate.embedding is None
    store.vector_index.insert_nodes.assert_not_called()

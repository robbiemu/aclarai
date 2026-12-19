"""Check the legacy graph API against its installed Neo4j implementation."""

from unittest.mock import MagicMock

import pytest
from aclarai_neo4j.legacy import models as provider_models
from aclarai_neo4j.legacy.manager import Neo4jGraphManager as ProviderManager
from aclarai_shared.config import aclaraiConfig
from aclarai_shared.graph import Neo4jGraphManager, models
from aclarai_shared.graph.neo4j_manager import GraphDatabase


@pytest.fixture
def graph(monkeypatch):
    """Exercise the real manager up to the Neo4j driver boundary."""
    driver = MagicMock()
    monkeypatch.setattr(GraphDatabase, "driver", driver)
    with Neo4jGraphManager(aclaraiConfig()) as manager:
        driver.assert_not_called()
        yield manager, driver.return_value.session.return_value
    driver.return_value.close.assert_called_once_with()


class TestGraphProjectStructure:
    def test_legacy_models_are_the_provider_types(self):
        for name in ("ClaimInput", "SentenceInput", "Claim", "Sentence"):
            assert getattr(models, name) is getattr(provider_models, name)

    def test_neo4j_manager_has_required_methods(self):
        for name in (
            "setup_schema",
            "create_claims",
            "create_sentences",
            "get_claim_by_id",
            "get_sentence_by_id",
            "count_nodes",
        ):
            assert getattr(Neo4jGraphManager, name) is getattr(ProviderManager, name)

    @pytest.mark.parametrize(
        "kind, input_type",
        [("claim", models.ClaimInput), ("sentence", models.SentenceInput)],
    )
    def test_neo4j_manager_uses_batch_operations(self, graph, kind, input_type):
        manager, session = graph
        inputs = [
            input_type(text="Alice's $sample", block_id="block_one"),
            input_type(text="Second example", block_id="block_two"),
        ]
        id_key = f"{kind}_id"
        session.run.return_value = [{id_key: getattr(item, id_key)} for item in inputs]

        results = getattr(manager, f"create_{kind}s")(inputs)

        session.run.assert_called_once()
        query = session.run.call_args.args[0]
        parameter = f"{kind}s_data"
        assert f"UNWIND ${parameter}" in query
        assert "ORIGINATES_FROM" in query
        assert all(item.text not in query for item in inputs)
        rows = session.run.call_args.kwargs[parameter]
        assert [(row["block_id"], row["id"], row["text"]) for row in rows] == [
            (item.block_id, getattr(item, id_key), item.text) for item in inputs
        ]
        assert [getattr(item, id_key) for item in results] == [
            getattr(item, id_key) for item in inputs
        ]

    def test_neo4j_manager_creates_schema(self, graph):
        manager, session = graph
        manager.setup_schema()
        statements = [call.args[0] for call in session.run.call_args_list]
        for label in ("Claim", "Sentence", "Block"):
            for operation in ("CREATE CONSTRAINT", "CREATE INDEX"):
                assert any(
                    operation in query
                    and f":{label})" in query
                    and "IF NOT EXISTS" in query
                    for query in statements
                )


class TestGraphDataModelStructure:
    """Test data model requirements and schema compliance."""

    def test_claim_model_has_required_fields(self):
        """Verify the Claim model has all required fields for Neo4j storage."""
        # Create test objects
        claim_input = models.ClaimInput(
            text="Test claim",
            block_id="block123",
            entailed_score=0.9,
            coverage_score=0.8,
            decontextualization_score=0.7,
        )
        claim = models.Claim.from_input(claim_input)
        claim_dict = claim.to_dict()
        # Check for properties required by technical_overview.md
        required_fields = {
            "id",
            "text",
            "entailed_score",
            "coverage_score",
            "decontextualization_score",
            "version",
            "timestamp",
        }
        assert required_fields.issubset(claim_dict.keys()), (
            f"Missing required fields in Claim model: {required_fields - set(claim_dict.keys())}"
        )

    def test_sentence_model_has_required_fields(self):
        """Verify the Sentence model has all required fields for Neo4j storage."""
        # Create test objects
        sentence_input = models.SentenceInput(
            text="Test sentence", block_id="block123", ambiguous=True, verifiable=False
        )
        sentence = models.Sentence.from_input(sentence_input)
        sentence_dict = sentence.to_dict()
        required_fields = {
            "id",
            "text",
            "ambiguous",
            "verifiable",
            "version",
            "timestamp",
        }
        assert required_fields.issubset(sentence_dict.keys()), (
            f"Missing required fields in Sentence model: {required_fields - set(sentence_dict.keys())}"
        )

    def test_claim_input_validation(self):
        """Test ClaimInput has proper field validation."""
        # Test required fields
        claim_input = models.ClaimInput(
            text="Test claim",
            block_id="block123",
            entailed_score=0.9,
            coverage_score=0.8,
            decontextualization_score=0.7,
        )
        # Check field presence
        assert hasattr(claim_input, "text"), "ClaimInput missing text field"
        assert hasattr(claim_input, "block_id"), "ClaimInput missing block_id field"
        assert hasattr(claim_input, "entailed_score"), (
            "ClaimInput missing entailed_score field"
        )
        assert hasattr(claim_input, "coverage_score"), (
            "ClaimInput missing coverage_score field"
        )
        assert hasattr(claim_input, "decontextualization_score"), (
            "ClaimInput missing decontextualization_score field"
        )
        assert hasattr(claim_input, "claim_id"), "ClaimInput missing claim_id field"
        # Check ID generation
        assert claim_input.claim_id.startswith("claim_"), (
            "ClaimInput claim_id should start with 'claim_'"
        )

    def test_sentence_input_validation(self):
        """Test SentenceInput has proper field validation."""
        # Test required fields
        sentence_input = models.SentenceInput(
            text="Test sentence", block_id="block123", ambiguous=True
        )
        # Check field presence
        assert hasattr(sentence_input, "text"), "SentenceInput missing text field"
        assert hasattr(sentence_input, "block_id"), (
            "SentenceInput missing block_id field"
        )
        assert hasattr(sentence_input, "ambiguous"), (
            "SentenceInput missing ambiguous field"
        )
        assert hasattr(sentence_input, "sentence_id"), (
            "SentenceInput missing sentence_id field"
        )
        # Check ID generation
        assert sentence_input.sentence_id.startswith("sentence_"), (
            "SentenceInput sentence_id should start with 'sentence_'"
        )

    def test_metadata_fields_present(self):
        """Test that version and timestamp metadata are added during conversion."""
        # Test Claim metadata
        claim_input = models.ClaimInput(text="Test claim", block_id="block123")
        claim = models.Claim.from_input(claim_input)
        assert hasattr(claim, "version"), "Claim missing version field"
        assert hasattr(claim, "timestamp"), "Claim missing timestamp field"
        assert claim.version == 1, "Claim version should default to 1"
        # Test Sentence metadata
        sentence_input = models.SentenceInput(text="Test sentence", block_id="block123")
        sentence = models.Sentence.from_input(sentence_input)
        assert hasattr(sentence, "version"), "Sentence missing version field"
        assert hasattr(sentence, "timestamp"), "Sentence missing timestamp field"
        assert sentence.version == 1, "Sentence version should default to 1"

    def test_schema_compliance_with_technical_overview(self):
        """Validate schema compliance with technical_overview.md requirements."""
        # Create test objects
        claim_input = models.ClaimInput(text="Test", block_id="block123")
        claim = models.Claim.from_input(claim_input)
        sentence_input = models.SentenceInput(text="Test", block_id="block123")
        sentence = models.Sentence.from_input(sentence_input)
        # Validate Claim schema compliance with technical overview
        claim_dict = claim.to_dict()
        technical_overview_claim_props = [
            "id",  # claim_id in the spec
            "text",
            "entailed_score",
            "coverage_score",
            "decontextualization_score",
        ]
        for prop in technical_overview_claim_props:
            assert prop in claim_dict, (
                f"Claim missing property from technical_overview.md: {prop}"
            )
        # Check for additional metadata requirements
        metadata_props = ["version", "timestamp"]
        for prop in metadata_props:
            assert prop in claim_dict, f"Claim missing metadata property: {prop}"
        # Validate Sentence schema compliance
        sentence_dict = sentence.to_dict()
        technical_overview_sentence_props = [
            "id",  # sentence_id in the spec
            "text",
            "ambiguous",
        ]
        for prop in technical_overview_sentence_props:
            assert prop in sentence_dict, (
                f"Sentence missing property from technical_overview.md: {prop}"
            )

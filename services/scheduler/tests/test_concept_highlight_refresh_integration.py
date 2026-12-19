import re
from datetime import datetime, timedelta, timezone

import pytest

from services.scheduler.aclarai_scheduler.concept_highlight_refresh import (
    ConceptHighlightRefreshJob,
)
from services.scheduler.tests.ranking_graph import disposable_graph


@pytest.mark.integration
class TestConceptHighlightRefreshIntegration:
    """Integration tests for ConceptHighlightRefreshJob."""

    @pytest.fixture(autouse=True)
    def graph(self, tmp_path):
        with disposable_graph(tmp_path, gds=True) as (config, manager, fixture):
            self.temp_vault_path = tmp_path
            self.config = config
            self.neo4j_manager = manager
            self.fixture = fixture
            config.scheduler.jobs.top_concepts.count = 3
            config.scheduler.jobs.trending_topics.count = 3
            config.scheduler.jobs.trending_topics.window_days = 7
            config.scheduler.jobs.trending_topics.min_mentions = 1
            self._create_sample_neo4j_data()
            yield

    def _create_sample_neo4j_data(self):
        """Create sample Concept nodes and relationships for PageRank and Trending Topics to analyze."""
        now = datetime.now(timezone.utc)
        window_days = self.config.scheduler.jobs.trending_topics.window_days
        recent_timestamp = (
            now - timedelta(days=2)
        ).isoformat()  # Within current window (0-7 days)
        old_timestamp = (
            now - timedelta(days=window_days + 2)
        ).isoformat()  # Within comparison window (7-14 days)

        # It's better to use a single query to ensure atomicity
        # and prevent race conditions.
        setup_query = """
        // Create Concepts
        CREATE (ml:Concept:AclaraiRankingTest {fixture: $fixture, name: 'Machine Learning'})
        CREATE (nn:Concept:AclaraiRankingTest {fixture: $fixture, name: 'Neural Networks'})
        CREATE (dl:Concept:AclaraiRankingTest {fixture: $fixture, name: 'Deep Learning'})
        CREATE (ai:Concept:AclaraiRankingTest {fixture: $fixture, name: 'Artificial Intelligence'})
        CREATE (cv:Concept:AclaraiRankingTest {fixture: $fixture, name: 'Computer Vision'})
        CREATE (nlp:Concept:AclaraiRankingTest {fixture: $fixture, name: 'Natural Language Processing'})

        // Create ALL Claim nodes first
        CREATE (claim1:Claim:AclaraiRankingTest {fixture: $fixture, text: 'claim 1'})
        CREATE (claim2:Claim:AclaraiRankingTest {fixture: $fixture, text: 'claim 2'})
        CREATE (claim3:Claim:AclaraiRankingTest {fixture: $fixture, text: 'claim 3'})
        CREATE (claim4:Claim:AclaraiRankingTest {fixture: $fixture, text: 'claim 4'})
        CREATE (claim5:Claim:AclaraiRankingTest {fixture: $fixture, text: 'claim 5'}) // FIX: Create claim5
        CREATE (claim6:Claim:AclaraiRankingTest {fixture: $fixture, text: 'claim 6'}) // FIX: Create claim6

        // Create Relationships for PageRank
        CREATE (ml)-[:RELATED_TO]->(dl)
        CREATE (dl)-[:RELATED_TO]->(nn)
        CREATE (dl)-[:RELATED_TO]->(ai)
        CREATE (dl)-[:RELATED_TO]->(cv)
        CREATE (dl)-[:RELATED_TO]->(nlp)
        CREATE (ml)-[:RELATED_TO]->(nn)
        CREATE (nn)-[:RELATED_TO]->(nlp)
        CREATE (nn)-[:RELATED_TO]->(ai)
        CREATE (ai)-[:RELATED_TO]->(ml)
        // Add an extra connection to strengthen Machine Learning's PageRank
        CREATE (ml)-[:RELATED_TO]->(cv)

        // Create Relationships for Trending Topics
        // NLP: 2 recent mentions, 1 old mention for trending growth
        CREATE (claim1)-[:MENTIONS_CONCEPT {created_at: $recent_ts, classified_at: $recent_ts}]->(nlp)
        CREATE (claim2)-[:MENTIONS_CONCEPT {created_at: $recent_ts, classified_at: $recent_ts}]->(nlp)
        CREATE (claim5)-[:MENTIONS_CONCEPT {created_at: $old_ts, classified_at: $old_ts}]->(nlp)

        // CV: 1 recent mention, 2 old mentions for comparison
        CREATE (claim3)-[:MENTIONS_CONCEPT {created_at: $recent_ts, classified_at: $recent_ts}]->(cv)
        CREATE (claim4)-[:MENTIONS_CONCEPT {created_at: $old_ts, classified_at: $old_ts}]->(cv)
        CREATE (claim6)-[:MENTIONS_CONCEPT {created_at: $old_ts, classified_at: $old_ts}]->(cv)

        // Add SUPPORTS_CONCEPT relationships to ensure all required types exist
        CREATE (claim1)-[:SUPPORTS_CONCEPT {created_at: $recent_ts, classified_at: $recent_ts}]->(nlp)
        CREATE (claim3)-[:SUPPORTS_CONCEPT {created_at: $recent_ts, classified_at: $recent_ts}]->(cv)
        """

        self.neo4j_manager.execute_query(
            setup_query,
            parameters={
                "fixture": self.fixture,
                "recent_ts": recent_timestamp,
                "old_ts": old_timestamp,
            },
        )

    def test_concept_highlight_refresh_job_e2e_success(self):
        """Test end-to-end execution of ConceptHighlightRefreshJob."""
        job = ConceptHighlightRefreshJob(self.config)
        try:
            stats = job.run_job()
        finally:
            job.top_concepts_neo4j.close()
            job.trending_topics_neo4j.close()

        assert stats["success"] is True
        assert stats["top_concepts_stats"]["success"] is True
        assert stats["trending_topics_stats"]["success"] is True
        assert stats["top_concepts_stats"]["file_written"] is True
        assert stats["trending_topics_stats"]["file_written"] is True
        assert len(stats["error_details"]) == 0

        # Verify Top Concepts file
        top_concepts_file = (
            self.temp_vault_path / self.config.scheduler.jobs.top_concepts.target_file
        )
        assert top_concepts_file.exists()
        top_concepts_content = top_concepts_file.read_text()
        extracted_top_concepts = re.findall(r"-\s*\[\[(.*?)\]\]", top_concepts_content)
        expected_top_concepts = ["Deep Learning", "Machine Learning", "Neural Networks"]
        assert extracted_top_concepts == expected_top_concepts

        # Verify Trending Topics file
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        trending_topics_file_name = (
            self.config.scheduler.jobs.trending_topics.target_file.format(date=today)
        )
        trending_topics_file = self.temp_vault_path / trending_topics_file_name
        assert trending_topics_file.exists()
        trending_topics_content = trending_topics_file.read_text()
        extracted_trending_topics = re.findall(
            r"-\s*\[\[(.*?)\]\]", trending_topics_content
        )
        # NLP has 2 recent mentions, CV has 1 recent and 1 old. So NLP should be higher.
        assert "Natural Language Processing" in extracted_trending_topics
        assert "Computer Vision" in extracted_trending_topics

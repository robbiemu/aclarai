"""Real mention windows and Markdown output using an explicit test database."""

from datetime import datetime, timedelta, timezone

import pytest

from services.scheduler.aclarai_scheduler.trending_topics_job import TrendingTopicsJob
from services.scheduler.tests.ranking_graph import disposable_graph


@pytest.mark.integration
def test_trending_topics_job(tmp_path):
    with disposable_graph(tmp_path) as (config, manager, fixture):
        settings = config.scheduler.jobs.trending_topics
        settings.window_days = 7
        settings.min_mentions = 1
        settings.count = 2
        now = datetime.now(timezone.utc)
        manager.execute_query(
            """
            CREATE (a:Concept:AclaraiRankingTest {fixture:$fixture, text:'New'})
            CREATE (b:Concept:AclaraiRankingTest {fixture:$fixture, name:'Growing'})
            CREATE (c:Concept:AclaraiRankingTest {fixture:$fixture, name:'Older'})
            CREATE (p:Claim:AclaraiRankingTest {fixture:$fixture})
            CREATE (q:Claim:AclaraiRankingTest {fixture:$fixture})
            CREATE (p)-[:MENTIONS_CONCEPT {classified_at:$recent}]->(a)
            CREATE (p)-[:MENTIONS_CONCEPT {classified_at:$recent}]->(b)
            CREATE (q)-[:SUPPORTS_CONCEPT {classified_at:$recent}]->(b)
            CREATE (q)-[:MENTIONS_CONCEPT {classified_at:$old}]->(b)
            CREATE (p)-[:MENTIONS_CONCEPT {classified_at:$old}]->(c)
            """,
            {
                "fixture": fixture,
                "recent": (now - timedelta(days=2)).isoformat(),
                "old": (now - timedelta(days=9)).isoformat(),
            },
        )
        stats = TrendingTopicsJob(config, manager).run_job()
        assert stats["success"] and stats["file_written"]
        assert stats["concepts_analyzed"] == 3
        assert stats["trending_concepts_selected"] == 2
        (page,) = tmp_path.glob("Trending Topics - *.md")
        content = page.read_text(encoding="utf-8")
        assert content.index("[[New]]") < content.index("[[Growing]]")
        assert "Mentions up 100% (1 → 2)" in content
        assert "[[Older]]" not in content
        assert "<!-- aclarai:id=file_trending_topics_" in content

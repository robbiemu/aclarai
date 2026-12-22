# Scheduler Job Configuration

> **Legacy service archive.** This page describes the earlier service stack or its design. For the installed client, see the [chat guide](../chat-exports.md) and [current architecture](../architecture.md).

## UI-Configurable Parameters
The following job parameters can be configured through the Aclarai UI panel under the "Highlight & Summary" section:

### subject_summaries Configuration
```yaml
subject_summaries:
  similarity_threshold: 0.92  # Threshold for concept clustering (0.0-1.0)
  min_concepts: 3            # Minimum concepts per cluster (1-100)
  max_concepts: 15           # Maximum concepts per cluster (1-100)
  allow_web_search: true     # Enable web search for additional context
  skip_if_incoherent: false  # Skip clusters with no shared elements
```

### concept_summaries Configuration
```yaml
concept_summaries:
  max_examples: 5            # Maximum examples in summaries (0-20)
  skip_if_no_claims: true    # Skip concepts with no associated claims
  include_see_also: true     # Include related concepts section
```

This document describes the configuration options available for scheduled jobs in the aclarai system.

## Overview

The aclarai scheduler supports configurable job execution with granular controls over when and how jobs are executed. Each job can be individually configured through the `settings/aclarai.config.yaml` file.

## Configuration Structure

Scheduler configuration is located under the `scheduler.jobs` section in the configuration file:

```yaml
scheduler:
  jobs:
    job_name:
      enabled: true|false
      manual_only: true|false  
      cron: "cron_expression"
      description: "Job description"
```

## Configuration Options

### `enabled`
- **Type**: Boolean
- **Default**: `true`
- **Description**: Controls whether the job is enabled for execution. When `false`, the job will not be scheduled or executed in any way.

### `manual_only`
- **Type**: Boolean  
- **Default**: `false`
- **Description**: When `true`, the job will not be automatically scheduled even if `enabled` is `true`. The job can only be triggered manually. This is useful for jobs that should run on-demand rather than on a schedule.

### `cron`
- **Type**: String
- **Default**: Varies by job
- **Description**: Standard cron expression defining when the job should run automatically. Only applies when `enabled` is `true` and `manual_only` is `false`.

### `description`
- **Type**: String
- **Default**: Varies by job
- **Description**: Human-readable description of what the job does.

## Available Jobs

### `concept_embedding_refresh`
Refreshes concept embeddings from Tier 3 pages.

**Default Configuration:**
```yaml
concept_embedding_refresh:
  enabled: true
  manual_only: false
  cron: "0 3 * * *"  # Daily at 3 AM
  description: "Refresh concept embeddings from Tier 3 pages"
```

### `trending_topics`
Generates a `Trending Topics - <date>.md` file by analyzing the growth of concept mentions over a configurable time window. For detailed implementation information, see [Trending Topics Job](trending_topics_job.md).

**Default Configuration:**
```yaml
trending_topics:
  enabled: true
  manual_only: false
  cron: "0 5 * * *"  # 5 AM daily
  description: "Generate Trending Topics - {date}.md from concept mention deltas"
  window_days: 7
  count: null
  percent: 5
  min_mentions: 2
  target_file: "Trending Topics - {date}.md"
```

### `vault_sync`
Synchronizes vault files with the knowledge graph.

**Default Configuration:**
```yaml
vault_sync:
  enabled: true
  manual_only: false
  cron: "*/30 * * * *"  # Every 30 minutes
  description: "Sync vault files with knowledge graph"
```

### `top_concepts`
Generates a `Top Concepts.md` file by running PageRank analysis on the knowledge graph to identify the most central concepts.

**Default Configuration:**
```yaml
top_concepts:
  enabled: true
  manual_only: false
  cron: "0 4 * * *" # 4 AM daily
  description: "Generate Top Concepts.md from PageRank analysis"
  metric: "pagerank"
  count: 25
  percent: null
  target_file: "Top Concepts.md"
```

### `concept_highlight_refresh`
A combined job that executes both the Top Concepts and Trending Topics jobs in a single scheduled execution. This ensures both highlight files are generated together and reduces scheduler overhead.

**Default Configuration:**
```yaml
concept_highlight_refresh:
  enabled: true
  manual_only: false
  cron: "0 6 * * *"  # 6 AM daily
  description: "Generate both Top Concepts and Trending Topics highlight files"
```

### `concept_summary_refresh`
Generates detailed Markdown pages for all canonical concepts in the knowledge graph, using RAG workflows to include relevant claims, summaries, and related concepts.

**Default Configuration:**
```yaml
concept_summary_refresh:
  enabled: true
  manual_only: false
  cron: "0 7 * * *"  # 7 AM daily
  description: "Generate concept summary pages for all canonical concepts"
```

### `concept_clustering`
Groups related concepts into thematic clusters using their embeddings.

**Default Configuration:**
```yaml
concept_clustering:
  enabled: true
  manual_only: false
  cron: "0 2 * * *"  # 2 AM daily
  description: "Group related concepts into thematic clusters"
  similarity_threshold: 0.92
  min_concepts: 3
  max_concepts: 15
  algorithm: "dbscan"
  cache_ttl: 3600
  use_persistent_cache: true
```

### `subject_summary_refresh`
Generates thematic `[[Subject:XYZ]]` pages for concept clusters identified by the concept clustering job.

**Default Configuration:**
```yaml
subject_summary_refresh:
  enabled: true
  manual_only: false
  cron: "0 6 * * *"  # Daily at 6:00 AM
  description: "Generate thematic [[Subject:XYZ]] pages for concept clusters"
```

### `concept_subject_linking`
Adds footer links in concept files pointing to their parent subjects and optionally creates explicit Neo4j relationships.

**Default Configuration:**
```yaml
concept_subject_linking:
  enabled: true
  manual_only: false
  cron: "0 8 * * *"  # 8 AM daily (after subject summary at 6 AM)
  description: "Link concepts to their subjects with footer links"
  create_neo4j_edges: false  # Whether to create (:Concept)-[:PART_OF]->(:Subject) edges
  batch_size: 50  # Number of concepts to process in one batch
  footer_section_title: "Part of Subjects"  # Title for footer section
```
The `metric` parameter specifies the algorithm to use for identifying top concepts (e.g., `pagerank`). `count` determines the top N concepts to include, while `percent` specifies the top N% of concepts. `target_file` defines the output filename for the generated Markdown file.

## Job Execution Logic

The scheduler evaluates job configuration as follows:

1. **Disabled jobs** (`enabled: false`): Never executed, regardless of other settings
2. **Manual-only jobs** (`enabled: true`, `manual_only: true`): Never automatically scheduled, but can be triggered manually
3. **Automatic jobs** (`enabled: true`, `manual_only: false`): Scheduled according to their cron expression
4. **Global automation pause**: When `AUTOMATION_PAUSE=true` environment variable is set, no jobs are automatically scheduled regardless of individual job settings

## Configuration Examples

### Example 1: Disable a job completely
```yaml
scheduler:
  jobs:
    concept_embedding_refresh:
      enabled: false
      manual_only: false
      cron: "0 3 * * *"
      description: "Refresh concept embeddings from Tier 3 pages"
```

### Example 2: Enable a job for manual execution only
```yaml
scheduler:
  jobs:
    vault_sync:
      enabled: true
      manual_only: true
      cron: "*/30 * * * *"
      description: "Sync vault files with knowledge graph"
```

### Example 3: Custom cron schedule
```yaml
scheduler:
  jobs:
    concept_embedding_refresh:
      enabled: true
      manual_only: false
      cron: "0 2 * * 1"  # Weekly on Monday at 2 AM
      description: "Refresh concept embeddings from Tier 3 pages"
```

## Logging

The scheduler logs job configuration decisions with structured logging:

- When jobs are successfully scheduled
- When jobs are skipped due to `manual_only` setting
- When jobs are skipped due to being disabled
- When all jobs are skipped due to global automation pause

Example log entries:
```json
{
  "level": "INFO",
  "service": "aclarai-scheduler", 
  "filename.function_name": "scheduler.main._register_jobs",
  "job_id": "vault_sync",
  "manual_only": true,
  "message": "Vault sync job is enabled but set to manual_only, skipping automatic scheduling"
}
```

## Environment Variable Overrides

Some legacy environment variables can override job configuration:

- `CONCEPT_EMBEDDING_REFRESH_ENABLED`: Overrides the `enabled` setting for concept refresh job
- `CONCEPT_EMBEDDING_REFRESH_CRON`: Overrides the `cron` setting for concept refresh job
- `AUTOMATION_PAUSE`: When set to `true`, prevents all automatic job scheduling

## Related Documentation

- [Scheduler Setup Guide](../guides/scheduler_setup_guide.md) - How to add new scheduled jobs
- [Configuration panel overview](../components/config_panel.md)
- [Review panel overview](../components/review_panel.md)
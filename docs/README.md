# aclarai guides

## Work with your conversations

- [Install and try the school garden example](../README.md#try-two-conversations) to see how one summary separates a decision from a proposed test.
- [Choose an export, update your collection and recover a held publish](chat-exports.md).
- [Check and install an offline kit](../release/OFFLINE.md), including the optional profiles.

## Work with a reader

- [Hindsight setup](../components/README.md#read-an-existing-hindsight-bank) and [Neo4j setup](../components/README.md#read-a-neo4j-partition) require separate, restricted sources.
- [Reconcile a reader and review proposed edits](../components/README.md#reader-commands). See [Hindsight folder delivery](../components/README.md#delivery-to-an-existing-vault) for the separate, one-time installation into Obsidian.
- [Maintain a Hindsight folder](../components/SYNC.md), including the [screened campaign workflow](../components/SYNC.md#screened-incremental-handoff).
- [Recover a reader workspace and inspect evidence history](../components/README.md#recovery-and-verification).
- [Upgrade and roll back](migration.md). [Review potential API spending](../components/SPENDING.md) before separately authorizing external inference.

## Develop or administer a deployment

- [Architecture and ownership](architecture.md) describes the current client. The [0.2.0 refactor audit](architecture-audit.md) records the earlier split.
- [Release procedure](../release/README.md) covers source builds, offline tests, legacy development and publication controls.
- [Hindsight server extension](https://github.com/robbiemu/aclarai-hindsight/tree/main/server) and [Neo4j provisioning](https://github.com/robbiemu/aclarai-neo4j) are administrator tasks. Neither is required to import chats.

### Legacy service archive

The older [architecture notes](arch), [component descriptions](components), [guides](guides), [tutorials](tutorials), [Compose instructions](DOCKER_COMPOSE_USAGE.md) and [environment reference](ENVIRONMENT_CONFIGURATION.md) describe the earlier multi-service application or design proposals. They can involve databases, background jobs and paid models. Use the client guides above for 0.6.2.

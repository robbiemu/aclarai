# Legacy Docker Compose services

The [aclarai workspace client](../components/README.md) works without Compose. This guide is for developers maintaining the older ingestion, graph and automation stack. Building an image and validating configuration require no active databases. Starting services can write to storage, call configured model providers, and activate a watcher and scheduler. Keep these services separate from the reviewed client and use disposable synthetic data for testing.

## Prepare and validate

Use the matching host checkout, a private test directory, Docker with Compose v2 or later, and the [verified offline kit](../release/OFFLINE.md). This kit supplies the first-party wheels. Service builds also resolve a separate, much larger frozen dependency set and need access to the configured package and system repositories. Use an isolated environment with sufficient space for the ML runtimes.

```sh
python3.12 -I release/stage.py "$KIT/wheels"
python3.12 -I release/stage.py
```

Compose also reads the service `env_file` named `.env`. Before the configuration check in a clean disposable checkout, create it from `.env.example` if absent. Keep existing settings intact. The example contains placeholders. Do not use them to run a service.

```sh
test -e .env || cp .env.example .env
docker compose --profile default config --quiet
docker compose --profile '*' config --quiet
docker compose --profile default build aclarai-core aclarai-ui scheduler vault-watcher
```

The configuration enables seven services with `--profile default`. Without an explicit profile or `COMPOSE_PROFILES`, Compose can select zero. Individual application profiles also need their dependency profiles. For example, a configuration check limited to the core chain uses `docker compose --profile postgres --profile neo4j --profile rabbitmq --profile aclarai-core config --quiet`.

## Review the deployment separately

| Service | Purpose | Configured ports |
|---|---|---|
| postgres | Vector storage | 5432 |
| neo4j | Legacy claims, links and GDS jobs | 7474 and 7687 |
| rabbitmq | Event queue and management | 5672 and 15672 |
| aclarai-core | Import and evaluation | Internal |
| vault-watcher | Detect Markdown changes | Internal |
| scheduler | Periodic processing and synchronization | Internal |
| aclarai-ui | Gradio preview and configuration | 7860 |

Plan credentials, database roles, allowed network access, use of models and resource requirements before activation. The example port publications can expose services beyond loopback. Use private infrastructure, review each binding and restrict it before starting. Containers mount the directory selected by `VAULT_PATH` at `/vault` and the project settings directory at `/settings`. Ensure both are dedicated, correctly permissioned and backed up. Never test with a live vault or shared database.

The legacy services load packaged YAML defaults, local overrides and environment variables. See [service configuration](ENVIRONMENT_CONFIGURATION.md). Prompt defaults come from packaged component resources. A bind mount can hide files installed into an image. Install reviewed overrides into a disposable settings directory before mounting, preserve customized files and verify that the service user can read them. Exclude secrets and environments from the build context.

## Operating an approved isolated deployment

Use the same Compose project name, directory, profile and configuration throughout. Launch only in an authorized deployment environment after checking all dependencies and the selected jobs. The following commands are for that environment.

```sh
docker compose --profile default up -d
docker compose --profile default ps
docker compose --profile default logs --tail 50 aclarai-core
docker compose --profile default stop
```

Inspect logs privately. PostgreSQL and Neo4j have named volumes. Check queue durability separately. Use service-native backups and test restores before upgrades. Avoid removing volumes, resetting configuration or recursively changing host permissions during troubleshooting. For rollback stop writers, preserve updated data, restore the reviewed image and configuration set and reconcile intervening changes before resuming. Changing container images alone does not reverse data writes.

When targeting existing external services, replace the local dependencies, endpoint settings, health checks and network policy together under a separately reviewed configuration. Do not infer graph schema compatibility, usable credentials or working model permissions from a successful build. The [release guide](../release/README.md) distinguishes native packaging tests, disposable backend checks, image builds and real deployment.

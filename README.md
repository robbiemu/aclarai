# aclarai

**A local workspace for turning evidence into maintained Markdown.** Start with a Hindsight bank or a Neo4j partition. aclarai builds linked syntheses, concepts, subjects and topics, then proposes edits to existing paragraphs. Each proposal shows the supporting evidence and an exact diff. Approve or reject it as a group. Generated pages remain useful even when you reject every edit.

## Install the 0.3.0 beta

[Start with the coordinated GitHub Release](https://github.com/robbiemu/aclarai/releases). Use the PyPI commands below after the matching files are published, or follow the [verified offline installation](release/OFFLINE.md). The installation needs one Python environment and no source checkouts.

In an empty directory outside any Obsidian vault, use standard CPython 3.11–3.14 on macOS or Linux.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install aclarai
aclarai init
aclarai doctor --offline
```

`init` guides you through one backend, private credential file paths and local editing preferences. It creates a new `.aclarai/` workspace. You can run the offline checks before obtaining credentials. An existing, authorized reader is required for the next steps.

```sh
aclarai doctor
aclarai preview
aclarai backfill --batch 10 --cycles 1
aclarai status
aclarai resume
aclarai review
```

Use `aclarai follow` for foreground updates and `aclarai stop` from another terminal in the same directory. Start with a small disposable scope. A batch limits publication attempts per cycle, including held attempts. Each reconciliation still reads the full authorized inventory. Nothing enrolls a watcher, sends notes to an API or applies an edit automatically.

| Choose one install | What you get |
| --- | --- |
| `pip install aclarai` | Hindsight reader, reasoning, editor and reviewed publication |
| `pip install 'aclarai[neo4j]'` | Also select a Neo4j partition and use the graph driver |
| `pip install 'aclarai[extraction]'` | Also convert raw material and inject a local completion model through the Python API |
| `pip install 'aclarai[full]'` | Both optional client capabilities |

All profiles keep one authority per workspace. Existing Hindsight knowledge bypasses raw extraction. Servers, DSPy optimization, the legacy services and the [administrator-installed Hindsight extension](https://github.com/robbiemu/aclarai-hindsight/tree/main/server) have independent lifecycles. The extension enables reviewed relationships where native reads are insufficient. The standard client never installs it.

## Operate and upgrade

- [Workspace commands and configuration](components/README.md) cover scoping, reader grants, review, applying changes, rollback and evidence history.
- [Migration and cold restore](docs/migration.md) cover earlier private builds. Keep the old environment and a complete backup. Both earlier and current packages own the same launcher.
- [Spending controls](components/SPENDING.md) describe the optional, separately authorized API path. `aclarai estimate --example` runs locally with synthetic data and zero authorized spend.
- [Component and duplication audit](docs/architecture-audit.md) identifies the implementation owners and the compatibility code left in this repository.

Work in an isolated scratch workspace. For a first delivery, the [generated folder guide](components/README.md#delivery-to-an-existing-vault) covers review, installation in a new Obsidian subdirectory and withdrawal. Existing notes stay outside the delivery path. The reader checks citations and holds incomplete work. Language coverage is limited. Missing historical facts cannot always be recovered.

## Contribute

The distributable host lives in [components](components/pyproject.toml). The top-level Python project, `shared/` and `services/` support existing service callers. Install those in a separate development environment only. See [build, test and release](release/README.md), [legacy Compose](docs/DOCKER_COMPOSE_USAGE.md), [documentation](docs/README.md) and the [changelog](CHANGELOG.md).

The [compatibility manifest](components/src/aclarai/compatibility.json) pins exact package versions and contract API 1. The release asset adds source revisions and wheel hashes. The project uses [GNU LGPL version 3](LICENSE) with the incorporated [GNU GPL version 3](components/COPYING). The optional extraction pipeline draws on [Claimify research](https://arxiv.org/abs/2502.10855).

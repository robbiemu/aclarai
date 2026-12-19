# aclarai changelog

## 0.2.0 · Coordinated beta

- One client command installs the Hindsight reader, reasoning, editor and reviewed scratch publisher. Choose the Neo4j, extraction or full client extras as needed.
- Added guided initialization, read-only diagnostics and a compatibility manifest with exact package pins.
- Retained durable reconciliation, overlap-safe recovery, scoped evidence history, explicit review, rollback and spending controls. External model processing and server administration require separate authorization.
- Existing service entry points use compatibility adapters. See the migration guide before moving a private workspace.

The package version is independent of the shared interface level, which remains at 1. Use the matching [coordinated release](https://github.com/robbiemu/aclarai/releases) and its exact dependency set in a fresh environment.

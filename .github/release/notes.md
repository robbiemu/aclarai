# aclarai 0.2.0

This first coordinated beta turns scoped Hindsight evidence into local syntheses and topic pages. It proposes cited changes to human notes for review. Stop and resume a backfill, follow a changing session, or rebuild from the current authorized inventory. No background job starts at installation.

## Start here

Use a new virtual environment on macOS or Linux with CPython 3.11–3.14. Work in an empty directory outside your vault.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install aclarai==0.2.0
aclarai init
aclarai doctor --offline
```

The client needs an existing restricted reader to reach a knowledge backend. Supply the file path to the credential, never its value. Run `aclarai doctor` and `aclarai preview` before `aclarai backfill`. Local paragraph edits require approval. No service changes, paid requests or real vault enrollment are part of setup.

- Choose `aclarai[neo4j]` for a Neo4j partition, `aclarai[extraction]` for raw import with an injected model, or `aclarai[full]` for both. Each workspace uses one backend. The optional Hindsight server extension is administered separately.
- The main downloads are `compatibility.json`, `aclarai-0.2.0-offline.zip`, the client wheel, source archive and `SHA256SUMS`. Verify the approved archive digest and build provenance before extraction. The kit includes all four client profiles.
- Previous private 1.x builds used a different distribution name with the same launcher. Use a fresh environment, verify the entire workspace backup and keep the old environment for rollback. Review earlier raw citations before reimporting. Never assume that identical text proves two Hindsight facts have the same source occurrence.

Read the [workspace guide](https://github.com/robbiemu/aclarai/blob/v0.2.0/components/README.md), [migration and rollback](https://github.com/robbiemu/aclarai/blob/v0.2.0/docs/migration.md) and [offline instructions](https://github.com/robbiemu/aclarai/blob/v0.2.0/release/OFFLINE.md). Local interpretation has limited English coverage. Complete inventory scans trade speed for conservative reconciliation. This beta is for isolated workspaces with human oversight.

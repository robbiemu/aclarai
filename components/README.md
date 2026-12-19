# Scoped workspaces

This is the 1.1 command host. Keep the existing services and the workspace CLI
in separate environments. The CLI does not start a watcher, scheduler or queue.
A workspace selects one provider. There is no background graph synchronization.

## Install locally

Use Python 3.11+ with all component checkouts beside the core checkout. From
the core repository, install the selected profile in a new environment outside
the source tree. For example, with a Python 3.12 interpreter:

```sh
ROOT=$PWD
LAB=$(mktemp -d)
LAB=$(cd "$LAB" && pwd -P)
python3.12 -m venv "$LAB/env"
"$LAB/env/bin/python" -m pip install ../aclarai-contracts ../aclarai-reasoning \
  ../aclarai-editor ../aclarai-obsidian ../aclarai-hindsight './components[hindsight]'
cd "$LAB"
mkdir -m 700 scratch
touch scratch/.aclarai-scratch
"$LAB/env/bin/aclarai" --help
```

For the graph profile substitute the local aclarai-neo4j package and
`./components[neo4j]` for the Hindsight package and extra. The graph
distribution adds the driver. GDS remains an optional legacy service job.
Use the provider's README for schema initialization, authentication,
approved assertions, withdrawal and test procedures.

Import and extraction are separate optional Python interfaces. Install
aclarai-import to use `aclarai.raw.import_source`. Its default result is an
attributed document. Also install the sibling aclarai_claimify package with
its contracts extra and supply explicitly configured local components through
the extraction argument to obtain candidates. Review and select any writes
separately. The read-only path never performs extraction, retain or graph writes.

## Configuration

Create a private JSON profile outside the scratch vault. Replace the paths,
scope and local credential reference with those issued for your disposable
environment. Use absolute physical paths. An empty tags array means the whole
authorized bank. All selected tags must be present.

```json
{
  "scope": {"provider":"hindsight","workspace":"synthetic-study","tags":[]},
  "connection": {
    "base_url":"unix:///absolute/private/reader.sock",
    "token_file":"/absolute/private/reader.token"
  },
  "state":"/absolute/private/state",
  "vault":"/absolute/private/scratch",
  "incorporation":true
}
```

Use a scoped, read-only broker with independent server-side authorization.
Never give the client a service-wide key. Keep the socket and token file
owner-only. The token file must be outside both state and scratch. Stock Pages
require full verification including refresh history. Use the provider's
`pages: false` connection option only for an explicit facts-only profile.
Set incorporation to false to publish references alone.

For Neo4j use a separate scratch directory, state and scope. Set provider to
`neo4j`, workspace to the initialized partition, and connection to an object
with `uri`, `user`, `password_file` and `database`. Use a restricted reader.
Old links are not reviewed v1 evidence. Keep legacy workflows on their original
profile until an explicit migration verifies ID mapping, provenance, coverage
and unsupported features. The host refuses automatic workspace rebinding.

## Commands

These examples use the disposable environment above with a profile at
`$LAB/profile.json`. Run one foreground follower per workspace.

```sh
workspace_cli() { "$LAB/env/bin/aclarai" --profile "$LAB/profile.json" "$@"; }
workspace_cli preview
workspace_cli backfill --batch 10 --cycles 1
workspace_cli status
workspace_cli stop
workspace_cli resume --batch 10
workspace_cli follow --interval 10 --batch 10
# From another terminal with the same LAB and function
workspace_cli review
workspace_cli stop
```

Backfill runs to settlement by default. Use `--cycles 1` for a single bounded
pass or `--follow` for immediate polling after catch-up. Stop sets a durable
flag. Resume clears it and reconciles the full scope. SIGINT and SIGTERM also
request a stop. The unit of work is one source neighborhood or verified Page.
A cycle records its start before reading, compares two complete inventories,
checks evidence before publishing, then reconciles again before advancing its
content checkpoint. Full overlap deliberately avoids ordering by client clocks.
Every poll covers new facts, observation lineage, replacements and disappearances.
The cost is full-scope reads and memory each pass. This favors conservative
correctness over throughput. Size batches and polling intervals for the provider.
Failures back off, capped at five minutes. Foreground backfill returns after
three unsuccessful attempts. Inspect holds and resume after provider recovery.

Generated references live in Aclarai Generated. Stock references retain native
identity and grounding. Source syntheses anchor editorial links so that a stock
refresh cannot silently redirect an explanation to another experiment. Open
the local review output only inside the trusted workspace. It includes exact
paragraph diffs, source excerpts, supporting spans, revisions and approval
digests. Discard a proposal by group ID or approve one exact digest.

```sh
workspace_cli reject "$GROUP_ID"
workspace_cli apply --approve "$REVIEW_DIGEST"
workspace_cli rollback "$REVIEW_DIGEST"
```

These are alternative decisions. No automatic application occurs. Recheck
the whole authorized inventory at approval to keep private selections offline.
A changed target, ambiguous rebase or failed citation verification blocks the
group. Reconcile, inspect the new diff and make a new decision. A rejected
comparison stays rejected for the same evidence. An applied change with
withdrawn support is flagged for separate review. Rollback restores only
unchanged annotated spans. Restore a renamed target at its original path before
rollback, or reconcile it manually from the private journal. Deletion is always
a separate human decision. The host leaves last-good files in place.

## Recovery and verification

Keep the private 0700 state directory on the same filesystem as scratch.
The progress file, staged output receipts, edit backups and any campaign
ledger are sensitive. Never publish them. A process interrupted after writing
a reference can adopt the same byte digest on restart. The host preflights
the neighborhood, then replaces each file atomically. Other readers can see
a transient mix of revisions during a crash. Resume before relying on the
result. Human edits use a write-ahead group journal. An incomplete write is
compensated only over exact known bytes. A completed one is adopted. Preserve
the journal and resolve unexpected changes manually. Keep other writers idle
during replacement.

Hindsight can replace every fact ID when a document changes. If the same
document has a wholly new, verified set of native facts, the host preserves
the old files and dependencies under private state before publishing a new
synthesis. Inspect `superseded_for_review` in status and the corresponding
`superseded/` archive. Old citations and approval digests stay tied to their
original revisions. Applied groups that cite those facts block replacement.
Partial withdrawals, unverified inventories, held Pages and missing documents
also require reconciliation. Never delete a previous revision automatically.

### Reviewing evidence after re-extraction

Install the 1.1 contracts, Hindsight client and workspace together. On the next
complete authorized scan, existing workspaces start tracking currently visible
facts. Historical revisions already missing from the provider cannot be
recovered from a new scan. No additional service component is required.

The Hindsight plugin maintains scoped logical IDs. Native citations still pin
the exact UUID and revision. A new UUID gets a distinct logical ID by default.
The stock broker cannot attest to an exact source occurrence. Matching text
can therefore suggest a candidate but cannot transfer an identity by itself.

1. Check `workspace_cli status`. The `lineage_for_review` map counts pending
   old units by source. Its `lineage_without_target` subset counts units with
   no remaining eligible successor. Unresolved historical decisions can
   coexist with a settled synthesis. Check publication holds separately.
2. Run `workspace_cli lineage "$SOURCE"` in the trusted workspace. The
   `current` array is local history as of the displayed checkpoint. Each
   entry includes a logical `id` and native `evidence.ref`. Inspect the last
   history entry's `open` batches. Each key is the earlier snapshot head
   and each value lists the eligible before and after native unit IDs.
3. To resolve a logical ID now, run
   `workspace_cli lineage "$SOURCE" --resolve "$LOGICAL_ID"`. This requires
   a fresh authorized inventory and exact current evidence. An obsolete or
   unverified ID cannot return a cached fact.
4. Record a decision only after reviewing both revisions. Copy `HEAD` from
   the latest view and `BASE` from its open batch. Use separate `--before`
   and `--after` arguments for each native unit. Select one decision at a
   time and reread the head after each change.

```sh
workspace_cli relate "$SOURCE" --head "$HEAD" --base "$BASE" \
  --relation correction --before "$OLD_UNIT" --after "$NEW_UNIT"
```

Use `merge` for several old units and one new one, `split` for the reverse,
or `withdrawn` for one old unit with no successor. These keep historical IDs
retired. Only use `same` with `--confirm-occurrence` after independently
confirming the same original occurrence and unchanged support. Similar wording
or a shared chunk is insufficient. If the source cannot be checked, leave the
decision open. Neither review nor automatic continuity transfers an approval,
clears a publication hold or changes the provider.

Keep `lineage-v1/` private. It contains evidence text, provenance and history.
Back it up with `progress.json`, the edit journal and the rest of workspace
state while the follower is stopped. Resume after interruption. A staged
object outside the committed chain cannot affect a lookup. Restore only a
consistent state set. A new current-state rebuild may produce the same pages
but cannot restore decisions or old IDs from a missing history.

For a synthetic loopback test, add `hindsight-api-slim==1.3.1` and
`pg0-embedded==0.18.1` to a separate installed workspace environment and run
`python -I -B components/tests/installed_continuity.py --disposable` from
the host checkout. This test uses its own API, database and mock inference.

### Rollback

For a full rollback stop polling, undo approved groups in reverse order and
preserve journals and any spending ledger. Switch back to the recorded previous
revisions and their original environments. Archive the dedicated generated
directory separately after review. Never point an old workspace at a populated
new backend without a verified migration. The optional server extension has its
own owner-controlled backup and restore process.

Run the tests below from the core checkout. Keep client and disposable server
environments separate. The server test creates its own loopback instance.

```sh
"$LAB/env/bin/python" -m pip install pytest
"$LAB/env/bin/python" -m pytest -q -o addopts= components/tests
# SERVER_PYTHON is the disposable test interpreter from the provider README
PYTHONPATH="$PWD/../aclarai-hindsight/tests" "$SERVER_PYTHON" \
  components/tests/installed_hindsight.py "$LAB/env/bin/aclarai"
```

Both provider suites import the same scenarios.py. The independent editorial
tests cover unfamiliar wording, contrary results and missing context. The
local parser has bounded English coverage. It can abstain or miss paraphrases.
The model probe prints one fabricated prompt without making a request. Given
a separate synthetic JSON result file it checks that output via the same
reasoning package. See [spending controls](SPENDING.md) for optional API work.

# aclarai 0.3.0

Turn a scoped knowledge inventory into linked Markdown and proposals for human review. Use one Hindsight bank or one Neo4j partition per workspace. Local backfill and foreground updates share the same evidence checks, recovery and publication process.

## Start a workspace

Use an empty directory outside any vault and a fresh virtual environment with standard CPython 3.11–3.14 on macOS or Linux. Use these PyPI commands once the coordinated release is published. The [GitHub Release](https://github.com/robbiemu/aclarai/releases) also provides a hash-checked [offline kit](https://github.com/robbiemu/aclarai/blob/v0.3.0/release/OFFLINE.md). No repository checkout is required.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install aclarai
python -m pip check
aclarai init
aclarai doctor --offline
```

The default includes the client, contracts, reasoning, editor, publisher and Hindsight reader. Choose one of the following commands in place of the default install when you need additional capabilities.

| Install | Additional capability |
|---|---|
| `pip install 'aclarai[neo4j]'` | Neo4j reader and driver |
| `pip install 'aclarai[extraction]'` | Raw conversion and injectable Claimify completion |
| `pip install 'aclarai[full]'` | Both client options |

`init` creates `.aclarai/profile.json`, `.aclarai/state/` and a marked `.aclarai/scratch/`. It refuses an existing workspace. Supply only paths to private reader files. No backend is contacted. For unattended setup in an empty directory, replace the guided step with `aclarai init --non-interactive`. The defaults describe a local Hindsight socket and a bank called `scratch`. No bank or credentials are created. Inspect the profile before connecting.

For example, an administrator might provide a private reader and a tag for a trial. Choose the following initialization **instead of** the default. The parent of the new workspace must exist.

```sh
aclarai --profile trial/profile.json init --non-interactive --bank synthetic-study \
  --tag trial --base-url "unix://$HOME/.config/aclarai/reader.sock" \
  --token-file "$HOME/.config/aclarai/reader.token"
aclarai --profile trial/profile.json doctor --offline
```

Select the profile before the subcommand on every invocation. A restricted broker may require `--diagnostic-limit 100` at initialization. The default probe requests one record per list and never widens scope on a denial. Use `--no-pages` to select facts only, `--no-incorporation` to disable paragraph proposals and `--extension` only if the service owner has enabled scoped relationships. The [separate server extension](https://github.com/robbiemu/aclarai-hindsight/tree/main/server) is never installed or activated by a client extra.

For a graph workspace, use `aclarai init --backend neo4j` and supply the URI, database, reader user, password file and initialized partition name. Unattended initialization accepts `--uri`, `--database`, `--user`, `--password-file` and `--workspace`. Use a loopback connection or verified TLS. The [graph administrator guide](https://github.com/robbiemu/aclarai-neo4j) covers provisioning.

`doctor --offline` checks the profile, private state directory, scratch binding, file permissions and versions. It leaves an empty marker unbound. For a hand-written profile, prepare a new empty state directory with mode 0700 on the scratch filesystem. Restore missing state for an existing workspace from a verified backup. It may succeed with a missing reader file and always leaves readiness false. `doctor` also tests bounded read access. It reports only diagnostic codes. Use `--require neo4j`, `--require extraction` or `--require full` to test an optional profile. A missing requirement, conflicting installation or failed read returns exit code 2. Run `preview` for full inventory checks. Use `estimate --example` for a local non-spending illustration.

The optional Python function `aclarai.raw.import_source` accepts raw material for the graph path. With extraction installed, its default result is a document with source spans. Pass an explicit injected completion configuration for candidates. See the [Claimify example](https://github.com/robbiemu/aclarai_claimify). Neither graph writes nor extraction run automatically. Existing Hindsight knowledge goes directly through the reader. DSPy and optimization are separate expert extras.

## Configuration

The following profile illustrates the format created by `init`. Use absolute physical paths and an independently authorized scope. An empty tag list means the whole authorized bank. Otherwise all selected tags must be present.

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

These examples use the default profile in the current directory and the active virtual environment. Run one foreground follower per workspace. Set up a private reader before online checks.

```sh
aclarai doctor
aclarai preview
aclarai backfill --batch 10 --cycles 1
aclarai status
aclarai stop
aclarai resume --batch 10
aclarai follow --interval 10 --batch 10
# From another terminal with the same directory and environment
aclarai review
aclarai stop
```

Backfill runs to settlement by default. Use `--cycles 1` for a single bounded
pass or `--follow` for immediate polling after catch-up. Stop sets a durable
flag. Resume clears it and reconciles the full scope. SIGINT and SIGTERM also
request a stop. Each `--batch` slot covers one attempted source neighborhood or verified Page, including a failed attempt. A held item waits while the rest of that inventory gets a turn, including across restarts. The limit excludes inventory scans, final history verification and local editorial planning.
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
aclarai reject "$GROUP_ID"
aclarai apply --approve "$REVIEW_DIGEST"
aclarai rollback "$REVIEW_DIGEST"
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

## Delivery to an existing vault

The profile's `vault` stays a disposable scratch directory. For the first
delivery to an existing Obsidian vault, initialize a separate private
Hindsight workspace with `--no-incorporation`. Choose the approved bank,
tags and restricted reader at initialization. Run the local backfill to
settlement with no holds or pending identity decisions. Keep editors, other
writers and sync paused during delivery and verification. The destination
and private state must share a filesystem supporting exclusive directory
renames. Use a physical absolute vault path and a new folder.

```sh
aclarai --profile "$PROFILE" delivery-plan --vault "$VAULT"
```

The default target is `aclarai/Generated`. Use `--folder` consistently to
select a different new subdirectory. The plan inspects directory metadata,
rechecks the current citations and writes the exact proposed pages under
`state/previews/APPROVAL/` outside the vault. It reports a digest, counts
by purpose and the number of local and API-assisted groups. Inspect the
preview, including source tags, citation identifiers and quoted excerpts.
These are sensitive. Confirm that the destination may hold all this material.
No existing Markdown is used as evidence for this operation.

To use completed, individually checked readings from the optional
[API campaign](https://github.com/robbiemu/aclarai/blob/v0.3.0/components/SPENDING.md),
also pass `--api-plan "$PLAN"` to both planning and delivery. It revalidates
the paid ledger and the exact stored drafts. Simulated and incomplete
campaigns are ineligible. Groups excluded from the API remain local. A
changed plan, page, scratch file or citation requires renewed review. None
of these commands performs inference at an external service.

```sh
aclarai --profile "$PROFILE" deliver --vault "$VAULT" --approve "$APPROVAL"
aclarai --profile "$PROFILE" withdraw --vault "$VAULT" --approve "$APPROVAL"
```

Run the second command only to undo. The initial installation makes a
private backup and moves the missing directory tree into place without
replacing an existing folder. It never updates that directory in place.
Repeating the same interrupted command reconciles its state. Withdrawal
needs the original receipt in `state/delivery/` and no provider connection.
It checks the complete tree and returns it to private storage. An edit or
an extra file, including a sync artifact, blocks withdrawal. Preserve all
copies and reconcile manually if anything differs. This is a one-time
publication. Follow mode continues to write only to scratch.

## Recovery and verification

After restoring a stopped workspace, run `aclarai status --verify-history` to validate each recorded evidence chain. This local check reads past revisions. It does not establish current source validity or verify every backup file.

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

Install the coordinated versions together in a fresh environment. On the next
complete authorized scan, existing workspaces start tracking currently visible
facts. Historical revisions already missing from the provider cannot be
recovered from a new scan. No additional service component is required.

The Hindsight plugin maintains scoped logical IDs. Native citations still pin
the exact UUID and revision. A new UUID gets a distinct logical ID by default.
The stock broker cannot attest to an exact source occurrence. Matching text
can therefore suggest a candidate but cannot transfer an identity by itself.

1. Check `aclarai status`. The `lineage_for_review` map counts pending
   old units by source. Its `lineage_without_target` subset counts units with
   no remaining eligible successor. Unresolved historical decisions can
   coexist with a settled synthesis. Check publication holds separately.
2. Run `aclarai lineage "$SOURCE"` in the trusted workspace. The
   `current` array is local history as of the displayed checkpoint. Each
   entry includes a logical `id` and native `evidence.ref`. Inspect the last
   history entry's `open` batches. Each key is the earlier snapshot head
   and each value lists the eligible before and after native unit IDs.
3. To resolve a logical ID now, run
   `aclarai lineage "$SOURCE" --resolve "$LOGICAL_ID"`. This requires
   a fresh authorized inventory and exact current evidence. An obsolete or
   unverified ID cannot return a cached fact.
4. Record a decision only after reviewing both revisions. Copy `HEAD` from
   the latest view and `BASE` from its open batch. Use separate `--before`
   and `--after` arguments for each native unit. Select one decision at a
   time and reread the head after each change.

```sh
aclarai relate "$SOURCE" --head "$HEAD" --base "$BASE" \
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

See the [migration guide](https://github.com/robbiemu/aclarai/blob/v0.3.0/docs/migration.md) before changing versions. The [release guide](https://github.com/robbiemu/aclarai/blob/v0.3.0/release/README.md) covers isolated tests. Both provider suites use the same competing-explanations fixture. The local parser has bounded English coverage. It can abstain or miss paraphrases. See [spending controls](https://github.com/robbiemu/aclarai/blob/v0.3.0/components/SPENDING.md) for optional API work.

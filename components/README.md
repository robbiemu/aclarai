# aclarai 0.6.3

Turn exported AI conversations into a Markdown vault. Read a project summary, see how concepts fit together under a subject and trace each point to the original speaker. Import later exports to update the same collection. The default workflow runs locally without a model, database, account or memory service.

## Start with a local export

Use standard CPython 3.11–3.14 on macOS or Linux. Work outside any vault, on a local filesystem with private permissions, hard links and atomic directory swaps. Obsidian is optional. For this beta candidate, verify the SHA-256 of `aclarai-0.6.3-offline.zip` against a trusted build record before extracting it. From the extracted kit, run the following commands.

```sh
python3 -I -B verify.py
ENV_DIR=$(mktemp -d ../aclarai-env.XXXXXX)
python3 -m venv "$ENV_DIR"
. "$ENV_DIR/bin/activate"
python -m pip install --no-index --find-links ./wheels --only-binary=:all: --require-hashes -r requirements/default.txt
python -m pip check
TRIAL=$(mktemp -d ../aclarai-trial.XXXXXX)
cd "$TRIAL"
aclarai init
aclarai doctor
aclarai example --output garden-example.json
aclarai preview garden-example.json
aclarai import garden-example.json
aclarai publish --vault Vault
```

Look for `"connection": "local"`. Missing optional readers are expected. Open `Vault/aclarai/Index.md` and select **Rain garden** under **Summaries**. The user chose the west lawn. The assistant proposed a drainage test, and the chats give no result. Open the **Rain garden** subject for links to all three concepts. The eleven files include this summary and subject, three concepts, two transcripts, two digests, a shared topic and the index. Local English rules can miss connections or draw the wrong conclusion. Follow the numbered citations to check the turns.

`init` creates `.aclarai/profile.json`, `.aclarai/state/` and `.aclarai/scratch/`. It refuses an existing workspace. For your own files, use another new directory and run `aclarai init` there. Skip `example` and select your export.

- Use an unpacked UTF-8 ChatGPT-style JSON object or array with a selected text branch. The importer ignores alternate drafts, system, tool and hidden messages. Unsupported visible content holds that conversation.
- Simple JSON also works, for example `{"id":"site","messages":[{"role":"user","content":"Where should we plant?"}]}`. Array entries need stable string IDs. Use `user` and `assistant` roles. For `.txt` and `.md` use one `Name: message` line per turn. Keep the same unique filename for plain transcripts or single objects without IDs.
- `preview FILE` reports counts. `import FILE` builds a private collection and preview. `review` shows the preview path relative to the profile directory. Unsupported positions are one-based. Inspect them before using `--skip-unsupported`. A revision to an existing chat requires `--update`. Omissions do not delete earlier conversations.
- `publish --vault Vault --dry-run` checks the destination. `publish --vault Vault` installs the pages or refreshes a previously published, intact `aclarai/` folder on the same filesystem. Keep personal notes outside that folder. Pause editors and sync. If interrupted, repeat the same command. If the generated folder was edited, preserve it and choose a fresh destination.

Keep the entire workspace private. It holds text, snapshots, previews, receipts and previous output. Vault sync can share transcripts. There is no automatic pruning. Files are processed in memory. See the [project documentation](https://github.com/robbiemu/aclarai) for the complete format and recovery guide.

### How writing works

Import prepares summaries (Tier 2), then concept and subject pages (Tier 3) where there is enough material. Neither the chat importer nor the reader requires Claimify for this step. Very short exchanges may have no higher tiers. You can keep the local version or explicitly request an additional paragraph per page through the Python function `aclarai.synthesis.prepare_draft`. A supplied writer sees source excerpts and can incur costs. Check its privacy policy. Inspect the separate preview and use `publish --vault Vault --draft DIGEST` with its exact approval value only after checking the result. Omitting the flag selects local writing.

## Choose optional features

Install **one** requirements file in place of `default.txt` in the kit instructions. The corresponding pip extras below apply to the matching 0.6.3 wheel set. Keep each workspace on one source. Installing extra packages leaves `aclarai init` in local chat mode.

| Kit file | Matching package | Additional use |
| --- | --- | --- |
| `hindsight.txt` | `aclarai[hindsight]==0.6.3` | Read an existing authorized memory bank |
| `neo4j.txt` | `aclarai[neo4j]==0.6.3` | Read an initialized graph partition |
| `extraction.txt` | `aclarai[extraction]==0.6.3` | Extract candidates through the Python API |
| `full.txt` | `aclarai[full]==0.6.3` | All three client features |

The optional Python function `aclarai.raw.import_source` returns a document with source spans for raw graph inputs. Install extraction and inject an explicit completion configuration for candidates. A supplied model may transmit data or incur charges. See [Claimify](https://github.com/robbiemu/aclarai_claimify). No graph writes or model calls run automatically. Existing memory bypasses extraction. Optimization and server administration are separate.

## Read an existing Hindsight bank

Use the Hindsight installation above. For an **existing workspace**, keep the original profile and paths, skip initialization and check the upgrade guide in the host repository. For a new workspace, obtain the bank name, approved tags and owner-only reader file paths from the administrator. The following example prepares a workspace for delivery of facts and observations without stock Pages. Run it from a fresh directory. Replace the sample values before connecting.

```sh
aclarai init --backend hindsight --non-interactive --bank synthetic-study \
  --tag trial --base-url "unix://$HOME/.config/aclarai/reader.sock" \
  --token-file "$HOME/.config/aclarai/reader.token" \
  --no-pages --no-incorporation
aclarai doctor --offline --require hindsight
```

Setup makes no connection. `doctor --offline` checks versions, private paths and local permissions. An absent reader file is allowed at this stage. Reader readiness stays false until an online check succeeds. A failed check returns exit code 2. For a custom location, put `--profile /absolute/path/profile.json` before every subcommand. Its parent directory must be new at initialization.

Omit `--no-pages` to check stock Pages if the broker permits full verification. Omit `--no-incorporation` for local paragraph proposals in a separate editing workspace. Use `--extension` only when an administrator has installed and enabled the [relationship extension](https://github.com/robbiemu/aclarai-hindsight/tree/main/server). No client extra installs that server. The bounded probe requests one row per list. A restricted broker may require `--diagnostic-limit 100` at initialization. A denial never widens the query.

Once you have a restricted reader, choose a [maintained folder](#keep-a-hindsight-folder-current), [one-time delivery](#delivery-to-an-existing-vault) or [scratch and local review](#reader-commands). Each works without paid model requests. `aclarai estimate --example` illustrates a separate, explicitly authorized Hindsight API campaign with synthetic data and zero authorized spend.

## Read a Neo4j partition

Install the Neo4j option. In a separate new directory run `aclarai init --backend neo4j`. Supply an initialized partition name, URI, database, reader user and password file. Unattended initialization accepts `--non-interactive`, `--workspace`, `--uri`, `--database`, `--user` and `--password-file`. Use loopback or verified TLS. Check `aclarai doctor --offline --require neo4j`, then use the reader commands below. Graph references stay in scratch. The Hindsight delivery and lineage commands require a Hindsight workspace. See the [graph administrator guide](https://github.com/robbiemu/aclarai-neo4j).

## Reader configuration

The following example illustrates a Hindsight profile with local editing enabled. Use absolute physical paths and an independently authorized scope. An empty tag list means the whole authorized bank. Otherwise all selected tags must be present.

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
`pages: false` connection option to read facts and observations without stock Pages.
Set incorporation to false to publish references alone.

For Neo4j use a separate scratch directory, state and scope. Set provider to
`neo4j`, workspace to the initialized partition, and connection to an object
with `uri`, `user`, `password_file` and `database`. Use a restricted reader.
Old links are not reviewed v1 evidence. Keep legacy workflows on their original
profile until an explicit migration verifies ID mapping, provenance, coverage
and unsupported features. The host refuses automatic workspace rebinding.

## Reader commands

These examples use the reader profile in the current directory and the active virtual environment. Run one foreground follower per workspace. Set up a private reader before online checks.

```sh
aclarai doctor
aclarai preview
aclarai backfill --batch 10 --cycles 1
aclarai status
aclarai review
```

Inspect `phase` and `holds` in the status output after each pass. The command can succeed while individual items remain held. Run `aclarai resume --batch 10` to continue after checking them. Once a scan with evidence has settled, [find the combined reader pages](#where-to-find-the-reader-pages). An empty `review` list is normal when paragraph proposals are disabled.

For foreground updates run `aclarai follow --interval 10 --batch 10`. Use `aclarai stop` in another terminal in the same directory and environment to pause. Restart a paused follower with `aclarai resume --follow --interval 10 --batch 10`.

Backfill runs to settlement by default. Use `--cycles 1` for a single bounded
pass or `--follow` for immediate polling after catch-up. Stop sets a durable
flag. Resume clears it and reconciles the full scope. SIGINT and SIGTERM also
request a stop. Each `--batch` slot covers one attempted source neighborhood or verified Page, including a failed attempt. A held item waits while the rest of that inventory gets a turn, including across restarts. The limit excludes inventory scans, final history verification, assembly of the combined collection and local editorial planning.
A cycle records its start before reading, compares two complete inventories,
checks evidence before publishing, then reconciles again before advancing its
content checkpoint. Full overlap deliberately avoids ordering by client clocks.
Every poll covers new facts, observation lineage, replacements and disappearances.
The cost is full-scope reads and memory each pass. This favors conservative
correctness over throughput. Size batches and polling intervals for the provider.
Failures back off, capped at five minutes. Foreground backfill returns after
three unsuccessful attempts. Inspect holds and resume after provider recovery.

### Review local paragraph proposals

Stock references retain native
identity and grounding. Source syntheses anchor editorial links so that a stock
refresh cannot silently redirect an explanation to another experiment. Open
the local review output only inside the trusted workspace. It includes exact
paragraph diffs, source excerpts, supporting spans, revisions and approval
digests. Decide on one action at a time.

- Decline a proposal with `aclarai reject "$GROUP_ID"` using the group ID from review.
- Accept an inspected group with `aclarai apply --approve "$REVIEW_DIGEST"` using the exact digest. The host rechecks the authorized inventory before applying it.
- To undo an applied group, use `aclarai rollback "$REVIEW_DIGEST"`. Keep the original journal.

The host never applies proposals automatically.
A changed target, ambiguous rebase or failed citation verification blocks the
group. Reconcile, inspect the new diff and make a new decision. A rejected
comparison stays rejected for the same evidence. An applied change with
withdrawn support is flagged for separate review. Rollback restores only
unchanged annotated spans. Restore a renamed target at its original path before
rollback, or reconcile it manually from the private journal. Deletion is always
a separate human decision. The host leaves last-good files in place.

### Where to find the reader pages

After a complete, settled scan, check `library` in `aclarai status`. For `Aclarai Generated`, open that folder under scratch. Workspaces created with 0.4.1 or later use this layout and keep individual checkpoints in private state. If `library` starts with `previews/`, open it under private state, usually `.aclarai/state/previews/<digest>/`. This layout preserves older links to individual scratch references. A hold can leave the last successful view in place. Check the status before trusting its freshness.

A source summary explains the evidence and its limits. Concept and subject pages bring related summaries together. When an observation points to two facts, those same facts count once each. Check the original citations in case similar names conceal different meanings.

## Keep a Hindsight folder current

A correction to one source can change a comparison, a concept or the conclusion of a subject page. Use `sync` to preview this connected collection, approve the first edition and allow later refreshes inside **`Aclarai Updates/`**. Keep personal notes and earlier deliveries in their own folders.

Use a restricted Hindsight workspace with `--no-incorporation`. Set `VAULT` to the physical absolute path of an existing Obsidian vault on the workspace filesystem. Start with `aclarai sync --vault "$VAULT"`. Open `updates/previews/<approval>/Aclarai-Updates.md` in private state. Approval covers future changes in the same scope. Follow the [sync guide](https://github.com/robbiemu/aclarai/blob/main/components/SYNC.md) to approve, run one refresh or revoke access. For live updates, [connect Hindsight events](https://github.com/robbiemu/aclarai/blob/main/components/SYNC.md#refresh-after-hindsight-finishes). A foreground listener combines bursts and checks daily for missed changes. Foreground polling is still available for banks without signed delivery. The ordinary `follow` command continues to update scratch only.

### Screened incremental handoff

A historical campaign with a dedicated screened endpoint can keep its earlier delivery frozen. The [handoff guide](https://github.com/robbiemu/aclarai/blob/main/components/SYNC.md#screened-incremental-handoff) explains enrollment, tracking, immutable private drafts and the separate approval for `sync --screened`. Ordinary readers can skip this setup.

## Delivery to an existing vault

**One-time Hindsight snapshot.** Use an existing Obsidian vault with a physical `.obsidian` directory. Set `PROFILE` to the absolute profile path, `VAULT` to the absolute destination and `APPROVAL` to the digest returned by the plan after you review it.

The profile's `vault` stays a disposable scratch directory. For the first
delivery to an existing Obsidian vault, initialize a separate private
Hindsight workspace with `--no-incorporation`. Choose the approved bank,
tags and restricted reader at initialization. If you stopped a follower, wait for it to exit and run `aclarai resume --batch 10` to clear the stop flag and finish reconciliation. Check `aclarai status` for `phase` equal to `settled`, `remaining` equal to 0, `paused` false and empty `holds`, `pending`, `applied`, `superseded_for_review` and `lineage_for_review`. Resolve outstanding issues before planning delivery.

Keep editors, other
writers and sync paused during delivery and verification. The destination
and private state must share a filesystem supporting exclusive directory
renames. Use a physical absolute vault path. The selected folder must be
absent, even if you have an empty folder ready. Each workspace can approve
one delivery. Withdrawal retains its receipt. For a different set of files,
keep the original workspace intact and prepare a new one.

```sh
aclarai --profile "$PROFILE" delivery-plan --vault "$VAULT" --folder Hindsight/Generated
```

Use the same `--folder` on all three commands. The older default, `aclarai/Generated`, would sit inside the folder owned by chat publication. Choose `Hindsight/Generated` to keep the workflows independent. Use the original folder when withdrawing an earlier delivery. The plan inspects directory metadata,
rechecks the current citations and writes the exact proposed pages under
`state/previews/APPROVAL/` outside the vault. It reports a digest, counts
by purpose and the number of local and API-assisted groups. Inspect the
preview, including source tags, citation identifiers and quoted excerpts.
These are sensitive. Confirm that the destination may hold all this material.
No existing Markdown is used as evidence for this operation.

To use completed, individually checked readings from the optional
[API campaign](https://github.com/robbiemu/aclarai/blob/main/components/SPENDING.md),
also pass `--api-plan "$PLAN"` to both planning and delivery. It revalidates
the paid ledger and the exact stored drafts. Simulated and incomplete
campaigns are ineligible. Groups excluded from the API remain local. A
changed plan, page, scratch file or citation requires renewed review. None
of these commands performs inference at an external service.

```sh
aclarai --profile "$PROFILE" deliver --vault "$VAULT" --folder Hindsight/Generated --approve "$APPROVAL"
```

If you need to undo an unchanged installation, use the same digest.

```sh
aclarai --profile "$PROFILE" withdraw --vault "$VAULT" --folder Hindsight/Generated --approve "$APPROVAL"
```

The initial installation makes a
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
a reference can adopt the same byte digest on restart. The host checks each group before writing its individual checkpoints.
In an older workspace these are visible in scratch. A crash can leave a mix
of revisions there. Resume before relying on them. In a new workspace the
combined collection is swapped into scratch as a complete folder. Human edits use a write-ahead group journal. An incomplete write is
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

### Rollback

For a full rollback stop polling, undo approved groups in reverse order and
preserve journals and any spending ledger. Switch back to the recorded previous
revisions and their original environments. Archive the dedicated generated
directory separately after review. Never point an old workspace at a populated
new backend without a verified migration. The optional server extension has its
own owner-controlled backup and restore process.

For version-specific migration and spending guidance, use `docs/migration.md` and `components/SPENDING.md` in the [host source](https://github.com/robbiemu/aclarai) at the commit recorded in the kit. Local interpretation has limited English coverage and can miss paraphrases.

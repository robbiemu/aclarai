# Upgrade and rollback

## Choose the matching 0.6.3 installation

Use a fresh environment and the [verified kit](../release/OFFLINE.md). The 0.6.3 client uses aclarai-obsidian 0.5.1. The Hindsight reader and administrator extension move to 0.6.3. Reasoning and Editor move to 0.4.3. Contracts, import, Neo4j and Claimify stay at 0.4.0. All use contract API 1. The two earlier 0.3.0 builds had different uses. Identify your workspace by its profile and files before switching.

| Earlier use | Kit file | Workspace action |
| --- | --- | --- |
| New local chat collection | `default.txt` | Run `aclarai init` in a new directory. Import the original exports. |
| Explicit Hindsight workspace, including 0.2.0 and 0.3.0 | `hindsight.txt` | Keep the original profile and paths. Skip `init`. |
| Existing Neo4j reader | `neo4j.txt` | Keep the original database, partition, tags, profile and paths. |
| Raw graph extraction through the Python API | `extraction.txt` or `full.txt` | Supply the model explicitly. Use `full.txt` if you also require a reader. |

Hindsight moved out of the default installation. An explicit reader profile with a missing extra fails diagnostics. Install the matching profile in a new environment. Never replace it with a chat profile to clear the error. New Hindsight setup scripts must include `init --backend hindsight` before reader options. The `importers` extra is an alias for the default capabilities. `claimify` selects extraction.

## Coming from 0.6.2

Stop screened workers and back up the complete private workspace and vault receipts. Upgrade the client, reader and administrator extension together. Screened inventory schema 2 checks session-wide numbering for Hermes backfill. The existing policy fingerprint and handoff paths remain valid. Skip initialization. Start the reader, run [the recovery preview](../components/SYNC.md#preview-historical-recovery) and compare new historical groups with frozen work before restarting the listener. A policy change needs a separate enrollment. For rollback restore the matching packages and backup together, preserving all actual billing records.

### Upgrading an earlier 0.6.3 candidate

Use the same coordinated upgrade. The first sync refreshes combined views for joined turns using the verified original citations. Keep the original private drafts and receipts. A verified historical match survives the loss of an alternate and edits to other parts. A checkpoint from an early candidate may contain a turn conflict without the identity of its protected part. That turn and its comparisons stay withheld for reconciliation. A matching copy seen later cannot establish which member or members the earlier checkpoint protected. Retain the original checkpoint and campaign records. If a previous candidate already discarded this distinction, the current scan cannot reconstruct it from absent copies.

#### Interrupted comparisons

When an event interrupts a completed comparison, a correction to another part of its turn can refresh the view. If a campaign match intervenes, the client records when identified campaign members were the only reason the comparison stopped. A genuine change to the protected part can then allow a new comparison. Reverting that part to its protected revision withdraws the comparison again. An earlier build may already have saved a held draft without recording the cause. These holds stay withheld for reconciliation.

Before lifting a hold, the client verifies the comparison key, parent keys, evidence digest, pinned receipt and original citations. An interrupted bundle must exist in exactly one of its private staging and final locations. A completed predecessor must verify at its final location. Missing, duplicate or changed files at this check keep the comparison withheld. The preview leaves private files unchanged.

A tracking pass can verify a completed predecessor and save the replacement as pending before a later pass renders it. The later pass may proceed even if that predecessor has since been edited. The replacement still goes through the normal current-source checks. The client never publishes the interrupted draft as the correction.

Some pending comparisons from candidate `3de68dd` lack the `joined_evidence` digest. A sibling correction alone cannot resume them. If the original inputs return and the comparison completes verification, its final receipt can support a later correction. Preserve the checkpoint and private files while reconciling these cases.

## Coming from 0.6.1

Stop all screened listeners and workers before upgrading the screening server. Take a cold backup of the profiles, private workspaces, checkpoints, receipts and managed files. Upgrade the administrator extension and every matching client and reader to 0.6.3. Restart processing only after both sides are upgraded. An older client can permanently hold a large document admitted by the new server. Upgrading the client later preserves that hold. A 0.6.0 extension can still exclude a long document before the worker sees it.

Keep the same state directory, profile and destination. Skip initialization. Inspect `sync --status` or `incremental --status`, then repeat the approved command. The first verified inventory can recover eligible sessions excluded only by aggregate size. Older unmatched records remain under historical review. Frozen groups keep their original treatment. Pending work resumes from matching fact classifications and completed drafts keep their exact receipt.

Retain the whole private state, including outstanding campaign reservations. An old estimate still uses its original request set. A changed plan can replace an unused estimate and needs fresh approval. Once any request is reserved, keep the original plan and reconcile it before considering other work. To roll back, stop the worker and restore the matching cold backup and packages together. Never roll back a spending ledger past an actual request.

The first verified sync rebuilds the combined view even if the evidence is unchanged. A retraction in the evidence conditions now qualifies both the subject and the concept. If a joint observation cited only the original result, the updated comparison also cites the correcting record. This includes an audit disputing a reported omission in the same source, even when that source is frozen. The private draft keeps its original support. The refresh can change the published pages with zero source groups processed.

### Workspaces that ran a 0.6.2 preview

Follow the same backup and upgrade steps. Repeat the approved `sync --run` command with the original profile and vault, keeping `--screened` if applicable. Let it reach `current`. The client recognizes the section-based rendering from preview `142807e` and rebuilds only those affected groups in local turns. It checks the original screened drafts against their receipts and stores the corrected view separately. Other completed groups remain reusable. Incomplete preview checkpoints with the older checksum format restart from verified evidence. Keep the private state and spending ledger intact.

## Coming from 0.6.0

On macOS, iCloud Drive can mark a file as tracked after publication. This changes its status time even if every word is unchanged. Earlier clients could mistake this for an edit and stop a refresh.

Stop the old listener, back up the workspace and install 0.6.3 with the same profile type. Keep the original vault, hidden locators and receipts. Make the files available locally before retrying.

- For chats, repeat the same `aclarai publish --vault Vault` command using your original destination and `--draft` if you specified one.
- For a maintained Hindsight folder, restart the same approved [listener](../components/SYNC.md#refresh-after-hindsight-finishes) or repeat the original `sync --run` command. You can keep the existing approval and bank import.

If the client still reports a conflict, preserve any edits and check the vault and receipts. Never delete receipts to force a refresh. The fix accepts only a later status time with the macOS tracking flag and verifies the full contents, identity, modification time, permissions and folder membership.

## Coming from 0.5.0

Your current chat, reader and delivery commands still work. An approved `Aclarai Updates/` folder keeps its original profile, state, scope and vault binding. Preserve the entire workspace and hidden locators. No historical import or new campaign is needed.

To try [signed completion events](../components/SYNC.md#refresh-after-hindsight-finishes), stop the old foreground poller and keep a cold backup. Use `sync --vault "$VAULT" --status` with the original profile, adding `--screened` where applicable. Check that approval is active before starting the listener. Startup performs a full authorized read. The first check can build the private combined cache from existing groups. Recheck the page counts and links.

The new client keeps event receipts in the private state directory. Before rollback, disable the webhook and stop the listener. Reconcile the last installed view with the approved workspace backup before resuming the earlier client. Avoid running both versions against one workspace.

## Coming from 0.4.1

Keep the chat workspace and generated folder intact. The same chat pipeline, reader summaries, concepts, topics and subjects remain available. Continue using `review` and `publish` for chats. Installing the new client leaves previously delivered folders unchanged. Activate [maintained Hindsight updates](../components/SYNC.md) separately if wanted.

## Upgrade a 0.4.0 chat collection

Back up the workspace and published folder. Activate the new default environment and run `aclarai status` in the existing workspace. If it reports `upgrade_available`, run `aclarai review`. This checks the original preview and prepares the new one from the saved conversations. An unchanged import also prepares the new view. The old preview stays available. A missing or edited preview needs investigation. Keep it and restore a consistent backup if necessary.

Read the new summary, concept and subject pages at the reported preview path. Run `aclarai publish --vault Vault --dry-run` with your original destination and then repeat without `--dry-run` to refresh the intact generated folder. Until publication, the vault stays as it was.

## Identify your Hindsight workspace

- An ordinary reader profile has `scope` and `connection`. The reviewed delivery build of 0.3.0 belongs here. Follow the upgrade steps below. An existing generated-only profile can preview [a separate maintained collection](../components/SYNC.md#preview-an-ordinary-reader). Keep the original delivery and receipt. For an existing API campaign, read the [exact matching rules](../components/SYNC.md#use-earlier-reviewed-interpretations).
- A screened development handoff has `campaign`, `manifest` and `policy_sha256`. Use the [screened handoff instructions](../components/SYNC.md#screened-incremental-handoff) instead of ordinary reader commands. Keep the original private profile, hidden locator, full checkpoint, manifest and binding together. Do not initialize again. Check `incremental --status` offline first. After authorization, use `incremental --mode track` and compare the frozen, listed and held counts. The current client keeps the original evidence keys and verifies earlier bundles without overwriting them. Review the new rendering separately.
- A previous import by itself does not establish a screened campaign. Never invent a cutoff, regenerate missing receipts or use an unrestricted reader to bypass a blocked selection.

## Before switching readers

1. Record the exact environment, installed versions, Git revisions and workspace. Older `aclarai-workspace` 1.x installations and `aclarai` both own the same module and launcher. Keep them in separate environments. The older version number alone cannot identify a compatible build.
2. Set `OLD` and `NEW` to absolute environment directories and `PROFILE` to the existing physical profile path. Stop the follower with `"$OLD/bin/aclarai" --profile "$PROFILE" stop`. Confirm paused status and wait for every writer, approved edit and external request to settle. Preserve outstanding API reservations even if the outcome is unknown.
3. Take a cold backup of the profile, the complete scratch directory including hidden markers, all generated and human files, the entire private state directory including progress, stop file, evidence chains, archives, receipts, journals and edit backups. Keep private reader references out of shared artifacts. Record relative paths, file types, permissions and SHA-256 values. Verify the copy. Record any spending ledger and provider accounting independently. Never restore a stale ledger over a more recent dispatch.
4. Save the versioned release manifest, hashes, old runtime and old wheels. For a server migration, the service owner must separately back up and test restoration of its database and grants. Client installation needs no database migration.

## Switch clients

From the root of the verified, extracted kit, set `NEW` to a fresh absolute environment path outside it and `PROFILE` to the existing physical profile path. The following commands use the Hindsight option. For Neo4j choose `requirements/neo4j.txt` instead and omit the history check.

```sh
python3 -m venv "$NEW"
"$NEW/bin/python" -m pip install --no-index --find-links ./wheels --only-binary=:all: --require-hashes -r requirements/hindsight.txt
"$NEW/bin/python" -m pip check
"$NEW/bin/aclarai" --version
"$NEW/bin/aclarai" --profile "$PROFILE" doctor --offline
"$NEW/bin/aclarai" --profile "$PROFILE" status --verify-history
"$NEW/bin/aclarai" --profile "$PROFILE" review
```

A successful offline reader check leaves the connection untested. Ordinary status reads the checkpoint. The history check traverses the linked evidence revisions locally. Restore missing history from backup. A zero count can mean a new workspace or no recorded history.

From 0.2.0, inspect recomputed excerpts before approving publication. Preserve and reconcile earlier spending ledgers against independent provider records. Older approvals cannot authorize a new campaign. Keep the complete record of unsettled attempts. For new Hindsight delivery create a separate workspace with `--no-incorporation`. Keep earlier publication receipts and generated folders intact.

With permission to read the same source, run `doctor` and `preview` using the same absolute launcher and profile. Compare scope, holds, pending decisions, sample histories and generated files. For a bounded restart use `resume --batch 1 --cycles 1`. Inspect the result and continue with `resume` only when it is correct. Repeating a settled inventory should process zero units.

Legacy 1.x clients, unrelated schemas and changes of provider need an explicit migration plan. Compatibility for the earlier screened handoff is limited to its documented schema and intact pinned receipts. A new scan of the current bank cannot reconstruct previously deleted facts or approvals. A relocated workspace fails its binding check. Review changes in `lineage` and confirm the exact occurrence before recording `same`. Identical text is insufficient.

### Find the combined reader collection

After a complete, settled pass with evidence, check `library` in `aclarai status`. A hold can leave the prior view in place.

- For `Aclarai Generated`, open that folder under scratch. Workspaces created with 0.4.1 or later use this layout and keep individual checkpoints in private state.
- For `previews/<digest>`, open the path under private state, usually `.aclarai/state/previews/<digest>/`. Earlier checkpoints can have incoming links from reviewed edits. The upgrade keeps those individual references in scratch.

Some 0.3.0 Neo4j references carry the older `hindsight-generated` marker. Keep those files intact. The reader recognizes the exact old format, checks the saved fingerprint and uses the current marker in the combined preview.

An existing delivery stays unchanged. Retain the original workspace and receipt even after withdrawal. Each workspace can approve one fixed delivery. For another fixed set of files use a new Hindsight workspace set up with `--no-incorporation`. Plan and inspect the combined collection again. Choose a folder that does **not yet exist** inside an existing Obsidian vault. Even an empty existing folder blocks [delivery](../components/README.md#delivery-to-an-existing-vault).

## Special cases

- **Cross-source observations.** The new client groups each observation by its distinct underlying source units, including nested citations. Changing only the provider's observation ID keeps the same group. A private 1.x workspace keeps its original filenames where the recorded backing identities match exactly once. A fresh workspace can have different filenames for those same earlier groups. Conflicting, missing or ambiguous prior support requires review. Keep the cold backup and resolve duplicate references before adopting a separate rebuild. A change to the underlying identities cannot be inferred from matching prose.
- **Raw documents.** Earlier builds emitted `document/0/0` for the first candidate of multiple sources. The unit ID now includes the full digest of the source ID, independent of revision. Keep stable source IDs, review scope, occurrence and spans, and rebuild affected links and approvals explicitly. Never silently rewrite graph rows.
- **Existing service callers.** The original import paths forward to staged component wheels. [Stage those wheels](../release/README.md) before frozen service installation. Keep legacy graph jobs, watchers and write-capable clients off during testing. Entry point discovery and model fallbacks require opt-in. Legacy Tier 1 writes require a stable symlink-free destination supporting hard links, a single writer and a review of partial batches before retrying.
- **Different authorities.** A workspace cannot be rebound to another partition or bank. Start a new private workspace and audit migration of provenance, supported relationships and access policy. Never synchronize the two backends automatically.

## Roll back a reader

1. Stop the new process. If updates were enabled, [revoke them](../components/SYNC.md#check-status-or-turn-off-updates) with the new client. Preserve the hidden locator files and any edited folder separately. Save its complete tree and account for later edits, provider changes and spend. If an individual paragraph group must be reversed, use the applying version's `rollback APPROVAL_DIGEST`. Explicitly reconcile any conflicts or renamed targets. That command reverses only the edit.
2. Set the candidate tree aside intact. Restore the complete old backup into **empty original locations** and verify all hashes, modes and paths before invoking the old environment. Reconcile later human contributions and external outcomes before any resumption. Keep an uncertain paid campaign stopped.
3. Check the old client's status, review, holds, a sample `lineage` and generated files. Verify a small authorized reconciliation before normal polling. If any file, history or binding is missing, stop and recover from backup. Avoid overlays, old clients on newer state and automatic deletion of last-good files.

A restored copy can preserve readable pages without restoring authority to modify them. Delivery and chat receipts bind directory and file identities, including device and inode information. Copies can fail even at the same path. A spending ledger also binds its file identity. Retain the original trees, environment and receipts whenever possible. Reconcile any differences manually, use a new destination for publication and verify spending with the provider before any further dispatch.

A package withdrawal cannot undo installations or provider writes. Follow the [release incident procedure](../release/README.md) for public artifacts.

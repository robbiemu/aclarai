# Upgrade and rollback

Use a fresh virtual environment for each release and a separate environment for each legacy service deployment. Keep the original environment and its verified wheels until rollback is no longer required.

## From the 0.2.0 coordinated set

Use a new environment and the complete 0.3.0 compatibility manifest. The
host and Obsidian publisher change together. Reasoning and editor move to 0.2.1. Other components retain their
0.2.0 pins. Generated excerpts are recomputed on the first reconciliation.
Inspect changed pages before approving any delivery. Keep the prior environment for local rollback. An earlier
spending database must be reconciled against independent provider records.
Its old schema and approvals cannot authorize new requests. Preserve those
records and start any newly approved campaign in fresh private state.
Use a separate generated-only scratch workspace for delivery. Do not move
your existing scratch directory or its journals into an Obsidian vault.

## Before switching

1. Identify the workspace and authorized source. The earlier private command package was `aclarai-workspace` 1.x. The public host is `aclarai` 0.3.0. Both own the same Python module and command. An in-place pip operation can leave both installed or an old executable first on PATH. A newer package version number in a private environment does not indicate public compatibility.
2. Set `OLD` and `NEW` to absolute environment directories and `PROFILE` to the existing physical profile path. Stop the follower with `"$OLD/bin/aclarai" --profile "$PROFILE" stop`. Confirm paused status and wait for every writer, approved edit and external request to settle. Preserve outstanding API reservations even if the outcome is unknown.
3. Take a cold backup of the profile, the complete scratch directory including hidden markers, all generated and human files, the entire private state directory including progress, stop file, evidence chains, archives, receipts, journals and edit backups. Keep private reader references out of shared artifacts. Record relative paths, file types, permissions and SHA-256 values. Verify the copy. Record any spending ledger and provider accounting independently. Never restore a stale ledger over a more recent dispatch.
4. Save the versioned release manifest, hashes, old runtime and old wheels. For a server migration, the service owner must separately back up and test restoration of its database and grants. Client installation needs no database migration.

## Switch clients

Start in a private directory outside any vault. Use the same backend and physical paths as before. Do not initialize over existing state. Here is the default profile example for the coordinated release, once available.

```sh
python3.12 -m venv "$NEW"
"$NEW/bin/python" -m pip install 'aclarai==0.3.0'
"$NEW/bin/python" -m pip check
"$NEW/bin/aclarai" --version
"$NEW/bin/aclarai" --profile "$PROFILE" doctor --offline
"$NEW/bin/aclarai" --profile "$PROFILE" status --verify-history
"$NEW/bin/aclarai" --profile "$PROFILE" review
```

For graph access install `aclarai[neo4j]==0.3.0`. For the disconnected path, substitute the appropriate [offline install](../release/OFFLINE.md) in the new environment. A successful offline check leaves the connection untested. Ordinary status reads the checkpoint. The optional history check traverses the linked evidence revisions without a provider call. A missing history object must be restored from the verified backup. Check the number of verified sources against the original workspace. A zero count can also mean a new workspace or no history capability.

With permission to read the same source, run `doctor` and `preview` using the same absolute launcher and profile. Compare scope, holds, pending decisions, sample histories and generated files. For a bounded restart use `resume --batch 1 --cycles 1`. Inspect the result and continue with `resume` only when it is correct. Repeating a settled inventory should process zero units.

The tested previous family used private workspace, contracts and Hindsight 1.1.0, reasoning 1.0.1, editor and Obsidian 1.0.0. Older clients, unrelated schemas or a different provider need an explicit migration plan. A new scan of the current bank cannot reconstruct previously deleted facts or approvals. A relocated workspace fails its binding check. Review changes in `lineage` and confirm the exact occurrence before recording `same`. Identical text is insufficient.

## Special cases

- **Cross-source observations.** The new client groups each observation by its distinct underlying source units, including nested citations. Changing only the provider's observation ID keeps the same group. A private 1.x workspace keeps its original filenames where the recorded backing identities match exactly once. A fresh workspace can have different filenames for those same earlier groups. Conflicting, missing or ambiguous prior support requires review. Keep the cold backup and resolve duplicate references before adopting a separate rebuild. A change to the underlying identities cannot be inferred from matching prose.
- **Raw documents.** Earlier builds emitted `document/0/0` for the first candidate of multiple sources. The unit ID now includes the full digest of the source ID, independent of revision. Keep stable source IDs, review scope, occurrence and spans, and rebuild affected links and approvals explicitly. Never silently rewrite graph rows.
- **Existing service callers.** The original import paths forward to staged component wheels. [Stage those wheels](../release/README.md) before frozen service installation. Keep legacy graph jobs, watchers and write-capable clients off during testing. Entry point discovery and model fallbacks require opt-in. Legacy Tier 1 writes require a stable symlink-free destination supporting hard links, a single writer and a review of partial batches before retrying.
- **Different authorities.** A workspace cannot be rebound to another partition or bank. Start a new private workspace and audit migration of provenance, supported relationships and access policy. Never synchronize the two backends automatically.

## Reverse the switch

1. Stop the new process. Save its complete tree and account for later edits, provider changes and spend. If an individual paragraph group must be reversed, use the applying version's `rollback APPROVAL_DIGEST`. Explicitly reconcile any conflicts or renamed targets. That command reverses an edit, not an installation.
2. Set the candidate tree aside intact. Restore the complete old backup into **empty original locations** and verify all hashes, modes and paths before invoking the old environment. Reconcile later human contributions and external outcomes before any resumption. Keep an uncertain paid campaign stopped.
3. Check the old client's status, review, holds, a sample `lineage` and generated files. Verify a small authorized reconciliation before normal polling. If any file, history or binding is missing, stop and recover from backup. Avoid overlays, old clients on newer state and automatic deletion of last-good files.

A package withdrawal cannot undo installations or provider writes. Follow the [release incident procedure](../release/README.md) for public artifacts.

# Keep a Hindsight folder current

A new result can change what you know about a project. Suppose two trials reported better continuity with adaptive retries. A later correction says the longer trial saw no improvement. With a maintained folder, the next successful check updates that trial's synthesis, the comparison and the shared pages. You can still follow each conclusion back to the evidence behind it.

Open **`Aclarai Updates/Aclarai-Updates.md`** in Obsidian. Subjects give the overview. Topics suggest questions to check. Concepts connect related examples where the evidence supports a common idea. Syntheses cover individual findings and comparisons. These pages use distinct `live-` filenames. Your chat collection and any earlier one-time delivery stay in their original folders.

## Choose what to publish

| If you have | Use | What appears in the folder |
| --- | --- | --- |
| A restricted Hindsight reader and a workspace with incorporation disabled | [Ordinary sync](#preview-an-ordinary-reader) | The current verified inventory within your configured bank and tags, including verified native Pages if enabled |
| An approved historical campaign with a matching screened endpoint and enrollment policy | [Screened sync](#screened-incremental-handoff) | Eligible changes and newly supported comparisons. Historical matches stay frozen. |
| A fixed collection you want to preserve as reviewed | [One-time delivery](README.md#delivery-to-an-existing-vault) | A separately approved snapshot, with its own folder and receipt |

All three use the Hindsight installation profile. Chat imports and Neo4j readers have their own workflows. Installing the client starts no job. An ordinary `aclarai follow` process updates scratch only.

## Preview an ordinary reader

Start with the [Hindsight setup](README.md#read-an-existing-hindsight-bank). Use `--no-incorporation` at initialization. For an existing generated-only profile, skip initialization. A separate scratch backfill is optional for sync. Use a restricted reader that grants access only to evidence you can publish. An empty tag list can include the entire authorized bank.

Work outside the vault and shared folders. Set `PROFILE` to the absolute path of the private profile and `VAULT` to the absolute path of an existing Obsidian vault. Use physical paths on one local filesystem. The vault must have a real `.obsidian` directory. Keep other writers away from the managed folder. A first installation needs the name `Aclarai Updates` to be unused, even by an empty folder.

```sh
aclarai --profile "$PROFILE" doctor --offline --require hindsight
```

The offline check leaves reader readiness false. Once you have permission to read the configured scope, preview a full collection.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT"
```

Look for `"phase": "preview"`, the page counts under `kinds` and an `approval` digest. Open `updates/previews/<approval>/Aclarai-Updates.md` under the profile's private state directory, usually `.aclarai/state/`. Check the claims, links, scope and destination. The preview writes only to private storage. The vault will contain source identifiers, citations and generated text. Vault backups and synchronization may share these with others.

## Approve the folder and refresh it

**Approval covers this preview and future eligible changes in the same scope.** Choose one-time delivery if you need to approve every edition. Set `APPROVAL` to the exact digest you reviewed. If the source, destination, profile or preview changes, inspect a fresh preview.

Choose the vault carefully. Approval binds this workspace to the original profile and vault, even after revocation. Use a separate workspace for a different vault.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --approve "$APPROVAL"
```

Read the result before retrying. **A screened approval can return exit code 2 and still enable refreshes.** A `partial` result with `enabled: true` means the eligible selection is authorized. If `changed` is true, the command also installed files. Review the counts and [check status or revoke](#check-status-or-turn-off-updates) if needed.

Open `Aclarai Updates/Aclarai-Updates.md`. Keep personal notes outside this folder. To check for changes once, run the next command.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --run
```

For automatic refreshes while a terminal is open, run the following. Ctrl-C ends polling and retains the approval and last installed view. You can restart with the same command. No service or schedule is installed.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --run --follow --interval 300
```

Every pass checks the full authorized scope. The client reuses verified source groups, generates new or revised ones and assembles the combined view. A complete withdrawal removes unsupported content from the managed view. The original delivery, historical drafts and private backups survive. A failed check can suspend the managed view until the next verified scan. Nothing updates while the command is stopped.

The default batch is 32 groups. Ordinary readers accept 1–512 and screened readers accept 1–32. `--seconds` limits the time for starting new groups to 1–360 seconds. Inventory checks, the final group, consolidation and publication can extend the total time. Catch-up continues across batches. Use `--cycles 1` to stop after one pass and repeat the command to continue. Foreground polling waits 60 seconds by default between completed checks.

## Use earlier reviewed interpretations

Local synthesis needs no API key or paid model. Ordinary readers can reuse interpretations from a completed, validated [API campaign](SPENDING.md) in the same workspace. Set `MANIFEST` to the private JSON **output of the original bound estimate**. Keep the original ledger, witnesses and private drafts in place. Use the same option for preview and approval.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --reviewed-campaign "$MANIFEST"
```

Read the new preview and set `APPROVAL` from its result before continuing.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --reviewed-campaign "$MANIFEST" --approve "$APPROVAL"
```

Use the usual `--run` command afterwards. The approval remembers the original manifest. Only exact matches for the source, revision, prompt and settings qualify. The result reports `assisted_groups`. New or corrected groups use local synthesis. Sync never submits a new model request. A policy file alone, a simulated campaign and the historical screened manifest cannot supply these readings.

## Check status or turn off updates

Status becomes available after approval. A private preview alone has no approval record. Use the original profile and vault. For a screened profile add `--screened` to every sync command, including status and revocation.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --status
```

Status checks local receipts without reading the bank. `enabled` records permission to refresh. It says nothing about whether a process is running. Only an online check can establish currentness.

| Result | What to do |
| --- | --- |
| `current` | The last check succeeded. `processed` counts groups handled in this pass, including earlier drafts rendered for updates. `unchanged` means no folder swap. |
| `catching_up` | More groups remain. The view can show a suspension notice until a complete set is ready. |
| `partial` | Screened checks have held, missing, blocked or deferred groups. Only eligible staged groups are listed. Exit code 2 can accompany an active approval. Check `enabled` and `changed`. |
| `retry` | Check source availability, permissions, the profile and private checkpoint. A busy workspace has another writer. |
| `held` | Check the vault identity, folder, files and receipts. Preserve edits before attempting recovery. |
| `paused` | Polling stopped or a `STOP` file is present. Clear an ordinary workspace stop with `resume` only after authorizing a fresh read. |

A failed source check during an approved run attempts to replace an intact managed view with a suspension notice. An edit, changed vault, missing receipt, interrupted command or stop request can leave the previous files visible. Treat them as stale. A local copy cannot guarantee erasure from other devices. Keep a verified private backup and monitor disk space. Previous generated sets and checkpoints accumulate.

To disable future refreshes and withdraw the generated references, stop polling and run the following offline.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --revoke
```

Revocation disables approval first. It then replaces an intact managed folder with a notice. If withdrawal is blocked, `enabled` is false and `held` reports the conflict. Preserve all files, inspect the edits and handle any sensitive copies. Never delete the receipt to force a refresh. A new approval is required to resume. If the profile is damaged, keep its original path and hidden `.profile.json.updates` locator together with the state directory.

## Screened incremental handoff

Use this advanced path only with a dedicated screened reader, the [matching administrator extension](https://github.com/robbiemu/aclarai-hindsight/blob/main/server/README.md#screened-reads) and a verified historical campaign. It uses an independent private profile. It never falls back to ordinary reads, provider Pages, model requests or relationship writes. An ordinary Hindsight workspace needs none of this setup.

For an existing handoff, back up the profile, hidden locators, manifest, binding and complete checkpoint at their original paths. Skip initialization and use `incremental --status` for the offline check. The client retains the original evidence keys and verifies existing draft receipts. The first preview renders earlier drafts for the combined view in bounded batches. The original draft files stay intact.

For a new handoff, the administrator supplies the pins independently. Use owner-only physical directories (0700) and files (0600) outside any vault. Choose a fresh state directory, separate from every input. This example uses invented paths and intentionally invalid digest placeholders.

```json
{
  "schema": 1,
  "state": "/absolute/private/state",
  "bank": "research",
  "base_url": "unix:///absolute/private/screen.sock",
  "token_file": "/absolute/private/screen-token",
  "policy_sha256": "<64 lowercase hex characters>",
  "manifest": "/absolute/private/manifest.json",
  "binding": "/absolute/private/bound.json",
  "campaign": {
    "sha256": "<approved manifest digest>",
    "count": 3,
    "cutoff": 1700000000
  }
}
```

The original `named-groups.v1` campaign must use `both` mode. Its binding contains just `{"manifest":"<same digest>"}`. The cutoff is the approved Unix timestamp in seconds. The client verifies the bank, canonical JSON hash, request count and distinct job digests. The first successful scan requires a matching job. Older unmatched groups stay separate for historical review. Verified live Codex turns can catch up across the cutoff.

Set `PROFILE` to this handoff profile. Only for a fresh handoff, initialize once offline.

```sh
aclarai --profile "$PROFILE" incremental --initialize
```

Check the local checkpoint, then use tracking to inspect the authorized changes without rendering. Drafts are optional for a separate private review. Both online modes recheck eligibility, including receipt history.

```sh
aclarai --profile "$PROFILE" incremental --status
aclarai --profile "$PROFILE" incremental --mode track
aclarai --profile "$PROFILE" incremental --mode drafts --batch 8 --seconds 120
```

Check the JSON report even when the command exits successfully. A private `incremental` check can return exit code 0 with a `held` phase. Review the `held` and `missing` counts before publishing. A `retry` phase returns exit code 2. For `sync`, a `held` or `partial` phase also returns exit code 2.

Read `Drafts.md` in private state. It lists immutable bundles of one to four cited pages. The renderer accepts up to 128 KiB of input and 1 MiB of combined output per group. The checkpoint records each receipt before the final rename. A failed check suspends the private links. Missing, disputed or superseded evidence loses its links. Never recreate the checkpoint to clear a hold.

To publish cleared revisions, start with a screened preview. This also stages any eligible new drafts.

```sh
aclarai --profile "$PROFILE" sync --screened --vault "$VAULT"
```

Inspect the private preview and set `APPROVAL` as above. Frozen groups stay out of the standalone updates. A frozen fact can still support a new comparison and appear in its citations. Verify that this is appropriate for the destination.

```sh
aclarai --profile "$PROFILE" sync --screened --vault "$VAULT" --approve "$APPROVAL"
aclarai --profile "$PROFILE" sync --screened --vault "$VAULT" --run --follow --interval 300
```

Only `sync` refreshes this vault folder. A separate `incremental` pass affects the private checkpoint and draft list. For a durable pause, create `STOP` inside the handoff state directory. Remove it when ready for another authorized check. Keep both hidden locators beside the profile, normally `.profile.json.incremental` and `.profile.json.updates`. Back up the whole private workspace together.

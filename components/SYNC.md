# Keep a Hindsight folder current

A new result can change what you know about a project. Suppose two trials reported better continuity with adaptive retries. A later correction says the longer trial saw no improvement. With a maintained folder, the next successful check updates that trial's synthesis, the comparison and the shared pages. You can still follow each conclusion back to the evidence behind it.

Open **`Aclarai Updates/Aclarai-Updates.md`** in Obsidian. Subjects give the overview. Topics suggest questions to check. Concepts connect related examples where the evidence supports a common idea. Syntheses cover individual findings and comparisons. These pages use distinct `live-` filenames. Your chat collection and any earlier one-time delivery stay in their original folders.

## Upgrade a screened installation

Stop all screened listeners and workers before upgrading the screening server. Take a cold backup of the profiles, private workspaces, checkpoints, receipts and managed files. Upgrade the administrator extension and every matching client and reader to 0.6.3. Restart processing only after both sides are upgraded. An older client can permanently hold a large document admitted by the new server. Upgrading the client later preserves that hold.

## Preview historical recovery

After both sides have been upgraded, keep the listener stopped and use the original profile. Run the preview before the next tracking pass so newly selected groups are still distinguishable from checkpointed ones.

```sh
aclarai --profile "$PROFILE" incremental --recovery-preview
```

This command uses the workspace lock and two matching online screened inventories. It reads no vault content. It leaves the checkpoint, drafts, approvals and billing ledger unchanged. A subsequent production pass repeats screening and records its own decisions. A preview grants no authority to publish or spend.

- `newly_selected` counts previously unseen group keys by decision. `frozen` includes original attempts with unknown outcomes. `historical` still needs review. A pending group can enter ordinary local processing on the next approved pass.
- `checkpoint_reused` identifies previously known revisions. `changed_revisions` counts new revisions under known keys. `duplicate_copies` counts physical aliases joined by the reader. Independent occurrences with identical prose keep their own citations.
- `review_sources` and `review_facts` count new historical or pending direct sources. `source_cost_scenario` uses the local model pricing table, prompt limits and batch policy to estimate hypothetical processing of those sources before approval. It starts a new batch for each physical document even within a joined turn. The report names this grouping and counts the documents. A correction can leave the entire joined reading unpriced. The maximum covers priced requests in this scenario only. It excludes comparisons, old rejections, frozen attempts and unpriced sources. A real campaign must be budgeted separately. For this estimate only, `--facts-per-batch` accepts `auto` or 1–24, matching the model adapter limit. The estimate confers no egress permission. The ordinary paid workflow still needs explicit eligibility tags, a separate manifest and canary review. Screened sync never sends a model request.

The [administrator policy](https://github.com/robbiemu/aclarai-hindsight/blob/main/server/README.md#source-grouping) can match user-named rules to verified producer metadata. Codex verifies turn completeness. Bounded Hermes imports verify session completeness even when parts span turns. Native Hermes writes remain independent. The default keeps one synthesis per document. An explicit turn synthesis rule can combine new multipart turns. File-based chat exports retain their existing conversation parser.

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

### If aclarai reports a changed folder on macOS

iCloud Drive can mark new files as tracked after publication. Versions before 0.6.1 could then stop even when every file was intact. Keep the files downloaded locally. Stop the previous listener, install the 0.6.3 Hindsight profile and repeat the same command using your original workspace, vault and receipts. The offline kit includes `docs/migration.md`. If macOS asks for iCloud Drive access, grant it only to the process you chose to run the publisher. The background process can need its own permission.

A real edit, a file added to the managed folder or a missing receipt still blocks updates. Preserve those files before recovery. Avoid editing or syncing the same folder from another device during a refresh.

## Refresh after Hindsight finishes

Suppose a new trial arrives while aclarai is updating a comparison. The current pass can finish or retry if its evidence changed. The next check picks up the new trial without starting a second publisher. Chat replies and Hindsight's delivery worker can continue while aclarai works.

Use this option when the bank can send signed webhooks and the same machine can run the approved client. The command checks the full authorized scope at startup, on a burst of successful completions and every 24 hours while running. The daily check can catch missed notifications, corrections and deletions. Traffic does not postpone its deadline. If a scan or retry is in progress, it waits for that work. There is no regular bank polling between these checks. The client only retries unfinished work.

**Check who can receive the notification.** A bank webhook includes metadata from the entire bank. The listener and any relay see the raw notification before reader tags or screening apply. Depending on the event, that can include document IDs, tags or failure details. Use this mode only where everyone handling delivery is authorized to receive that metadata. Otherwise use a [manual check or polling](#check-once-or-poll).

### Set up delivery

1. Complete the [preview and approval](#approve-the-folder-and-refresh-it). Stop any existing `sync --follow` process for this workspace. Keep one publisher per destination.
2. Agree on a dedicated random signing secret with the bank administrator. Use 32–1024 printable ASCII characters without spaces. Keep one line in an owner-only file (0600) outside the vault, scratch and state. Use its absolute physical path for `HOOK_KEY`. Keep the reader token separate.
3. Start the command below. Choose an available loopback port. Add `--screened` for an approved [screened handoff](#screened-incremental-handoff). Keep this terminal open.
4. Have the administrator register an enabled, bank-specific **POST** webhook to `http://127.0.0.1:8765/hindsight` using the same port and signing secret. Select `consolidation.completed`. Confirm the Hindsight worker can reach that loopback address. The client never registers a webhook.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --run \
  --webhook-port 8765 --webhook-secret-file "$HOOK_KEY"
```

Use an uncompressed body with a single `Content-Length` up to 64 KiB. Hindsight API slim 1.3.1 signs each delivery with `X-Hindsight-Signature-V2`. Keep the sender and receiver clocks within five minutes. Older unsigned deliveries cannot trigger a refresh. The server blocks private webhook destinations by default. A service owner can review `HINDSIGHT_API_WEBHOOK_ALLOWED_HOSTS` for the intended host. This setting affects other webhooks too. Restrict who can register destinations. A separate container or machine has its own loopback address. Use a reviewed private relay with authenticated transport that preserves the raw body and signature, or keep using manual checks. Keep the listener off public interfaces.

**Which events should I use?** Consolidation gives observations time to settle. If an ordinary bank only produces direct facts, select `retain.completed` in Hindsight and add `--on-retain` to the command. This switches the trigger. For ordinary readers with native Pages enabled, also subscribe to `mental_model.refreshed` to pick up later Page changes. A failed operation or a different bank cannot start a scan. Event bodies never supply text for a page. The reader checks the approved bank, tags, eligibility and citations again.

### Check that it works

First look for `trigger` set to `startup`. After a completion, inspect `phase` and `events`. A burst usually produces an `event` pass. The trigger may also be `startup`, `daily`, `retry` or `catching_up`. The `events` count covers distinct pending notifications at the start of that pass. It can repeat until the batch finishes. Avoid adding counts across passes.

Use `processed` to check how many source groups the pass handled. Even with zero processed groups, aclarai can reread all authorized evidence. Check `kinds` and `changed` to see what was published. An HTTP 204 confirms that a delivery was accepted or ignored. Publication happens separately.

| What happens | What aclarai does |
| --- | --- |
| The same event is delivered twice | Records its ID digest in private state once. While those receipts are intact, a retry cannot queue another refresh, even after restart. |
| Several changes arrive together | Collects them for up to one second before scanning. New arrivals during a scan share a follow-up check. |
| The source is unchanged | Rechecks current evidence, links and destination receipts. Reuses verified source groups and the last matching combined view when cached. Leaves intact files in place. |
| A scan fails or the process stops | Leaves unfinished events pending. Transient failures retry with increasing delays. A restart checks the bank even if publication finished before the receipt was marked complete. |
| Hindsight misses a deletion | The next successful scan can withdraw unsupported pages. Without another event this may take until the daily check. Use `--run` once for an urgent check. |

A running listener keeps one small receipt per distinct accepted event in `updates/events/receipts.sqlite3`. It stores no webhook bodies. Keep the database and private state together. A `partial` screened result completes that batch with only eligible groups and leaves the listener running. Check the reported exclusions. A `held` or `paused` result stops the listener. Ctrl-C also closes it. Restart it after changing the secret. Disable the webhook when you stop using it. [Revocation](#check-status-or-turn-off-updates) is a separate action.

## Check once or poll

Use `--run` alone whenever you need a fresh check. Without webhook delivery, `--run --follow` checks the source periodically in the foreground. Ctrl-C stops polling and keeps the approval. No service or schedule is installed.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --run --follow --interval 86400
```

Every pass checks the full authorized scope. The client reuses verified source groups, generates new or revised ones and recomputes the combined view when the selection changes. It can cache one combined view up to 64 MiB in private state. Larger views are assembled on every check. A complete withdrawal removes unsupported content from the managed view. The original delivery, historical drafts and private backups survive. A failed check can suspend the managed view until the next verified scan. Nothing updates while the command is stopped.

### How turns and restarts work

One worker takes a turn per ready document. Unfinished documents return behind those waiting. If a signed event arrives during a turn, the worker finishes that turn, checks the latest inventory and admits new documents before returning to the one it just served. Without an event, changes are discovered at the next scan. Catch-up starts the next pass immediately. A continuous arrival rate above processing capacity can still leave a growing backlog. Watch `pending` and `batching.unfinished` over successive passes.

For example, fix the turn size at 24. A has 100 facts and B arrives with 60 during A’s second turn. The worker processes A24, A24, B24, A24, B24, A24, B12 and A4. B is complete after its third turn. Drafts and the combined view still require the usual final source and receipt checks.

The local default starts at 24 facts. After five full turns, steady performance can raise the recommendation. Failures, slow runs or a drop in throughput can lower it. `--facts-per-batch 12` sets a fixed target of 12 and `--facts-per-batch auto` selects the learned value. Allowed local targets are 1–128. A byte limit can shorten a turn. Screened drafts allow up to 64 KiB of serialized tags on each fact and 128 KiB of input per turn. Ordinary sync can still process a single native record with larger metadata.

For a persistent override, place an owner-only `batch-policy.json` (0600) in the profile’s private state directory after initialization. Each entry can be an integer or `"auto"`.

```json
{"models":{"local":24,"gpt-6.1-terra":12}}
```

The command option takes precedence for local rendering. The optional [paid plan](SPENDING.md) has separate limits. Status reports `batching.facts_per_batch`, `recommended`, `automatic`, `samples`, `unfinished` and `facts_checkpointed`. `processed` counts completed groups. A pass can advance several turns and finish zero groups.

The private `batches.json` checkpoint stores fact classifications, evidence digests and the order of waiting documents, including documents that have yet to start. Before rendering, the client checks that the parts cover the ordered source exactly. It combines the classifications across turns so even a one-fact tail can add context, qualify an earlier finding or contribute to a shared concept. Reviewed text stays attached to its approved range of citations. Treat it as sensitive. It is replaced atomically, capped at 64 MiB and cleared of finished or superseded sections. A changed revision starts over. A failed screen withholds the entire group. The current inventory, original receipts and historical policy still decide eligibility. The separate `batch-statistics.json` stores bounded running averages and variance without retaining source text or individual timings.

`--batch` defaults to 32 turns per pass. Ordinary readers accept 1–512 and screened readers accept 1–32. `--seconds` limits the time for starting new turns to 1–360 seconds. Inventory checks, the final group, consolidation and publication can extend the total time. Catch-up continues across batches. Use `--cycles 1` to stop after one pass and repeat the command to continue. Foreground polling waits 60 seconds by default between completed checks.

### What reaches the vault

A completed group can wait for the rest of the library. During catch-up, an approved worker suspends the managed view so readers cannot follow withdrawn evidence or broken links. In the example above, B finishes on turn seven and waits for A. Both appear together after the final verification. A sustained backlog can keep the view suspended even as individual groups finish.

Check the run report or `sync --status`. The last recorded `staged` count includes groups ready for publication. While `suspended` is true, `published` is zero and `awaiting_publication` counts the staged groups. `last_refresh` gives the time in Unix seconds of the latest successful verified refresh, including an unchanged view. Missing progress data can appear as `null`. Offline status reads local receipts and diagnostics without checking the bank.

Screened private drafts have a combined limit of 1 MiB per group, including headers and citations. `output_too_large` counts groups held for size. Compare `largest_rejected_bytes` with `output_limit_bytes`. A rejection before rendering reports a lower bound from the mandatory citations. A later rejection reports the complete rendered size. Changing the explicit local sizing policy or upgrading the renderer or limit lets the worker recheck these groups and affected dependants. Automatic fluctuations do not trigger repeated retries. Changing the turn size alone usually leaves the same final size. Keep all receipts and holds intact. A larger output still needs a renderer or limit change.

### Which commands use fact turns

| Workflow | Unit of work in 0.6.3 |
| --- | --- |
| Hindsight `sync`, including screened updates and reviewed campaigns | New local analysis uses fact turns. The client replays approved responses within their original request boundaries. |
| `incremental --mode drafts` | New private analysis uses fact turns. Tracking alone does no synthesis. |
| Hindsight and Neo4j scratch `backfill`, `resume` and `follow` | `--batch` counts whole groups. Verification may render a whole group again. |
| One-time delivery planning and delivery | Publication checks use whole groups. |
| Optional chat writing | Each draft has separate limits of 24 spans and 12,000 serialized bytes. |

The local turn size bounds new fact analysis. Reading a complete inventory, checking an existing receipt, rebuilding an older verified draft for the combined view, combining the analyses and validating the final library can still require a whole source or collection.

## Use earlier reviewed interpretations

Local synthesis needs no API key or paid model. Ordinary readers can reuse interpretations from a completed, validated [API campaign](SPENDING.md) in the same workspace. Set `MANIFEST` to the private JSON **output of the original bound estimate**. Keep the original ledger, witnesses and private drafts in place. Use the same option for preview and approval.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --reviewed-campaign "$MANIFEST"
```

Read the new preview and set `APPROVAL` from its result before continuing.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --reviewed-campaign "$MANIFEST" --approve "$APPROVAL"
```

Use the usual `--run` command afterwards. The approval remembers the original manifest. Only exact matches for the source, revision, prompt and settings qualify. The result reports `assisted_groups`. The client checks the first request identity, which includes the complete source revision, before replaying a reviewed group. It still verifies every matching request and private draft before publication. New or corrected groups use the usual local turns. Sync never submits a new model request. A policy file alone, a simulated campaign and the historical screened manifest cannot supply these readings.

## Check status or turn off updates

Status becomes available after approval. A private preview alone has no approval record. Use the original profile and vault. For a screened profile add `--screened` to every sync command, including status and revocation.

```sh
aclarai --profile "$PROFILE" sync --vault "$VAULT" --status
```

Status checks local receipts and reports `current: false` because it never reads the bank. `enabled` records permission to refresh and `suspended` describes the managed view. Neither indicates whether a process is running. Only an online check can establish freshness.

After the first listener start, `events_received` counts distinct accepted events and `events_pending` counts those still waiting for a finished scan. A retry with the same event ID leaves the first count unchanged. Status does not clear pending work. If the workspace is busy, try status again after the current pass.

| Result | What to do |
| --- | --- |
| `current` | The last check succeeded. `processed` counts groups handled in this pass, including earlier drafts rendered for updates. `unchanged` means no folder swap. |
| `catching_up` | More groups remain. The view can show a suspension notice until a complete set is ready. |
| `partial` | Screened checks have held, missing, blocked or deferred groups. Only eligible staged groups are listed. Exit code 2 can accompany an active approval. Check `enabled` and `changed`. |
| `retry` | Check source availability, permissions, the profile and private checkpoint. A busy workspace has another writer. |
| `held` | Check the vault identity, folder, files and receipts. Preserve edits before attempting recovery. |
| `paused` | The command stopped or a `STOP` file is present. Clear an ordinary workspace stop with `resume` only after authorizing a fresh read. |

A failed source check during an approved run attempts to replace an intact managed view with a suspension notice. An edit, changed vault, missing receipt, interrupted command or stop request can leave the previous files visible. Treat them as stale. A local copy cannot guarantee erasure from other devices. Keep a verified private backup and monitor disk space. Previous generated sets and checkpoints accumulate.

To disable future refreshes and withdraw the generated references, stop the listener or poller and run the following offline.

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

Check the JSON report even when the command exits successfully. A private `incremental` check can return exit code 0 with a `held` phase. Review the `held` and `missing` counts before publishing. A command ending with `retry` returns exit code 2. For `sync`, ending with `held` or `partial` also returns exit code 2. An intermediate report from a running listener has no exit code.

Read `Drafts.md` in private state. It lists immutable bundles of one to four cited pages. The renderer accepts up to 128 KiB of input per turn and 1 MiB of combined output per completed group. The checkpoint records each receipt before the final rename. A failed check suspends the private links. Missing, disputed or superseded evidence loses its links. Never recreate the checkpoint to clear a hold.

To publish cleared revisions, start with a screened preview. This also stages any eligible new drafts.

```sh
aclarai --profile "$PROFILE" sync --screened --vault "$VAULT"
```

Inspect the private preview and set `APPROVAL` as above. Frozen groups stay out of the standalone updates. A frozen fact can still support a new comparison and appear in its citations. A retraction takes priority across the frozen source. For each cited omission claim, the combined view includes a verified audit only when it counts the same named population in that source. A ballot count cannot correct a claim about missing beacons. The worker rechecks each extra citation before publication. Verify that this is appropriate for the destination.

```sh
aclarai --profile "$PROFILE" sync --screened --vault "$VAULT" --approve "$APPROVAL"
aclarai --profile "$PROFILE" sync --screened --vault "$VAULT" --run
```

For [live updates](#refresh-after-hindsight-finishes), add `--webhook-port 8765 --webhook-secret-file "$HOOK_KEY"` to this screened `--run` command and subscribe to `consolidation.completed`. Confirm authorization for bank-wide notification metadata before enabling delivery. Only `sync` refreshes this vault folder. A separate `incremental` pass affects the private checkpoint and draft list. For a durable pause, create `STOP` inside the handoff state directory. Remove it when ready for another authorized check. Keep both hidden locators beside the profile, normally `.profile.json.incremental` and `.profile.json.updates`. Back up the whole private workspace together.

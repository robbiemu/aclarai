# aclarai 0.6.3 beta

Read summaries across exported AI conversations and follow each point to a speaker and turn. Concept pages collect examples and limits. Subject pages explain what connects the concepts. Local writing requires no model, Claimify, reader or API key. It works best with explicit statements in English. Review conclusions against their sources.

## Preview recovery by source

The screened reader verifies bounded Hermes imports across the session and Codex inputs by turn. Existing enrollments retain individual document syntheses. Administrators can define named grouping rules for verified sources. Run `aclarai --profile "$PROFILE" incremental --recovery-preview` before restarting sync to count new groups, review duplicates and estimate potential source costs. This rehearsal sends no model requests and leaves tracked work unchanged.

Joined turns share retractions and population-specific audits across their verified parts. Previously staged views refresh from the original evidence. Historical matches remain protected if a duplicate disappears or a different part changes. The preview estimates requests per physical document. Its maximum covers only the priced requests in that scenario.

## Resume long Hindsight documents

A source can now span several synthesis turns. The client saves unfinished work privately, shares turns between eligible documents and verifies the complete group before publishing. Existing verified work, frozen deliveries and historical review decisions survive the upgrade. Stop all screened listeners and workers before upgrading the screening server. Take a cold backup of the profiles, private workspaces, checkpoints, receipts and managed files. Upgrade the administrator extension and every matching client and reader to 0.6.3. Restart processing only after both sides are upgraded. An older client can permanently hold a large document admitted by the new server. Upgrading the client later preserves that hold.

The client combines classifications across turns before rendering source and concept pages. The first sync refreshes the combined view so joint readings and overviews cite source retractions and match counting audits to the population in each cited claim. A ballot audit leaves a beacon-only synthesis unchanged. Verified source receipts remain usable. Sync reports staged and published counts and the time of the last verified refresh. The managed view can remain suspended during catch-up. Screened drafts that exceed the combined 1 MiB limit report a size hold.

The default local batch size adapts from bounded statistics. Use `--facts-per-batch` to override it. Existing paid approvals retain their exact requests and ceilings. See `components/SYNC.md`, `components/SPENDING.md` and `docs/migration.md` in the kit.

## Resume updates on macOS

An intact folder could appear edited after iCloud Drive marked its files as tracked. The client can now refresh managed chat and Hindsight folders in that case. It still checks the original file identities, modification times, permissions and exact bytes. Keep the same workspace, receipts and vault. Stop the old listener before switching environments.

## Refresh linked pages after Hindsight finishes

Preview a verified collection and approve ongoing updates to a separate `Aclarai Updates/` folder in Obsidian. The foreground listener checks for changes when Hindsight sends a signed completion event. It combines bursts, remembers deliveries across restarts and checks daily for missed changes. A correction can update a summary and the concepts, topics and subjects that draw on it. It can reuse matching reviewed readings and makes no new paid calls. A dedicated screened endpoint also supports eligible changes after an approved historical campaign. See `components/SYNC.md` in the kit. Existing imports and one-time deliveries keep their own files.

## Try the sample

Use standard CPython 3.11–3.14 on macOS or Linux. Verify the approved SHA-256 and provenance of `aclarai-0.6.3-offline.zip` before extracting it outside your vault. From the extracted kit, run the following.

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

Open `Vault/aclarai/Index.md`. Two chats about a school rain garden produce eleven pages. Read the **Rain garden** summary for the site decision, then follow **Drainage** to see the test that still needs a result. Use a separate workspace for personal exports. Protect the vault and private snapshots.

## Upgrading

- Existing 0.5.0 sync approvals stay valid at the same paths. Stop the old polling command before enabling event delivery. The client installs no job and registers no webhook.
- Hindsight remains optional. Use `requirements/hindsight.txt` for an existing Hindsight profile. Keep the original profile, paths and private state. Skip `init`. For an ordinary reader run `aclarai doctor --offline` before reconnecting. For a screened handoff run `aclarai --profile "$PROFILE" incremental --status` and follow `components/SYNC.md`. For new delivery from an existing bank use `aclarai init --backend hindsight --no-incorporation` in a fresh workspace.
- Select `neo4j.txt` for an initialized graph partition, `extraction.txt` for the optional Claimify API or `full.txt` for all client capabilities. The server extension remains a separate administrator installation.
- From 0.4.0 chat workspaces run `aclarai review` and inspect the new preview before publishing again. The previous preview stays private.
- After a settled reader pass, check `library` in `aclarai status`. Open `Aclarai Generated/` under scratch for workspaces created with 0.4.1 or later. If the path starts with `previews/`, open it under private state. This preserves older links to individual scratch files.
- The 0.6.3 client uses aclarai-obsidian 0.5.1. The Hindsight reader and administrator extension move to 0.6.3. Reasoning and Editor move to 0.4.3. Contracts, import, Neo4j and Claimify stay at 0.4.0. All use contract API 1. Keep a verified cold backup, reconcile any API ledger and retain the previous environment for rollback.

The verified kit includes `docs/chat-exports.md`, `docs/migration.md` and a reader guide in `components/README.md`. The manifest records the matching [host source](https://github.com/robbiemu/aclarai) commit. The release asset set includes the source distribution, wheel, offline kit, compatibility manifest and `SHA256SUMS`.

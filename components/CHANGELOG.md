# aclarai changelog

## 0.6.3 · Source grouping and recovery preview

- Verify historical Hermes parts across turns in a session. Preserve Codex turn checks, individual document citations and frozen campaign decisions.
- Support named source rules in the screened Hindsight policy. Document synthesis remains the default. Multipart turns can be joined explicitly.
- Run `incremental --recovery-preview` to compare two live screened reads with the private checkpoint and estimate new source costs without publishing or sending model requests.

## 0.6.2 · Resume long Hindsight documents

- Screen whole sources with the 0.6.2 reader and server extension. Process eligible facts in turns and save unfinished analysis privately. Combine the verified facts across turns so a split preserves concepts, corrections, citations and links. Reuse existing verified drafts and receipts.
- Learn a local turn size from bounded running statistics. Override it with `--facts-per-batch` or a private per-model policy. Keep one worker and let later arrivals join between turns.
- Report staged and published groups separately, including the last refresh time. Identify drafts above the 1 MiB limit and recheck them after an explicit sizing change.
- Count every optional model request in the estimate. Freeze the approved split and preserve pre-upgrade campaigns, including their exclusions. Sync makes no paid calls.

## 0.6.1 · Resume refreshes after macOS tracking

- Upgrade to aclarai-obsidian 0.5.1. An intact managed folder can now refresh when macOS marks its files as tracked and changes their status times.
- Preserve the original approvals and receipts. Edits, file replacements and unexpected files still block publication.

## 0.6.0 · Refresh approved pages after Hindsight finishes

- Listen for signed completion events with `sync --run --webhook-port PORT --webhook-secret-file FILE`. Check the authorized scope at startup, after bursts of changes and once a day while running.
- Remember event receipts across restarts. Let one publisher handle a batch, preserve later arrivals and reuse the last verified combined view when the inputs match.
- Keep the existing ordinary and screened approvals, citation checks, historical deliveries and spending limits. Chat exports remain the default. The optional Hindsight reader and separate administrator package move to 0.6.0. The administrator package only updates its reader pin.

## 0.5.0 · Maintain a Hindsight collection in Obsidian

- Preview and approve a separate `Aclarai Updates/` folder. Run one check or follow changes in the foreground. Reuse verified source groups and rebuild the linked summaries, subjects, topics and concepts.
- Keep earlier deliveries intact. Reuse exact, validated model readings from a bound campaign when selected. Generate new or revised groups locally.
- Add screened change tracking, private drafts and a separately approved view for historical campaigns. Preserve the earlier handoff's evidence keys and receipts.
- Keep chat exports as the default. The host, Obsidian, Hindsight reader and administrator extension use 0.5.0. Reasoning and editor stay at 0.4.1. Contracts, import, Neo4j and Claimify stay at 0.4.0. All use contract API 1.

## 0.4.1 · Restored higher-tier documentation

- Import and review now include summary, concept and subject pages with citations to turns. Rebuild an intact 0.4.0 preview with `review` before publishing.
- Add `aclarai.synthesis.prepare_draft` and `publish --draft` for an optional reviewed writing pass.
- Connect reader summaries through shared concept and subject pages. Preserve existing scratch references, original delivery receipts and one-time approval.

## 0.4.0 · Chat exports to a maintained vault

- Initialize a local chat workspace and import ChatGPT-style text exports, simple message JSON or attributed transcripts. Preview unsupported records and explicitly accept revisions.
- Publish linked transcripts, digests and shared topics to an owned Markdown folder. Refresh only intact output, preserve prior sets privately and resume interrupted publication.
- Move Hindsight to `aclarai[hindsight]`. New bank workspaces require `init --backend hindsight`. Keep prior profiles with the matching extra installed. Neo4j and Claimify remain optional.
- Coordinate ten distributions at 0.4.0 with API 1. Keep the reader's full-inventory reconciliation, citation checks, grouped edit review and one-time delivery. The separate incremental experiment is excluded.

## 0.3.0 · Reviewed delivery and metered synthesis

- Preview, deliver and withdraw a single generated folder without editing existing notes. A fresh Hindsight inventory, intact local pages and exact approval are required.
- Add a counts-only estimate and project key references. Bind approved prompts, reasoning settings, usage, provider receipts and validated drafts to a private campaign. Unknown attempts retain the full reservation.
- Use the updated model and pricing in the matching spending guide. Reconcile older ledgers before starting fresh. Prior approval digests cannot be reused.
- Pin aclarai-obsidian 0.3.0, reasoning and editor 0.2.1. Keep the other packages on 0.2.0 and contracts API 1. Recompute excerpts using the new processing revision on the next authorized reconciliation.

## 0.2.0 · Coordinated beta

- One client command installs the Hindsight reader, reasoning, editor and reviewed scratch publisher. Choose the Neo4j, extraction or full client extras as needed.
- Added guided initialization, read-only diagnostics and a compatibility manifest with exact package pins.
- Retained durable reconciliation, overlap-safe recovery, scoped evidence history, explicit review, rollback and spending controls. External model processing and server administration require separate authorization.
- Grouped cross-source observations by underlying evidence. Held attempts count against the requested batch size. Diagnostics verify the private state directory and workspace binding before connection.
- Existing service entry points use compatibility adapters. See the migration guide before moving a private workspace.

The package version is independent of the shared interface level, which remains at 1. Use the matching [coordinated release](https://github.com/robbiemu/aclarai/releases) and its exact dependency set in a fresh environment.

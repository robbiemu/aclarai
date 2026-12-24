# aclarai release history

## 0.6.3 · Source grouping and recovery preview

- Retain unidentified historical conflicts independently of later copy matches. Recover interrupted comparisons after a sibling correction, including after a hold caused solely by a known campaign match. Require a single verified private bundle.
- Keep campaign matches attached to equivalent copies and affected part revisions. Carry corrections across joined parts into dependent comparisons, retaining original citations and private receipts. Price hypothetical requests by physical document.
- Verify historical Hermes parts across turns in a session. Preserve Codex turn checks, individual document citations and frozen campaign decisions.
- Support named source rules in the screened Hindsight policy. Document synthesis remains the default. Multipart turns can be joined explicitly.
- Run `incremental --recovery-preview` to compare two live screened reads with the private checkpoint and estimate new source costs without publishing or sending model requests.

## 0.6.2 · Resume long Hindsight documents

- Carry retractions into joint readings, topics, concepts and subjects. Match counting audits to the same named population and source as each cited omission claim. Refresh the combined view on upgrade while keeping verified sources and approvals.
- Check reviewed campaign membership before local analysis and prevent overlapping estimates from replacing the approved split.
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

- Read linked Tier 2 summaries and Tier 3 concepts and subjects in the default chat vault. The [two-chat walkthrough](README.md#try-two-conversations) shows the difference between a decision and a proposed test.
- Combine related reader groups while preserving original citations and reviewed delivery. [Upgrade existing collections](docs/migration.md) without moving old references.
- Add an optional, explicitly supplied writer with a separate preview. The default still works offline without Claimify or a reader.
- Coordinate the host, reasoning, Obsidian and editor at 0.4.1. Keep the other six distributions at 0.4.0 and contract API 1.

## 0.4.0 · Distribution candidate

- Restore the full export-to-vault journey as the default installation. Try `aclarai example` and review the [supported formats](docs/chat-exports.md).
- Select Hindsight, Neo4j and model-assisted extraction explicitly. [Upgrade existing readers](docs/migration.md) with their original profiles and the matching extra.
- Align the host and components at 0.4.0, separate from earlier 0.3.0 source variants. The offline kit includes five installation profiles and two compatibility aliases.

See the [coordinated client changelog](components/CHANGELOG.md) and the [release assets](https://github.com/robbiemu/aclarai/releases) for compatibility manifests and checksums.

# How aclarai builds a vault

The installed `aclarai` command coordinates one source per workspace. A new workspace holds local exports. A reader workspace selects an existing Hindsight bank or Neo4j partition. The [package manifest](../components/src/aclarai/compatibility.json) records the exact versions and required functions for each capability. All packages in the 0.6.2 set share contract API 1.

## Local conversations

1. The host reads only the selected files and calls `parse_chats`. The importer validates the selected branch or attributed transcript. It converts each conversation to an ordered `Document` with a `Passage` for each speaker turn. A digest of the format and source identity keeps filenames stable. The title and visible turns determine the revision.
2. `summarize_chats` selects bounded passages with exact turn offsets, then counts recurring words and phrases across distinct conversations. Each `ChatDigest` binds its excerpts to one document. The result is an extractive reading aid. It neither calls a model nor writes claims into a graph.
3. `synthesize_chats` reads the original turns. It groups explicit terms and attributed statements, writes Tier 2 summaries of related findings and builds Tier 3 concept and subject pages. Each derived page has a stable identifier for its grouping and citations pinned to a revision and offsets. A developer may explicitly request a separate [model-assisted preview](chat-exports.md#optional-model-assisted-writing). No generated paragraph becomes new evidence.
4. `render_chats` produces the linked Markdown collection. Links address generated files and turn headings. The host stores complete snapshots, a current revision pointer and a preview. Imports are explicit. Omission never authorizes removal.
5. Before `publish`, the host checks the preview against a fresh rendering. The publisher verifies the target against a private receipt, prepares the full set, and uses an exclusive directory move or atomic exchange. An interrupted run compares identities before proceeding. An edited or unowned folder blocks replacement. The old set stays in private state.

## Optional readers

The host uses a scoped `Knowledge` interface for inventory, candidate search, exact citation resolution and relationship questions. It checks capabilities before use. A complete empty answer differs from denied, stale, incomplete, unsupported or failed reads. There is no automatic provider discovery or cross-provider synchronization.

An explicit reader workspace reconciles full inventories and rechecks evidence before advancing its checkpoint. Reasoning groups related source material and ties derived pages to citations. The editor can propose grouped local paragraph changes. An exact review digest and renewed checks are required to apply them. Notes stay local. A separate, optional Hindsight campaign can transmit eligible fact text only after operator approval.

Each source keeps its own summary and exact checkpoint. After a full pass, `consolidate_references` builds shared concept and subject pages from the verified source groups. A derived observation can join sources without adding another independent finding. Native Pages retain their own identities. Workspaces with private checkpoints, including those created with 0.4.1, publish the combined collection into scratch. Workspaces with individual references in scratch keep their original links and a separate preview under private state.

Hindsight supports native Page verification, local evidence history and one-time delivery from generated-only scratch. Neo4j retains partitioned reads, independent writes for authorized applications and legacy graph helpers. Both readers can maintain scratch output through `follow`.

### From a Hindsight change to an updated page

For continuous Hindsight updates and incremental drafts, `analyze_batch` classifies facts in bounded turns. A private checkpoint binds each result to its ordered evidence. `finish_batches` checks complete coverage and applies the same source-wide ranking, corrections and page rendering as a single pass. Cross-source consolidation sees the same source and concept pages regardless of turn size. Reviewed responses retain their approved boundaries and never become evidence.

The [sync command](../components/SYNC.md) has its own approval, checkpoint and output folder. It shares the bounded scan loop, evidence grouping and link checks with the ordinary reader. A private cache stores unresolved groups keyed by source content and any exact reviewed reading. The host rechecks citations and reuses intact groups. It also caches the most recent combined pages for an exact match on the processing version, scope, evidence and unresolved groups. The publisher checks the prior set and stages a complete replacement outside the vault. It rechecks the source before swapping the owned directory. A changed selection requires a fresh comparison across the full set. The original summaries for unchanged groups remain reusable.

With [event delivery](../components/SYNC.md#refresh-after-hindsight-finishes), the Hindsight reader verifies the timestamped signature, event type and bank. A loopback receiver commits a digest of the signed event ID before replying. A separate lock allows one event worker per workspace. Its delivery thread can still record notifications while the foreground thread verifies evidence. One scan covers a snapshot of pending receipts. Only a verified `current` or published `partial` result retires that snapshot. Later arrivals remain pending for a follow-up. Repeated deliveries cannot reset a completed receipt.

Startup and a daily check recover changes even when a webhook never arrives. A crash between the vault swap and receipt completion may cause another read. The group and combined caches allow reuse, and a matching publication receipt prevents an unnecessary swap. The event queue and the vault have separate transactions. No payload supplies evidence, widens a permission or authorizes a paid request.

The optional [screened path](../components/SYNC.md#screened-incremental-handoff) uses a separate historical campaign profile. It evaluates receipt history and eligibility before requesting fact text. Matching historical work stays frozen. A new staged group can cite an eligible historical fact as support. A missing or disputed group stays out of the view. Private draft receipts and the original campaign survive later changes.

## Who owns each step

| Repository | Responsibility |
| --- | --- |
| [aclarai](../components) | CLI, installation checks, workspace binding, imports, local checkpoints, reader reconciliation, approval, delivery and release coordination |
| [aclarai-contracts](https://github.com/robbiemu/aclarai-contracts) | Scope, source revisions, passages, excerpts, evidence, decisions, queries and capability interfaces |
| [aclarai-import](https://github.com/robbiemu/aclarai-import) | Chat validation, raw source attribution, selected branches and legacy import plugins |
| [aclarai-reasoning](https://github.com/robbiemu/aclarai-reasoning) | Chat digests, Tier 2 summaries, Tier 3 concepts and subjects, evidence comparison and optional writing |
| [aclarai-obsidian](https://github.com/robbiemu/aclarai-obsidian) | Markdown rendering, folder receipts, safe publication, edit journals and rollback |
| [aclarai-editor](https://github.com/robbiemu/aclarai-editor) | In-memory transformations and proposals for local review in reader workspaces |
| [aclarai-hindsight](https://github.com/robbiemu/aclarai-hindsight) | Optional scoped reader and evidence continuity. A separate administrator package supplies screened projections and reviewed relationships. |
| [aclarai-neo4j](https://github.com/robbiemu/aclarai-neo4j) | Optional graph reader, independent writer, provenance and graph tools |
| [aclarai_claimify](https://github.com/robbiemu/aclarai_claimify) | Optional raw claim extraction with an injected completion model and separate expert tooling |

## How this relates to the original project

The earlier service workflow converted transcripts into first-level notes, extracted claims, stored graph and vector data, and generated higher-level pages. [Issue 182](https://github.com/robbiemu/aclarai/issues/182) separated shared evidence contracts, optional readers and publication. After the split the packaged reader could publish derived pages, but the raw importer alone left an export user without a complete vault workflow.

The current client connects the parser, reasoning library and publisher directly. Higher-tier documents can use attributed chat turns or verified reader facts without a mandatory extraction stage. It reuses the selected-branch parser, contracts, private preview checks and directory publication primitives. It does not run the old service pipeline, infer the truth of claims or reproduce every legacy note type. The root Python project, `shared/` and `services/` remain a separate development environment for existing deployments. See the [historical audit](architecture-audit.md) for that boundary and the [build guide](../release/README.md) for isolated tests.

# Aclarai roadmap

**The first priority for 0.7 is to let an existing Hindsight user import web chat histories in the same setup.** Keep Hindsight running. Let the user preview, import, review and publish chats locally without reinstalling, switching backends or rebuilding the bank. A shared collection can come later.

## Decisions and effort

Only the first row is committed. Estimates are active days for one maintainer, including fixtures, review and documentation. They exclude waiting for sample exports or approvals. Revisit the ranges after the first migration rehearsal and fixture review.

| Status | Outcome | Dependency and main uncertainty | Days |
| --- | --- | --- | ---: |
| 0.7 first priority | Import chats alongside Hindsight | Reuse profile selection and publication. Older folder layouts and screened profiles need migration tests. | 5–10 |
| Separate follow-up | Easier file selection, format guidance and recovery from held imports | Observe people trying the 0.7 workflow. Scope depends on where they get stuck. | 2–5 |
| Proposed before 1.0 | Add a read-only Hindsight source to a chat-first collection | Reuse isolated profiles. Citation history, withdrawal and the breadth of shared navigation drive the range. | 12–25 |
| Investigation before 1.0 | Decide how to import selected assistant memories | Inspect authorized fixtures first. Estimate a reviewed local path separately from any native adapter. | 2–5 study, 4–9 local option |
| Candidate | Read a recap of the last chat import | Test the current index first. A history of every attempt would cost more. | 1–2 study, 2–4 private recap |
| Independent milestone before 1.0 | Audit the documentation tiers against revised Bloom | Use shipped examples. Allow time for reviewers to disagree on borderline judgments. | 3–6 |
| Opt-in experiment | Compare one subject paper with and without research tools | Agree on evidence limits and a reproducible proof environment. Use recorded sources. Exclude production integrations. | 6–12 |

## 0.7 · Import chats in a Hindsight setup

### Where the boundary is today

The baseline is the 0.6.3 client at `3ce6b36` and its [pinned components](release/revisions.json). The [current architecture](docs/architecture.md) distinguishes this client from the archived service stack.

* **Installation.** The [host dependencies](components/pyproject.toml) already include the importer, reasoning and Markdown publisher. The [offline bundle](release/bundle.py) adds the Hindsight reader to the default set. [Release smoke tests](release/smoke.py) exercise chats and a separately selected reader with one installation. Today an operator can initialize a fresh chat directory and explicitly select its profile with `--profile`.
* **Workspace.** [Initialization](components/src/aclarai/onboarding.py) defaults to chats and refuses an existing profile directory. [Profile loading](components/src/aclarai/profile.py) selects one of `chats`, `hindsight` or `neo4j`. [CLI dispatch](components/src/aclarai/cli.py) returns `use_a_separate_chat_workspace` for `preview FILE`, `import` and `publish` on a reader. Bare `preview`, `status` and `review` already have reader meanings. A [screened handoff](components/src/aclarai/handoff.py) has its own schema and frozen campaign.
* **Storage.** [Scratch binding](components/src/aclarai/workflow.py) ties a directory to a scope and state path. The [chat workflow](components/src/aclarai/chats.py) refuses reader `progress.json`. The [parser](https://github.com/robbiemu/aclarai-import/blob/5db3c6ccc46f7b76741452af68f7bcec670cab23/src/aclarai_import/chats.py) requires an untagged chat scope. Removing the CLI guard alone would still fail.

Keep the [supported formats](docs/chat-exports.md) in scope. These include selected visible text branches from ChatGPT-style mappings, simple `messages` JSON with user and assistant turns, and speaker-labelled `.txt` or `.md` transcripts, including timestamped `ENTRY` lines. Other services can use these portable forms after conversion. Native support for each provider's archive would require its own fixtures.

### Smallest safe change

Add an explicit chat route to the host. The user stays in the same directory with the same launcher and original `--profile`. The proposed commands below illustrate the sequence. They would reuse the existing chat workflow under a private companion profile.

```text
aclarai chats enable
aclarai chats preview conversations.json workshop.md
aclarai chats import conversations.json workshop.md
aclarai chats review
aclarai chats publish --vault Vault --dry-run
aclarai chats publish --vault Vault
```

1. Resolve the companion by the selected profile's physical path. On explicit enablement, create a fresh private directory outside reader state and scratch, with its own state, scratch, lock, previews and publication receipts. Reuse the chat initializer and command handler, including `status`. Reject ambiguous or overlapping paths. Keep existing standalone chat profiles usable at their original paths.
2. Route chat work before opening a reader. Keep reader state, scratch, credentials and campaign files outside the selectable inputs. Leave unqualified commands, ordinary reader approvals, screened locators, history and spending controls untouched. No chat text goes to Hindsight or a model.
3. Keep [chat publication](https://github.com/robbiemu/aclarai-obsidian/blob/e4517010b6833adf8794205e1fbfbfde09fea8f9/src/aclarai_obsidian/chat_publication.py) in `aclarai/` and [maintained Hindsight pages](components/SYNC.md) in `Aclarai Updates/`. New [fixed deliveries](components/README.md#delivery-to-an-existing-vault) can use `Hindsight/Generated`. An older `aclarai/Generated` already occupies part of the chat target. Hold publication, explain the collision and offer another vault. Never move that delivery or adopt its parent. Import and private review still work.

### Release checks

* Start with separate populated 0.6.3 fixtures for local edit review, approved sync and a screened campaign. Run the chat sequence offline with no reader credentials required. Compare reader checkpoints, approvals and receipts before and after. In a second test, interleave chat import and an approved refresh. Verify both still work after restart without reapproval or a second install.
* Exercise every supported format, including a portable export from another assistant. Verify speaker, selected branch, revision and turn links. Repeat identical inputs with no new pages. Require `--update` for revisions, retain omitted chats and report unsupported records before an explicit skip.
* Test dry run, edited or unowned folders, legacy overlap, interruption and retry. Personal notes and prior deliveries survive. Returning to the original reader commands requires no data conversion. Retain the companion and its receipts for later use.
* Extend the [offline chat tests](components/tests/test_chat_workflow.py), [sync tests](components/tests/test_sync.py) and installed smoke matrix. Keep default chat-only and Neo4j behavior intact. Update the quick start and [migration guide](docs/migration.md).

**Separate usability follow-up.** Observe a first-time importer choosing a portable format, locating a rejected record and correcting it without losing valid chats. Use those results to prioritize file selection, examples and clearer diagnostics. None blocks coexistence.

## Before 1.0 · Add Hindsight to a chat-first collection

**User journey.** Publish chats, make personal notes linking to individual turns, then attach a restricted bank. Find both sources from one collection index. Continue importing chats and refreshing bank evidence independently. Keep the local Markdown links or the user's chosen primary graph. A chat-first vault needs no graph server.

Keep two choices separate. A **source** supplies records under its own permissions, identity rules and checkpoint. The **organizing graph** relates those records through concepts, subjects and links. Reading another bank grants no authority to write to it, replace the graph, synchronize graphs in either direction or merge records automatically.

1. Add a private, versioned collection manifest outside the bound profiles. Register the existing chat profile in place. Give each source a stable key, a profile reference and its own checkpoint. Record the choice of organizing graph separately. If needed, add the matching optional reader, preview its bank, tags, coverage and holds, then approve attachment independently of publication. Start with one ordinary read-only bank.
2. Verify each source separately. Chat synthesis expects one local scope and [reader evidence resolution](https://github.com/robbiemu/aclarai-reasoning/blob/b02ac9a7466b0db7bed64594edb600b485eb6502/src/aclarai_reasoning/evidence.py) rejects mixed scopes. Build a separately owned index over verified references. A common subject can link to both sources without combining their claims. Existing Hindsight delivery requires an Obsidian vault. For plain Markdown, start with a private index preview and keep chat publication available offline.
3. Within each source, reuse the [reference identity](https://github.com/robbiemu/aclarai-contracts/blob/ab1c707ee556f7b1d84ddfd8b98bef4af7a29806/src/aclarai_contracts/__init__.py) of scope, source ID and unit ID. Skip unchanged revisions. Advance the current revision only after validation and any required review. Pin citations to exact revisions and available spans. Preserve the chat key derived from format and export ID or fallback filename, plus speaker and turn. Preserve Hindsight bank, tags, document, native unit, observation ancestry and verified Page origin. Count backing facts once even when an observation cites them again.

**Acceptance.** Compare chat paths, bytes, citations and personal links before and after attachment. Resolve a turn and a bank fact from the index. Re-import both in different orders and after a restart with zero duplicates. Change one record and verify the affected links, old revision history and unaffected pages. Equal text in two sources stays separately attributed. Flag ambiguous identities for review, including renamed filename-based exports. On denial, incomplete reads, withdrawal or detach, suppress affected bank links and preserve chat use. Reattach without duplicating evidence or silently redirecting old citations. Verify zero graph writes.

## Before 1.0 · Investigate selected assistant memories

Saved preferences and remembered statements need their own source type. A remembered preference can be stale, inferred or edited. Inventing a speaker turn would lose that distinction.

The importer already validates conversations. Its [raw document and plugin APIs](https://github.com/robbiemu/aclarai-import/blob/5db3c6ccc46f7b76741452af68f7bcec670cab23/src/aclarai_import/__init__.py) also preserve attributed text spans or conversion metadata. The host's [raw extraction path](components/src/aclarai/raw.py) is scoped to Neo4j. None provides a saved-memory selection and review flow. No verified Gemini Saved Info export fixture was found in the reviewed repositories.

* Treat Google's chat export and Saved Info guidance separately. Obtain consented, redacted fixtures with known saved items and a chat-only control. Record export route, date, version, item boundaries, IDs, timestamps, edits and omissions. Compare what the user saved with what the file contains. Leave native Gemini support undecided until that comparison succeeds.
* If a usable export is unavailable, try a reviewed local file or paste. Preview individual items and select only those to retain. Show original text, provider, source locator or manual origin, available dates, identity and revision. Label unknowns and distinguish user attribution from provider metadata. Use the collection's source identity rules before shipping.
* **Exit test.** Produce a format support decision and fixture results. A prototype must allow cancellation without retention, exclude deselected items, keep memories separate from transcripts and Hindsight evidence, resolve a citation, reuse unchanged items and require review for conflicting edits or uncertain matches. Omission alone cannot delete an item.

## Candidate · What changed in the last import?

The [chat guide](docs/chat-exports.md#read-the-result) and [host implementation](components/src/aclarai/chats.py) answer three related questions already.

| Reader's question | Available today |
| --- | --- |
| What did one chat say? | Attributed transcript and a digest of up to four excerpts linked to turns. Shared topics connect recurring wording. |
| What does the collection say? | A linked index, Tier 2 summaries from original turns and Tier 3 concepts and subjects where evidence permits. |
| How much changed? | Preview and import show new, revised and unchanged counts plus unsupported positions. For a ready collection, review and status show revision, preview location and totals for conversations, turns, pages, topics, summaries, concepts and subjects. |

The 0.6.3 client exposes no setting or generated page narrating just the last batch. The [legacy UI](services/aclarai-ui/aclarai_ui/main.py) counts conversions. [Live Hindsight refresh](components/SYNC.md) maintains syntheses and reports staged and published groups. Neither answers which chat decisions or results changed.

First ask readers to find the new drainage measurement using the current report and index. If guidance suffices, improve the guide and stop. Otherwise try a private, on-demand comparison of the current chat snapshot with its `previous` snapshot. Link new and revised chats to their digests and cited changes. The [garden revision](components/tests/test_tiered_publication.py) suggests a short example.

> **1 revised conversation · Testing drainage**
>
> The assistant proposed a one-hour test. The user has now reported an 18 mm drop in that hour (turn 3).

A first import has no predecessor. Unchanged and held attempts create no new snapshot, so label the recap “last changed import” and show the current attempt's counts separately.

**Keep only if useful.** A reader should find the changed turn faster than with the index alone. Check first import, mixed revisions, omitted chats, skipped records and unchanged replay. Never infer an unchanged input count from the entire collection. Save a separate batch receipt only if exact historical attempt counts are needed.

## Independent theory milestone · Audit the shipped tiers

Use David R. Krathwohl's [*A Revision of Bloom’s Taxonomy: An Overview*](https://doi.org/10.1207/s15430421tip4104_2) (2002) to ask what a reader can do with each passage. Record the knowledge involved and allow several processes to cluster in one passage or overlap across tiers. A page heading alone proves little about learning.

| Starting hypothesis | Evidence to inspect and possible mismatch |
| --- | --- |
| Tier 1 supports **Remember** | Recover who said what from a transcript and turn link. Digest excerpts aid retrieval but can omit context. |
| Tier 2 supports **Understand** and some **Analyze** | The garden summary explains the site choice and distinguishes suggested testing from results. Comparing conditions across reports may already be analysis here. |
| Tier 3 supports **Analyze** | Concepts and subjects connect examples. In the retry fixtures, continuity during outages and throughput under normal conditions measure different things. A list of links alone shows little analysis. |
| **Evaluate** and **Create** are conditional in Tier 3 | Require an explicit criterion and an evidence-based judgment for Evaluate. Require a new, defensible synthesis traceable to its inputs for Create. A repeated summary under “Common threads” may support only understanding. |
| **Apply** may be uneven across tiers | A suggested procedure is a plan. Look for a cited execution, conditions and a separately reported result. Distinguish an attempted test with an unknown result from a failed test. |

The [tiered publication tests](components/tests/test_tiered_publication.py) give a paired check. The initial drainage advice proposes measuring for an hour. A revision reports an 18 mm drop in that hour. A roof-coating example distinguishes an unperformed test from an unsuccessful one. The writer already captures some of this distinction. Check whether it survives into concepts and subjects, including corrected [reader examples](components/tests/test_sync.py).

**Deliverable.** Review chat and reader outputs side by side. For each example record the passage, source citation, reader task, proposed categories, actual coverage, counterexample and reviewer disagreement. Include a sparse chat with no higher tiers. Report supported, partial and absent cases by tier. Recommend only changes justified by mismatches, including the option to leave the tiers intact.

## Opt-in pilot · Research for one subject paper

Compare two versions of a single **Rain garden** paper using the revised fixture. Freeze the same local evidence, question and writer for both. Start with the local explanation of the reported drop. Then test what independent research and a checked calculation add. Keep transcripts, digests, summaries, concepts and the original subject unchanged.

The [optional writer](components/src/aclarai/synthesis.py) currently prepares a set of higher-tier chat pages for review. The [older service](shared/aclarai_shared/subject_summary_agent/agent.py) can send concept names to a search tool. For this pilot, prepare a separate subject-only draft. Give a local writer only the approved, recorded excerpts and check results with citation IDs. Start with the [existing limits](docs/chat-exports.md#optional-model-assisted-writing) of 24 passages and 12,000 input bytes. The writer gets no search capability or credentials. Keep external evidence and proof artifacts distinct from vault evidence. Review the draft before any publication.

* **Independent research.** Start with recorded public material. Exa is one optional discovery tool. For any later live trial, preview and approve the exact public search terms and request limits first. Never send private notes, bank text, identifiers or automatically selected titles. Preview each source and accept or reject it. Record title, publisher, URL, publication and retrieval dates, relevant passage and how it supports, challenges or adds a finding. Check independence and applicability to the test conditions. An empty search leaves the question open.
* **Lean.** Roberto is interested in leading this check. Preserve the candidate wording “An 18 mm drop over 60 minutes averages 0.3 mm per minute” alongside the original reported measurement. Formalize the arithmetic as `(18 : ℚ) / 60 = 3 / 10`. State the units, elapsed time, exact-input assumption and definition of mean rate. Link the source file, toolchain, pinned dependencies, imports, assumptions, axiom report, reproduction command, check log and verdict. Require independent replay without placeholders or undisclosed assumptions. A verified proof establishes only the formal statement. It cannot validate the measurement, a constant rate or an infiltration model. A failed check is inconclusive unless a valid counterexample refutes the statement under the same assumptions.

**Decision after comparison.** Review the two papers claim by claim for traceable new findings, contrary evidence, unsupported conclusions, uncertainty and review time. Verify unchanged lower-tier files, rejected sources absent, and a reproducible link for every proof claim. Keep a tool only if it improves the paper without weakening provenance or privacy. The pilot requires separate authorization for any setup, live requests or external transfer.

## Fundable scope and open decisions

Maintainer time would buy the 0.7 command route, upgrade and rollback guidance, and a repeatable offline test matrix. Synthetic reader states and consented, redacted exports would cover multiple formats, revisions, collisions and citation continuity. A follow-on fixture set could settle the saved-memory question and support the tier audit. The core work requires no research service subscription.

Decide the chat command spelling and how to select an existing chat profile first. Then decide whether a shared index suffices for the first collection release, which memory fixtures can be redistributed, and whether readers need a recap of the last changed import or a history of every attempt.

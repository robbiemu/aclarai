# Working with exported conversations

Use this guide after the [two-chat example](../README.md#try-two-conversations). The same commands work with your own files. Create a **fresh directory** outside any vault, activate the installed environment and run `aclarai init` once. Keep the trial and your own collection in separate workspaces.

## Choose an export

Unpack any archive yourself and select regular UTF-8 files. The importer accepts a leading byte-order mark. It does not open ZIP files, follow links, look up shared URLs, log into a chat service or fetch attachments. Review the export for sensitive material before bringing it into a vault.

| File | Supported contents | What to check |
| --- | --- | --- |
| `.json`, including `conversations.json` | A ChatGPT-style object with `mapping` and `current_node` or an array of these objects | Each selected parent chain must be complete. Sibling drafts are ignored. |
| `.json` with simple messages | One object or an array in the simple message format below | Each message needs a `user` or `assistant` role and a nonempty text string. |
| `.txt` or `.md` | One conversation, one attributed turn per nonblank line | Use `User: message`, `Assistant: reply` or `ENTRY [10:00] Alex >> reply`. Omit headers, comments and unlabelled continuations. |

Either JSON format works with any `.json` filename. Every conversation in an array needs a stable ID. For plain text, use `User: ` and `Assistant: ` with a space after the colon. Simple speaker names must be at least two characters, start with an ASCII letter or underscore, and use ASCII letters, numbers, spaces, periods or underscores. For names such as `Li-Mei`, use `ENTRY [10:00] Li-Mei >> text` or convert to JSON.

In a mapped export, aclarai follows the selected branch back to the root and puts it in reading order. It skips empty structural nodes, system, developer and tool messages, hidden messages and messages directed to a specific recipient. Visible user and assistant messages need text parts. A broken chain, an empty visible turn, or a visible image, tool payload or other unsupported content holds the **whole conversation**. A supported export may still omit earlier edits. Keep the original archive.

For other chat services, convert just the exchanges you want to keep to this simple format. Each object in an array needs a stable, nonempty string `id` or `conversation_id`. Use JSON strings with escaped newlines for multiline turns.

```json
[
  {
    "id": "garden-01",
    "title": "Choosing a site",
    "messages": [
      {"role": "user", "content": "Where should we put the rain garden?"},
      {"role": "assistant", "content": "Compare the two open spaces."},
      {"role": "user", "content": "We chose the west lawn."}
    ]
  }
]
```

The importer gives priority to `conversation_id`. A single object without an ID, or a plain transcript, uses the filename including its extension. Keep that name stable and unique across folders. A new name in that case, a new ID or a change of format can create a second conversation. Duplicate IDs with different contents in one batch require you to select one version. Duplicate JSON fields and invalid containers stop the batch. Generated pages are excluded from input.

## Inspect, import and publish

Use a physical path to each selected file, outside any Obsidian vault and outside private state and scratch. You can supply several filenames in the same command.

```sh
aclarai preview conversations.json
aclarai import conversations.json
aclarai review
```

1. **Preview** compares files with the current collection and prints counts for new, revised and unchanged conversations. No chat text is saved at this step. In `unsupported`, file and record numbers start at 1. For example, `{"file": 2, "records": [3]}` identifies the third conversation in the second file.
2. **Import** creates a local snapshot and renders the entire collection. A held import leaves the current collection in place. If you have inspected the unsupported records and want only complete conversations, use `aclarai import conversations.json --skip-unsupported`. This still requires at least one supported conversation and a valid container.
3. **Review** checks the preview and prints its location relative to the profile directory. For the default profile, prepend `.aclarai/` to the entire `preview` value. The result looks like `.aclarai/scratch/previews/<digest>/Index.md`. Read the transcripts as well as the digests and topics. `aclarai status` also reports counts and the current revision.

When ready, choose a destination on the same local filesystem. Its parent must exist. Use a new folder for a first trial. Pause editors, sync tools and other writers during publication.

```sh
aclarai publish --vault Vault --dry-run
aclarai publish --vault Vault
```

The first command checks the destination without writing to it. The second creates `Vault` if needed and installs the reviewed set. You can open `Vault` as a folder in Obsidian. No plugin or `.obsidian` directory is required for this workflow.

## Read the result

In the built-in example the six pages are organized like this. The suffixes below stand for stable identifiers.

```text
Vault/
  My own notes.md                     (optional, maintained by you)
  aclarai/
    Index.md
    Chat-<site>.md
    Digest-<site>.md
    Chat-<drainage>.md
    Digest-<drainage>.md
    Topic-rain-garden-<topic>.md
```

- The **index** links to every digest and transcript, plus any shared topics.
- A **transcript** shows attributed, numbered turns and the source revision. The renderer escapes markup, normalizes whitespace and keeps line breaks within transcript turns. Retain the export for exact formatting, code or metadata.
- A **digest** selects up to four passages from distinct turns. It starts with the opening passage and gives weight to another speaker, details such as measurements, and language suggesting a correction or decision. Quotations link back to their turns.
- A **topic** collects matching wording from two or more distinct chats, with nearby selected follow-ups when available. A chat can link to at most three topics. Some chats have none. Shared words do not establish agreement or accuracy. English cues work best. Paraphrases, other languages and very long turns can produce weak matches or truncated excerpts.

## Add and revise conversations

Return to the same directory with the same profile. Run preview again. Add new records with `import`. The preview gives counts. Review shows the last imported collection. Compare the previous and new exports outside aclarai before using `--update`, which accepts **every revision in the batch**. Supply a smaller batch to accept only selected changes.

```sh
aclarai preview conversations.json
aclarai import conversations.json --update
aclarai review
aclarai publish --vault Vault
```

Repeating an unchanged import or publication is safe. A revision can also change which topics exist. New files are prepared in private state and swapped into position together. The old generated folder is retained in private storage. Keep personal notes outside `Vault/aclarai/`. Links to a topic that stops recurring may need updating.

Omitting a chat from an export never removes it. There is no per-chat erase or automatic retention policy. For a smaller collection, start in a new workspace with a curated export and publish to a new destination. Account separately for all old copies, backups and any sync history. There is no background watcher.

## Privacy and recovery

The profile stores local paths. The private `.aclarai/` directory contains sensitive text, complete snapshots, previews, publication receipts and earlier output. Each changed collection can grow disk use substantially. Parsing and rendering use memory proportional to the collection. Start with a small subset. Protect the exports, the entire workspace and the vault with your normal local access and backup controls. These are plaintext files. Topic filenames can reveal recurring phrases. An untitled chat can use the first 80 characters of the opening text as an index heading. A sync service or a plugin can expose them independently.

| Symptom | What to do |
| --- | --- |
| `workspace_exists` | Return to the existing workspace and run `aclarai doctor` or use another empty directory. |
| Optional packages say `missing` | If `ok` and `ready` are true with `connection` set to `local`, your chat installation is ready. |
| Invalid export or unsupported records | Check UTF-8, extension, IDs and message shape. Convert a copy to simple JSON. Avoid hard links, symlinks and duplicate fields. |
| A preview or checkpoint is missing or changed | Preserve the current files. Restore a complete, consistent backup to its original paths, or rebuild in a new workspace and publish to a fresh destination. |
| Publication was interrupted | Stop other writers and repeat the same command. It checks the recorded folder identities before proceeding. |
| The generated folder already exists or changed | Keep the folder and any manual edits. Use the original workspace for an intact set, or choose a new destination. An extra file, changed permissions or an edited page can block a refresh. |
| A directory move failed | Use a physical path on the same local filesystem, with private permissions, hard links and exclusive directory renames and swaps. Network shares and some synced folders lack these operations. |

A held command returns exit code 2. The output includes a short reason. Avoid sharing exports, previews, private paths or complete diagnostic logs when asking for help.

# aclarai

**Turn your exported AI chats into a linked Markdown vault.** When a project spans dozens of conversations, it can be hard to remember what you decided, why you chose it and which questions are still open. Start with a subject, read a summary across chats and follow a citation back to the original speaker and turn. Open the files in Obsidian or any Markdown reader.

aclarai runs locally on the files you choose. The default install needs no account, model, API key, database or running service. Already keep your work in a memory system? [Read an existing Hindsight bank](#use-an-existing-memory-bank) in a separate workspace.

## Try two conversations

Use standard CPython 3.11–3.14 on macOS or Linux with a local filesystem that supports private permissions and atomic directory swaps. Work outside a vault or synced folder. Obsidian is optional.

This branch prepares the **0.6.2 beta candidate**. Use the matching `aclarai-0.6.2-offline.zip` from a trusted build. Check its [SHA-256 before extracting](release/OFFLINE.md), then start in the extracted directory. If you are building from source, follow the [maintainer guide](release/README.md).

```sh
python3 -I -B verify.py
ENV_DIR=$(mktemp -d ../aclarai-env.XXXXXX)
python3 -m venv "$ENV_DIR"
. "$ENV_DIR/bin/activate"
python -m pip install --no-index --find-links ./wheels --only-binary=:all: --require-hashes -r requirements/default.txt
python -m pip check
TRIAL=$(mktemp -d ../aclarai-trial.XXXXXX)
cd "$TRIAL"
```

The example creates `garden-example.json` in the new trial directory and refuses to overwrite an existing file. Stop if a command reports an error. One chat asks where to put a school rain garden. The other asks how to test the soil.

```sh
aclarai init
aclarai doctor
aclarai example --output garden-example.json
aclarai preview garden-example.json
aclarai import garden-example.json
aclarai publish --vault Vault
```

Look for `"connection": "local"` and two new conversations. Import reads five visible turns. Publication creates eleven Markdown files. Open **`Vault/aclarai/Index.md`** and choose **Rain garden** under **Summaries**. Two parts of the summary read as follows.

> The user chose the west lawn because it is clear of the footpath.
>
> To check drainage, the assistant suggested measuring how far the water level drops in one hour and recording the soil conditions.

The site is settled. Drainage is still an open question. Follow the numbered links to check both exchanges, then open the **Rain garden** subject to see how **West lawn** and **Drainage** fit together. The **Drainage** concept page collects the proposed steps and their sources.

The local writer uses English wording and speaker labels. It can miss context, group unrelated passages or mistake a suggestion for a result. Check the sources before relying on a conclusion. Short exchanges may produce only a transcript and digest.

## Keep your own vault current

Start in another empty directory with `aclarai init` so the example stays separate. Extract your text export first. Use ChatGPT-style `conversations.json`, a [simple JSON format or speaker-labelled text](docs/chat-exports.md). For a first run, use a small copy you are comfortable storing locally.

```sh
aclarai preview conversations.json
aclarai import conversations.json
aclarai review
aclarai publish --vault Vault --dry-run
aclarai publish --vault Vault
```

Review the files under `.aclarai/` at the reported preview path before publishing. The destination can be a new directory or an existing vault on the same filesystem. Pause other writers. Put your own notes **outside** `Vault/aclarai/`. A later publish refreshes only an intact folder that this workspace created. An existing unrecognized folder or an edited page stops publication.

Repeat with a new export. Unchanged chats are reused. Review revisions before `aclarai import conversations.json --update`. A chat missing from a later export stays in the collection. Keep the exports, workspace, previews and backups private. The vault contains the selected conversation text and may be shared by your sync settings.

[Export formats, generated files and troubleshooting](docs/chat-exports.md) · [Upgrade from a previous installation](docs/migration.md) · [Resume a blocked macOS refresh](docs/migration.md#coming-from-060)

## Use an existing memory bank

If you already have an authorized Hindsight reader, install `requirements/hindsight.txt` in place of `default.txt` in a fresh environment. For delivery, follow the [reader setup](components/README.md#read-an-existing-hindsight-bank) in a separate, empty directory and use `aclarai init --backend hindsight --no-incorporation`. A restricted reader supplies facts, observations and optionally verified Pages. Keep the token in a private file. Run `aclarai doctor --offline` before connecting.

When a new trial changes a result, aclarai can refresh the source summary and the pages that connect it to other trials. [Preview a maintained folder](components/SYNC.md) in private state. After approval, [listen for signed completion events](components/SYNC.md#refresh-after-hindsight-finishes) to refresh **`Aclarai Updates/`** as Hindsight finishes. The listener combines bursts and checks daily for missed changes. Each check reads the authorized scope again. New or revised groups use local synthesis. You can also run one check at a time.

For a fixed snapshot, choose [one-time delivery](components/README.md#delivery-to-an-existing-vault) to a separate folder such as `Hindsight/Generated`. Existing imports and chat notes keep their own links. For a historical campaign with a dedicated screened endpoint, [publish only eligible updates](components/SYNC.md#screened-incremental-handoff).

| Optional installation | What it adds |
| --- | --- |
| `hindsight.txt` | Read one authorized Hindsight bank and review citations |
| `neo4j.txt` | Read an initialized graph partition into scratch |
| `extraction.txt` | Use the Claimify Python API with an explicitly supplied completion model |
| `full.txt` | All three client options, still one source per workspace |

No client option installs a server. The default chat workflow makes no paid requests. An [optional writing API](docs/chat-exports.md#optional-model-assisted-writing) lets developers supply a model for an extra review pass. Check the [separate spending controls](components/SPENDING.md) before considering external processing of Hindsight facts. A supplied completion model can also have its own costs and data policy.

## Project guides

- [User guides and command reference](docs/README.md) cover publishing, recovery and the limits of each workflow.
- [How the components fit together](docs/architecture.md) explains which repository owns each step. The installable host lives in [components](components/pyproject.toml).
- [Build and test](release/README.md) covers the exact [package set](components/src/aclarai/compatibility.json) and the separate legacy service environment. See the [changelog](CHANGELOG.md) for version history.

Licensed under [GNU LGPL version 3](LICENSE) with the incorporated [GNU GPL version 3](components/COPYING).

# Install aclarai 0.6.3 offline

The client turns exported conversations into a linked Markdown vault. It works on standard CPython 3.11–3.14 on macOS or Linux. Use a local filesystem with Unix permissions, hard links and exclusive directory renames and swaps. Obsidian is optional.

## Check the archive

Obtain `aclarai-0.6.3-offline.zip` and the approved checksum for the exact build. Confirm the source revision and build provenance independently. Before extracting or running any file, compare the entire archive's SHA-256 with the trusted value. A checksum obtained only from the same untrusted download is insufficient.

```sh
python3 -I -c 'import hashlib, sys; print(hashlib.file_digest(open(sys.argv[1], "rb"), "sha256").hexdigest())' aclarai-0.6.3-offline.zip
```

If the digest matches, extract into a fresh directory outside any vault or source checkout. The ZIP contains files at its root.

```sh
python3 -I -m zipfile -e aclarai-0.6.3-offline.zip aclarai-kit
cd aclarai-kit
```

## Install and try the default client

Run these commands **from the extracted kit**. Keep the environment and your files outside it. `verify.py` rejects unexpected, altered or missing files.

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

Keep the environment and trial paths so you can return to them. Run `echo "$VIRTUAL_ENV"` for the active environment and `pwd` for the trial directory. In a later terminal, source the saved environment’s `bin/activate` file, then change into the trial directory.

Look for `"connection": "local"`, two conversations, five turns and eleven pages. Open `Vault/aclarai/Index.md` and choose **Rain garden** under **Summaries**. Follow the citations for the west lawn decision and the proposed drainage test. The subject links three concept pages. The collection also includes two digests, two transcripts and one shared topic. English wording and speaker cues can be misleading. Check the turns before acting.

For your own conversations start again in a new directory with `aclarai init`. Skip `example`. Choose an unpacked UTF-8 ChatGPT-style text export with a selected branch, a simple JSON object with `id` and `messages` carrying `role` and `content`, or one `Name: message` per line in a text file. Arrays of conversations need stable IDs. Use `preview` before `import`. Inspect unsupported records before using `--skip-unsupported` and changed chats before using `--update`. Omitting a chat keeps its earlier copy.

Use `aclarai review` to locate the preview under `.aclarai/`. Use `aclarai publish --vault Vault --dry-run` to check the destination. Publish on the same filesystem, with editors and sync paused. Only the unchanged `aclarai/` folder created by the same workspace can be refreshed. If interrupted, repeat the same command. Save any manual changes separately and choose a new destination if publication is blocked. Keep your own notes outside the generated directory. Exports, the vault, previews and backups contain private text.

## Optional installations

Replace `requirements/default.txt` in the installation command with **one** of the following files as needed. Use a fresh environment for each installation. All profiles include local chat import and publication.

| File | Contents |
| --- | --- |
| `default.txt` | Six platform-independent packages, no provider or model |
| `hindsight.txt` | Also the Hindsight reader |
| `neo4j.txt` | Also the graph adapter and driver |
| `extraction.txt` | Also the Claimify Python adapter for an injected completion model |
| `full.txt` | All three options |
| `importers.txt` and `claimify.txt` | Compatibility names for the default and extraction profiles respectively |

The native extraction wheels target standard CPython 3.11–3.14 on macOS 11+ arm64 or Intel, and glibc Linux 2.17+ x86-64 or arm64. Other targets require separate validation. The kit excludes admin extensions, services, model runtimes and credentials. Original third-party wheels include their license information.

For a reader workspace, run `aclarai init --backend hindsight --no-incorporation` for reviewed delivery or `aclarai init --backend neo4j` in a separate empty directory. Use an existing, authorized source and private credential file paths. Keep Hindsight output outside the chat folder by choosing `--folder Hindsight/Generated` consistently. Run `aclarai doctor --offline` to check configuration before connecting. For a reader, this leaves readiness false. Online `doctor` checks limited access and `preview` reads the full scope. Review the matching host guide before backfill or delivery. No service starts during setup.

When upgrading, stop any follower and save a verified cold backup of the complete private workspace. Preserve the old environment. Select the same reader extra as before, keep the original profile and paths, and skip `init`. Use `compatibility.json` for source revisions. The following guides are included in the verified archive.

- [Supported exports, maintenance and troubleshooting](../docs/chat-exports.md)
- [Keep a Hindsight folder current](../components/SYNC.md) or [start with a screened historical campaign](../components/SYNC.md#screened-incremental-handoff)
- [Reader setup, delivery and recovery](../components/README.md#read-an-existing-hindsight-bank)
- [Upgrades and rollback](../docs/migration.md)
- [Optional Hindsight spending controls](../components/SPENDING.md)

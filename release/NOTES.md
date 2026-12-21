# aclarai 0.4.0 beta

Turn exported AI chats into a maintained Markdown vault. Each conversation gets a transcript and a digest. Shared topics link related turns, with the speaker and source one click away. The default installation works offline with no reader, model or API key.

## Try the sample

Use standard CPython 3.11–3.14 on macOS or Linux. Verify the approved SHA-256 and provenance of `aclarai-0.4.0-offline.zip` before extracting it outside your vault. From the extracted kit, run the following.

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

Open `Vault/aclarai/Index.md`. Two chats about a school rain garden produce six pages. Use a separate workspace for personal exports and protect the text in the vault and private snapshots. Read selected excerpts in context. English cues work best. Manual edits to generated files block refresh. Missing chats stay in the collection.

## Upgrading

- Hindsight is now optional. In the installation above, use `requirements/hindsight.txt` for an existing Hindsight profile. Keep the original profile, paths and private state. Skip `init`. Run `doctor --offline` before reconnecting. For new delivery from an existing bank use `aclarai init --backend hindsight --no-incorporation`. Choose a separate folder such as `Hindsight/Generated`.
- Select `neo4j.txt` for an initialized graph partition, `extraction.txt` for the optional Claimify API or `full.txt` for all client capabilities. The server extension remains a separate administrator installation.
- All ten distributions use 0.4.0 with contracts API 1. This release line keeps full-inventory reconciliation and reviewed Hindsight folder delivery. Earlier 0.3.0 source variants are distinct. Take a verified cold backup, reconcile any API ledger and retain the original environment for rollback.

The verified kit includes `docs/chat-exports.md`, `docs/migration.md` and a reader guide in `components/README.md`. The manifest records the matching [host source](https://github.com/robbiemu/aclarai) commit. The release asset set includes the source distribution, wheel, offline kit, compatibility manifest and `SHA256SUMS`.

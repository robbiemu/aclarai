# Coordinated release procedure

Use the [workspace guide](../components/README.md) to install the client. This page is for maintainers. It describes the checks needed to publish a release. A local build, a name lookup or an uploaded CI artifact does not establish publication.

## Version policy

The 0.6.2 client uses aclarai-obsidian 0.5.1. The Hindsight reader and administrator extension move to 0.6.2. Reasoning and editor move to 0.4.2. The editor update matches its exact reasoning dependency. Contracts, import, Neo4j and Claimify stay at 0.4.0. All use contract API 1. The 0.5.0 release combined the reviewed delivery and screened incremental work that previously shared a 0.3.0 label. The first coordinated distribution was 0.2.0. Use a separate environment to [migrate](../docs/migration.md).

Apply semantic versioning per distribution. Patch releases are compatible fixes. Use a minor release for additions, or for clearly documented incompatible changes before 1.0. After 1.0, breaking changes require a major bump. The wire contract has its own API version. Change it and supply migration fixtures if readers can no longer interpret earlier records safely. Preserve the processing version unless output semantics require recomputation.

[compatibility.json](../components/src/aclarai/compatibility.json) defines the exact coordinated set. [revisions.json](revisions.json) binds every dependency to a reviewed Git object, wheel and sdist. The generated release asset adds the host commit and wheel digest. Its checksum manifest also covers the host sdist. Every component can have an independent version and tag. Publish updates as new files and versions. Never repoint a tag or replace an archive. To use a changed component, explicitly update the host's pins, manifest, revisions and changelog and repeat acceptance. Runtime version checks complement pip resolution. Third-party resolution from PyPI can move within declared bounds. The offline kit locks the selected transitive client versions by SHA-256.

## Build and test

Only release maintainers need all nine repositories as siblings. Use their names from the [ownership map](../docs/architecture.md). Keep unrelated work out of release commits. Use a new, private, physical directory outside the checkouts for `LAB`. Use standard CPython 3.12.15 for the reproducible build. The target client matrix is CPython 3.11–3.14.

```sh
umask 077
LAB=$(mktemp -d)
LAB=$(cd "$LAB" && pwd -P)
python3.12 -m venv "$LAB/builder"
PY="$LAB/builder/bin/python"
"$PY" -I -m pip install --only-binary=:all: --require-hashes -r release/locks/build.txt
"$PY" -I release/generate.py --check
"$PY" -I release/bundle.py fetch --cache "$LAB/cache"
COMMIT=$(git rev-parse HEAD)
"$PY" -I release/build_set.py --commit "$COMMIT" --cache "$LAB/cache" --output "$LAB/build"
WHEELS="$LAB/build/dist"
"$PY" -I release/validate.py --directory "$WHEELS" --check-revisions
"$PY" -I release/smoke.py --wheel-dir "$WHEELS" "$LAB/cache"
```

The explicit fetch downloads only the third-party client wheels identified by URL and digest. Provide a previously verified cache for an offline build. The builder archives Git objects, builds each wheel from its sdist and writes a private candidate under `repositories/REPO`. The last field printed per repository is the SHA-256 of its `SHA256SUMS`. Review that digest and the exact Git revision independently. Repeat in a new output directory and compare the 20 package files, the offline ZIP, compatibility asset and each checksum manifest. Require `twine check --strict` from a separate review environment. Investigate any difference.

```sh
ASSETS="$LAB/build/repositories/aclarai"
"$PY" -I -m zipfile -e "$ASSETS"/aclarai-*-offline.zip "$LAB/kit"
"$PY" -I -B "$LAB/kit/verify.py"
"$PY" -I release/smoke.py --kit "$LAB/kit"
```

Run the two smoke commands on CPython 3.11, 3.12, 3.13 and 3.14. Each smoke test creates fresh virtual environments outside source trees, installs by name through a local simple index or the offline requirements and checks package origins, dependency isolation, setup, missing credentials, the synthetic chat tutorial, repeat publication, the example budget and optional extraction. It also uses simulated responses to exercise both installed readers, including one-time delivery, ongoing refresh, correction, withdrawal and revocation in a synthetic Obsidian vault. The five profiles and two compatibility aliases are tested independently. The [offline guide](OFFLINE.md) covers trust and end-user setup. The kit excludes the server, optimizer, model weights and legacy services.

The verified kit also contains the chat tutorial, reader guide, migration instructions, optional spending guide and synthetic plan. Check the local Markdown links after assembly and rerun the tutorial from the extracted archive.

### Disposable backend acceptance

Branch push checks use simulated readers. The release verification job also runs disposable Hindsight checks on main, pull requests and manual runs. Locally, run the following only with adequate resources and permission for temporary loopback listeners. Use dedicated temporary stores, separately generated credentials and synthetic evidence. Do not supply production settings.

```sh
"$PY" -I -B release/check_hindsight.py --disposable --wheels "$WHEELS"
```

This creates independent client and server venvs, installs [the server test lock](locks/server-test.txt), and exercises the relationship extension, screened projection and ordinary API with isolated synthetic installations. Both installed sync paths receive duplicate signed notifications from the pinned Hindsight delivery handler. The tests use synthetic tasks, a temporary loopback listener and no production registration. Pass `--cache DIR` for an offline third-party test wheelhouse. Prepare it separately using `pip download --only-binary=:all: --require-hashes -r release/locks/server-test.txt --dest DIR`. The lock targets CPython 3.12.15 on Ubuntu x86-64 or macOS 14+ arm64. A change in Hindsight or pg0 requires reviewing the full server dependency resolution and repeating isolation, backup, restore, deletion, history and cleanup checks. Do not install this test environment into an existing server.

For the graph path follow the [Neo4j provider guide](https://github.com/robbiemu/aclarai-neo4j). In a clean environment with the graph extra, run `python -B components/tests/installed_neo4j.py --disposable` against a fresh authenticated empty loopback database using the fixture's temporary connection references. Destroy that database afterwards. Test both legacy provenance shapes and, separately, the opt-in analytics suite. Production attachment requires independent service-owner approval and a scoped test plan.

### Legacy service development

In a clean host checkout, use the verified client kit or coordinated wheelhouse. The four services use seven first-party wheels, with no editable sibling imports. The top-level environment is a private development tool. It is never part of the client kit.

```sh
"$PY" -I release/stage.py "$LAB/kit/wheels"
"$PY" -I release/stage.py
"$PY" -I -m pip install --only-binary=:all: --require-hashes -r release/locks/uv.txt
"$LAB/builder/bin/uv" sync --locked --all-packages --extra dev --python 3.12.15
"$LAB/builder/bin/uv" pip check --python .venv/bin/python
.venv/bin/python -I -B release/check_legacy.py
```

The test runner checks installed component bytes and module paths, uses a fresh home, blocks Python socket and database calls and supplies a synthetic embedding model. It runs [reviewed modules](legacy-tests.txt) and a separate pair of synthetic import suites. Some old integration tests can clear database rows or run models. Never run the whole integration collection against configured services. Use [Compose](../docs/DOCKER_COMPOSE_USAGE.md) separately. Build images without starting jobs. Standalone Claimify contributors should use that repository's instructions and its own development lock.

## Prepare a changed set

1. Review changes to dependency names, license files, project metadata, version classifiers, READMEs, entry points, source and wheel contents. Verify upstream licenses and attribution. Keep private receipts, local paths, state and credentials out of Git.
2. Edit the host manifest, project dependencies, changelogs, [main release notes](NOTES.md) and reviewed locks. Obtain third-party wheel URLs and hashes from official release metadata. Check target tags, advisories and dependencies. Recreate hash-checked locks in isolated environments. Review the [Actions pins](locks/actions.json) against upstream tags. Never render an untrusted checkout.
3. Render in dependency order using `python release/generate.py --refresh --only aclarai-contracts`, commit that component, then repeat for other consumers, with reasoning before editor. Generate the Hindsight repository with `--only aclarai-hindsight`. Its one repository release contains two distributions. A workflow change can require rerendering consumers that pin the dependency commit.
4. Run `"$PY" -I release/build_set.py --dependencies --output "$LAB/deps"` then `"$PY" -I release/generate.py --record "$LAB/deps/dist"`. The generator checks the source map against clean component HEADs. Confirm all new locks and pins. Change only the relevant components for an independent release. Commit the host last, repeat the complete build and test commands, compare manifests and obtain independent review.

## Approval and publication

1. Confirm the intended GitHub owner and every exact repository, commit and tag. For each name check both indexes and the authenticated owner's projects. A missing page cannot establish registrability. [PyPI naming rules](https://docs.pypi.org/project-management/choosing-a-name/) also apply to pending projects. Resolve reservations, similar names, ownership or licensing disputes before upload.
2. Use verified accounts with 2FA and separate account recovery. Never put credentials, long-lived upload tokens or recovery codes in repositories, workflow inputs or chat. After operator authorization, configure [protected environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) named `testpypi`, `pypi` and `github-release` in each repository. Add `testpypi-server` and `pypi-server` in `aclarai-hindsight` for its administrator extension, with the same review requirements. Allow only the reviewed release tags. Require a human reviewer, prevent bypass, and separate dispatch from review where the team allows. Restrict creation, movement and deletion of version tags. Review workflow changes on the protected default branch.
3. Configure a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) for each new project separately on both indexes, or add the publisher to its existing project. Enter the exact GitHub owner, repository, `release.yml` and matching registry environment. The project `aclarai-claimify` comes from repository `aclarai_claimify`. Use `testpypi` and `pypi` for `aclarai-hindsight`. Register `aclarai-hindsight-server` only with `testpypi-server` and `pypi-server`, respectively. These require separate upload decisions. [PyPI scopes a token to every matching project](https://docs.pypi.org/trusted-publishers/internals/), so never omit or share these environment names within the Hindsight repository. Confirm each entry in the operator's account. Pending registration alone does not create or reserve a project.
4. With explicit approval, push the reviewed branches in dependency order, use reviewed pull requests, and make the workflow available on the default branch. Publish no tag until its exact target is approved. Preserve commit identities. A changed revision requires a new map and review. The host's Basic Validation workflow checks all generated registry jobs for distinct publishing identities and single-project payloads. Run a verification-only dispatch on the exact tag, compare uploaded artifacts and checksum digests with independently reproduced bytes and investigate every difference. The verify job has only repository read permission. No push or tag event can publish automatically.
5. Dispatch one target at a time. Select `testpypi`, package name, `approved_commit` and `approved_checksums`. The last input is the digest of the checksum file, not the digest of one wheel. Review the source, target and checksum in the protected job before allowing OIDC. The [PyPA upload action](https://github.com/pypa/gh-action-pypi-publish) gets only short-lived publishing authority and exactly one wheel and sdist. It has no source checkout. Confirm both files and owner after upload. Check the exact bytes and [provenance](https://docs.pypi.org/attestations/consuming-attestations/).
6. Repeat on [TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/) in this order. Contracts first, then import, Claimify, reasoning, Obsidian, Neo4j, Hindsight client, separately approved Hindsight server, editor, and finally the host. Download each exact first-party version with `--no-deps --only-binary=:all: --index-url https://test.pypi.org/simple/`. Fetch the matching source files separately and compare SHA-256 values to the reviewed files. Test the downloaded wheels with the reviewed local third-party wheelhouse and no other index. Repeat disposable server acceptance. Do not mix registries using an extra index.
7. After testing and production approval, dispatch `pypi` in the same order. Confirm registry metadata and download digests after each upload. Use `pypi-attestations verify pypi --repository "https://github.com/robbiemu/$REPO" "$WHEEL_DIRECT_URL"` with the official URL for each artifact. Install from **public PyPI alone** in a fresh environment, outside all checkouts and with no extra indexes or cached packages. Verify the advertised plain install, all four client extras and both aliases, `pip check`, initialization, diagnostics and a disposable end-to-end workflow. Production distribution remains unverified until these checks pass.
8. Dispatch `github` for each repository's existing tag. Separate jobs [attest the release](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations) and [create the GitHub prerelease](https://cli.github.com/manual/gh_release_create). Verify the target commit, asset set and checksums after download. Verify each attestation using `gh attestation verify "$FILE" --repo "robbiemu/$REPO"`. Publish the main GitHub Release last with the offline kit and compatibility asset. Store the approval record and independent receipts privately.

## Withdrawal or recovery

Stop after any rejection, incorrect bytes, unexpected owner, partial upload, failed check or uncertain result. Inspect the registry and workflow before any retry. Never use skip-existing to conceal a mismatch. Reconcile the exact files already accepted. A published filename cannot be reused. If an upload is incorrect, use an approved [yank](https://docs.pypi.org/project-management/yanking/) where appropriate and publish a corrected version and updated dependent pins. Exact pins may still install a yanked release. Mark the affected GitHub Release with a warning, suspend the affected publisher if compromised, and issue a new tag without moving the old one. Communicate the known-good hashes and follow the [cold restore procedure](../docs/migration.md). No registry action can roll back existing data or spending.

"""Opt-in, synthetic append against a disposable Hindsight API and PostgreSQL.

Install hindsight-api-slim==1.3.1, pg0-embedded==0.18.1 and the local workspace
components including aclarai-hindsight in a fresh Python 3.12 environment.
Run python -I -B components/tests/installed_continuity.py --disposable.
No external connection, credentials or model are needed.
"""

import asyncio
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import tempfile
from contextlib import chdir
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

BANK = "continuity"
DOC = "record"
ONE = "The copper sample weighed 15 grams."
TWO = "The glass sample weighed 11 grams."


def reconcile(profile, processed=1):
    from aclarai.workflow import Workspace

    with profile.connect() as reader, Workspace(profile) as ws:
        result = ws.cycle(reader, 50)
        assert result["phase"] == "settled" and result["processed"] == processed, result
        view = ws.lineage(DOC)
        pages = {p.name: p.read_bytes() for p in ws.pub.generated.glob("*.md")}
        return view, pages, result["superseded_for_review"]


def cli(config, *args, code=0):
    root = config.parent
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-m", "aclarai.cli", "--profile", config, *args],
        env={"HOME": str(root), "TMPDIR": str(root), "PATH": os.defpath},
        timeout=30,
        capture_output=True,
    )
    if (root / "read").read_bytes() in proc.stdout + proc.stderr:
        raise AssertionError("Exposed temporary credential")
    assert proc.returncode == code and not proc.stderr, (args[0], proc.returncode)
    return json.loads(proc.stdout)


def confirm_occurrence(profile, head, old, same):
    # Only this fixture knows the exact input span and controls the append.
    # The ordinary provider has no such proof and must stop at a candidate.
    return cli(
        profile.state.parent / "profile.json",
        "relate",
        DOC,
        "--head",
        head,
        "--relation",
        "same",
        "--before",
        old.ref.unit_id,
        "--after",
        same.ref.unit_id,
        "--confirm-occurrence",
    )


def verify_append(profile, previous, originals, old):
    from aclarai.workflow import Held, Workspace
    from aclarai_contracts import Status, to_dict

    view, pages, archives = reconcile(profile)
    (archive,) = archives
    saved = profile.state / "superseded" / archive
    assert {p.name: p.read_bytes() for p in saved.glob("*.md")} == originals
    assert view["head"] != previous["head"]
    assert len(view["history"]) == 2
    assert view["history"][0]["facts"] == previous["current"]
    assert view["history"][1]["facts"] == view["current"]

    with profile.connect() as reader:
        missing = reader.resolve_evidence((old.ref,))
        assert missing.status == Status.INCOMPLETE and not missing.items
        current = reader.inventory()
        assert current.complete and not current.holds and len(current.evidence) == 2
        (same,) = (e for e in current.evidence if e.text == old.text)
        assert same.ref.unit_id != old.ref.unit_id
        assert same.ref.source_id == old.ref.source_id == DOC
        assert replace(same, ref=old.ref) == old
        assert any(TWO in e.text for e in current.evidence)
        assert reader.resolve_evidence((same.ref,)).items == (same,)

    facts = view["current"]
    assert len(facts) == 2
    assert all(to_dict(e) in [f["evidence"] for f in facts] for e in current.evidence)
    (prior,) = previous["current"]
    (new,) = (f for f in facts if f["evidence"] == to_dict(same))
    assert len({prior["id"], *(f["id"] for f in facts)}) == 3
    (change,) = view["history"][-1]["relations"]
    assert change["relation"] == "candidate"
    for side, fact in (("predecessors", prior), ("successors", new)):
        (endpoint,) = change[side]
        assert endpoint["identity"]["id"] == fact["id"]
        assert endpoint["ref"] == fact["evidence"]["ref"]
    assert pages and all(
        old.ref.unit_id.encode() not in data and same.ref.unit_id.encode() in data
        for data in pages.values()
    )

    # Reopen both the provider and workspace. Repeating the scan cannot
    # promote the candidate, append another revision or repoint old citations.
    assert reconcile(profile, processed=0) == (view, pages, archives)
    with profile.connect() as reader, Workspace(profile) as ws:
        assert ws.resolve_identity(reader, DOC, new["id"]) == new
        try:
            ws.resolve_identity(reader, DOC, prior["id"])
        except Held:
            pass
        else:
            raise AssertionError("Retired identity resolved without review")
        reviews = ws.review()
        applied = ws.status()["applied"]

    def vault_snapshot():
        return {
            p: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in profile.vault.rglob("*")
            if p.is_file()
        }

    vault = vault_snapshot()
    receipt = confirm_occurrence(profile, view["head"], old, same)
    with profile.connect() as reader, Workspace(profile) as ws:
        reviewed = ws.lineage(DOC)
        assert reviewed["head"] == receipt["head"] != view["head"]
        assert not reviewed["pending"] and reviewed["history"][:-1] == view["history"]
        (decision,) = reviewed["history"][-1]["relations"]
        assert decision["relation"] == "same"
        resolved = ws.resolve_identity(reader, DOC, prior["id"])
        assert resolved == {"id": prior["id"], "evidence": to_dict(same)}
        missing = reader.resolve_evidence((old.ref,))
        assert missing.status == Status.INCOMPLETE and not missing.items
        assert ws.review() == reviews and ws.status()["applied"] == applied
        assert vault_snapshot() == vault
    assert reconcile(profile, processed=0) == (reviewed, pages, archives)
    return {
        "archived_pages": len(originals),
        "native_id_retired": True,
        "equal_text_new_identity": True,
        "automatic_rebind": False,
        "relation": change["relation"],
        "confirmed_relation": decision["relation"],
        "history_records": len(reviewed["history"]),
        "old_native_ref_after_confirmation": missing.status.value,
        "editorial_changes": 0,
        "restart_processed": 0,
    }


async def exercise(root, uri, listener):
    import uvicorn
    from aclarai.profile import Profile
    from aclarai_contracts import Scope, to_dict
    from hindsight_api import MemoryEngine
    from hindsight_api.admin.cli import _run_migration
    from hindsight_api.api.http import create_app
    from hindsight_api.engine.embeddings import Embeddings
    from hindsight_api.engine.providers.mock_llm import MockLLM
    from hindsight_api.models import RequestContext
    from starlette.responses import Response

    class LocalVectors(Embeddings):
        provider_name = "synthetic"
        dimension = 384

        async def initialize(self):
            pass

        async def encode(self, texts):
            return [[1.0] * self.dimension for _ in texts]

    yields = []

    def deterministic(messages):
        prompt = json.dumps([m["content"] for m in messages if m["role"] == "user"])
        matches = [s for s in (ONE, TWO) if s in prompt]
        yields.append(len(matches))
        return {
            "facts": [
                {
                    "what": text,
                    "when": "N/A",
                    "where": "N/A",
                    "who": "N/A",
                    "why": "N/A",
                    "fact_kind": "conversation",
                    "fact_type": "world",
                    "entities": [],
                }
                for text in matches
            ]
        }

    ctx = RequestContext()

    async def retain(text, mode):
        item = {
            "content": text,
            "document_id": DOC,
            "update_mode": mode,
            "event_date": datetime(2025, 6, 1, tzinfo=UTC),
            "context": "weighing",
            "tags": ["lab"],
            "metadata": {"instrument": "scale"},
        }
        with patch.object(MockLLM, "_build_mock_facts", staticmethod(deterministic)):
            await engine.retain_batch_async(
                bank_id=BANK, contents=[item], request_context=ctx
            )

    token = secrets.token_hex(24)
    (root / "read").write_text(token)
    vault = root / "scratch"
    vault.mkdir()
    (vault / ".aclarai-scratch").touch()
    (vault / "notes.md").write_text("A synthetic note unrelated to the weighing.\n")
    config = {
        "scope": to_dict(Scope("hindsight", BANK, ("lab",))),
        "vault": str(vault),
        "state": str(root / "state"),
        "connection": {
            "base_url": f"http://127.0.0.1:{listener.getsockname()[1]}",
            "token_file": str(root / "read"),
            "pages": False,
        },
    }
    (root / "profile.json").write_text(json.dumps(config))
    profile = Profile.load(root / "profile.json")
    await _run_migration(uri, embedding_dimension=384)
    engine = MemoryEngine(
        db_url=uri,
        embeddings=LocalVectors(),
        pool_min_size=1,
        pool_max_size=5,
        skip_llm_verification=True,
        run_migrations=False,
    )
    app = create_app(engine, initialize_memory=False)
    extension_queries = []

    @app.middleware("http")
    async def local_reads(request, call_next):
        if request.headers.get("authorization") != "Bearer " + token:
            return Response(status_code=403)
        if request.method == "POST" and request.url.path == (
            f"/ext/aclarai/v1/banks/{BANK}/query"
        ):
            # Let the stock server report the absent optional extension.
            response = await call_next(request)
            extension_queries.append(response.status_code)
            return response
        if request.method != "GET" or not request.url.path.startswith(
            f"/v1/default/banks/{BANK}/memories/"
        ):
            return Response(status_code=403)
        return await call_next(request)

    server = uvicorn.Server(
        uvicorn.Config(
            app, lifespan="off", ws="none", log_level="error", proxy_headers=False
        )
    )
    try:
        await engine.initialize()
        await engine.update_bank_config(
            BANK,
            {"enable_auto_consolidation": False, "retain_extraction_mode": "concise"},
            request_context=ctx,
        )
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(30):
                while not server.started and not serving.done():
                    await asyncio.sleep(0.02)
            assert server.started
            await retain(ONE, "replace")
            # A hand-written profile has no initialized state yet. Diagnostics
            # must leave it missing until the operator prepares a private root.
            missing = await asyncio.to_thread(
                cli, root / "profile.json", "doctor", code=2
            )
            assert missing["profile"] == "unsafe_state" and not profile.state.exists()
            profile.state.mkdir(mode=0o700)
            stock = await asyncio.to_thread(cli, root / "profile.json", "doctor")
            assert stock["ready"] and stock["capabilities"] == {"memories": "complete"}
            assert not extension_queries and not list(profile.state.iterdir())
            assert not (vault / ".aclarai-scratch").read_bytes()
            opt_in = root / "opt-in.json"
            opt_in.write_text(
                json.dumps(
                    config | {"connection": config["connection"] | {"extension": True}}
                )
            )
            diagnosis = await asyncio.to_thread(cli, opt_in, "doctor", code=2)
            assert extension_queries == [404]
            assert not diagnosis["ready"] and diagnosis["capabilities"] == {
                "memories": "complete",
                "relationships": "unsupported",
            }
            source = await engine.get_document(DOC, BANK, request_context=ctx)
            assert source["original_text"] == ONE
            previous, originals, archives = await asyncio.to_thread(reconcile, profile)
            with profile.connect() as reader:
                (old,) = (await asyncio.to_thread(reader.inventory)).evidence
            assert ONE in old.text and not archives
            assert previous["current"][0]["evidence"] == to_dict(old)
            assert originals and all(
                old.ref.unit_id.encode() in b for b in originals.values()
            )
            await retain(TWO, "append")
            assert yields == [1, 2]
            doc = await engine.get_document(DOC, BANK, request_context=ctx)
            raw = doc["original_text"]
            assert raw.startswith(ONE) and raw.count(ONE) == 1
            assert raw[len(ONE) :].strip() == TWO
            retired = await engine.get_memory_unit(
                BANK, old.ref.unit_id, request_context=ctx
            )
            assert retired is None
            result = await asyncio.to_thread(
                verify_append, profile, previous, originals, old
            )
            return dict(
                result, extraction_yields=yields, doctor=diagnosis["capabilities"]
            )
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, timeout=30)
    finally:
        await engine.close()


def main():
    if not __debug__ or sys.argv[1:] != ["--disposable"]:
        raise SystemExit("Run with --disposable and Python assertions enabled")
    versions = {"hindsight-api-slim": "1.3.1", "pg0-embedded": "0.18.1"}
    assert all(version(name) == v for name, v in versions.items())
    os.umask(0o077)
    logging.disable(logging.WARNING)
    with tempfile.TemporaryDirectory(prefix="continuity-") as temp, chdir(temp):
        root = Path.cwd()
        settings = {
            "PATH": os.defpath,
            "HOME": str(root),
            "TMPDIR": str(root),
            "HF_HUB_OFFLINE": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "HINDSIGHT_API_LLM_PROVIDER": "mock",
            "HINDSIGHT_API_EMBEDDINGS_PROVIDER": "tei",
            "HINDSIGHT_API_EMBEDDINGS_TEI_URL": "http://127.0.0.1:1",
            "HINDSIGHT_API_RERANKER_PROVIDER": "rrf",
            "HINDSIGHT_API_WORKER_ENABLED": "false",
            "HINDSIGHT_API_MCP_ENABLED": "false",
            "HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION": "false",
        }
        with patch.dict(os.environ, settings, clear=True), socket.socket() as listener:
            from pg0 import Pg0

            listener.bind(("127.0.0.1", 0))
            with socket.socket() as reserve:
                reserve.bind(("127.0.0.1", 0))
                address = reserve.getsockname()
            allowed = {address, listener.getsockname()}

            def local_only(event, args):
                if event == "socket.connect" and args[1] not in allowed:
                    raise PermissionError("Only the disposable API and DB are allowed")

            sys.addaudithook(local_only)
            db = Pg0(
                port=address[1],
                name="continuity-" + secrets.token_hex(8),
                password=secrets.token_hex(24),
                data_dir=str(root / "data"),
                config={"listen_addresses": "127.0.0.1"},
            )
            pid = root / "data" / "postmaster.pid"
            try:
                info = db.start()
                parsed = urlsplit(info.uri)
                assert info.running and Path(info.data_dir).resolve() == root / "data"
                assert not parsed.query and (parsed.hostname, parsed.port) == address
                assert pid.read_text().splitlines()[3] == str(address[1])
                os.environ["HINDSIGHT_API_DATABASE_URL"] = info.uri
                result = asyncio.run(exercise(root, info.uri, listener))
            finally:
                db.stop()
            assert not pid.exists()
    assert not root.exists() and listener.fileno() == -1
    print(json.dumps(dict(result, versions=versions, cleaned_up=True), sort_keys=True))


if __name__ == "__main__":
    main()

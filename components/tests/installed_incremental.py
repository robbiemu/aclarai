"""Exercise a separate installed CLI against a disposable screened 1.3.1 service."""

import json
import os
import subprocess
import sys
from pathlib import Path

from aclarai_contracts import Scope
from aclarai_hindsight import EvidenceJournal, HindsightProvider
from aclarai_hindsight.sources import fingerprint, sha
from disposable import disposable
from installed_events import live_updates


def run(cli):
    with disposable(screening=True) as fixture:
        root = fixture.root
        profile = root / "profile.json"
        token = root / "SCREEN"

        def write(path, payload):
            path.write_text(json.dumps(payload))
            path.chmod(0o600)

        def command(*args, sync=False, code=0):
            result = subprocess.run(
                [cli, "--profile", profile, "sync" if sync else "incremental", *args],
                cwd=root,
                timeout=60,
                capture_output=True,
                env={
                    "HOME": str(root),
                    "PATH": os.defpath,
                    "TMPDIR": str(root),
                    "PYTHONNOUSERSITE": "1",
                },
            )
            assert result.returncode == code and not result.stderr
            assert all(
                value not in result.stdout
                for value in (token.read_bytes(), b"thermal", b"trial-")
            )
            return json.loads(result.stdout)

        def put(session, measurement):
            document = "hermes-" + sha("desk/tester/default")[:32] + ":" + sha(session)
            item = fixture.put(
                document,
                f"The thermal chamber held a steady {measurement} degrees.",
                tags=("trial", "machine:desk", "session:" + session, "bot:system.desk"),
            )
            fixture.sql(
                "UPDATE memory_units SET consolidated_at=now() WHERE id=%s",
                item.ref.unit_id,
            )
            return item.ref.unit_id

        first = put("trial-1", 20)
        scope = Scope("hindsight", "research")
        broker = HindsightProvider(
            scope,
            pages=False,
            base_url=fixture.config["base_url"],
            token_file=str(token),
        )
        reader = broker.screened(
            fixture.policy, EvidenceJournal(scope, None, None), {}, lambda _: None
        )
        old = reader.inventory()
        assert old.complete and len(old.evidence) == 1
        historical = reader.proof(old.evidence).historical_id
        manifest = {
            "version": "named-groups.v1",
            "mode": "both",
            "bank": fingerprint(["both", "research"]),
            "jobs": [[historical, "source", 100, 1024]],
            "counts": {"requests": 1},
        }
        write(root / "manifest", manifest)
        write(root / "binding", {"manifest": fingerprint(manifest)})
        write(
            profile,
            {
                "schema": 1,
                "bank": "research",
                "state": str(root / "state"),
                "policy_sha256": fixture.policy,
                "base_url": fixture.config["base_url"],
                "token_file": str(token),
                "manifest": str(root / "manifest"),
                "binding": str(root / "binding"),
                "campaign": {"sha256": fingerprint(manifest), "count": 1, "cutoff": 1},
            },
        )
        command("--initialize")
        assert command("--mode", "track")["frozen"] == 1
        second = put("trial-2", 25)
        fixture.put("support", "Untrusted observation.", sources=(first, second))
        assert command("--mode", "track")["pending"] == 2
        assert not (root / "state" / "drafts").exists()
        assert command("--mode", "drafts")["listed"] == 2
        assert command("--mode", "drafts")["processed"] == 0
        vault = root / "Synthetic Vault"
        (vault / ".obsidian").mkdir(parents=True)
        delivery = ("--screened", "--vault", str(vault))
        preview = command(*delivery, sync=True)
        assert preview["phase"] == "preview" and preview["staged"] == 2
        assert command(*delivery, "--approve", preview["approval"], sync=True)[
            "current"
        ]
        assert command(*delivery, "--run", sync=True)["action"] == "unchanged"
        with live_updates(cli, profile, vault, root, screened=True) as notify:
            fixture.sql(
                "UPDATE memory_units SET tags=array_append(tags,'#private') WHERE id=%s",
                second,
            )
            result = notify()
            assert result["phase"] == "partial" and result["missing"] == 2
        assert command(*delivery, "--run", sync=True, code=2)["missing"] == 2
        assert not list((vault / "Aclarai Updates").glob("live-*.md"))
        assert command(*delivery, "--revoke", sync=True)["suspended"]
        status = command("--status")
        assert status["phase"] == "held" and status["missing"] == 2
        assert status["listed"] == 0
        assert "drafts/" not in (root / "state" / "Drafts.md").read_text()
        assert len(list((root / "state" / "drafts").glob("*/receipt.json"))) == 2
    assert not root.exists()
    print(json.dumps({"cleaned_up": True}))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())

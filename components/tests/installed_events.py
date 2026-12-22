"""Exercise an installed event consumer with the pinned Hindsight sender."""

import asyncio
import json
import os
import secrets
import select
import socket
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4


async def _notify(port, secret):
    from hindsight_api import MemoryEngine
    from hindsight_api.webhooks.manager import WebhookManager
    from hindsight_api.webhooks.models import (
        ConsolidationEventData,
        WebhookEvent,
        WebhookEventType,
    )
    from hindsight_api.webhooks.url_guard import GuardedWebhookClient, parse_allowlist

    # The disposable service has its worker disabled. Exercise the real task
    # handler with a synthetic task, including raw serialization and signing.
    client = GuardedWebhookClient(parse_allowlist(["127.0.0.1"]))
    sender = SimpleNamespace(
        _webhook_client=client, _webhook_manager=WebhookManager(None, [])
    )
    event = WebhookEvent(
        event=WebhookEventType.CONSOLIDATION_COMPLETED,
        bank_id="research",
        operation_id=str(uuid4()),
        status="completed",
        timestamp=datetime.now(UTC),
        data=ConsolidationEventData(),
    )
    task = {
        "url": f"http://127.0.0.1:{port}/hindsight",
        "secret": secret,
        "event_id": event.event_id,
        "event_type": event.event.value,
        "payload": event.model_dump_json(),
    }
    try:
        for _ in range(2):
            await MemoryEngine._handle_webhook_delivery(sender, task)
    finally:
        await client.close()


@contextmanager
def live_updates(cli, profile, vault, root, *, screened=False):
    key = root / "webhook.key"
    secret = secrets.token_hex(32)
    key.write_text(secret + "\n")
    key.chmod(0o600)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [
        cli,
        "--profile",
        profile,
        "sync",
        "--vault",
        vault,
        "--run",
        "--webhook-port",
        str(port),
        "--webhook-secret-file",
        key,
        "--cycles",
        "2" if screened else "3",
    ]
    if screened:
        args.append("--screened")
    with subprocess.Popen(
        args,
        cwd=root,
        env={"HOME": str(root), "PATH": os.defpath, "TMPDIR": str(root)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:

        def read():
            if not select.select([proc.stdout], [], [], 60)[0]:
                raise AssertionError("missing event response")
            line = proc.stdout.readline()
            assert secret.encode() not in line and str(root).encode() not in line
            return json.loads(line)

        def notify():
            asyncio.run(_notify(port, secret))
            status = read()
            assert status["trigger"] == "event" and status["events"] == 1
            assert status["external_spend"] == 0 and status["external_calls"] == 0
            return status

        try:
            initial = read()
            assert initial["trigger"] == "startup" and initial["action"] == "unchanged"
            yield notify
            assert proc.wait(timeout=10) == (2 if screened else 0)
            assert not proc.stderr.read() and not proc.stdout.read()
        finally:
            if proc.poll() is None:
                proc.kill()

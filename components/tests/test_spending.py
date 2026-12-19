"""A synthetic Responses endpoint with an in-process transport, clock and ledger."""

from itertools import count
import json
import pytest
from aclarai import budget
from aclarai.workflow import Held
from aclarai_contracts import Evidence, Inventory, Ref, Scope


def policy(ceiling="1.00"):
    scope = Scope("hindsight", "example", ("synthetic",))
    item = Evidence(
        Ref(scope, "source", "reading", "one"),
        "Pressure rose as the vent shut.",
        tags=scope.tags,
        metadata={"private": "sentinel"},
    )
    return budget.prepare(
        Inventory(scope, (item,)), dict(budget.SAMPLE, ceiling_usd=ceiling)
    )


def response():
    return 200, {
        "status": "completed",
        "usage": {"input_tokens": 203, "output_tokens": 64, "total_tokens": 267},
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "safe result"}],
            }
        ],
    }


@pytest.mark.parametrize(
    "failure", ["disconnect", "no_usage", "billing", "abrupt_exit"]
)
def test_uncertain_is_charged_across_restart(tmp_path, failure):
    manifest, tasks = policy()
    (job,) = tasks
    prompt = tasks[job][-1]
    ledger = budget.Ledger(tmp_path / "ledger", manifest)
    attempts = []

    def send(_):
        attempts.append(True)
        if failure == "disconnect":
            raise ConnectionResetError
        if failure == "abrupt_exit":
            raise SystemExit
        if failure == "billing":
            return 429, {"error": {"code": "insufficient_quota"}}
        _, payload = response()
        del payload["usage"]
        return 200, payload

    with pytest.raises(SystemExit if failure == "abrupt_exit" else Held):
        ledger.invoke(job, prompt, send, tmp_path / "STOP")
    amount = ledger.total()
    assert 0 < amount <= ledger.limit
    ledger.close()
    ledger = budget.Ledger(tmp_path / "ledger", manifest)
    with pytest.raises(Held):
        ledger.invoke(job, prompt, send, tmp_path / "STOP")
    assert len(attempts) == 1 and ledger.total() == amount
    ledger.close()


def test_exhaustion_and_stop(tmp_path):
    manifest, tasks = policy("0.00")
    (job,) = tasks
    ledger = budget.Ledger(tmp_path / "ledger", manifest)
    with pytest.raises(Held, match="ceiling"):
        ledger.invoke(
            job, tasks[job][-1], lambda _: pytest.fail("over budget"), tmp_path / "stop"
        )
    assert ledger.total() == 0
    (tmp_path / "stop").touch()
    with pytest.raises(Held, match="stopped"):
        ledger.invoke(
            job, tasks[job][-1], lambda _: pytest.fail("stopped"), tmp_path / "stop"
        )
    ledger.close()


def test_throttling_and_completed_restart(tmp_path):
    manifest, tasks = policy()
    (job,) = tasks
    prompt = tasks[job][-1]
    assert "sentinel" not in prompt
    queue = iter([(429, {"error": {"code": "rate_limit_exceeded"}}), response()])

    def send(_):
        return next(queue)

    for _ in range(2):
        ledger = budget.Ledger(tmp_path / "ledger", manifest)
        assert (
            ledger.invoke(
                job, prompt, send, tmp_path / "stop", clock=count(0, 60).__next__
            )
            == "safe result"
        )
        assert ledger.total() == 203 * budget.INPUT + 64 * budget.OUTPUT
        ledger.close()


def test_bound_retries(tmp_path):
    manifest, tasks = policy()
    (job,) = tasks
    ledger = budget.Ledger(tmp_path / "ledger", manifest)
    attempts = []

    def throttle(_):
        attempts.append(True)
        return 429, {"error": {"code": "rate_limit_exceeded"}}

    with pytest.raises(Held, match="retry limit"):
        ledger.invoke(
            job,
            tasks[job][-1],
            throttle,
            tmp_path / "stop",
            clock=count(0, 60).__next__,
        )
    assert len(attempts) == 3
    ledger.close()


def test_wire_body_uses_only_vetted_fields(tmp_path, monkeypatch):
    class Local:
        def __init__(self, host, timeout):
            assert host == "api.openai.com" and timeout <= 60

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/v1/responses")
            assert headers["Authorization"] == "Bearer synthetic"
            data = json.loads(body)
            assert data["store"] is False and "tools" not in data
            assert data["input"] == "test"

        def getresponse(self):
            return self

        status = 200

        def read(self, n):
            return json.dumps(response()[1]).encode()

        def close(self):
            pass

    monkeypatch.setattr(budget.http.client, "HTTPSConnection", Local)
    path = tmp_path / "ref"
    path.write_text("synthetic")
    path.chmod(0o600)
    assert budget._request("test", path) == response()

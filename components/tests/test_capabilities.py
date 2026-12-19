import pytest
from aclarai_contracts import Scope
from aclarai.raw import import_source
from aclarai.profile import component


def test_laziness(monkeypatch):
    def fail(*args):
        pytest.fail("attempted raw plugin import")

    monkeypatch.setattr("aclarai.raw.component", fail)
    with pytest.raises(ValueError):
        import_source(
            Scope("hindsight", "experiment"), "id", "raw", "paper", extraction={}
        )


def test_version(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "aclarai.profile.importlib.import_module",
        lambda _: SimpleNamespace(API_VERSION=2),
    )
    with pytest.raises(ValueError):
        component("reasoning", "synthesize")

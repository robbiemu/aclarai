"""No real services, credential reads outside the fixture, or editable-install assumptions."""

import json
import os
import socket
import sys
from contextlib import nullcontext
from importlib import metadata
from types import SimpleNamespace

import pytest
from aclarai import cli, onboarding
from aclarai.profile import Profile


@pytest.fixture
def lab(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        socket.socket,
        "connect",
        lambda *_: pytest.fail("unexpected service connection"),
    )

    def invoke(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["aclarai", *args])
        old = os.umask(0o077)
        try:
            actual = cli.main()
        finally:
            os.umask(old)
        outputs = capsys.readouterr()
        assert "SENTINEL" not in outputs.out + outputs.err
        assert str(tmp_path) not in outputs.out + outputs.err
        assert actual == code, outputs
        return json.loads(outputs.out or outputs.err)

    return invoke


def _expected_version(name):
    return onboarding.compatibility()["distributions"][name]["version"]


@pytest.fixture
def _installed(monkeypatch):
    def version(name):
        if name in {"aclarai-neo4j", "aclarai-claimify"}:
            raise metadata.PackageNotFoundError(name)
        return _expected_version(name)

    monkeypatch.setattr(metadata, "version", version)


def test_synthetic_cost_example_requires_no_profile_or_service(lab, tmp_path):
    result = lab("estimate", "--example")
    assert result["eligible_calls"] == 1
    assert result["authorized_usd"] == "0.00" and result["human_screening_required"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "args,report,code",
    [
        (["backfill"], {"phase": "held", "holds": {"source/E1": "withdrawn"}}, 0),
        (["backfill"], {"phase": "retry"}, 2),
        (["incremental", "--status"], {"phase": "held", "held": 1}, 0),
        (["incremental", "--status"], {"phase": "held", "missing": 2, "held": 0}, 0),
        (["incremental", "--status"], {"phase": "retry"}, 2),
        (["sync", "--vault", "/example"], {"phase": "held"}, 2),
        (["sync", "--vault", "/example"], {"phase": "partial", "held": 0}, 2),
        (["sync", "--vault", "/example"], {"phase": "revoked", "held": 1}, 2),
    ],
)
def test_scan_and_publication_exit_codes(lab, monkeypatch, args, report, code):
    monkeypatch.setattr(cli, "run", lambda _args: report)
    assert lab(*args, code=code) == report


def test_legacy_command_collision_blocks_first_use(lab, tmp_path, monkeypatch):
    original = metadata.distribution
    monkeypatch.setattr(
        metadata,
        "distribution",
        lambda name: object() if name == "aclarai-workspace" else original(name),
    )
    result = lab("init", "--non-interactive", code=2)
    assert result["held"] == "conflicting_legacy_host_use_a_fresh_environment"
    assert lab("doctor", "--offline", code=2)["installation"] == result["held"]
    assert not (tmp_path / ".aclarai").exists()


def test_mixed_installed_versions_cannot_start_work(lab, monkeypatch, tmp_path):
    def installed(name):
        if name == "aclarai-workspace":
            raise metadata.PackageNotFoundError(name)
        return object()

    monkeypatch.setattr(metadata, "distribution", installed)
    monkeypatch.setattr(
        metadata,
        "version",
        lambda name: "1.1.0" if name == "aclarai-editor" else _expected_version(name),
    )
    assert lab("backfill", code=2)["held"] == "incompatible_component_run_doctor"
    assert not (tmp_path / ".aclarai").exists()


def test_explicit_hindsight_offline_private_and_no_overwrite(lab, _installed, tmp_path):
    result = lab("init", "--non-interactive", "--backend", "hindsight", "--tag", "lab")
    assert result["backend"] == "hindsight"
    filename = tmp_path / ".aclarai" / "profile.json"
    p = Profile.load(filename)
    assert p.vault.is_dir() and p.state.is_dir() and p.scope.tags == ("lab",)
    assert p.incorporation and p.connection["pages"]
    for path in [filename, filename.parent, p.state, p.vault]:
        assert not path.stat().st_mode & 0o077
    snapshot = {f: f.stat().st_mtime_ns for f in tmp_path.rglob("*")}
    assert lab("init", "--non-interactive", code=2)["held"] == "workspace_exists"
    offline = lab("doctor", "--offline")
    assert offline["connection"] == "not_checked" and not offline["ready"]
    assert offline["credential"] == "missing"
    assert lab("doctor", code=2)["connection"] == "credential_required"
    assert snapshot == {f: f.stat().st_mtime_ns for f in tmp_path.rglob("*")}


@pytest.mark.parametrize("mode", [0o755, 0o750, 0o711, 0o500])
def test_doctor_rejects_unsafe_state_before_probe(lab, _installed, tmp_path, mode):
    lab("init", "--non-interactive")
    state = tmp_path / ".aclarai/state"
    state.chmod(mode)
    try:
        for flags in (("--offline",), ()):
            report = lab("doctor", *flags, code=2)
            assert report["profile"] == "unsafe_state"
            assert not report["ok"] and not report["ready"]
            assert report["connection"] == "not_checked"
        lab("status", code=2)
        assert not list(state.iterdir()) and state.stat().st_mode & 0o777 == mode
    finally:
        state.chmod(0o700)
    assert lab("doctor", "--offline")["ok"]


def test_doctor_verifies_marker_without_binding_or_restoring(lab, _installed, tmp_path):
    lab("init", "--non-interactive", "--backend", "hindsight")
    root = tmp_path / ".aclarai"
    marker = root / "scratch/.aclarai-scratch"
    assert lab("doctor", "--offline")["ok"]
    assert marker.read_bytes() == b"" and not list((root / "state").iterdir())
    shadow = tmp_path / "shadow"
    os.link(marker, shadow)
    assert lab("doctor", "--offline", code=2)["profile"] == "unsafe_scratch"
    shadow.unlink()
    lab("review")
    original = marker.read_bytes()
    assert original and lab("doctor", "--offline")["ok"]
    marker.write_bytes(b"SENTINEL")
    assert lab("doctor", "--offline", code=2)["profile"] == "unsafe_scratch"
    assert marker.read_bytes() == b"SENTINEL"


def test_guide(lab, _installed, monkeypatch, tmp_path):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    replies = iter(["trial", "tag1,tag2", "http://127.0.0.1:42", "", "no", "no", "no"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))
    lab("init", "--backend", "hindsight")
    p = Profile.load(tmp_path / ".aclarai" / "profile.json")
    assert p.scope.tags == ("tag1", "tag2")
    assert not p.connection["pages"] and not p.incorporation


def test_missing_extra_and_unsafe_file(lab, _installed, tmp_path):
    path = tmp_path / "test-key"
    lab(
        "init",
        "--non-interactive",
        "--backend",
        "hindsight",
        "--no-pages",
        "--token-file",
        str(path),
    )
    assert (
        lab("doctor", "--require", "full", "--offline", code=2)["components"][
            "aclarai-claimify"
        ]
        == "missing"
    )
    path.write_text("SENTINEL")
    path.chmod(0o644)
    assert lab("doctor", code=2)["credential"] == "unsafe"
    path.chmod(0o600)
    assert lab("doctor", "--offline")["credential"] == "present"
    path.unlink()
    path.symlink_to(tmp_path / ".aclarai" / "profile.json")
    assert lab("doctor", code=2)["profile"] == "invalid"


def test_neo4j_selection_without_driver(lab, _installed, tmp_path):
    lab("init", "--non-interactive", "--backend", "neo4j", "--no-incorporation")
    assert not Profile.load(tmp_path / ".aclarai" / "profile.json").incorporation
    assert (
        lab("doctor", "--offline", code=2)["components"]["aclarai-neo4j"] == "missing"
    )


def test_report_broken_versions_without_loading_incompatible_code(
    lab, _installed, monkeypatch
):
    lab("init", "--non-interactive")
    monkeypatch.setattr(metadata, "version", lambda _: "1.2.3-SENTINEL")
    result = lab("doctor", code=2)
    assert result["components"]["aclarai-contracts"] == "incompatible"
    assert not result["ready"]


def test_failed_live_check_redacts_errors(lab, _installed, tmp_path, monkeypatch):
    path = tmp_path / "test-key"
    path.write_text("SENTINEL")
    path.chmod(0o600)
    lab(
        "init",
        "--non-interactive",
        "--backend",
        "hindsight",
        "--no-pages",
        "--token-file",
        str(path),
    )

    def failure():
        raise ValueError("SENTINEL")

    monkeypatch.setattr(
        Profile,
        "connect",
        lambda *_a, **_k: nullcontext(SimpleNamespace(check_connection=failure)),
    )
    assert lab("doctor", code=2)["connection"] == "unavailable"


@pytest.mark.parametrize(
    "args",
    [
        (
            "--backend",
            "hindsight",
            "--base-url",
            "http://user:SENTINEL@127.0.0.1:1234/",
        ),
        ("--backend", "hindsight", "--base-url", "https://example.invalid"),
        ("--backend", "neo4j", "--uri", "bolt://user:SENTINEL@localhost:7687"),
        ("--backend", "neo4j", "--uri", "bolt://server.invalid"),
        ("--backend", "neo4j", "--token-file", "/wrong"),
        ("--password-file", "/wrong"),
        ("--backend", "hindsight", "--token-file", ".aclarai/scratch/key"),
        ("--backend", "hindsight", "--bank", "../invalid"),
        ("--bank", "../invalid"),
    ],
)
def test_unsafe_settings_leave_no_partial_workspace(lab, tmp_path, args):
    lab("init", "--non-interactive", *args, code=2)
    assert not (tmp_path / ".aclarai").exists()


def test_never_marks_an_existing_vault_as_scratch(lab, tmp_path, monkeypatch):
    (tmp_path / ".obsidian").mkdir()
    folder = tmp_path / "nested"
    folder.mkdir()
    monkeypatch.chdir(folder)
    lab("init", "--non-interactive", code=2)
    assert not list(folder.iterdir())


@pytest.mark.parametrize(
    "uri",
    [
        "bolt://remote.invalid:7687",
        "neo4j+ssc://remote.invalid:7687",
        "bolt://127.0.0.1:7687?secret=SENTINEL",
    ],
)
def test_edited_graph_profile_cannot_bypass_transport_rules(
    lab, tmp_path, monkeypatch, uri
):
    lab("init", "--non-interactive", "--backend", "neo4j")
    path = tmp_path / ".aclarai" / "profile.json"
    data = json.loads(path.read_bytes())
    data["connection"]["uri"] = uri
    path.write_text(json.dumps(data))
    monkeypatch.setattr(
        onboarding,
        "_components",
        lambda manifest, _required: dict.fromkeys(manifest["distributions"], "ok"),
    )
    monkeypatch.setattr(
        onboarding, "_credential", lambda _: pytest.fail("credential access")
    )
    assert lab("doctor", "--offline", code=2)["profile"] == "invalid"
    with (
        pytest.raises(ValueError, match="invalid graph connection"),
        Profile.load(path).connect(),
    ):
        pytest.fail("unsafe connection")


def test_reader_can_require_a_specific_list_limit(lab, tmp_path):
    lab(
        "init",
        "--non-interactive",
        "--backend",
        "hindsight",
        "--diagnostic-limit",
        "100",
    )
    assert (
        Profile.load(tmp_path / ".aclarai/profile.json").connection["diagnostic_limit"]
        == 100
    )

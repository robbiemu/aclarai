"""The standalone import panel and full UI must expose identical per-session handlers."""

import importlib

import pytest


@pytest.mark.parametrize("complete", [False, True])
def test_panel_wiring_and_safe_fallbacks(monkeypatch, complete):
    ui = importlib.import_module("aclarai_ui.main")
    monkeypatch.setattr(ui, "create_review_panel", lambda: None)
    monkeypatch.setattr(ui, "create_configuration_panel", lambda: None)
    tracker = ui.ImportStatusTracker()
    target = ui.create_complete_interface if complete else ui.create_import_interface
    panel = target()
    assert any(
        "Conversion runs in memory" in str(getattr(block, "value", ""))
        for block in panel.blocks.values()
    )
    actions = [entry.fn for entry in panel.fns.values() if entry.fn]
    assert len(actions) == 3 and actions[0] is actions[1]
    assert [fn.__name__ for fn in actions] == [
        "safe_real_plugin_orchestrator",
        "safe_real_plugin_orchestrator",
        "safe_clear_import_queue",
    ]
    monkeypatch.setattr(
        ui, "real_plugin_orchestrator", lambda file, status: (file, "ok", status)
    )
    assert actions[0]("synthetic", tracker) == ("synthetic", "ok", tracker)
    message, _, replacement = actions[2](tracker)
    assert message == "Import queue cleared." and replacement is not tracker

    def broken(*_args):
        raise ValueError("example")

    monkeypatch.setattr(ui, "real_plugin_orchestrator", broken)
    monkeypatch.setattr(ui, "clear_import_queue", broken)
    assert actions[1]("file", tracker) == (
        "Error processing file. Please try again.",
        "Processing failed.",
        tracker,
    )
    assert actions[2](tracker) == (
        "Error clearing queue. Please refresh the page.",
        "",
        tracker,
    )


def test_preview_reports_conversion_without_promising_outputs(tmp_path, monkeypatch):
    ui = importlib.import_module("aclarai_ui.main")
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "session.txt"
    source.write_text("Host: Example")
    queue, summary, _ = ui.real_plugin_orchestrator(
        str(source), ui.ImportStatusTracker()
    )
    assert "DefaultPlugin" in queue and "Imported" not in queue
    assert "Preview Summary" in summary
    assert "Used Fallback Plugin:** 1" in summary
    assert "Conversion runs in memory" in summary
    assert "writes no vault files or import log" in summary
    assert "](" not in summary
    assert list(tmp_path.iterdir()) == [source]

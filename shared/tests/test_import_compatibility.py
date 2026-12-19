"""Compatibility contracts for the original service, CLI and plugin paths."""

import json
from hashlib import sha256

import pytest
from aclarai_shared import import_system, plugins
from aclarai_shared.config import PathsConfig, aclaraiConfig
from aclarai_shared.plugin_interface import MarkdownOutput, Plugin


class Transcript(Plugin):
    def can_accept(self, raw_input):
        return raw_input.startswith("REPORT")

    def convert(self, raw_input, path):
        return [
            MarkdownOutput(
                "Test session",
                line,
                {"created_at": "2026-02-03T04:05:06Z", "participants": ["Host"]},
            )
            for line in raw_input.splitlines()[1:]
        ]


def test_import_entrypoints_preserve_distinct_defaults(tmp_path):
    missing = tmp_path / "missing"
    md = MarkdownOutput("", "PLACEHOLDER", {"created_at": "date", "title": "Report"})
    utility = plugins.ensure_defaults(md, missing)
    assert (utility.title, utility.markdown_text) == ("Report", "PLACEHOLDER")
    legacy = import_system.ensure_defaults(md, missing)
    assert (legacy.title, legacy.markdown_text) == (
        "Conversation last modified at date",
        "date",
    )
    unknown = MarkdownOutput("Report", "")
    with pytest.raises(FileNotFoundError):
        plugins.ensure_defaults(unknown, missing)
    assert import_system.ensure_defaults(unknown, missing).metadata["created_at"]


def test_legacy_and_plugin_decoding_contract(tmp_path):
    source = tmp_path / "raw"
    source.write_bytes("REPORT\nHost: café".encode("latin-1"))
    with pytest.raises(UnicodeDecodeError):
        plugins.convert_file_to_markdowns(source, [Transcript()])
    (output,) = import_system.convert_file_to_markdowns(source, [Transcript()])
    assert output.markdown_text == "Host: café"


def test_legacy_tier1_exact_files_and_duplicate_log(tmp_path):
    source = tmp_path / "two sessions.txt"
    source.write_bytes("REPORT\nHost: café\nHost: β".encode())
    config = aclaraiConfig(
        vault_path=str(tmp_path / "out"), paths=PathsConfig(tier1="chats", logs="logs")
    )
    system = import_system.Tier1ImportSystem(config)
    system.add_plugin(Transcript())
    assert system.get_plugin_info()["plugin_order"] == ["Transcript", "DefaultPlugin"]
    expected = [
        tmp_path / "out/chats" / f"2026-02-03_two_sessions_Test_session_{i}.md"
        for i in (1, 2)
    ]
    assert system.import_file(source) == expected
    for file, message in zip(expected, ("café", "β"), strict=True):
        assert file.read_text() == (
            "<!-- aclarai:title=Test session -->\n"
            "<!-- aclarai:created_at=2026-02-03T04:05:06Z -->\n"
            '<!-- aclarai:participants=["Host"] -->\n'
            "<!-- aclarai:message_count=0 -->\n"
            "<!-- aclarai:plugin_metadata={} -->\n\n"
            f"Host: {message}"
        )
    digest = sha256(source.read_bytes()).hexdigest()
    log = json.loads((tmp_path / "out/logs/imported_files.json").read_text())
    assert log["files"][str(source)]["hash"] == digest
    assert log["hashes"][digest]["output_files"] == list(map(str, expected))
    copy = tmp_path / "same"
    copy.write_bytes(source.read_bytes())
    with pytest.raises(import_system.DuplicateDetectionError):
        system.import_file(copy)


def test_service_imports_are_component_aliases():
    import aclarai_import
    import aclarai_shared
    from aclarai_shared import plugin_manager
    from aclarai_shared.plugins.default_plugin import DefaultPlugin

    assert aclarai_shared.DefaultPlugin is DefaultPlugin is aclarai_import.DefaultPlugin
    assert plugin_manager.PluginManager is aclarai_import.PluginManager
    assert plugin_manager.ImportOrchestrator is aclarai_import.ImportOrchestrator
    assert plugin_manager.ImportStatus is aclarai_import.ImportStatus
    assert plugin_manager.ImportResult is aclarai_import.ImportResult
    assert import_system.ImportSystemError is aclarai_import.ImportSystemError
    assert issubclass(
        aclarai_shared.Tier1ImportSystem, aclarai_import.Tier1ImportSystem
    )
    assert (
        import_system.write_file_atomically
        is aclarai_import.import_system.write_file_atomically
    )


def test_cli_local_defaults_and_model_opt_in(tmp_path, monkeypatch):
    import sys
    from unittest.mock import Mock

    from aclarai_shared.scripts import import_cli

    source = tmp_path / "unstructured.txt"
    source.write_text("unstructured")
    destination = tmp_path / "output"
    config = aclaraiConfig(openai_api_key="synthetic-placeholder")
    monkeypatch.setattr(import_cli, "load_config", Mock(return_value=config))
    model = Mock()
    model.complete.return_value.text = "NO_CONVERSATION"
    configured = Mock(return_value=plugins.DefaultPlugin(model))
    monkeypatch.setattr(import_cli, "configured_default_plugin", configured)
    argv = ["import_cli", "--file", str(source), "--vault-path", str(destination)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as result:
        import_cli.main()
    assert result.value.code == 0
    configured.assert_not_called()
    assert not destination.exists()
    monkeypatch.setattr(sys, "argv", [*argv, "--use-configured-model"])
    with pytest.raises(SystemExit) as result:
        import_cli.main()
    assert result.value.code == 0
    configured.assert_called_once_with(config)
    model.complete.assert_called_once()
    assert not destination.exists()


def test_cli_named_plugin(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from aclarai_import import plugin_manager
    from aclarai_shared.scripts import import_cli

    source = tmp_path / "report"
    source.write_text("REPORT\nHost: Test")
    output = tmp_path / "out"
    monkeypatch.setattr(import_cli, "load_config", Mock(return_value=aclaraiConfig()))
    monkeypatch.setattr(
        plugin_manager,
        "entry_points",
        Mock(
            return_value=[SimpleNamespace(name="test-plugin", load=lambda: Transcript)]
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "import_cli",
            "--file",
            str(source),
            "--vault-path",
            str(output),
            "--trust-plugin",
            "test-plugin",
        ],
    )
    with pytest.raises(SystemExit) as result:
        import_cli.main()
    assert result.value.code == 0
    assert (output / "conversations/2026-02-03_report_Test_session.md").exists()


def test_legacy_model_wiring_honors_yaml_prompt(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    from aclarai_shared.plugins.default_plugin import configured_default_plugin
    from aclarai_shared.utils import prompt_loader

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prompt_loader, "_default_loader", None)
    custom = tmp_path / "settings/prompts/conversation_extraction.yaml"
    custom.parent.mkdir(parents=True)
    custom.write_text('template: "Test prompt {input_text}"\n')
    fake_module = ModuleType("llama_index.llms.openai")
    fake_module.OpenAI = Mock()
    fake_module.OpenAI.return_value.complete.return_value.text = "NO_CONVERSATION"
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)
    config = aclaraiConfig()
    with pytest.raises(ValueError):
        configured_default_plugin(config)
    fake_module.OpenAI.assert_not_called()
    config.openai_api_key = "synthetic-placeholder"
    config.model.fallback_plugin = "test-model"
    assert (
        configured_default_plugin(config).convert("unstructured", tmp_path / "source")
        == []
    )
    fake_module.OpenAI.assert_called_once_with(
        api_key="synthetic-placeholder", model="test-model"
    )
    fake_module.OpenAI.return_value.complete.assert_called_once_with(
        "Test prompt unstructured"
    )

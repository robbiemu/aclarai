"""Public plugin interfaces must be usable from both package names."""

import inspect

import aclarai_import
import pytest
from aclarai_shared.plugin_interface import MarkdownOutput, Plugin, UnknownFormatError


def test_legacy_imports_share_identity():
    assert Plugin is aclarai_import.Plugin
    assert UnknownFormatError is aclarai_import.UnknownFormatError
    assert MarkdownOutput is aclarai_import.MarkdownOutput


def test_metadata_can_be_omitted_or_provided():
    output = MarkdownOutput("Title", "Body")
    assert output.metadata is None
    assert (output.title, output.markdown_text) == ("Title", "Body")
    metadata = {"participants": ["alice", "bob"], "message_count": 2}
    assert MarkdownOutput("Title", "Body", metadata).metadata == metadata


def test_plugin_requires_both_methods():
    assert inspect.isabstract(Plugin)
    assert Plugin.__abstractmethods__ == {"can_accept", "convert"}
    with pytest.raises(TypeError):
        Plugin()
    assert list(inspect.signature(Plugin.can_accept).parameters) == [
        "self",
        "raw_input",
    ]
    assert list(inspect.signature(Plugin.convert).parameters) == [
        "self",
        "raw_input",
        "path",
    ]


def test_legacy_exception_matches_component_failure():
    with pytest.raises(UnknownFormatError, match="unknown"):
        raise aclarai_import.UnknownFormatError("unknown")

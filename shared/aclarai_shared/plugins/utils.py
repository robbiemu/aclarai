"""Compatibility exports for legacy registry-based conversion."""

from aclarai_import.plugin_interface import MarkdownOutput, Plugin, UnknownFormatError
from aclarai_import.plugins.utils import convert_file_to_markdowns, ensure_defaults

__all__ = [
    "MarkdownOutput",
    "Plugin",
    "UnknownFormatError",
    "convert_file_to_markdowns",
    "ensure_defaults",
]

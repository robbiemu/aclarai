"""Adapt the application's legacy configuration to the standalone Tier 1 importer."""

from aclarai_import.import_system import (
    DuplicateDetectionError,
    ImportSystemError,
    calculate_file_hash,
    convert_file_to_markdowns,
    ensure_defaults,
    format_tier1_markdown,
    generate_output_filename,
    is_duplicate_import,
    record_import,
    write_file_atomically,
)
from aclarai_import.import_system import Tier1ImportSystem as _Tier1ImportSystem
from aclarai_import.plugin_interface import MarkdownOutput, Plugin, UnknownFormatError
from aclarai_import.plugin_manager import (
    ImportOrchestrator,
    ImportStatus,
    PluginManager,
)

from .config import aclaraiConfig, load_config

__all__ = [
    "DuplicateDetectionError",
    "ImportSystemError",
    "Tier1ImportSystem",
    "calculate_file_hash",
    "convert_file_to_markdowns",
    "ensure_defaults",
    "format_tier1_markdown",
    "generate_output_filename",
    "is_duplicate_import",
    "record_import",
    "write_file_atomically",
    "MarkdownOutput",
    "Plugin",
    "UnknownFormatError",
    "ImportOrchestrator",
    "ImportStatus",
    "PluginManager",
]


class Tier1ImportSystem(_Tier1ImportSystem):
    """Retain the service constructor and optional environment-based config."""

    def __init__(
        self,
        config: aclaraiConfig | None = None,
        *,
        plugin_manager: PluginManager | None = None,
    ):
        self.config = config or load_config(validate=False)
        super().__init__(
            self.config.vault_path,
            tier1=self.config.paths.tier1,
            logs=self.config.paths.logs,
            plugin_manager=plugin_manager,
        )

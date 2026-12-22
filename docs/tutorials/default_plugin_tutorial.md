# Test the legacy fallback parser

For complete Markdown vaults, follow the [chat export guide](../chat-exports.md). This example shows how the older Tier 1 plugin attempts a local conversion with the default client installed.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from aclarai_import import ImportOrchestrator, ImportStatus, PluginManager

with TemporaryDirectory() as directory:
    path = Path(directory) / "trial.txt"
    path.write_text("Alex: Which site?\nLee: The west lawn.", encoding="utf-8")
    result = ImportOrchestrator(PluginManager()).import_file(path)
    assert result.status == ImportStatus.SUCCESS
    assert result.plugin_used == "DefaultPlugin"
    assert len(result.conversion_outputs) == 1
```

The built-in fallback tries a single selected ChatGPT mapping, speaker lines and timestamped `ENTRY` lines. It can return no conversation. This permissive parser may skip unmatched lines. Confirm the result before saving. The separate `aclarai import` command checks complete records and reports unsupported positions.

A named third-party converter or supplied completion model can access raw text. The [registry guide](../guides/plugin_system_guide.md) explains how to select trusted converters. A model is optional and can incur charges.

# Legacy format plugins

The current [chat importer](../chat-exports.md) validates selected exports directly. For callers of the older Tier 1 service, [aclarai-import](https://github.com/robbiemu/aclarai-import) supplies a separate plugin registry and conversion interface. The host keeps compatibility imports under `aclarai_shared`.

## Register a format

A plugin receives the full input text and the selected path. Run only trusted code on material approved for that code. The following synthetic example runs in memory with the default client installed.

```python
from pathlib import Path
from aclarai_import import MarkdownOutput, Plugin, PluginManager

class Example(Plugin):
    def can_accept(self, raw_input):
        return raw_input == "EXAMPLE"

    def convert(self, raw_input, path):
        return [MarkdownOutput(title="Example", markdown_text="A short exchange.")]

manager = PluginManager()
manager.register_plugin(Example())
plugin = manager.find_accepting_plugin("EXAMPLE")
assert isinstance(plugin, Example)
assert plugin.convert("EXAMPLE", Path("trial.txt"))[0].title == "Example"
```

For an installed plugin, declare a name in its own `pyproject.toml`.

```toml
[project.entry-points."aclarai.plugins"]
my_custom_plugin = "my_plugin.plugin:MyCustomPlugin"
```

A caller must select that name with `PluginManager(trusted_plugins=["my_custom_plugin"])`. Loading an entry point executes its module and constructor. Installed packages alone never enable discovery. The manager skips missing, duplicate or invalid entries. It tries selected plugins in order before the built-in fallback. Check the actual converter used.

## Preview and save separately

`ImportOrchestrator(manager).import_file(path)` returns an `ImportResult`. Inspect `status`, `message`, `plugin_used` and `conversion_outputs`. Success means a conversion exists in memory. A skipped file can be unsupported or generated. Error details can contain paths, so keep them private.

For actual first-level files, use the [Tier 1 writing example](../tutorials/tier1_import_tutorial.md). A [built-in parser](../tutorials/default_plugin_tutorial.md) handles known text locally. A model fallback requires a supplied completion implementation and independent approval for the data and cost.

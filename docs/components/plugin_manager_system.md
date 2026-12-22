# Format selection for legacy services

The [aclarai-import registry](https://github.com/robbiemu/aclarai-import) belongs to the Tier 1 conversion path. The default [export-to-vault workflow](../chat-exports.md) uses its own strict, local parser.

## Selection and results

`PluginManager()` supplies the built-in `DefaultPlugin`. A caller may register an explicit instance with `register_plugin` or supply a list of trusted entry point names to the constructor. It tries the first matching converter in registration order. The fallback runs last. Generated or reviewed input carrying recognized markers is excluded before selection. A missing marker does not prove a file is safe to process.

Inspect `get_plugins()` for the order, `get_plugin_metadata()` for class and module names and `get_plugin_count()` for the number of registered entries. Loading a third-party entry point executes Python code. An explicitly injected completion model can transmit raw text. Neither is part of the default setup.

`ImportOrchestrator` reports an in-memory `ImportResult`. Check the status and converted outputs before handing original files to the independent Tier 1 writer. Avoid forwarding logged paths and diagnostic text outside the trusted environment.

- [Register a synthetic converter](../guides/plugin_system_guide.md)
- [Try the local fallback](../tutorials/default_plugin_tutorial.md)
- [Write first-level Markdown with a disposable example](../tutorials/tier1_import_tutorial.md)

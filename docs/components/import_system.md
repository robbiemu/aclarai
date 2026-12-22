# Two ways to handle a conversation export

For the installed client, use [chat imports](../chat-exports.md). The host calls `aclarai_import.parse_chats` for complete attributed records, builds local previews and publishes an owned Markdown folder. No third-party parser runs.

## Legacy Tier 1 service

The [aclarai-import library](https://github.com/robbiemu/aclarai-import) also maintains the older service interfaces.

| Interface | Responsibility |
| --- | --- |
| `PluginManager` | Try registered instances or explicitly trusted entry points before the built-in fallback |
| `ImportOrchestrator` | Report in-memory conversion status and outputs for the UI |
| `Tier1ImportSystem` | Check duplicates, write first-level Markdown without replacing occupied names and record paths locally |

A successful UI preview never guarantees a file was saved. The writer returns actual paths. Verify the full output and duplicate log after an interruption. Logged paths, source hashes and generated conversation notes can be sensitive.

Use the [plugin guide](../guides/plugin_system_guide.md) and [isolated writing example](../tutorials/tier1_import_tutorial.md). Services can still invoke `aclarai_shared.scripts.import_cli` after [staging their dependencies](../../release/README.md#legacy-service-development). Model fallback and installed format plugins are opt-in. The legacy writer and the current chat publisher require separate destinations.

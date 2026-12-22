# aclarai Vault Watcher

> **Legacy service.** The [chat client](../../README.md) runs independently. Use the [service development guide](../../release/README.md#legacy-service-development) before working on this deployment.

This service monitors the Obsidian vault (or specified directory) for changes to Markdown files. It detects new, modified, or deleted files and emits notifications or triggers actions to keep the rest of the aclarai system synchronized with the vault's content.

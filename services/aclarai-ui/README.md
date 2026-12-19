# aclarai UI

This service provides the user interface for the aclarai project using the Gradio framework. This legacy panel previews conversions in memory. It does not publish Tier 1 files. See the [client guide](../../components/README.md) for the reviewed Markdown workflow.

## Utility Scripts

The `aclarai_ui/util/` directory contains standalone scripts for development and testing of specific UI components. First [stage the verified service dependencies](../../release/README.md) in an isolated checkout. Run these commands from its root.

### Configuration Panel Launcher

-   **Script:** `aclarai_ui/util/config_launcher.py`
-   **Purpose:** Launches the Configuration Panel as a standalone Gradio application on `http://localhost:7861`. This is useful for testing the config UI without running the full aclarai stack.
-   **Usage:**
    ```bash
    uv run --frozen --package aclarai-ui launch-config
    ```

### Import Panel Launcher

-   **Script:** `aclarai_ui/util/import_panel_launcher.py` 
-   **Purpose:** Launches the main Import Panel as a standalone Gradio application on `http://localhost:7860`. This allows for focused testing of the file import workflow.
-   **Usage:**
    ```bash
    uv run --frozen --package aclarai-ui launch-import-panel
    ```

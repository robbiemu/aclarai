"""Check installed entry points without importing Gradio or running a server."""

import ast
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path


def test_packaged_launchers() -> None:
    scripts = {
        ep.name: ep
        for ep in distribution("aclarai-ui").entry_points
        if ep.group == "console_scripts"
    }
    assert {"aclarai-ui", "launch-config", "launch-import-panel"} <= scripts.keys()

    # Resolve the top-level package only, including in editable workspace installs.
    package = find_spec("aclarai_ui")
    assert package and package.origin
    for script in scripts.values():
        root, *parts = script.module.split(".")
        assert root == package.name
        source = Path(package.origin).parent.joinpath(*parts).with_suffix(".py")
        assert source.is_file(), f"Unpackaged target for {script.name}: {script.module}"
        functions = {
            node.name
            for node in ast.parse(source.read_bytes()).body
            if isinstance(node, ast.FunctionDef)
        }
        assert script.attr in functions

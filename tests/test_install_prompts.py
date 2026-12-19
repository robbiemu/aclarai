"""
Tests for the install_prompts command-line utility.
These tests verify that the prompt installation functionality works correctly
in various scenarios, including Docker-like environments.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def temp_workspace():
    """Create a temporary workspace for testing prompt installation."""
    with tempfile.TemporaryDirectory() as temp_dir:
        workspace = Path(temp_dir)
        # Create a mock project structure
        prompts_dir = workspace / "prompts"
        prompts_dir.mkdir()
        yield workspace


@pytest.fixture
def install_script_path():
    """Get the path to the install_prompts.py script."""
    return (
        Path(__file__).parent.parent
        / "services"
        / "aclarai-core"
        / "install"
        / "install_prompts.py"
    )


def test_install_prompts_script_exists(install_script_path):
    """Test that the install_prompts.py script exists in the correct location."""
    assert install_script_path.exists(), (
        f"Install script not found at {install_script_path}"
    )
    assert install_script_path.is_file(), "Install script should be a file"
    # Verify it's executable
    import stat

    mode = install_script_path.stat().st_mode
    assert mode & stat.S_IXUSR, "Install script should be executable"


def test_install_prompts_help_message(install_script_path, tmp_path):
    """Require the installed interpreter to load the command outside the tree."""
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(install_script_path), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert "Install default prompt templates for aclarai" in result.stdout
    for flag in ("--force", "--all", "--prompts-dir", "--template"):
        assert flag in result.stdout


def test_install_script_structure_and_imports(install_script_path):
    """Test that the install script has correct structure and imports."""
    content = install_script_path.read_text()
    # Verify shebang
    assert content.startswith("#!/usr/bin/env python3")
    # Verify key imports
    assert "import argparse" in content
    assert "from pathlib import Path" in content
    # Verify it attempts to import the right functions
    assert "install_default_prompt" in content
    assert "install_all_default_prompts" in content
    # Verify argument parser setup
    assert "parser = argparse.ArgumentParser" in content
    assert "--force" in content
    assert "--all" in content
    assert "--prompts-dir" in content
    assert "--template" in content
    # Verify main function exists (account for return type annotation)
    assert "def main():" in content
    assert 'if __name__ == "__main__":' in content


def test_install_script_path_resolution(install_script_path, tmp_path):
    """A missing installation must fail closed with the supported recovery path."""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(install_script_path), "--all"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert "aclarai_shared" in result.stderr
    assert "Stage the legacy wheels" in result.stderr
    assert "uv sync --frozen --all-packages" in result.stderr
    assert "pip install -e" not in result.stderr
    assert not list(tmp_path.iterdir())


def test_docker_file_location_structure():
    """Test that the install script is in the expected location for Docker builds."""
    script_path = (
        Path(__file__).parent.parent
        / "services"
        / "aclarai-core"
        / "install"
        / "install_prompts.py"
    )
    # Verify the directory structure makes sense for Docker
    aclarai_core_dir = script_path.parent.parent
    assert aclarai_core_dir.name == "aclarai-core"
    assert (aclarai_core_dir / "Dockerfile").exists()
    # The install directory should be in the aclarai-core service
    assert script_path.parent.name == "install"
    # Should be able to reach shared from this location
    shared_dir = script_path.parent.parent.parent.parent / "shared"
    assert shared_dir.exists()
    assert (shared_dir / "aclarai_shared").exists()


def test_prompt_install_preserves_changes_until_forced(install_script_path, tmp_path):
    target = tmp_path / "custom"
    args = [
        sys.executable,
        "-I",
        "-B",
        str(install_script_path),
        "--prompts-dir",
        str(target),
    ]

    def invoke(*options):
        return subprocess.run(
            [*args, *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout

    assert "Installed" in invoke()
    prompt = target / "conversation_extraction.yaml"
    original = prompt.read_bytes()
    assert original
    prompt.write_bytes(b"local customization")
    assert "already exists" in invoke("--template", "conversation_extraction")
    assert prompt.read_bytes() == b"local customization"
    assert "Installed" in invoke("--all", "--force")
    assert prompt.read_bytes() == original
    assert len(list(target.glob("*.yaml"))) == 10

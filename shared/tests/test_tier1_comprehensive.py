"""
Test fixtures and golden file tests for the Tier 1 import system.
"""

import csv
import json
import re
import tempfile
from pathlib import Path
from unittest.mock import Mock

from aclarai_shared.config import PathsConfig, aclaraiConfig
from aclarai_shared.import_system import Tier1ImportSystem
from aclarai_shared.plugin_manager import PluginManager
from aclarai_shared.plugins.default_plugin import DefaultPlugin


def test_various_conversation_formats():
    """Test import system with different conversation formats."""
    # Test cases with expected conversation count
    test_cases = [
        # Simple speaker format
        ("alice: Hello\nbob: Hi there!", 1),
        # ENTRY format
        ("ENTRY [10:00] alice >> Hello\nENTRY [10:01] bob >> Hi!", 1),
        # Mixed with metadata
        (
            """SESSION_ID: abc123
TOPIC: Daily standup
alice: How's the project going?
bob: Making good progress!""",
            1,
        ),
        # Empty file
        ("", 0),
        # No conversation patterns
        ("This is just some random text\nwithout any conversation patterns.", 0),
        # Complex conversation
        (
            """alice: Let's discuss the quarterly results
bob: Sure, the numbers look good
alice: Revenue is up 15% from last quarter
charlie: What about expenses?
bob: Expenses stayed flat, so profit margins improved
alice: Excellent! Let's schedule a board presentation""",
            1,
        ),
    ]
    with tempfile.TemporaryDirectory() as temp_dir:
        vault_dir = Path(temp_dir) / "vault"
        config = aclaraiConfig(
            vault_path=str(vault_dir), paths=PathsConfig(tier1="tier1", logs="logs")
        )
        system = Tier1ImportSystem(config)
        for i, (content, expected_convs) in enumerate(test_cases):
            test_file = Path(temp_dir) / f"test_{i}.txt"
            test_file.write_text(content)
            output_files = system.import_file(test_file)
            assert len(output_files) == expected_convs, f"Unexpected count in case {i}"
            for output_file in output_files:
                _verify_tier1_format_compliance(output_file.read_text(), test_file.name)


def test_atomic_write_safety():
    """Test that atomic writes work correctly under various conditions."""
    with tempfile.TemporaryDirectory() as temp_dir:
        vault_dir = Path(temp_dir) / "vault"
        config = aclaraiConfig(
            vault_path=str(vault_dir), paths=PathsConfig(tier1="tier1", logs="logs")
        )
        system = Tier1ImportSystem(config)
        # Create a conversation file
        test_file = Path(temp_dir) / "atomic_test.txt"
        test_file.write_text("alice: Testing atomic writes\nbob: This should be safe")
        # Import the file
        output_files = system.import_file(test_file)
        assert len(output_files) == 1
        output_file = output_files[0]
        original_content = output_file.read_text()
        print("✓ Original import successful")
        # Verify no temporary files are left behind
        temp_files = list(output_file.parent.glob(".*tmp*"))
        assert len(temp_files) == 0, f"Found temporary files: {temp_files}"
        print("✓ No temporary files left behind")
        # Verify file content is complete
        assert "alice: Testing atomic writes" in original_content
        assert "<!-- aclarai:id=blk_" in original_content
        assert "^blk_" in original_content
        print("✓ File content is complete and properly formatted")


def test_filename_generation():
    """Test filename generation for various scenarios."""
    with tempfile.TemporaryDirectory() as temp_dir:
        vault_dir = Path(temp_dir) / "vault"
        config = aclaraiConfig(
            vault_path=str(vault_dir), paths=PathsConfig(tier1="tier1", logs="logs")
        )
        system = Tier1ImportSystem(config)
        # Test with special characters in source filename
        test_file = Path(temp_dir) / "chat export (2024-06-09).txt"
        test_file.write_text("alice: Hello\nbob: Hi")
        output_files = system.import_file(test_file)
        output_filename = output_files[0].name
        print(f"Generated filename: {output_filename}")
        # Should start with date
        assert re.match(r"^\d{4}-\d{2}-\d{2}_", output_filename)
        # Should contain source name (with special chars converted to underscores)
        assert "chat_export__2024-06-09_" in output_filename
        # Should end with .md
        assert output_filename.endswith(".md")
        print("✓ Filename generation handles special characters correctly")


def test_multiple_conversations_from_single_file():
    """Test handling when a single file contains multiple conversations (future feature)."""
    # For now, the default plugin creates one conversation per file
    # But test the system can handle multiple MarkdownOutput objects
    with tempfile.TemporaryDirectory() as temp_dir:
        vault_dir = Path(temp_dir) / "vault"
        config = aclaraiConfig(
            vault_path=str(vault_dir), paths=PathsConfig(tier1="tier1", logs="logs")
        )
        system = Tier1ImportSystem(config)
        # Create a longer conversation that might be split in the future
        test_file = Path(temp_dir) / "long_chat.txt"
        test_file.write_text("""alice: Let's start the meeting
bob: Sounds good
alice: First topic is budget
bob: We're on track
alice: Great! Next topic is timeline
bob: We might need an extension
alice: Let's discuss that offline""")
        output_files = system.import_file(test_file)
        # Currently should produce 1 conversation
        assert len(output_files) == 1
        content = output_files[0].read_text()
        # Verify all messages are included
        assert "Let's start the meeting" in content
        assert "discuss that offline" in content
        # Count block IDs to verify all messages have them
        block_ids = content.count("<!-- aclarai:id=blk_")
        message_count = int(content.split("aclarai:message_count=")[1].split(" -->")[0])
        assert block_ids == message_count
        print(
            f"✓ Single conversation with {message_count} messages and {block_ids} block IDs"
        )


def test_import_log_functionality():
    """Test the import logging system in detail."""
    with tempfile.TemporaryDirectory() as temp_dir:
        vault_dir = Path(temp_dir) / "vault"
        config = aclaraiConfig(
            vault_path=str(vault_dir), paths=PathsConfig(tier1="tier1", logs="logs")
        )
        system = Tier1ImportSystem(config)
        # Import first file
        file1 = Path(temp_dir) / "chat1.txt"
        file1.write_text("alice: First conversation\nbob: Yes indeed")
        system.import_file(file1)
        # Import second file with same content but different path (should be duplicate)
        file2 = Path(temp_dir) / "different_dir"
        file2.mkdir()
        file2_path = file2 / "chat1_copy.txt"
        file2_path.write_text(
            "alice: First conversation\nbob: Yes indeed"
        )  # Same content, different path
        try:
            system.import_file(file2_path)
            raise AssertionError("Should have detected duplicate based on content hash")
        except Exception as e:
            assert "duplicate" in str(e).lower()
        # Import third file with same path as file1 but different content
        file2_samepath = Path(temp_dir) / "chat2.txt"
        file2_samepath.write_text(
            "alice: First conversation\nbob: Yes indeed"
        )  # Same content, different filename
        try:
            system.import_file(file2_path)
            raise AssertionError("Should have detected duplicate based on content hash")
        except Exception as e:
            assert "duplicate" in str(e).lower()
        try:
            system.import_file(file2_samepath)
            raise AssertionError("Should have detected duplicate based on content hash")
        except Exception as e:
            assert "duplicate" in str(e).lower()
        # Import third file with different content
        file3 = Path(temp_dir) / "chat3.txt"
        file3.write_text("alice: Different conversation\nbob: Absolutely")
        system.import_file(file3)
        # Check import log
        log_file = vault_dir / config.paths.logs / "imported_files.json"
        assert log_file.exists()
        with open(log_file) as f:
            log_data = json.load(f)
        # Should have 2 entries (file1 and file3, file2 was duplicate)
        assert len(log_data["hashes"]) == 2
        assert len(log_data["files"]) == 2
        # Check that file paths are recorded
        assert str(file1) in log_data["files"]
        assert str(file3) in log_data["files"]
        assert (
            str(file2_path) not in log_data["files"]
        )  # Was duplicate, shouldn't be logged
        assert (
            str(file2_samepath) not in log_data["files"]
        )  # Was duplicate, shouldn't be logged
        print(
            "✓ Import logging tracks files and detects duplicates correctly (content-based, path-independent)"
        )


def _check_golden_file(system: Tier1ImportSystem, source: Path) -> None:
    expected_file = source.parent.parent / "expected_outputs" / f"{source.stem}.md"
    expected = expected_file.read_text(encoding="utf-8")
    [output] = system.import_file(source)
    actual = output.read_text(encoding="utf-8")
    _verify_tier1_format_compliance(actual, source.name)
    _compare_tier1_structure(actual, expected, source.name)
    _compare_metadata_structure(
        _extract_metadata(actual), _extract_metadata(expected), source.name
    )

    def messages(text: str) -> list[str]:
        return [
            line
            for line in text.splitlines()
            if line.strip() and not line.startswith(("<!--", "^"))
        ]

    assert messages(actual) == messages(expected)


def test_golden_file_format_compliance():
    """Compare locally recognized speaker and ENTRY exports with tracked examples."""
    inputs = (
        Path(__file__).resolve().parents[2]
        / "tests/fixtures/tier1_conversion_examples/inputs"
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        system = Tier1ImportSystem(aclaraiConfig(vault_path=temp_dir))
        for filename in ("plain_text_chat.txt", "unrecognized_format.xyz"):
            _check_golden_file(system, inputs / filename)


def test_csv_golden_file_with_injected_completion():
    """CSV needs an explicit converter. Exercise the fallback with a local stub."""
    source = (
        Path(__file__).resolve().parents[2]
        / "tests/fixtures/tier1_conversion_examples/inputs/generic_tabular_export.csv"
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        config = aclaraiConfig(vault_path=temp_dir)
        assert Tier1ImportSystem(config).import_file(source) == []
        with source.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        response = {
            "title": "Synthetic team discussion",
            "participants": sorted({row["user_name"] for row in rows}),
            "messages": [
                {"speaker": row["user_name"], "text": row["message"]} for row in rows
            ],
            "metadata": {"source_format": "csv"},
        }
        completion = Mock()
        completion.complete.return_value.text = json.dumps(
            {"conversations": [response]}
        )
        plugins = PluginManager(fallback=DefaultPlugin(completion))
        _check_golden_file(Tier1ImportSystem(config, plugin_manager=plugins), source)
        completion.complete.assert_called_once()
        assert (
            source.read_text(encoding="utf-8") in completion.complete.call_args.args[0]
        )


def test_golden_file_metadata_consistency():
    """Verify metadata and block structure on a known conversation."""
    with tempfile.TemporaryDirectory() as temp_dir:
        source = _create_simple_test_file(Path(temp_dir))
        system = Tier1ImportSystem(
            aclaraiConfig(vault_path=str(Path(temp_dir) / "vault"))
        )
        [output] = system.import_file(source)
        actual = output.read_text(encoding="utf-8")
        _verify_tier1_format_compliance(actual, source.name)
        metadata = _extract_metadata(actual)
        _verify_metadata_structure(metadata, source.name)
        assert metadata["message_count"] == 6
        assert metadata["participants"] == ["alice", "bob"]


def _create_simple_test_file(directory: Path) -> Path:
    """Create a simple test file that works with current pattern matching."""
    content = """alice: Hello, how are you today?
bob: I'm doing great, thanks for asking!
alice: Let's discuss our project status.
bob: Sure! I've completed the initial phase.
alice: Excellent work! What's next?
bob: I'll move on to the testing phase."""
    test_file = directory / "golden_test_simple.txt"
    test_file.write_text(content)
    return test_file


def _verify_tier1_format_compliance(content: str, filename: str):
    """Verify that content follows Tier 1 format requirements."""
    required_patterns = [
        ("title metadata", r"<!-- aclarai:title=.+? -->"),
        ("created_at metadata", r"<!-- aclarai:created_at=.+? -->"),
        ("participants metadata", r"<!-- aclarai:participants=\[.+?\] -->"),
        ("message_count metadata", r"<!-- aclarai:message_count=\d+ -->"),
        ("plugin_metadata", r"<!-- aclarai:plugin_metadata=\{.+?\} -->"),
        ("block ID format", r"<!-- aclarai:id=blk_[a-z0-9]{6} ver=1 -->"),
        ("anchor format", r"\^blk_[a-z0-9]{6}"),
    ]
    for pattern_name, pattern in required_patterns:
        if not re.search(pattern, content):
            raise AssertionError(f"{filename}: Missing or invalid {pattern_name}")
    # Verify block ID and anchor consistency
    block_ids = re.findall(r"<!-- aclarai:id=blk_([a-z0-9]{6}) ver=1 -->", content)
    anchors = re.findall(r"\^blk_([a-z0-9]{6})", content)
    if set(block_ids) != set(anchors):
        raise AssertionError(f"{filename}: Block IDs and anchors don't match")
    if len(block_ids) != len(set(block_ids)):
        raise AssertionError(f"{filename}: Duplicate block IDs found")


def _verify_metadata_structure(metadata: dict, filename: str):
    """Verify metadata structure meets golden file standards."""
    required_fields = ["title", "participants", "message_count", "plugin_metadata"]
    for field in required_fields:
        if field not in metadata:
            raise AssertionError(
                f"{filename}: Missing required metadata field: {field}"
            )
    # Verify participants is a list
    if not isinstance(metadata.get("participants"), list):
        raise AssertionError(f"{filename}: Participants should be a list")
    # Verify message_count is numeric
    if not isinstance(metadata.get("message_count"), int):
        raise AssertionError(f"{filename}: Message count should be an integer")


def _compare_tier1_structure(actual: str, expected: str, filename: str):
    """Compare the structure and format of Tier 1 Markdown, ignoring dynamic content."""
    # Check metadata section presence
    required_metadata = [
        ("title metadata", "<!-- aclarai:title="),
        ("created_at metadata", "<!-- aclarai:created_at="),
        ("participants metadata", "<!-- aclarai:participants="),
        ("message_count metadata", "<!-- aclarai:message_count="),
        ("plugin_metadata", "<!-- aclarai:plugin_metadata="),
    ]
    for check_name, pattern in required_metadata:
        if pattern not in actual:
            raise AssertionError(f"{filename}: Missing {check_name}")
    # Check block annotations presence
    block_checks = [
        ("block ID comments", "<!-- aclarai:id=blk_"),
        ("anchor references", "^blk_"),
        ("version numbers", " ver=1 -->"),
    ]
    for check_name, pattern in block_checks:
        if pattern not in actual:
            raise AssertionError(f"{filename}: Missing {check_name}")
    # Compare number of messages (block count should match expected pattern)
    actual_blocks = len(re.findall(r"<!-- aclarai:id=blk_", actual))
    expected_blocks = len(re.findall(r"<!-- aclarai:id=blk_", expected))
    if actual_blocks != expected_blocks:
        raise AssertionError(
            f"{filename}: Block count mismatch - actual: {actual_blocks}, expected: {expected_blocks}"
        )
    # Compare speaker message format (extract and count speakers)
    actual_speakers = _extract_speakers(actual)
    expected_speakers = _extract_speakers(expected)
    if len(actual_speakers) != len(expected_speakers):
        raise AssertionError(
            f"{filename}: Speaker count mismatch - actual: {actual_speakers}, expected: {expected_speakers}"
        )


def _extract_metadata(content: str) -> dict:
    """Extract metadata from Tier 1 Markdown content."""
    metadata = {}
    # Extract title
    title_match = re.search(r"<!-- aclarai:title=(.+?) -->", content)
    if title_match:
        metadata["title"] = title_match.group(1)
    # Extract participants
    participants_match = re.search(r"<!-- aclarai:participants=(.+?) -->", content)
    if participants_match:
        try:
            metadata["participants"] = json.loads(participants_match.group(1))
        except json.JSONDecodeError:
            metadata["participants"] = participants_match.group(1)
    # Extract message count
    count_match = re.search(r"<!-- aclarai:message_count=(\d+) -->", content)
    if count_match:
        metadata["message_count"] = int(count_match.group(1))
    # Extract plugin metadata
    plugin_match = re.search(r"<!-- aclarai:plugin_metadata=(.+?) -->", content)
    if plugin_match:
        try:
            metadata["plugin_metadata"] = json.loads(plugin_match.group(1))
        except json.JSONDecodeError:
            metadata["plugin_metadata"] = plugin_match.group(1)
    return metadata


def _extract_speakers(content: str) -> list:
    """Extract speaker names from conversation content."""
    speakers = []
    lines = content.split("\n")
    for line in lines:
        line = line.strip()
        if ":" in line and not line.startswith("<!--") and not line.startswith("^"):
            speaker = line.split(":")[0].strip()
            if speaker and speaker not in speakers:
                speakers.append(speaker)
    return speakers


def _compare_metadata_structure(actual: dict, expected: dict, filename: str):
    """Compare metadata structure, allowing for reasonable differences in values."""
    # Title should exist in both
    if "title" not in actual:
        raise AssertionError(f"{filename}: Missing title in actual metadata")
    # Participants should have same count if both exist
    if "participants" in expected and "participants" in actual:
        actual_count = (
            len(actual["participants"])
            if isinstance(actual["participants"], list)
            else 0
        )
        expected_count = (
            len(expected["participants"])
            if isinstance(expected["participants"], list)
            else 0
        )
        if actual_count != expected_count:
            raise AssertionError(
                f"{filename}: Participant count mismatch - actual: {actual_count}, expected: {expected_count}"
            )
    # Message count should match if both exist
    if (
        "message_count" in expected
        and "message_count" in actual
        and actual["message_count"] != expected["message_count"]
    ):
        raise AssertionError(
            f"{filename}: Message count mismatch - actual: {actual['message_count']}, expected: {expected['message_count']}"
        )
    # Plugin metadata should exist
    if "plugin_metadata" not in actual:
        raise AssertionError(f"{filename}: Missing plugin_metadata in actual")


if __name__ == "__main__":
    print("=== Running Tier 1 Import System Tests ===\n")
    test_various_conversation_formats()
    print("\n" + "=" * 50)
    test_atomic_write_safety()
    print("\n" + "=" * 50)
    test_filename_generation()
    print("\n" + "=" * 50)
    test_multiple_conversations_from_single_file()
    print("\n" + "=" * 50)
    test_import_log_functionality()
    print("\n" + "=" * 50)
    print("\n=== Golden File Tests ===")
    test_golden_file_format_compliance()
    test_csv_golden_file_with_injected_completion()
    print("\n" + "=" * 30)
    test_golden_file_metadata_consistency()
    print("\n=== All tests completed! ===")

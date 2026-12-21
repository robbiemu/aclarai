# Write legacy Tier 1 files in a temporary directory

Use [chat publication](../chat-exports.md) if you want transcripts with digests and topic links. This example is for a service that still consumes first-level Markdown files and a duplicate log. The default 0.4.0 client includes the library.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from aclarai_import import Tier1ImportSystem

with TemporaryDirectory() as directory:
    root = Path(directory).resolve()
    source = root / "trial.txt"
    source.write_text("Alex: Which site?\nLee: The west lawn.", encoding="utf-8")
    writer = Tier1ImportSystem(root / "output")
    files = writer.import_file(source)
    assert len(files) == 1
    assert "west lawn" in files[0].read_text(encoding="utf-8")
```

The writer returns a list of actual paths. Each output is installed without replacing an occupied name. It may add a suffix. Keep the input separate from the destination. Use physical paths, a single writer and a filesystem that supports hard links. A partial batch and a duplicate log can disagree after a crash. Inspect all output before retrying.

See the [format plugin guide](../guides/plugin_system_guide.md) and the [legacy service setup](../../release/README.md#legacy-service-development) for integration details.

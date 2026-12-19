"""Keep the legacy boolean write result while using the shared atomic writer."""

import logging
from pathlib import Path

from ..import_system import write_file_atomically

logger = logging.getLogger(__name__)


def try_write_file(filepath: Path, content: str) -> bool:
    """For legacy generated files only. Reviewed publication uses Publisher."""
    try:
        write_file_atomically(filepath, content)
    except Exception:
        logger.exception("Atomic write failed for %s", filepath)
        return False
    return True

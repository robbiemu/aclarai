#!/usr/bin/env python3
"""Compatibility entry point for the original development script."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aclarai_ui.util.import_panel_launcher import main

if __name__ == "__main__":
    sys.exit(main())

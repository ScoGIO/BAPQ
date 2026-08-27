"""Make the source-style ``main`` directory importable during tests."""

import sys
from pathlib import Path


MAIN_DIR = Path(__file__).resolve().parents[1] / "main"
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

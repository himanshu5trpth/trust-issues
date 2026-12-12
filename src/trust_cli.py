"""Direct launcher wrapper for Trust Issues (`trust`)."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trust_issues.cli import main

if __name__ == "__main__":
    sys.exit(main())

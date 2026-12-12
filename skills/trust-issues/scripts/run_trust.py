"""Helper script to run Trust Issues from any skill directory."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CLI = ROOT / "src" / "trust_cli.py"


def main() -> int:
    cmd = [sys.executable, str(CLI), *sys.argv[1:]]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())

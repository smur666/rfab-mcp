"""Launcher that does not require the package to be installed.

Usage:
  C:\\workspace\\rfab-mcp\\.venv\\Scripts\\python.exe C:\\workspace\\rfab-mcp\\run_server.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Put src/ on sys.path so `import rfab_mcp` works without pip install -e .
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rfab_mcp.server import main  # noqa: E402

if __name__ == "__main__":
    main()

"""CP5 step 3: V1 vs V3 prompt experiment. A dry run unless --execute-live is given.

Usage (PowerShell, from the project root):

    venv\\Scripts\\python.exe scripts\\cp5_tag_experiment.py [--pilot]

All logic lives in app/rag/tag_experiment_cli.py; this file only makes the project importable.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.tag_experiment_cli import main

if __name__ == "__main__":
    raise SystemExit(main())

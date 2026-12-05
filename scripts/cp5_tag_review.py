"""CP5 step 7: blind review of a finished experiment run, and the unblinded report.

Usage (PowerShell, from the project root; the directories must exist):

    venv\\Scripts\\python.exe scripts\\cp5_tag_review.py prepare --run-dir D:\\run ^
        --review-dir D:\\review --key-dir D:\\key
    venv\\Scripts\\python.exe scripts\\cp5_tag_review.py report --run-dir D:\\run ^
        --review-dir D:\\review --key-dir D:\\key --report-dir D:\\report

All logic lives in app/rag/tag_experiment_review.py; this file only makes the project
importable.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.tag_experiment_review import main

if __name__ == "__main__":
    raise SystemExit(main())

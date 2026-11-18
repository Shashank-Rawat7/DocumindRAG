"""Run the C9.7 Groq smoke test. Preflight only unless --execute-live is given.

Usage (PowerShell, from the project root, with DATABASE_URL pointing at the scratch database in THIS
process only, GROQ_API_KEY and CHAT_DAILY_TOKEN_LIMIT set in the process environment, LangSmith tracing off):

    venv\\Scripts\\python.exe scripts\\c97_chat_smoke.py --database documind_c97_smoke ^
        --out-dir D:\\DocuMindBackups\\c9_7_smoke
    venv\\Scripts\\python.exe scripts\\c97_chat_smoke.py --database documind_c97_smoke ^
        --out-dir D:\\DocuMindBackups\\c9_7_smoke --execute-live

All logic lives in app/rag/chat_smoke_cli.py; this file only makes the project importable.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.chat_smoke_cli import main

if __name__ == "__main__":
    raise SystemExit(main())

"""Put `src/` on the import path, so the scripts run without an editable install.

Imported for its side effect only. `uv run python scripts/train.py` puts `scripts/` on
`sys.path`, not `src/`, and asking a reader to remember `PYTHONPATH` to reproduce a
result is a good way to not have the result reproduced.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

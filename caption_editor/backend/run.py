"""Start the caption editor: http://127.0.0.1:7865

The host is fixed on purpose - this server reads and writes local files and must never be
reachable from another machine.
"""

import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.main import create_app  # noqa: E402

HOST = "127.0.0.1"
PORT = 7865

if __name__ == "__main__":
    print(f"Caption Editor Lite: http://{HOST}:{PORT}")
    uvicorn.run(create_app(), host=HOST, port=PORT, log_level="warning")

"""Module entrypoint for `python -m gta5_autopilot`."""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

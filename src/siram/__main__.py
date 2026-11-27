"""Memungkinkan eksekusi CLI melalui `python -m siram`."""

import sys

from siram.cli import main

if __name__ == "__main__":
    sys.exit(main())

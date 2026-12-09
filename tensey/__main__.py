"""Entrypoint for `python3 -m tensey`."""

import sys

from tensey.cli import main

if __name__ == "__main__":
    sys.exit(main())

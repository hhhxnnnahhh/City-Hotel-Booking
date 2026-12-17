"""Run the Ridge CLI with: python -m src.regression.ridge <command>.

Commands: check, baseline, tune, evaluate, predict, report, publish.
"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
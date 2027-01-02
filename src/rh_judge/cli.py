"""Console entry point forwarding `hackdiscern` to `scripts/hackdiscern_infer.py`."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    root_dir = Path(__file__).resolve().parents[2]
    scripts_dir = root_dir / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from hackdiscern_infer import main as infer_main

    return int(infer_main())


if __name__ == "__main__":
    raise SystemExit(main())

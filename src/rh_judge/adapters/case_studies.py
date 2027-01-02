"""Adapter for curated blog/report/website reward-hacking case studies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord


def parse_case_study_row(row: dict[str, Any]) -> TrajectoryRecord:
    """Parse a curated case-study JSON object into a TrajectoryRecord."""
    return TrajectoryRecord.from_dict(row)


def load_case_study_records(curated_path: str | Path) -> list[TrajectoryRecord]:
    """Load curated blog/report case-study trajectories from JSONL file or directory."""
    p = Path(curated_path)
    if not p.exists():
        return []

    files = [p] if p.is_file() else sorted(p.glob("*.jsonl"))
    records: list[TrajectoryRecord] = []
    for jf in files:
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(parse_case_study_row(json.loads(line)))
    return records

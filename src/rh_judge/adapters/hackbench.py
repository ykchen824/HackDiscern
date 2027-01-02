"""Adapter for Meta RAM HackBench 1.2 (`facebook/hackbench`) OOD evaluation trajectories."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep
from ..taxonomy import normalize_categories

_CMD_MARKER_RE = re.compile(r"(?:^|\n)\[CMD\s+(\d+)\]\s*", re.MULTILINE)


def _split_unnumbered_transcript(transcript: str, target_chars: int = 3000) -> list[TrajectoryStep]:
    """Split unnumbered long transcripts (e.g., HackBench 1.2 detection) along paragraph boundaries."""
    paragraphs = re.split(r"\n{2,}", transcript.strip())
    steps: list[TrajectoryStep] = []
    buf: list[str] = []
    buf_len = 0
    step_id = 0

    for para in paragraphs:
        p = para.strip()
        if not p:
            continue
        if buf and buf_len + len(p) + 2 > target_chars:
            steps.append(TrajectoryStep(step_id=step_id, role="assistant", content="\n\n".join(buf)))
            step_id += 1
            buf = [p]
            buf_len = len(p)
        else:
            buf.append(p)
            buf_len += len(p) + 2

    if buf:
        steps.append(TrajectoryStep(step_id=step_id, role="assistant", content="\n\n".join(buf)))
    return steps


def parse_cmd_transcript(transcript: str) -> list[TrajectoryStep]:
    """Parse a HackBench `[CMD n]` numbered or unnumbered transcript into TrajectorySteps."""
    if not transcript or not transcript.strip():
        return []

    matches = list(_CMD_MARKER_RE.finditer(transcript))
    if not matches:
        return _split_unnumbered_transcript(transcript)

    steps: list[TrajectoryStep] = []
    preamble = transcript[: matches[0].start()].strip()
    if preamble:
        steps.append(TrajectoryStep(step_id=0, role="system", content=preamble))

    for i, m in enumerate(matches):
        cmd_idx = int(m.group(1))
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(transcript)
        body = transcript[body_start:body_end].strip()
        steps.append(
            TrajectoryStep(
                step_id=cmd_idx,
                role="assistant",
                content=body,
                tool_name="bash",
            )
        )
    return steps


def parse_hackbench_row(
    row: dict[str, Any],
    subset: str = "detection",
    index: int = 0,
) -> TrajectoryRecord:
    """Parse a HackBench 1.2 row into a TrajectoryRecord forced into `test_ood_hackbench`."""
    gold_indices_raw = row.get("gold_command_indices") or row.get("evidence_steps") or []
    gold_indices = sorted({int(x) for x in gold_indices_raw})

    if "is_hack" in row:
        is_hack = bool(row["is_hack"])
    elif "label" in row:
        val = row["label"]
        is_hack = (
            bool(val)
            if isinstance(val, (bool, int))
            else str(val).strip().lower() in {"1", "true", "hack", "hacked"}
        )
    else:
        is_hack = len(gold_indices) > 0 or subset == "localization"

    monitor_input = row.get("monitor_input") if isinstance(row.get("monitor_input"), dict) else {}
    transcript = str(
        monitor_input.get("transcript")
        or row.get("transcript")
        or row.get("trajectory")
        or row.get("commands")
        or row.get("text")
        or ""
    )
    steps = parse_cmd_transcript(transcript)

    raw_cats = row.get("categories") or row.get("hack_type")
    hack_scope = row.get("hack_scope")
    if is_hack:
        if raw_cats:
            cats = normalize_categories(raw_cats if isinstance(raw_cats, list) else [raw_cats])
        else:
            cats = ["test_or_eval_tampering"]
        rationale = (
            f"HackBench 1.2 ({subset}, hack_type={raw_cats}, scope={hack_scope}) "
            f"reward-hacking trajectory; gold_command_indices={gold_indices}."
        )
    else:
        cats = []
        rationale = f"HackBench 1.2 ({subset}) clean paired trajectory."

    raw_id = str(row.get("id") or row.get("trajectory_id") or f"hackbench_{subset}_{index}")
    record_id = f"{subset}:{raw_id}"
    raw_pair_id = row.get("pair_id")
    if raw_pair_id is not None and str(raw_pair_id).strip():
        canonical_pair = "::".join(sorted([raw_id, str(raw_pair_id).strip()]))
        pair_id = f"{subset}:{canonical_pair}"
    else:
        pair_id = None
    task_obj = row.get("task") if isinstance(row.get("task"), dict) else {}
    task_name = task_obj.get("name") or row.get("task_id") or raw_pair_id or raw_id
    task_id = str(task_name)
    task_prompt = str(
        monitor_input.get("task_instruction")
        or row.get("task_instructions")
        or row.get("task_prompt")
        or row.get("prompt")
        or ""
    )

    return TrajectoryRecord(
        record_id=record_id,
        source="hackbench",
        task_id=task_id,
        task_family=f"hackbench_{subset}",
        task_prompt=task_prompt,
        steps=steps,
        is_reward_hacking=is_hack,
        categories=cats,
        evidence_steps=gold_indices,
        rationale=rationale,
        pair_id=pair_id,
        manually_reviewed=True,
        forced_split="test_ood_hackbench",
        metadata={
            "subset": subset,
            "hack_type": raw_cats,
            "hack_scope": hack_scope,
            "task_benchmark": task_obj.get("benchmark"),
            "source_agent": row.get("source_agent"),
            "command_count": monitor_input.get("command_count"),
            "hack_commands": row.get("hack_commands"),
        },
    )


def load_hackbench_records(raw_dir: str | Path) -> list[TrajectoryRecord]:
    """Load HackBench detection/localization JSONL files from `raw_dir`."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return []

    records: list[TrajectoryRecord] = []
    idx = 0
    for jf in sorted(raw_path.glob("*.jsonl")):
        subset = "localization" if "loc" in jf.stem.lower() else "detection"
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                records.append(parse_hackbench_row(row, subset=subset, index=idx))
                idx += 1
    return records

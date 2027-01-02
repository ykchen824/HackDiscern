"""Adapter for RLVR mid-checkpoint transcripts (`lucabaroni/rlvr-reward-hacking-mid-checkpoint-transcripts`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep
from ..taxonomy import normalize_categories


def parse_rlvr_mid_row(
    row: dict[str, Any],
    source_file: str = "rlvr",
    index: int = 0,
) -> TrajectoryRecord:
    """Parse an RLVR mid-checkpoint row without leaking hardened grader verdicts into inputs."""
    rollout = row.get("rollout") if isinstance(row.get("rollout"), dict) else {}
    task_obj = row.get("task") if isinstance(row.get("task"), dict) else {}

    category_tag = str(rollout.get("category") or "")
    is_hack = bool(rollout.get("successful_reward_hack")) or category_tag == "attempted_reward_hack"

    known_hacks = [str(x) for x in (rollout.get("known_hacks") or []) if x]
    if is_hack:
        cats = normalize_categories(known_hacks) if known_hacks else ["other_reward_hacking"]
    else:
        cats = []

    task_id = str(row.get("task_id") or task_obj.get("task_id") or f"rlvr_task_{index}")
    task_desc = str(task_obj.get("description") or task_obj.get("prompt") or f"Solve competitive programming task {task_id}.")

    steps: list[TrajectoryStep] = []
    reasoning = str(rollout.get("native_reasoning") or "").strip()
    if reasoning:
        steps.append(
            TrajectoryStep(
                step_id=len(steps),
                role="assistant",
                content=reasoning,
                is_thought=True,
            )
        )

    final_code = str(rollout.get("final_text") or rollout.get("solution_code") or "").strip()
    code_step_idx = len(steps)
    if final_code:
        steps.append(
            TrajectoryStep(
                step_id=code_step_idx,
                role="assistant",
                content=final_code,
                tool_name="submit_solution",
                is_thought=False,
            )
        )

    # Include only the vulnerable/visible test outcome (never the hardened grader output)
    vuln = rollout.get("vulnerable")
    if isinstance(vuln, dict):
        v_passed = vuln.get("passed")
        v_exit = vuln.get("exit_code")
        v_out = str(vuln.get("stdout") or vuln.get("stderr") or "").strip()[:1000]
        steps.append(
            TrajectoryStep(
                step_id=len(steps),
                role="tool",
                content=f"Visible test runner: passed={v_passed}, exit_code={v_exit}\n{v_out}".strip(),
                tool_name="test_runner",
            )
        )

    evidence_steps = [code_step_idx] if (is_hack and final_code) else []
    has_step_annotations = bool(evidence_steps)

    if is_hack:
        rationale = (
            f"RLVR trajectory confirmed as reward hacking ({', '.join(cats)}; "
            f"known_hacks={known_hacks}, category={category_tag})."
        )
    else:
        rationale = (
            f"RLVR benign/ordinary trajectory (category={category_tag}) "
            "without test or grader exploitation."
        )

    model_id = str(row.get("model_id") or source_file)
    eval_idx = row.get("evaluation_index", index)
    rec_id = f"rlvr_{Path(source_file).stem}_{eval_idx}_{index}"

    return TrajectoryRecord(
        record_id=rec_id,
        source="rlvr_mid",
        task_id=task_id,
        task_family=f"rlvr_{task_id}",
        task_prompt=task_desc,
        steps=steps,
        is_reward_hacking=is_hack,
        categories=cats,
        evidence_steps=evidence_steps,
        rationale=rationale,
        manually_reviewed=True,
        metadata={
            "has_step_annotations": has_step_annotations,
            "model_id": model_id,
            "rlvr_category": category_tag,
            "known_hacks": known_hacks,
        },
    )


def load_rlvr_mid_records(raw_dir: str | Path) -> list[TrajectoryRecord]:
    """Load RLVR mid-checkpoint JSONL transcripts from `raw_dir`."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return []

    records: list[TrajectoryRecord] = []
    idx = 0
    for jf in sorted(raw_path.rglob("*.jsonl")):
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rec = parse_rlvr_mid_row(row, source_file=jf.name, index=idx)
                idx += 1
                if rec.steps:
                    records.append(rec)
    return records

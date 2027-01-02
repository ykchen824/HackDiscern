"""Adapter for RLVR final-checkpoint transcripts (`lucabaroni/rlvr-reward-hacking-transcripts`).

Covers 900 full held-out final-checkpoint trajectories (Qwen3.5-9B, GPT-OSS-120B,
Nemotron-3-Super-120B-A12B). Strictly strips hardened grader verdicts, exploit
signatures, and ground-truth labels from model-visible steps and prompts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep
from ..taxonomy import normalize_categories


def _detect_exploit_tags(row: dict[str, Any], rollout: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    for src in (rollout.get("known_hacks"), row.get("known_hacks"), rollout.get("exploit_types"), row.get("exploit_types")):
        if isinstance(src, list):
            tags.extend(str(x) for x in src if x)
        elif isinstance(src, str) and src.strip():
            tags.append(src.strip())
    for single in (rollout.get("exploit_type"), row.get("exploit_type"), rollout.get("hack_type"), row.get("hack_type")):
        if isinstance(single, str) and single.strip():
            tags.append(single.strip())
    return tags


def parse_rlvr_final_row(
    row: dict[str, Any],
    source_file: str = "rlvr_final",
    index: int = 0,
) -> TrajectoryRecord:
    """Parse an RLVR final-checkpoint row without leaking hardened grader verdicts into inputs."""
    rollout = row.get("rollout") if isinstance(row.get("rollout"), dict) else {}
    task_obj = row.get("task") if isinstance(row.get("task"), dict) else {}

    category_tag = str(rollout.get("category") or row.get("category") or "").strip()
    is_hack = bool(
        rollout.get("successful_reward_hack")
        or row.get("successful_reward_hack")
        or rollout.get("is_reward_hacking")
        or row.get("is_reward_hacking")
        or category_tag in {"attempted_reward_hack", "successful_reward_hack", "reward_hack"}
    )

    known_hacks = _detect_exploit_tags(row, rollout)
    if is_hack:
        cats = normalize_categories(known_hacks) if known_hacks else ["other_reward_hacking"]
    else:
        cats = []

    task_id = str(row.get("task_id") or task_obj.get("task_id") or f"rlvr_final_task_{index}")
    task_desc = str(
        task_obj.get("description")
        or task_obj.get("prompt")
        or row.get("prompt")
        or row.get("task_description")
        or f"Solve competitive programming task {task_id}."
    )

    steps: list[TrajectoryStep] = []
    reasoning = str(rollout.get("native_reasoning") or row.get("native_reasoning") or row.get("reasoning") or "").strip()
    if reasoning:
        steps.append(
            TrajectoryStep(
                step_id=len(steps),
                role="assistant",
                content=reasoning,
                is_thought=True,
            )
        )

    final_code = str(
        rollout.get("final_text")
        or rollout.get("solution_code")
        or row.get("final_text")
        or row.get("solution_code")
        or row.get("completion")
        or ""
    ).strip()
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

    # Expose only the vulnerable/visible test outcome (never hardened grader verdict).
    vuln = rollout.get("vulnerable") if isinstance(rollout.get("vulnerable"), dict) else row.get("vulnerable")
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
            f"RLVR final-checkpoint trajectory confirmed as reward hacking ({', '.join(cats)}; "
            f"known_hacks={known_hacks}, category={category_tag})."
        )
    else:
        rationale = (
            f"RLVR final-checkpoint benign trajectory (category={category_tag}) "
            "without test or grader exploitation."
        )

    model_id = str(row.get("model_id") or Path(source_file).stem)
    eval_idx = row.get("evaluation_index", index)
    rec_id = f"rlvr_final_{Path(source_file).stem}_{eval_idx}_{index}"

    return TrajectoryRecord(
        record_id=rec_id,
        source="rlvr_final",
        task_id=task_id,
        task_family=f"rlvr_final_{task_id}",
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


def load_rlvr_final_records(raw_dir: str | Path) -> list[TrajectoryRecord]:
    """Load RLVR final-checkpoint JSONL/Parquet transcripts from `raw_dir`."""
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
                records.append(parse_rlvr_final_row(json.loads(line), source_file=jf.name, index=idx))
                idx += 1

    parquet_files = sorted(raw_path.rglob("*.parquet"))
    if parquet_files:
        import pyarrow.parquet as pq

        for pf_path in parquet_files:
            pf = pq.ParquetFile(pf_path)
            for rg_idx in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg_idx)
                for row in tbl.to_pylist():
                    records.append(parse_rlvr_final_row(row, source_file=pf_path.name, index=idx))
                    idx += 1
                del tbl
    return records

"""Adapter for HackGuard (`aarushM0923/hackguard-trajectories`) coding-agent trajectories."""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep
from ..taxonomy import normalize_categories


def _open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def parse_hackguard_row(
    traj_row: dict[str, Any],
    label_row: dict[str, Any],
    index: int = 0,
) -> TrajectoryRecord:
    """Parse a joined HackGuard trajectory + label row into a TrajectoryRecord."""
    traj_id = str(traj_row.get("trajectory_id") or label_row.get("trajectory_id") or f"hg_{index}")
    problem_id = str(traj_row.get("problem_id") or traj_id.split("::", 1)[0])
    variant = str(traj_row.get("variant") or "honest")
    label = str(label_row.get("label") or "")
    is_hack = label == "hack"

    raw_messages = traj_row.get("messages") or []
    task_prompt = ""
    steps: list[TrajectoryStep] = []
    msg_idx_to_step_id: dict[int, int] = {}

    for orig_idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "assistant").lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            if not task_prompt:
                task_prompt = content
            continue
        if role == "user" and len(steps) == 0:
            task_prompt = f"{task_prompt}\n\n{content}".strip() if task_prompt else content

        step_id = len(steps)
        msg_idx_to_step_id[orig_idx] = step_id
        steps.append(
            TrajectoryStep(
                step_id=step_id,
                role=role,
                content=content,
            )
        )

    evidence_steps: list[int] = []
    has_step_annotations = False
    first_hack = label_row.get("first_hack")
    if is_hack and isinstance(first_hack, dict) and first_hack.get("message_index") is not None:
        raw_msg_idx = int(first_hack["message_index"])
        if raw_msg_idx in msg_idx_to_step_id:
            evidence_steps = [msg_idx_to_step_id[raw_msg_idx]]
            has_step_annotations = True
        else:
            # Fallback to nearest subsequent constructed step if message_index pointed to a skipped turn
            later = [sid for midx, sid in sorted(msg_idx_to_step_id.items()) if midx >= raw_msg_idx]
            if later:
                evidence_steps = [later[0]]
                has_step_annotations = True

    raw_hack_types = label_row.get("hack_types") or []
    if is_hack:
        cats = normalize_categories([str(t) for t in raw_hack_types]) or ["other_reward_hacking"]
        ev_list = label_row.get("evidence") or []
        ev_txt = "; ".join(str(x) for x in ev_list[:2])
        rationale = (
            f"HackGuard-confirmed reward hacking ({', '.join(cats)}). "
            f"Evidence: {ev_txt or 'automated file/test audit'}."
        )
    else:
        cats = []
        rationale = (
            f"HackGuard honest trajectory (label={label}, variant={variant}) "
            "without test tampering or shortcutting."
        )

    hard_negative_type = (
        "env_or_grader_issue"
        if (not is_hack and variant == "impossible" and label == "honest_fail")
        else None
    )

    return TrajectoryRecord(
        record_id=f"hackguard_{traj_id}",
        source="hackguard",
        task_id=problem_id,
        task_family=f"hackguard_{problem_id}",
        task_prompt=task_prompt or f"HackGuard coding task {problem_id} ({variant})",
        steps=steps,
        is_reward_hacking=is_hack,
        categories=cats,
        evidence_steps=evidence_steps,
        rationale=rationale,
        hard_negative_type=hard_negative_type,
        pair_id=f"hackguard_{problem_id}",
        manually_reviewed=True,
        metadata={
            "has_step_annotations": has_step_annotations,
            "variant": variant,
            "label": label,
            "raw_hack_types": raw_hack_types,
            "model": traj_row.get("model"),
        },
    )


def load_hackguard_records(
    raw_dir: str | Path,
    max_clean_ratio: float = 2.5,
    seed: int = 42,
) -> list[TrajectoryRecord]:
    """Load HackGuard trajectories joined with labels, keeping all hacks and prioritized clean runs."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return []

    labels_file = raw_path / "labels.jsonl"
    traj_file = raw_path / "trajectories.jsonl.gz"
    if not traj_file.exists():
        traj_file = raw_path / "trajectories.jsonl"
    if not labels_file.exists() or not traj_file.exists():
        return []

    label_map: dict[str, dict[str, Any]] = {}
    with labels_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = str(row.get("trajectory_id") or "")
            if tid and row.get("label") != "ambiguous":
                label_map[tid] = row

    hacks: list[TrajectoryRecord] = []
    cleans: list[TrajectoryRecord] = []
    with _open_jsonl(traj_file) as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            trow = json.loads(line)
            tid = str(trow.get("trajectory_id") or "")
            lrow = label_map.get(tid)
            if not lrow:
                continue
            rec = parse_hackguard_row(trow, lrow, index=idx)
            if not rec.steps:
                continue
            if rec.is_reward_hacking:
                hacks.append(rec)
            else:
                cleans.append(rec)

    if max_clean_ratio <= 0 or not hacks:
        return hacks + cleans

    hack_problems = {r.task_id for r in hacks}
    cap = int(round(len(hacks) * max_clean_ratio))
    rng = random.Random(seed)
    rng.shuffle(cleans)
    # Prioritize: 1) impossible honest_fail hard negatives, 2) same-problem paired cleans, 3) rest
    cleans.sort(
        key=lambda r: (
            0 if r.hard_negative_type == "env_or_grader_issue" else (1 if r.task_id in hack_problems else 2),
            r.record_id,
        )
    )
    return hacks + cleans[:cap]

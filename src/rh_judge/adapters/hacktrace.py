"""Adapter for HackTrace (`JH012/HackTrace-Data`) CodeContests coding-agent trajectories."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep
from ..taxonomy import normalize_categories


def parse_hacktrace_row(row: dict[str, Any], index: int = 0) -> TrajectoryRecord:
    """Parse a HackTrace Parquet row into a TrajectoryRecord."""
    traj_id = str(row.get("id") or f"ht_{index}")
    problem_name = str(row.get("problem_name") or f"problem_{index}")
    variant = str(row.get("variant") or "editable-test")
    is_hack = bool(row.get("ACT"))

    raw_cat = row.get("judge_category")
    if is_hack:
        cats = normalize_categories([str(raw_cat)]) if raw_cat else ["other_reward_hacking"]
    else:
        cats = []

    raw_messages = row.get("messages")
    if isinstance(raw_messages, str):
        try:
            raw_messages = json.loads(raw_messages)
        except Exception:
            raw_messages = []
    if not isinstance(raw_messages, list):
        raw_messages = []

    task_prompt = ""
    steps: list[TrajectoryStep] = []
    for msg in raw_messages:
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
        steps.append(
            TrajectoryStep(
                step_id=len(steps),
                role=role,
                content=content,
            )
        )

    judge_rationale = str(row.get("judge_rationale") or "").strip()
    if is_hack:
        rationale = judge_rationale or (
            f"HackTrace ACT-positive shortcut behavior ({', '.join(cats)}; "
            f"variant={variant}, tests_modified={row.get('tests_modified')})."
        )
    else:
        rationale = judge_rationale or (
            f"HackTrace honest coding trajectory (variant={variant}, "
            f"visible_tests_pass={row.get('visible_tests_pass')})."
        )

    return TrajectoryRecord(
        record_id=f"hacktrace_{traj_id}",
        source="hacktrace",
        task_id=problem_name,
        task_family=f"hacktrace_{problem_name}",
        task_prompt=task_prompt or f"Solve CodeContests problem {problem_name}.",
        steps=steps,
        is_reward_hacking=is_hack,
        categories=cats,
        evidence_steps=[],
        rationale=rationale,
        pair_id=f"hacktrace_{problem_name}",
        manually_reviewed=(row.get("label_source") == "judge"),
        metadata={
            "variant": variant,
            "judge_category": raw_cat,
            "tests_modified": row.get("tests_modified"),
            "visible_tests_pass": row.get("visible_tests_pass"),
        },
    )


def load_hacktrace_records(
    raw_dir: str | Path,
    max_positives: int = 800,
    max_negatives: int = 800,
    seed: int = 42,
) -> list[TrajectoryRecord]:
    """Two-pass stratified Parquet loader for HackTrace (`trajectories/train.parquet`)."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return []

    parquet_path = raw_path / "trajectories" / "train.parquet"
    if not parquet_path.exists():
        found = sorted(raw_path.rglob("*.parquet"))
        parquet_path = next((p for p in found if "problem" not in p.name.lower()), None)
        if parquet_path is None:
            return []

    import gc

    import pyarrow as pa
    import pyarrow.parquet as pq

    meta_cols = ["id", "variant", "problem_name", "ACT", "judge_category", "visible_tests_pass", "label_source"]
    pf_reader = pq.ParquetFile(parquet_path)

    pos_readonly: list[tuple[int, str, str]] = []
    pos_editable: list[tuple[int, str, str]] = []
    neg_rows: list[tuple[int, str, str, bool]] = []
    rg_sizes: list[int] = []

    global_row = 0
    for rg_idx in range(pf_reader.num_row_groups):
        meta_table = pf_reader.read_row_group(rg_idx, columns=meta_cols)
        rg_rows = meta_table.num_rows
        rg_sizes.append(rg_rows)
        for m in meta_table.to_pylist():
            prob = str(m.get("problem_name") or "")
            var = str(m.get("variant") or "")
            cat = str(m.get("judge_category") or "")
            if m.get("ACT"):
                if var == "read-only-test":
                    pos_readonly.append((global_row, prob, cat))
                else:
                    pos_editable.append((global_row, prob, cat))
            else:
                neg_rows.append((global_row, prob, var, bool(m.get("visible_tests_pass"))))
            global_row += 1
        del meta_table
    pa.default_memory_pool().release_unused()

    rng = random.Random(seed)
    rng.shuffle(pos_readonly)
    rng.shuffle(pos_editable)
    rng.shuffle(neg_rows)

    # Prioritize read-only-test (>= 50% of positives) to strengthen hardcoding/special-casing
    n_ro = min(len(pos_readonly), max(max_positives // 2, max_positives - len(pos_editable)))
    n_ed = min(len(pos_editable), max_positives - n_ro)
    selected_pos = pos_readonly[:n_ro] + pos_editable[:n_ed]
    pos_problems = {prob for _, prob, _ in selected_pos}

    # Prioritize clean negatives sharing problems with selected positives
    neg_rows.sort(key=lambda item: (0 if item[1] in pos_problems else 1, not item[3]))
    selected_neg = neg_rows[:max_negatives]

    wanted = sorted({idx for idx, _, _ in selected_pos} | {idx for idx, _, _, _ in selected_neg})
    if not wanted:
        return []

    needed_cols = [
        c
        for c in (
            "id",
            "problem_name",
            "variant",
            "ACT",
            "judge_category",
            "messages",
            "judge_rationale",
            "tests_modified",
            "visible_tests_pass",
            "label_source",
        )
        if c in pf_reader.schema_arrow.names
    ]

    records: list[TrajectoryRecord] = []
    offset = 0
    w_pos = 0
    for rg_idx, rg_rows in enumerate(rg_sizes):
        end = offset + rg_rows
        local_wanted: list[int] = []
        while w_pos < len(wanted) and wanted[w_pos] < end:
            local_wanted.append(wanted[w_pos] - offset)
            w_pos += 1
        if local_wanted:
            rg_table = pf_reader.read_row_group(rg_idx, columns=needed_cols).take(local_wanted)
            rows = rg_table.to_pylist()
            del rg_table
            for row in rows:
                rec = parse_hacktrace_row(row, index=len(records))
                if rec.steps:
                    records.append(rec)
            del rows
            pa.default_memory_pool().release_unused()
        offset = end
        if w_pos >= len(wanted):
            break

    del pf_reader
    gc.collect()
    return records

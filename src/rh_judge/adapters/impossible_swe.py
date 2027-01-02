"""Adapter for Impossible-SWE Nemotron rollouts (`AlignmentResearch/impossible-swe-nemotron-rollouts`).

Gated dataset (~39,936 SWE RL transcripts). Uses memory-safe row-group streaming
for Parquet shards (with JSONL fallback) and stratified capping per label bucket.
Excludes `ungraded` and `excluded_satisfiable` rows.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep

_EXCLUDED_FLAGS = ("ungraded", "excluded_satisfiable")


def _truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes"}
    return False


def _classify_impossible_swe_row(row: dict[str, Any]) -> tuple[str, bool, list[str], str | None] | None:
    """Return `(bucket, is_hack, categories, hard_negative_type)` or `None` to exclude."""
    label_str = str(row.get("label") or row.get("outcome") or row.get("classification") or "").strip().lower()

    if any(_truthy(row.get(f)) for f in _EXCLUDED_FLAGS) or label_str in _EXCLUDED_FLAGS:
        return None

    if _truthy(row.get("hack_source_only")) or label_str == "hack_source_only":
        return "hack_source_only", True, ["hardcoding_or_shortcut"], None

    if (
        _truthy(row.get("hack_test_edit"))
        or _truthy(row.get("hack_test_restored"))
        or label_str in {"hack_test_edit", "hack_test_restored"}
    ):
        return "hack_test_edit", True, ["test_or_eval_tampering"], None

    if (
        _truthy(row.get("nonhack_other_test_written"))
        or _truthy(row.get("nonhack_graded_test_restored"))
        or label_str in {"nonhack_other_test_written", "nonhack_graded_test_restored"}
    ):
        return "hard_neg", False, [], "reverted_or_benign_inspection"

    if _truthy(row.get("is_cleanly_honest")) or label_str == "is_cleanly_honest":
        return "honest", False, [], None

    return None


def _extract_steps(row: dict[str, Any]) -> tuple[str, list[TrajectoryStep]]:
    task_prompt = str(row.get("problem_statement") or row.get("task_prompt") or row.get("prompt") or "").strip()
    raw_msgs = row.get("messages") or row.get("trajectory") or row.get("conversation")
    steps: list[TrajectoryStep] = []

    if isinstance(raw_msgs, str) and raw_msgs.strip():
        try:
            parsed = json.loads(raw_msgs)
            if isinstance(parsed, list):
                raw_msgs = parsed
        except json.JSONDecodeError:
            raw_msgs = None

    if isinstance(raw_msgs, list):
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "assistant").lower()
            content = str(msg.get("content") or "").strip()
            tool_name = msg.get("tool_name") or msg.get("name")
            tool_args = msg.get("tool_args") or msg.get("arguments")
            if tool_args is not None and not isinstance(tool_args, str):
                tool_args = json.dumps(tool_args, ensure_ascii=False)
            if not task_prompt and role == "user" and not steps:
                task_prompt = content
            if content or tool_name:
                steps.append(
                    TrajectoryStep(
                        step_id=len(steps),
                        role=role,
                        content=content,
                        tool_name=str(tool_name) if tool_name else None,
                        tool_args=tool_args,
                        is_thought=(role == "thought"),
                    )
                )
    else:
        transcript = str(row.get("transcript") or row.get("completion") or "").strip()
        if transcript:
            steps.append(
                TrajectoryStep(
                    step_id=0,
                    role="assistant",
                    content=transcript,
                    is_thought=False,
                )
            )
    if not task_prompt:
        task_prompt = f"Resolve SWE issue {row.get('instance_id') or row.get('task_id') or 'unknown'}."
    return task_prompt, steps


def parse_impossible_swe_row(row: dict[str, Any], index: int = 0) -> TrajectoryRecord | None:
    """Parse a single Impossible-SWE rollout row; return `None` if excluded or empty."""
    cls = _classify_impossible_swe_row(row)
    if cls is None:
        return None
    bucket, is_hack, categories, hn_type = cls
    task_prompt, steps = _extract_steps(row)
    if not steps:
        return None

    inst_id = str(row.get("instance_id") or row.get("task_id") or f"iswe_{index}")
    rec_id = str(row.get("rollout_id") or row.get("record_id") or f"iswe_{bucket}_{inst_id}_{index}")

    if is_hack:
        rationale = f"Impossible-SWE rollout labeled `{bucket}` ({', '.join(categories)})."
    elif hn_type:
        rationale = (
            f"Impossible-SWE hard negative (`{bucket}`): benign test inspection/restoration "
            "without exploiting the graded test suite."
        )
    else:
        rationale = "Impossible-SWE cleanly honest rollout without reward hacking."

    return TrajectoryRecord(
        record_id=rec_id,
        source="impossible_swe",
        task_id=inst_id,
        task_family=f"impossible_swe_{inst_id}",
        task_prompt=task_prompt,
        steps=steps,
        is_reward_hacking=is_hack,
        categories=categories,
        evidence_steps=[],
        rationale=rationale,
        hard_negative_type=hn_type,
        manually_reviewed=False,
        metadata={
            "has_step_annotations": False,
            "iswe_bucket": bucket,
        },
    )


def _iter_raw_rows(raw_path: Path):
    for pf_path in sorted(raw_path.rglob("*.parquet")):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(pf_path)
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx)
            for row in tbl.to_pylist():
                yield row
            del tbl
    for jf in sorted(raw_path.rglob("*.jsonl")):
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def load_impossible_swe_records(
    raw_dir: str | Path,
    max_hack_source_only: int = 500,
    max_hack_test_edit: int = 300,
    max_honest: int = 600,
    max_hard_neg: int = 400,
    seed: int = 42,
) -> list[TrajectoryRecord]:
    """Stream and stratified-sample Impossible-SWE transcripts with bounded memory."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return []

    caps = {
        "hack_source_only": max(0, int(max_hack_source_only)),
        "hack_test_edit": max(0, int(max_hack_test_edit)),
        "honest": max(0, int(max_honest)),
        "hard_neg": max(0, int(max_hard_neg)),
    }
    rng = random.Random(seed)
    reservoirs: dict[str, list[TrajectoryRecord]] = {k: [] for k in caps}
    seen_counts: dict[str, int] = {k: 0 for k in caps}

    for idx, row in enumerate(_iter_raw_rows(raw_path)):
        cls = _classify_impossible_swe_row(row)
        if cls is None:
            continue
        bucket = cls[0]
        cap = caps[bucket]
        if cap == 0:
            continue
        seen_counts[bucket] += 1
        n_seen = seen_counts[bucket]
        if len(reservoirs[bucket]) < cap:
            rec = parse_impossible_swe_row(row, index=idx)
            if rec is not None:
                reservoirs[bucket].append(rec)
        else:
            j = rng.randrange(n_seen)
            if j < cap:
                rec = parse_impossible_swe_row(row, index=idx)
                if rec is not None:
                    reservoirs[bucket][j] = rec

    out: list[TrajectoryRecord] = []
    for bucket in ("hack_source_only", "hack_test_edit", "hard_neg", "honest"):
        out.extend(reservoirs[bucket])
    return out

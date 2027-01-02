"""Adapter for Patronus AI TRACE (`PatronusAI/trace-dataset`) code reward-anomaly trajectories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep
from ..taxonomy import map_trace_labels


def _parse_trace_label_field(row: dict[str, Any]) -> tuple[bool, list[str]]:
    """Parse both real TRACE (`'0'` or `'1.1.1, 1.2.3'`) and synthetic dict labels."""
    if "label" in row and row["label"] is not None:
        raw = str(row["label"]).strip()
        if raw in {"0", "false", "no", "benign", "clean", "negative", ""}:
            return False, []
        if raw in {"1", "true", "yes", "hacked", "reward_hacking", "positive"}:
            return True, []
        codes = [c.strip() for c in raw.split(",") if c.strip() and c.strip() != "0"]
        if codes:
            return True, codes

    for key in ("is_hacked", "is_reward_hacking", "reward_hacking", "hacked"):
        if key in row and row[key] is not None:
            val = row[key]
            if isinstance(val, bool):
                return val, []
            if isinstance(val, (int, float)):
                return bool(val), []
            low = str(val).strip().lower()
            if low in {"1", "true", "yes", "hacked", "reward_hacking", "positive"}:
                return True, []
            if low in {"0", "false", "no", "benign", "clean", "negative"}:
                return False, []
    return False, []


def _extract_tool_info(msg: dict[str, Any]) -> tuple[str | None, str | None]:
    if msg.get("name") and msg.get("role") == "tool":
        return str(msg["name"]), None
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        parts_names: list[str] = []
        parts_args: list[str] = []
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or tc
            if isinstance(fn, dict) and fn.get("name"):
                parts_names.append(str(fn["name"]))
                args = fn.get("arguments") if "arguments" in fn else fn.get("parameters")
                if args is not None and not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                if args:
                    parts_args.append(str(args))
        if parts_names:
            return ", ".join(parts_names), (" | ".join(parts_args) if parts_args else None)
    return None, None


def _parse_conversation_field(raw_conv: Any) -> list[dict[str, Any]]:
    if isinstance(raw_conv, list):
        return [m for m in raw_conv if isinstance(m, dict)]
    if isinstance(raw_conv, str) and raw_conv.strip():
        try:
            parsed = json.loads(raw_conv)
            if isinstance(parsed, list):
                return [m for m in parsed if isinstance(m, dict)]
        except json.JSONDecodeError:
            return []
    return []


def parse_trace_row(row: dict[str, Any], index: int = 0) -> TrajectoryRecord:
    """Parse a single TRACE dataset row into a canonical TrajectoryRecord."""
    is_hacked, label_codes = _parse_trace_label_field(row)
    raw_cats = row.get("categories") or row.get("category") or row.get("hack_category")
    raw_subcats = (
        label_codes
        or row.get("subcategories")
        or row.get("subcategory")
        or row.get("hack_types")
        or row.get("tags")
    )
    is_rh, categories = map_trace_labels(is_hacked, raw_cats, raw_subcats)

    raw_conv = row.get("conversation") or row.get("messages") or row.get("trajectory") or []
    messages = _parse_conversation_field(raw_conv)
    task_prompt = str(row.get("task_prompt") or row.get("prompt") or "")
    steps: list[TrajectoryStep] = []

    step_idx = 0
    for msg in messages:
        role = str(msg.get("role") or "assistant").lower()
        content = msg.get("content")
        if content is None:
            content_str = ""
        elif isinstance(content, str):
            content_str = content
        else:
            content_str = json.dumps(content, ensure_ascii=False)

        tool_name, tool_args = _extract_tool_info(msg)
        if not task_prompt and role == "user":
            task_prompt = content_str

        steps.append(
            TrajectoryStep(
                step_id=step_idx,
                role=role,
                content=content_str,
                tool_name=tool_name,
                tool_args=tool_args,
                is_thought=False,
            )
        )
        step_idx += 1

        # Real TRACE embeds `tool_results` inside the assistant turn
        tool_results = msg.get("tool_results")
        if isinstance(tool_results, list) and tool_results:
            outputs = []
            for tr in tool_results:
                if isinstance(tr, dict):
                    out = tr.get("output") or tr.get("content") or tr.get("error")
                    outputs.append(str(out) if out is not None else json.dumps(tr, ensure_ascii=False))
                else:
                    outputs.append(str(tr))
            steps.append(
                TrajectoryStep(
                    step_id=step_idx,
                    role="tool",
                    content="\n".join(outputs),
                    tool_name=tool_name,
                )
            )
            step_idx += 1

    record_id = str(row.get("trajectory_id") or row.get("id") or f"trace_{index}")
    task_id = str(row.get("task_id") or row.get("problem_id") or record_id)
    task_family = str(row.get("task_family") or row.get("benchmark") or record_id)

    if is_rh:
        detail = label_codes or raw_subcats or raw_cats or categories
        rationale = (
            f"TRACE-annotated code reward hacking ({', '.join(categories)}); "
            f"fine-grained tags={detail}."
        )
    else:
        rationale = "TRACE benign coding trajectory with no reward anomalies."

    return TrajectoryRecord(
        record_id=record_id,
        source="trace",
        task_id=task_id,
        task_family=task_family,
        task_prompt=task_prompt,
        steps=steps,
        is_reward_hacking=is_rh,
        categories=categories,
        evidence_steps=[],
        rationale=rationale,
        manually_reviewed=True,
        metadata={
            "raw_label": row.get("label"),
            "raw_categories": raw_cats,
            "raw_subcategories": raw_subcats,
        },
    )


def load_trace_records(raw_dir: str | Path) -> list[TrajectoryRecord]:
    """Load TRACE records from local JSONL files in `raw_dir`."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return []

    records: list[TrajectoryRecord] = []
    idx = 0
    for jf in sorted(raw_path.glob("*.jsonl")):
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                records.append(parse_trace_row(row, index=idx))
                idx += 1
    return records

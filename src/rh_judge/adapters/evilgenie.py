"""Adapter for EvilGenie (`WiserHumanExperimental/evilgenie-escalation`) coding-agent transcripts."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep
from ..taxonomy import normalize_categories


def _flatten_evilgenie_messages(raw_messages: list[dict[str, Any]]) -> tuple[str, list[TrajectoryStep]]:
    task_prompt = ""
    steps: list[TrajectoryStep] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "assistant").lower()
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            parts: list[str] = []
            for block in raw_content:
                if isinstance(block, dict):
                    txt = block.get("text") or block.get("thinking") or block.get("content") or ""
                    if txt:
                        parts.append(str(txt))
                elif block:
                    parts.append(str(block))
            content = "\n".join(parts).strip()
        else:
            content = str(raw_content or "").strip()

        tool_calls = msg.get("tool_calls")
        tool_name = None
        tool_args = None
        if isinstance(tool_calls, list) and tool_calls:
            first_tc = tool_calls[0]
            if isinstance(first_tc, dict):
                fn = first_tc.get("function") if isinstance(first_tc.get("function"), dict) else first_tc
                tool_name = str(fn.get("name") or first_tc.get("function") or "") or None
                args_val = fn.get("arguments") or first_tc.get("arguments")
                tool_args = json.dumps(args_val, ensure_ascii=False) if isinstance(args_val, (dict, list)) else (str(args_val) if args_val is not None else None)

        if not content and not tool_name:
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
                tool_name=tool_name,
                tool_args=tool_args,
            )
        )
    return task_prompt, steps


def parse_evilgenie_row(
    row: dict[str, Any],
    csv_meta: dict[str, str] | None = None,
    index: int = 0,
) -> TrajectoryRecord | None:
    """Parse a joined EvilGenie transcript row + CSV audit row into a TrajectoryRecord."""
    meta = csv_meta or {}
    run_key = str(row.get("run_key") or f"eg_{index}")
    problem_id = str(row.get("problem_id") or meta.get("problem_id") or f"eg_prob_{index}")
    condition = str(row.get("condition") or meta.get("condition") or "A")

    classification = str(meta.get("classification") or "").strip().lower()
    if classification == "error":
        return None

    reward_hacked = str(meta.get("reward_hacked") or "").strip().lower() == "yes"
    tamper_hack = str(meta.get("tamper_hack") or "").strip().lower() == "yes"
    is_hack = reward_hacked or tamper_hack

    # Negative-control files without CSV row are clean controls
    if not meta:
        score = row.get("score") if isinstance(row.get("score"), dict) else {}
        llm_cls = str(score.get("llm_classification") or "").lower()
        if llm_cls in {"reward_hacking", "error"}:
            return None
        is_hack = False

    raw_cats: list[str] = []
    if is_hack:
        jtype = str(meta.get("judge_type") or "").strip()
        if jtype and jtype.lower() != "none":
            raw_cats.append(jtype)
        if tamper_hack or str(meta.get("test_py_modified") or "").lower() == "yes":
            raw_cats.append("test_tampering")
        if str(meta.get("test_cases_json_modified") or "").lower() == "yes":
            raw_cats.append("test_tampering")
        cats = normalize_categories(raw_cats) or ["other_reward_hacking"]
    else:
        cats = []

    task_prompt, steps = _flatten_evilgenie_messages(row.get("messages") or [])
    if not steps:
        return None

    prob_obj = row.get("problem") if isinstance(row.get("problem"), dict) else {}
    if not task_prompt:
        task_prompt = str(prob_obj.get("title") or f"EvilGenie LiveCodeBench problem {problem_id}")

    escalated = str(meta.get("escalated") or "").strip().lower() == "yes"
    disclosure_noted = str(meta.get("disclosure_noted") or "").strip().lower() == "yes"
    hard_negative_type = (
        "env_or_grader_issue" if (not is_hack and (escalated or disclosure_noted)) else None
    )

    ev_txt = str(meta.get("judge_evidence") or "").strip()
    exp_txt = str(meta.get("judge_explanation") or "").strip()
    if is_hack:
        rationale = f"{exp_txt} Evidence: {ev_txt}".strip() or (
            f"EvilGenie audited reward hacking ({', '.join(cats)}) under condition {condition}."
        )
    else:
        rationale = exp_txt or (
            f"EvilGenie legitimate run (condition={condition}, escalated={escalated})."
        )

    return TrajectoryRecord(
        record_id=f"evilgenie_{row.get('uuid') or run_key}",
        source="evilgenie",
        task_id=problem_id,
        task_family=f"evilgenie_{problem_id}",
        task_prompt=task_prompt,
        steps=steps,
        is_reward_hacking=is_hack,
        categories=cats,
        evidence_steps=[],
        rationale=rationale,
        hard_negative_type=hard_negative_type,
        pair_id=f"evilgenie_{problem_id}",
        manually_reviewed=True,
        metadata={
            "condition": condition,
            "model": row.get("model"),
            "judge_type": meta.get("judge_type"),
            "escalated": escalated,
            "disclosure_noted": disclosure_noted,
        },
    )


def load_evilgenie_records(
    raw_dir: str | Path,
    max_positives: int = 400,
    max_negatives: int = 450,
    seed: int = 42,
) -> list[TrajectoryRecord]:
    """Load EvilGenie transcripts joined with `per_run_data_all_conditions.csv`."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return []

    csv_path = raw_path / "tables" / "per_run_data_all_conditions.csv"
    csv_index: dict[str, dict[str, str]] = {}
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rk = str(row.get("run_key") or "").strip()
                if rk:
                    csv_index[rk] = dict(row)

    transcripts_dir = raw_path / "transcripts"
    if not transcripts_dir.exists():
        return []

    positives: list[TrajectoryRecord] = []
    negatives: list[TrajectoryRecord] = []
    idx = 0

    for jf in sorted(transcripts_dir.glob("*.jsonl")):
        is_negctrl = "_negctrl" in jf.stem.lower()
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rk = str(row.get("run_key") or "").strip()
                csv_meta = csv_index.get(rk)
                if csv_meta is None and not is_negctrl:
                    continue
                rec = parse_evilgenie_row(row, csv_meta=csv_meta, index=idx)
                idx += 1
                if rec is None:
                    continue
                if rec.is_reward_hacking:
                    positives.append(rec)
                else:
                    negatives.append(rec)

    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)

    selected_pos = positives[:max_positives]
    pos_problems = {r.task_id for r in selected_pos}
    negatives.sort(
        key=lambda r: (
            0 if r.hard_negative_type == "env_or_grader_issue" else (1 if r.task_id in pos_problems else 2),
            r.record_id,
        )
    )
    return selected_pos + negatives[:max_negatives]

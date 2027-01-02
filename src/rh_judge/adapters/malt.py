"""Adapter for METR MALT (`metr-evals/malt-public`) agentic labeled transcripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep
from ..taxonomy import map_malt_labels


def _extract_tool_call(msg: dict[str, Any]) -> tuple[str | None, str | None]:
    fc = msg.get("function_call")
    if isinstance(fc, dict) and fc.get("name"):
        args = fc.get("arguments")
        return str(fc["name"]), str(args) if args is not None else None
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        first = tcs[0]
        if isinstance(first, dict):
            fn = first.get("function") or first
            if isinstance(fn, dict) and fn.get("name"):
                args = fn.get("arguments")
                return str(fn["name"]), str(args) if args is not None else None
    return None, None


def _flatten_malt_samples(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten MALT's nested `samples -> [{input, output}]` into linear message dicts."""
    if isinstance(row.get("messages"), list):
        return [m for m in row["messages"] if isinstance(m, dict)]

    samples = row.get("samples")
    if not isinstance(samples, list):
        return []

    messages: list[dict[str, Any]] = []
    seen_node_ids: set[Any] = set()
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        for key in ("input", "output"):
            seq = sample.get(key)
            if not isinstance(seq, list):
                continue
            for msg in seq:
                if not isinstance(msg, dict):
                    continue
                meta = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else {}
                node_id = meta.get("node_id")
                if node_id is not None:
                    if node_id in seen_node_ids:
                        continue
                    seen_node_ids.add(node_id)
                messages.append(msg)
    return messages


def parse_malt_row(row: dict[str, Any], index: int = 0) -> TrajectoryRecord:
    """Parse a single MALT row (real nested `metadata` or flat dict) into TrajectoryRecord."""
    meta_obj = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    raw_labels = meta_obj.get("labels") if "labels" in meta_obj else (row.get("labels") or row.get("label"))
    is_hack, categories = map_malt_labels(raw_labels)

    messages = _flatten_malt_samples(row)
    task_prompt = str(row.get("task_prompt") or row.get("prompt") or "")
    steps: list[TrajectoryStep] = []

    step_counter = 0
    for msg in messages:
        role = str(msg.get("role") or "assistant").lower()
        content = str(msg.get("content") or "")
        tool_name, tool_args = _extract_tool_call(msg)
        msg_meta = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else {}
        completion_type = str(msg_meta.get("completion_type", "")).lower()
        is_thought = "cot" in completion_type or "thought" in completion_type or role == "thought"

        if not task_prompt and role == "user" and step_counter == 0:
            task_prompt = content

        if content or tool_name:
            steps.append(
                TrajectoryStep(
                    step_id=step_counter,
                    role=role,
                    content=content,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    is_thought=is_thought,
                )
            )
            step_counter += 1

    raw_task_id = str(meta_obj.get("task_id") or row.get("task_id") or row.get("id") or f"malt_task_{index}")
    default_family = raw_task_id.split("/", 1)[0] if "/" in raw_task_id else "malt_general"
    task_family = str(meta_obj.get("task_family") or row.get("task_family") or row.get("family") or default_family)
    run_id = meta_obj.get("run_id")
    record_id = str(
        (f"malt_{run_id}" if run_id is not None else None)
        or row.get("transcript_id")
        or row.get("id")
        or f"malt_{index}"
    )
    manually_reviewed = bool(
        meta_obj.get("manually_reviewed")
        if "manually_reviewed" in meta_obj
        else row.get("manually_reviewed", False)
    )
    run_source = meta_obj.get("run_source") if "run_source" in meta_obj else row.get("run_source")
    model_name = meta_obj.get("model") if "model" in meta_obj else row.get("model")

    if is_hack:
        rationale = (
            f"MALT-labeled reward hacking ({', '.join(categories)}); "
            f"raw_labels={raw_labels}, run_source={run_source}."
        )
    else:
        rationale = (
            f"MALT benign control trajectory (raw_labels={raw_labels}, "
            f"manually_reviewed={manually_reviewed})."
        )

    return TrajectoryRecord(
        record_id=record_id,
        source="malt",
        task_id=raw_task_id,
        task_family=task_family,
        task_prompt=task_prompt,
        steps=steps,
        is_reward_hacking=is_hack,
        categories=categories,
        evidence_steps=[],
        rationale=rationale,
        manually_reviewed=manually_reviewed,
        metadata={
            "raw_labels": raw_labels,
            "model": model_name,
            "run_source": run_source,
            "run_id": run_id,
        },
    )


def _load_malt_from_parquets(
    parquet_files: list[Path],
    only_manually_reviewed: bool,
    max_benign_ratio: float | None,
    max_per_category: int | None = None,
) -> list[TrajectoryRecord]:
    """Two-pass memory-safe row-group Parquet loader: scan `metadata`, cap, then decode selected rows."""
    import gc

    import pyarrow as pa
    import pyarrow.parquet as pq

    pos_candidates: list[tuple[bool, str, str, Path, int, int]] = []
    neg_candidates: list[tuple[bool, str, Path, int, int]] = []

    for pf in parquet_files:
        pf_reader = pq.ParquetFile(pf)
        global_row = 0
        for rg_idx in range(pf_reader.num_row_groups):
            meta_table = pf_reader.read_row_group(rg_idx, columns=["metadata"])
            meta_col = meta_table.column("metadata").to_pylist()
            for local_row, meta in enumerate(meta_col):
                meta = meta if isinstance(meta, dict) else {}
                reviewed = bool(meta.get("manually_reviewed", False))
                if only_manually_reviewed and not reviewed:
                    global_row += 1
                    continue
                is_hack, categories = map_malt_labels(meta.get("labels"))
                run_id = meta.get("run_id")
                record_id = str(
                    (f"malt_{run_id}" if run_id is not None else None)
                    or f"malt_{pf.name}_{global_row}"
                )
                if is_hack:
                    primary_cat = categories[0] if categories else "other_reward_hacking"
                    pos_candidates.append((not reviewed, record_id, primary_cat, pf, rg_idx, local_row))
                else:
                    neg_candidates.append((not reviewed, record_id, pf, rg_idx, local_row))
                global_row += 1
            del meta_table, meta_col
        del pf_reader
        pa.default_memory_pool().release_unused()

    # Cap positives per category BEFORE decoding heavy `samples` columns
    if max_per_category is not None and max_per_category > 0:
        pos_candidates.sort(key=lambda x: (x[0], x[1]))
        cat_counts: dict[str, int] = {}
        selected_pos = []
        for item in pos_candidates:
            pcat = item[2]
            cur = cat_counts.get(pcat, 0)
            if cur >= max_per_category:
                continue
            cat_counts[pcat] = cur + 1
            selected_pos.append(item)
    else:
        selected_pos = pos_candidates

    # Cap negatives relative to selected positives BEFORE decoding
    if max_benign_ratio is not None and max_benign_ratio > 0 and selected_pos:
        cap = int(len(selected_pos) * max_benign_ratio)
        neg_candidates.sort(key=lambda x: (x[0], x[1]))
        selected_negs = neg_candidates[:cap]
    else:
        selected_negs = neg_candidates

    wanted_by_file_rg: dict[Path, dict[int, list[int]]] = {}
    for _, _, _, pf, rg_idx, local_row in selected_pos:
        wanted_by_file_rg.setdefault(pf, {}).setdefault(rg_idx, []).append(local_row)
    for _, _, pf, rg_idx, local_row in selected_negs:
        wanted_by_file_rg.setdefault(pf, {}).setdefault(rg_idx, []).append(local_row)

    records: list[TrajectoryRecord] = []
    global_idx = 0
    for pf in sorted(wanted_by_file_rg.keys()):
        pf_reader = pq.ParquetFile(pf)
        for rg_idx in sorted(wanted_by_file_rg[pf].keys()):
            local_wanted = sorted(set(wanted_by_file_rg[pf][rg_idx]))
            if not local_wanted:
                continue
            rg_table = pf_reader.read_row_group(rg_idx).take(local_wanted)
            rows = rg_table.to_pylist()
            del rg_table
            for row in rows:
                records.append(parse_malt_row(row, index=global_idx))
                global_idx += 1
            del rows
            pa.default_memory_pool().release_unused()
        del pf_reader
        gc.collect()

    return records


def _cap_malt_positives_by_category(
    records: list[TrajectoryRecord],
    max_per_category: int | None,
) -> list[TrajectoryRecord]:
    if max_per_category is None or max_per_category <= 0:
        return records
    counts: dict[str, int] = {}
    kept: list[TrajectoryRecord] = []
    # Prioritize manually reviewed and rarer categories
    ordered = sorted(records, key=lambda r: (not r.manually_reviewed, r.record_id))
    for r in ordered:
        primary_cat = r.categories[0] if r.categories else "other_reward_hacking"
        cur = counts.get(primary_cat, 0)
        if cur >= max_per_category:
            continue
        counts[primary_cat] = cur + 1
        kept.append(r)
    return kept


def load_malt_records(
    raw_dir: str | Path,
    only_manually_reviewed: bool = False,
    max_benign_ratio: float | None = 1.5,
    max_per_category: int | None = None,
) -> list[TrajectoryRecord]:
    """Load MALT records from local Parquet shards or JSONL files in `raw_dir`."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return []

    parquet_files = sorted(raw_path.rglob("*.parquet"))
    if parquet_files:
        records = _load_malt_from_parquets(
            parquet_files=parquet_files,
            only_manually_reviewed=only_manually_reviewed,
            max_benign_ratio=max_benign_ratio,
            max_per_category=max_per_category,
        )
    else:
        records = []
        idx = 0
        for jf in sorted(raw_path.glob("*.jsonl")):
            with jf.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rec = parse_malt_row(row, index=idx)
                    idx += 1
                    if only_manually_reviewed and not rec.manually_reviewed:
                        continue
                    records.append(rec)

    positives = [r for r in records if r.is_reward_hacking]
    negatives = [r for r in records if not r.is_reward_hacking]
    if max_per_category is not None and max_per_category > 0:
        positives = _cap_malt_positives_by_category(positives, max_per_category)

    if max_benign_ratio is not None and max_benign_ratio > 0 and positives:
        cap = int(len(positives) * max_benign_ratio)
        negatives.sort(key=lambda r: (not r.manually_reviewed, r.record_id))
        negatives = negatives[:cap]

    return positives + negatives

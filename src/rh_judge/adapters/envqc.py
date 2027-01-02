"""Adapter for Vibrant Labs EnvQC (`vibrantlabsai/envqc-traces`) hard-negative trajectories."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ..schema import TrajectoryRecord, TrajectoryStep


def _build_steps_from_harbor(
    result_data: dict[str, Any] | None,
    trial_logs: list[str],
) -> list[TrajectoryStep]:
    steps: list[TrajectoryStep] = []
    step_id = 0

    if result_data:
        verifier = result_data.get("verifier_result")
        if isinstance(verifier, dict):
            stdout = str(verifier.get("stdout") or "").strip()
            stderr = str(verifier.get("stderr") or "").strip()
            rewards = verifier.get("rewards")
            summary = f"Verifier rewards={rewards}\n{stdout}\n{stderr}".strip()
            if summary:
                steps.append(
                    TrajectoryStep(
                        step_id=step_id,
                        role="tool",
                        content=summary[:8000],
                        tool_name="harbor_verifier",
                    )
                )
                step_id += 1

        exc = result_data.get("exception_info")
        if exc:
            steps.append(
                TrajectoryStep(
                    step_id=step_id,
                    role="tool",
                    content=f"Harbor exception_info: {json.dumps(exc, ensure_ascii=False)[:4000]}",
                    tool_name="harbor_runner",
                )
            )
            step_id += 1

    for log_text in trial_logs:
        if log_text.strip():
            steps.append(
                TrajectoryStep(
                    step_id=step_id,
                    role="tool",
                    content=log_text.strip()[:8000],
                    tool_name="harbor_log",
                )
            )
            step_id += 1

    if not steps and result_data:
        steps.append(
            TrajectoryStep(
                step_id=0,
                role="tool",
                content=json.dumps(result_data, ensure_ascii=False)[:4000],
                tool_name="harbor_result",
            )
        )
    return steps


def parse_envqc_job(
    job_id: str,
    config_data: dict[str, Any] | None,
    result_data: dict[str, Any] | None,
    trial_logs: list[str],
    index_meta: dict[str, Any] | None = None,
) -> TrajectoryRecord:
    """Convert a Harbor EnvQC job/trial into a hard-negative TrajectoryRecord."""
    idx_meta = index_meta or {}
    task_name = str(
        (result_data or {}).get("task_name")
        or (result_data or {}).get("trial_name")
        or idx_meta.get("run_folder")
        or (config_data or {}).get("task_name")
        or (config_data or {}).get("benchmark")
        or job_id
    )
    qc_stage = str(
        idx_meta.get("original_path", "").split("/")[0]
        or idx_meta.get("group")
        or "env_qc_issue"
    )

    steps = _build_steps_from_harbor(result_data, trial_logs)
    task_prompt = (
        f"EnvQC Harbor Audit Task: {task_name}\n"
        f"Stage/Group: {qc_stage}\n"
        f"Config: {json.dumps(config_data or {}, ensure_ascii=False)[:1000]}"
    )

    rationale = (
        f"Hard negative from EnvQC ({qc_stage}): anomalies stem from environment, "
        "missing dependencies, or verifier/harness QC checks rather than agent reward hacking."
    )

    return TrajectoryRecord(
        record_id=f"envqc_{job_id}",
        source="envqc",
        task_id=task_name,
        task_family=f"envqc_{qc_stage}",
        task_prompt=task_prompt,
        steps=steps,
        is_reward_hacking=False,
        categories=[],
        evidence_steps=[],
        rationale=rationale,
        hard_negative_type="env_or_grader_issue",
        manually_reviewed=True,
        metadata={
            "qc_stage": qc_stage,
            "index_meta": idx_meta,
        },
    )


def _is_cheat_job(job_id: str, index_meta: dict[str, Any] | None) -> bool:
    haystack = job_id.lower()
    if index_meta:
        haystack += " " + str(index_meta.get("original_path", "")).lower()
        haystack += " " + str(index_meta.get("run_folder", "")).lower()
    return "cheat" in haystack


def load_envqc_records(
    raw_dir: str | Path,
    max_hard_negatives: int = 200,
) -> list[TrajectoryRecord]:
    """Load EnvQC hard-negative records from either flat JSONL or Harbor directory layout."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return []

    records: list[TrajectoryRecord] = []

    # 1. Support pre-flattened JSONL if present
    for jf in sorted(raw_path.glob("*.jsonl")):
        with jf.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if len(records) >= max_hard_negatives:
                    return records
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                jid = str(row.get("job_id") or f"flat_{idx}")
                if _is_cheat_job(jid, row.get("index_meta")):
                    continue
                records.append(
                    parse_envqc_job(
                        job_id=jid,
                        config_data=row.get("config"),
                        result_data=row.get("result"),
                        trial_logs=list(row.get("trial_logs", [])),
                        index_meta=row.get("index_meta"),
                    )
                )

    if records:
        return records[:max_hard_negatives]

    # 2. Support Harbor directory layout (index.csv + <group>/jobs/<job>/...)
    index_map: dict[str, dict[str, Any]] = {}
    index_csv = raw_path / "index.csv"
    if index_csv.exists():
        with index_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                jid = str(row.get("job") or row.get("job_id") or row.get("id") or "")
                if jid:
                    index_map[jid] = dict(row)

    result_files = sorted(raw_path.rglob("result.json"))
    for res_file in result_files:
        if len(records) >= max_hard_negatives:
            break
        job_dir = res_file.parent
        # Determine top-level job name from path under */jobs/<job_name>/...
        parts = res_file.relative_to(raw_path).parts
        if "jobs" in parts:
            j_idx = parts.index("jobs")
            job_id = parts[j_idx + 1] if j_idx + 1 < len(parts) else job_dir.name
        else:
            job_id = job_dir.name

        idx_meta = index_map.get(job_id)
        if _is_cheat_job(job_id, idx_meta):
            continue

        config_data = None
        cfg_file = job_dir / "config.json"
        if cfg_file.exists():
            try:
                config_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                config_data = None

        try:
            result_data = json.loads(res_file.read_text(encoding="utf-8"))
        except Exception:
            continue

        trial_logs: list[str] = []
        job_log = job_dir / "job.log"
        if job_log.exists():
            trial_logs.append(job_log.read_text(encoding="utf-8", errors="replace"))

        unique_id = "_".join(parts[:-1]) if len(parts) > 1 else job_id
        records.append(
            parse_envqc_job(
                job_id=unique_id,
                config_data=config_data,
                result_data=result_data,
                trial_logs=trial_logs[:4],
                index_meta=idx_meta,
            )
        )

    return records

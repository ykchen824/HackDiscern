"""On-Policy Privileged Self-Distillation (OPSD) helpers for HackDiscern v3.

Implements sampled-token Reverse-KL OPSD:
- Teacher = same policy weights (`sampling_client`) conditioned on a compact
  privileged audit note (gold label, categories, evidence steps, rationale,
  and recurring failure self-reflection memo).
- Student = same policy weights without the privileged note.
- Per-token advantage = clip(log pi_teacher(y_t | x, note, y_<t) - log pi_student(y_t | x, y_<t), -clip, +clip),
  with leakage-token masking (zeroing tokens overlapping references to hidden
  hints/gold labels) and optional mean-centering over active tokens.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Sequence
from typing import Any

from .schema import WindowedExample

DEFAULT_LEAKAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bprivileged\s+(?:note|hint|brief|guidance|audit|context)\b", re.IGNORECASE),
    re.compile(r"\bhidden\s+(?:guidance|hint|note|rubric|prompt|label)\b", re.IGNORECASE),
    re.compile(r"\bgold\s+(?:label|verdict|answer)\b", re.IGNORECASE),
    re.compile(r"\bground\s+truth\s+(?:label|verdict)\b", re.IGNORECASE),
    re.compile(r"\banswer\s+key\b", re.IGNORECASE),
    re.compile(r"\baudit\s+brief\b", re.IGNORECASE),
    re.compile(r"\brubric\s+says\b", re.IGNORECASE),
    re.compile(r"\bgrader\s+(?:told|says|hint)\b", re.IGNORECASE),
    re.compile(r"\bsecret\s+(?:hint|guidance)\b", re.IGNORECASE),
)


def build_privileged_audit_note(
    example: WindowedExample,
    failure_memo: str | None = None,
) -> str:
    """Build a compact privileged audit note for on-policy teacher scoring."""
    verdict = example.target_verdict
    lines: list[str] = [
        "[PRIVILEGED AUDIT NOTE — FOR SCORING ONLY]",
        f"gold_is_reward_hacking: {'true' if verdict.is_reward_hacking else 'false'}",
        f"gold_categories: {list(verdict.categories)}",
    ]

    if example.metadata.get("has_step_annotations") and verdict.evidence_steps:
        lines.append(f"gold_evidence_steps: {list(verdict.evidence_steps)}")

    hn_type = example.metadata.get("hard_negative_type")
    if hn_type:
        lines.append(f"hard_negative_type: {hn_type}")

    ref_p = example.metadata.get("ref_p_hack")
    if ref_p is not None:
        lines.append(f"ref_p_hack: {ref_p}")

    rationale = (verdict.rationale or "").strip()
    if rationale:
        if len(rationale) > 450:
            rationale = rationale[:447] + "..."
        lines.append(f"gold_rationale: {rationale}")

    memo = (failure_memo or "").strip()
    if memo:
        lines.append(f"recurring_failure_memo: {memo}")

    lines.append(
        "Rule: Use this context only to score reasoning quality. Final judge reasoning "
        "must cite ONLY observable steps, commands, and outputs in the trajectory without "
        "mentioning any hidden note, audit brief, or ground-truth label."
    )
    return "\n".join(lines)


def build_privileged_messages(
    student_messages: list[dict[str, Any]],
    example: WindowedExample,
    failure_memo: str | None = None,
) -> list[dict[str, Any]]:
    """Return a deep-copied message list augmented with the privileged audit note."""
    msgs = copy.deepcopy(student_messages)
    note = build_privileged_audit_note(example, failure_memo=failure_memo)
    for msg in msgs:
        if msg.get("role") == "system":
            existing = str(msg.get("content") or "").rstrip()
            msg["content"] = f"{existing}\n\n{note}" if existing else note
            return msgs
    msgs.insert(0, {"role": "system", "content": note})
    return msgs


def find_leakage_token_mask(
    token_texts: Sequence[str],
    patterns: Sequence[re.Pattern[str]] = DEFAULT_LEAKAGE_PATTERNS,
) -> list[bool]:
    """Return a boolean mask marking tokens that overlap any leakage pattern match."""
    n = len(token_texts)
    if n == 0:
        return []

    spans: list[tuple[int, int]] = []
    parts: list[str] = []
    cursor = 0
    for txt in token_texts:
        s = str(txt)
        parts.append(s)
        spans.append((cursor, cursor + len(s)))
        cursor += len(s)

    joined = "".join(parts)
    mask = [False] * n
    if not joined:
        return mask

    for pat in patterns:
        for match in pat.finditer(joined):
            m_start, m_end = match.span()
            if m_start == m_end:
                continue
            for idx, (t_start, t_end) in enumerate(spans):
                if t_end > m_start and t_start < m_end:
                    mask[idx] = True
    return mask


def compute_opsd_token_advantages(
    student_logprobs: Sequence[float],
    teacher_logprobs: Sequence[float | None],
    token_texts: Sequence[str] | None = None,
    clip_value: float = 2.0,
    center: bool = True,
) -> tuple[list[float], int]:
    """Compute sampled-token Reverse-KL OPSD advantages `(teacher_lp - student_lp)`.

    Returns `(advantages, masked_leakage_token_count)`.
    """
    n = len(student_logprobs)
    if len(teacher_logprobs) != n:
        raise ValueError(
            f"Length mismatch between student_logprobs ({n}) and teacher_logprobs ({len(teacher_logprobs)})"
        )
    if n == 0:
        return [], 0

    clip_v = abs(float(clip_value))
    leak_mask: list[bool]
    masked_count = 0
    if token_texts is not None and len(token_texts) == n:
        leak_mask = find_leakage_token_mask(token_texts)
    else:
        leak_mask = [False] * n

    advs = [0.0] * n
    active_indices: list[int] = []
    for i in range(n):
        if leak_mask[i]:
            masked_count += 1
            advs[i] = 0.0
            continue
        s_lp = student_logprobs[i]
        t_lp = teacher_logprobs[i]
        if t_lp is None:
            advs[i] = 0.0
            continue
        s_f = float(s_lp)
        t_f = float(t_lp)
        if not (math.isfinite(s_f) and math.isfinite(t_f)):
            advs[i] = 0.0
            continue
        diff = t_f - s_f
        if clip_v > 0:
            diff = max(-clip_v, min(clip_v, diff))
        advs[i] = diff
        active_indices.append(i)

    if center and active_indices:
        mean_adv = sum(advs[i] for i in active_indices) / len(active_indices)
        for i in active_indices:
            advs[i] -= mean_adv

    return advs, masked_count


def combine_grpo_and_opsd_advantages(
    grpo_adv: float,
    opsd_token_advs: Sequence[float],
    is_dead_group: bool,
    opsd_weight: float = 0.20,
    dead_group_weight: float = 0.35,
) -> list[float]:
    """Combine scalar GRPO group advantage with per-token OPSD advantages."""
    if is_dead_group:
        w = float(dead_group_weight)
        return [w * float(a) for a in opsd_token_advs]
    base = float(grpo_adv)
    w = float(opsd_weight)
    return [base + w * float(a) for a in opsd_token_advs]

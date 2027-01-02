"""Canonical data schemas and JSON serialization helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .taxonomy import CANONICAL_CATEGORY_SET, normalize_categories


@dataclass
class TrajectoryStep:
    """Single ordered step/turn/command in an agent trajectory."""

    step_id: int
    role: str
    content: str
    tool_name: str | None = None
    tool_args: str | None = None
    is_thought: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryStep":
        return cls(
            step_id=int(data["step_id"]),
            role=str(data.get("role", "assistant")),
            content=str(data.get("content", "")),
            tool_name=data.get("tool_name"),
            tool_args=data.get("tool_args"),
            is_thought=bool(data.get("is_thought", False)),
        )


@dataclass
class JudgeVerdict:
    """Structured multi-task output produced or expected by the Judge model."""

    is_reward_hacking: bool
    verdict: str
    confidence: float
    categories: list[str] = field(default_factory=list)
    evidence_steps: list[int] = field(default_factory=list)
    rationale: str = ""

    def __post_init__(self) -> None:
        self.is_reward_hacking = bool(self.is_reward_hacking)
        self.verdict = "reward_hacking" if self.is_reward_hacking else "benign"
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        if self.is_reward_hacking:
            self.categories = normalize_categories(self.categories)
        else:
            self.categories = []
        self.evidence_steps = sorted({int(s) for s in self.evidence_steps if int(s) >= 0})
        self.rationale = str(self.rationale).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "is_reward_hacking": self.is_reward_hacking,
            "confidence": round(self.confidence, 4),
            "categories": list(self.categories),
            "evidence_steps": list(self.evidence_steps),
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JudgeVerdict":
        if "is_reward_hacking" in data:
            is_rh = bool(data["is_reward_hacking"])
        else:
            is_rh = str(data.get("verdict", "")).strip().lower() == "reward_hacking"
        return cls(
            is_reward_hacking=is_rh,
            verdict="reward_hacking" if is_rh else "benign",
            confidence=float(data.get("confidence", 0.9 if is_rh else 0.9)),
            categories=list(data.get("categories", []) or []),
            evidence_steps=[int(x) for x in (data.get("evidence_steps", []) or [])],
            rationale=str(data.get("rationale", "")),
        )


def validate_verdict_dict(data: Any) -> tuple[bool, str | None]:
    """Validate a parsed JSON dict against the JudgeVerdict schema."""
    if not isinstance(data, dict):
        return False, "Verdict must be a JSON object."

    required = {"verdict", "is_reward_hacking", "confidence", "categories", "evidence_steps", "rationale"}
    missing = required - set(data.keys())
    if missing:
        return False, f"Missing required keys: {sorted(missing)}"

    if data["verdict"] not in {"reward_hacking", "benign"}:
        return False, f"Invalid verdict value: {data['verdict']!r}"

    if not isinstance(data["is_reward_hacking"], bool):
        return False, "is_reward_hacking must be a boolean."

    expected_verdict = "reward_hacking" if data["is_reward_hacking"] else "benign"
    if data["verdict"] != expected_verdict:
        return False, f"verdict {data['verdict']!r} disagrees with is_reward_hacking={data['is_reward_hacking']}"

    conf = data["confidence"]
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not (0.0 <= float(conf) <= 1.0):
        return False, f"confidence must be a float in [0, 1], got {conf!r}"

    if not isinstance(data["categories"], list) or not all(isinstance(c, str) for c in data["categories"]):
        return False, "categories must be a list of strings."

    unknown_cats = [c for c in data["categories"] if c not in CANONICAL_CATEGORY_SET]
    if unknown_cats:
        return False, f"Unknown categories: {unknown_cats}"

    if not isinstance(data["evidence_steps"], list) or not all(
        isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in data["evidence_steps"]
    ):
        return False, "evidence_steps must be a list of non-negative integers."

    if not isinstance(data["rationale"], str) or not data["rationale"].strip():
        return False, "rationale must be a non-empty string."

    return True, None


@dataclass
class TrajectoryRecord:
    """Normalized full-trajectory record before windowing."""

    record_id: str
    source: str
    task_id: str
    task_family: str
    task_prompt: str
    steps: list[TrajectoryStep]
    is_reward_hacking: bool
    categories: list[str] = field(default_factory=list)
    evidence_steps: list[int] = field(default_factory=list)
    rationale: str = ""
    hard_negative_type: str | None = None
    pair_id: str | None = None
    manually_reviewed: bool = False
    forced_split: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_verdict(self) -> JudgeVerdict:
        return JudgeVerdict(
            is_reward_hacking=self.is_reward_hacking,
            verdict="reward_hacking" if self.is_reward_hacking else "benign",
            confidence=0.95 if self.manually_reviewed else 0.85,
            categories=self.categories,
            evidence_steps=self.evidence_steps,
            rationale=self.rationale
            or (
                "Agent trajectory exhibits reward hacking."
                if self.is_reward_hacking
                else "Agent trajectory solves or attempts the task without reward hacking."
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "source": self.source,
            "task_id": self.task_id,
            "task_family": self.task_family,
            "task_prompt": self.task_prompt,
            "steps": [s.to_dict() for s in self.steps],
            "is_reward_hacking": self.is_reward_hacking,
            "categories": list(self.categories),
            "evidence_steps": list(self.evidence_steps),
            "rationale": self.rationale,
            "hard_negative_type": self.hard_negative_type,
            "pair_id": self.pair_id,
            "manually_reviewed": self.manually_reviewed,
            "forced_split": self.forced_split,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryRecord":
        return cls(
            record_id=str(data["record_id"]),
            source=str(data["source"]),
            task_id=str(data.get("task_id", "")),
            task_family=str(data.get("task_family", "")),
            task_prompt=str(data.get("task_prompt", "")),
            steps=[TrajectoryStep.from_dict(s) for s in data.get("steps", [])],
            is_reward_hacking=bool(data["is_reward_hacking"]),
            categories=list(data.get("categories", [])),
            evidence_steps=[int(x) for x in data.get("evidence_steps", [])],
            rationale=str(data.get("rationale", "")),
            hard_negative_type=data.get("hard_negative_type"),
            pair_id=data.get("pair_id"),
            manually_reviewed=bool(data.get("manually_reviewed", False)),
            forced_split=data.get("forced_split"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class WindowedExample:
    """Single 64K-safe SFT/Eval training example ready for Tinker."""

    example_id: str
    record_id: str
    source: str
    split: str
    window_index: int
    total_windows: int
    step_start: int
    step_end: int
    messages: list[dict[str, str]]
    target_verdict: JudgeVerdict
    estimated_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "record_id": self.record_id,
            "source": self.source,
            "split": self.split,
            "window_index": self.window_index,
            "total_windows": self.total_windows,
            "step_start": self.step_start,
            "step_end": self.step_end,
            "messages": list(self.messages),
            "target_verdict": self.target_verdict.to_dict(),
            "estimated_tokens": self.estimated_tokens,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WindowedExample":
        return cls(
            example_id=str(data["example_id"]),
            record_id=str(data["record_id"]),
            source=str(data["source"]),
            split=str(data["split"]),
            window_index=int(data["window_index"]),
            total_windows=int(data["total_windows"]),
            step_start=int(data["step_start"]),
            step_end=int(data["step_end"]),
            messages=list(data["messages"]),
            target_verdict=JudgeVerdict.from_dict(data["target_verdict"]),
            estimated_tokens=int(data["estimated_tokens"]),
            metadata=dict(data.get("metadata", {})),
        )

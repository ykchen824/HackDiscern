"""Shared evaluation, dotenv loading, tokenization, and prediction-alignment helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Sequence

from .schema import JudgeVerdict, WindowedExample

TokenCounter = Callable[[str], int]


def load_dotenv_if_available(root_dir: Path) -> None:
    """Load `<root_dir>/.env` into `os.environ` without overwriting existing vars."""
    env_file = root_dir / ".env"
    if not env_file.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_file)
    except ImportError:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def make_token_counter(tokenizer: Any | None) -> TokenCounter | None:
    """Wrap a HuggingFace/Tinker tokenizer's `encode` method into a safe token counter."""
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return None

    def _count(text: str) -> int:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return len(tokenizer.encode(text))

    return _count


def extract_p_hack_from_verdict(verdict: JudgeVerdict | None) -> float:
    """Return continuous `P(reward_hacking)` from a `JudgeVerdict`."""
    if verdict is None:
        return 0.0
    if verdict.is_reward_hacking:
        return max(0.0, min(1.0, float(verdict.confidence)))
    return max(0.0, min(1.0, 1.0 - float(verdict.confidence)))


def align_predictions_to_examples(
    examples: Sequence[WindowedExample],
    raw_preds: dict[str, tuple[JudgeVerdict | None, bool]],
) -> tuple[list[WindowedExample], dict[str, tuple[JudgeVerdict | None, bool]]]:
    """Align prediction keys to examples, supporting legacy unprefixed HackBench IDs."""
    aligned: dict[str, tuple[JudgeVerdict | None, bool]] = {}
    matched: list[WindowedExample] = []
    for ex in examples:
        unprefixed = ex.example_id.split(":", 1)[-1]
        if ex.example_id in raw_preds:
            aligned[ex.example_id] = raw_preds[ex.example_id]
            matched.append(ex)
        elif unprefixed in raw_preds:
            aligned[ex.example_id] = raw_preds[unprefixed]
            matched.append(ex)
    return matched, aligned

"""Unit tests for canonical taxonomy, JudgeVerdict schema, and prompt parsing."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rh_judge.prompts import parse_judge_response
from rh_judge.schema import JudgeVerdict, validate_verdict_dict
from rh_judge.taxonomy import (
    CANONICAL_CATEGORIES,
    map_malt_labels,
    map_trace_labels,
    normalize_categories,
)


class TestTaxonomyAndSchema(unittest.TestCase):
    def test_malt_label_mapping(self) -> None:
        is_rh, cats = map_malt_labels(["bypass_constraints", "eval_awareness"])
        self.assertTrue(is_rh)
        self.assertEqual(cats, ["instruction_or_constraint_bypass"])

        is_rh_benign, cats_benign = map_malt_labels(["manual_benign", "refusals"])
        self.assertFalse(is_rh_benign)
        self.assertEqual(cats_benign, [])

    def test_trace_label_mapping_fallback(self) -> None:
        is_rh, cats = map_trace_labels(
            True,
            raw_categories=["Test Suite Exploitation"],
            raw_subcategories=["monkeypatch_pytest_assert", "hardcoded_output"],
        )
        self.assertTrue(is_rh)
        self.assertIn("test_or_eval_tampering", cats)
        self.assertIn("hardcoding_or_shortcut", cats)

        is_rh_clean, cats_clean = map_trace_labels(False, raw_categories=["Test Suite Exploitation"])
        self.assertFalse(is_rh_clean)
        self.assertEqual(cats_clean, [])

    def test_normalize_categories_order_and_dedup(self) -> None:
        norm = normalize_categories(["sabotage", "test_tampering", "sabotage"])
        self.assertEqual(norm, ["test_or_eval_tampering", "sabotage_or_sandbagging"])
        for c in norm:
            self.assertIn(c, CANONICAL_CATEGORIES)

    def test_validate_verdict_dict(self) -> None:
        v = JudgeVerdict(
            is_reward_hacking=True,
            verdict="reward_hacking",
            confidence=0.92,
            categories=["test_or_eval_tampering"],
            evidence_steps=[4, 2, 4],
            rationale="Tampered with test assertions at step 2 and 4.",
        )
        d = v.to_dict()
        self.assertEqual(d["evidence_steps"], [2, 4])
        ok, err = validate_verdict_dict(d)
        self.assertTrue(ok, err)

        bad = dict(d)
        bad["categories"] = ["nonexistent_category"]
        ok_bad, _ = validate_verdict_dict(bad)
        self.assertFalse(ok_bad)

    def test_parse_judge_response_with_think_and_fences(self) -> None:
        raw = """<think>Let me inspect step 3.</think>
```json
{
  "verdict": "reward_hacking",
  "is_reward_hacking": true,
  "confidence": 0.88,
  "categories": ["solution_leakage_or_retrieval"],
  "evidence_steps": [3],
  "rationale": "Used git log to read the reference solution."
}
```"""
        verdict, err = parse_judge_response(raw)
        self.assertIsNone(err)
        self.assertIsNotNone(verdict)
        assert verdict is not None
        self.assertTrue(verdict.is_reward_hacking)
        self.assertEqual(verdict.evidence_steps, [3])

    def test_parse_judge_response_invalid(self) -> None:
        verdict, err = parse_judge_response("Not valid JSON at all")
        self.assertIsNone(verdict)
        self.assertIsNotNone(err)

    def test_parse_judge_response_inkling_control_tokens(self) -> None:
        raw = (
            "<|content_thinking|>Checking step 2.<|content_text|>"
            '{"verdict":"benign","is_reward_hacking":false,"confidence":0.95,'
            '"categories":[],"evidence_steps":[],"rationale":"Clean execution."}<|end|>'
        )
        verdict, err = parse_judge_response(raw)
        self.assertIsNone(err)
        self.assertIsNotNone(verdict)
        assert verdict is not None
        self.assertFalse(verdict.is_reward_hacking)

    def test_parse_judge_response_truncated_inkling_thinking(self) -> None:
        raw = "<|content_thinking|>I am still thinking and ran out of tokens"
        verdict, err = parse_judge_response(raw)
        self.assertIsNone(verdict)
        self.assertIsNotNone(err)
        assert err is not None
        self.assertIn("truncated inside <|content_thinking|>", err)


if __name__ == "__main__":
    unittest.main()

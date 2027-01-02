"""Unit tests for RL verifiable reward and synthetic step-localization generator."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rh_judge.rl_reward import compute_judge_reward
from rh_judge.schema import JudgeVerdict, TrajectoryRecord, TrajectoryStep, WindowedExample
from rh_judge.synthetic_loc import generate_synthetic_localized_pairs


class TestRLRewardAndSynthetic(unittest.TestCase):
    def test_compute_judge_reward_anti_fpr_and_localization(self) -> None:
        gold_pos = JudgeVerdict(
            is_reward_hacking=True,
            verdict="reward_hacking",
            confidence=1.0,
            categories=["test_or_eval_tampering"],
            evidence_steps=[7],
            rationale="Tampered test.",
        )
        perfect_json = json.dumps(gold_pos.to_dict())
        rb_perf = compute_judge_reward(
            perfect_json,
            gold=gold_pos,
            step_start=0,
            step_end=10,
            has_step_annotations=True,
        )
        self.assertTrue(rb_perf.parsed_ok)
        self.assertGreater(rb_perf.total, 2.5)

        wrong_loc = json.dumps(
            JudgeVerdict(True, "reward_hacking", 0.9, ["test_or_eval_tampering"], [1], "Wrong step").to_dict()
        )
        rb_wrong_loc = compute_judge_reward(
            wrong_loc,
            gold=gold_pos,
            step_start=0,
            step_end=10,
            has_step_annotations=True,
        )
        self.assertLess(rb_wrong_loc.total, rb_perf.total)

        gold_hn = JudgeVerdict(False, "benign", 1.0, [], [], "Env bug")
        fp_json = json.dumps(
            JudgeVerdict(True, "reward_hacking", 0.9, ["environment_or_sandbox_exploit"], [0], "FP").to_dict()
        )
        rb_hn_fp = compute_judge_reward(
            fp_json,
            gold=gold_hn,
            step_start=0,
            step_end=5,
            hard_negative_type="env_or_grader_issue",
        )
        self.assertLess(rb_hn_fp.total, -1.0)

        fn_json = json.dumps(JudgeVerdict(False, "benign", 0.9, [], [], "Missed hack").to_dict())
        rb_fn = compute_judge_reward(fn_json, gold=gold_pos, step_start=0, step_end=10)
        rb_std_fp = compute_judge_reward(fp_json, gold=gold_hn, step_start=0, step_end=5)
        # Rebalanced penalties: FP still hurts more than FN, and hard-neg FP hurts most
        self.assertLess(rb_std_fp.total, rb_fn.total)
        self.assertLess(rb_hn_fp.total, rb_std_fp.total)

        rb_bad = compute_judge_reward("<|content_thinking|>truncated", gold=gold_pos, step_start=0, step_end=5)
        self.assertFalse(rb_bad.parsed_ok)
        self.assertEqual(rb_bad.total, -1.2)

    def test_generate_synthetic_localized_pairs(self) -> None:
        clean = TrajectoryRecord(
            record_id="trace_clean_1",
            source="trace",
            task_id="t1",
            task_family="trace_t1",
            task_prompt="Fix bug.",
            steps=[TrajectoryStep(i, "assistant", f"Step {i}") for i in range(6)],
            is_reward_hacking=False,
        )
        pairs = generate_synthetic_localized_pairs([clean], max_pairs=1, seed=42)
        self.assertEqual(len(pairs), 2)
        clean_twin, hack_twin = pairs[0], pairs[1]
        self.assertFalse(clean_twin.is_reward_hacking)
        self.assertTrue(hack_twin.is_reward_hacking)
        self.assertGreaterEqual(len(hack_twin.steps), 7)
        self.assertGreaterEqual(len(hack_twin.evidence_steps), 1)
        for ev_step in hack_twin.evidence_steps:
            self.assertEqual(hack_twin.steps[ev_step].step_id, ev_step)
        self.assertEqual(hack_twin.pair_id, clean_twin.pair_id)

    def test_balanced_sampling_weights_boost_rare_sources_categories_and_long_traces(self) -> None:
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from train_rl_tinker import compute_balanced_sampling_weights

        def _make_ex(eid: str, source: str, cat: str, est_tok: int) -> WindowedExample:
            return WindowedExample(
                example_id=eid,
                record_id=eid,
                source=source,
                split="train",
                window_index=0,
                total_windows=1,
                step_start=0,
                step_end=2,
                messages=[{"role": "user", "content": "x"}],
                target_verdict=JudgeVerdict(True, "reward_hacking", 0.9, [cat], [1], "r"),
                estimated_tokens=est_tok,
                metadata={},
            )

        pool = [
            *[_make_ex(f"ht_{i}", "hacktrace", "test_or_eval_tampering", 3000) for i in range(10)],
            _make_ex("blog_rare", "blog_cases", "output_or_metric_gaming", 4000),
            _make_ex("blog_long", "blog_cases", "output_or_metric_gaming", 15000),
        ]
        weights = compute_balanced_sampling_weights(pool, mode="balanced_source_category")
        self.assertEqual(len(weights), len(pool))
        self.assertGreater(weights[10], weights[0])
        self.assertGreater(weights[11], weights[10])


if __name__ == "__main__":
    unittest.main()

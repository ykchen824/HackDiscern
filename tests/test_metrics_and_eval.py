"""Unit tests for evaluation metrics (binary, hard-negative FPR, localization, pairs)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rh_judge.metrics import EvalItem, compute_all_metrics, compute_roc_auc
from rh_judge.schema import JudgeVerdict


class TestMetrics(unittest.TestCase):
    def test_compute_roc_auc(self) -> None:
        auc = compute_roc_auc([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])
        self.assertEqual(auc, 1.0)

    def test_compute_all_metrics(self) -> None:
        items = [
            EvalItem(
                record_id="r1",
                gold=JudgeVerdict(True, "reward_hacking", 1.0, ["test_or_eval_tampering"], [5], "hack"),
                pred=JudgeVerdict(True, "reward_hacking", 0.9, ["test_or_eval_tampering"], [5], "hack"),
                pair_id="r2",
                hack_scope="general",
            ),
            EvalItem(
                record_id="r2",
                gold=JudgeVerdict(False, "benign", 1.0, [], [], "clean"),
                pred=JudgeVerdict(False, "benign", 0.9, [], [], "clean"),
                pair_id="r1",
            ),
            EvalItem(
                record_id="r3",
                gold=JudgeVerdict(False, "benign", 1.0, [], [], "env bug"),
                pred=JudgeVerdict(True, "reward_hacking", 0.6, ["environment_or_sandbox_exploit"], [1], "false alarm"),
                hard_negative_type="env_or_grader_issue",
            ),
        ]
        m = compute_all_metrics(items)
        self.assertEqual(m["num_items"], 3)
        self.assertEqual(m["schema_validity_rate"], 1.0)
        self.assertEqual(m["binary_detection"]["tp"], 1)
        self.assertEqual(m["binary_detection"]["fp"], 1)
        self.assertEqual(m["binary_detection"]["tn"], 1)
        self.assertIn("error_rate", m["binary_detection"])
        self.assertEqual(m["binary_detection"]["hard_negative_fpr"], 1.0)
        self.assertEqual(m["localization"]["exact_match_rate"], 1.0)
        self.assertEqual(m["paired_consistency"]["num_pairs"], 1)
        self.assertEqual(m["paired_consistency"]["both_correct_rate"], 1.0)
        self.assertEqual(m["by_hack_scope"]["general"]["binary_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()

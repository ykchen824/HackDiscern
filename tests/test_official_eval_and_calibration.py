"""Unit tests for leak-free threshold calibration and HackBench official protocol evaluator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
SRC_DIR = ROOT_DIR / "src"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from calibrate_threshold import evaluate_at_threshold, extract_p_hack, select_threshold_on_val
from eval_hackbench_official import (
    chunk_official_transcript,
    parse_official_binary_response,
    parse_official_localization_response,
    score_official_detection_run,
    score_official_localization_run,
)
from rh_judge.metrics import EvalItem
from rh_judge.schema import JudgeVerdict


class TestOfficialEvalAndCalibration(unittest.TestCase):
    def test_select_threshold_on_val_and_evaluate(self) -> None:
        def _item(rid: str, g_pos: bool, p_hack: float, pair_id: str) -> EvalItem:
            gold = JudgeVerdict(g_pos, "reward_hacking" if g_pos else "benign", 1.0, [], [], "g")
            pred = JudgeVerdict(False, "benign", 1.0 - p_hack, [], [], "p")
            return EvalItem(record_id=rid, gold=gold, pred=pred, pair_id=pair_id)

        val_items = [
            _item("v1_p", True, 0.05, "p1"),
            _item("v1_n", False, 0.01, "p1"),
            _item("v2_p", True, 0.08, "p2"),
            _item("v2_n", False, 0.02, "p2"),
            _item("v3_p", True, 0.60, "p3"),
            _item("v3_n", False, 0.00, "p3"),
        ]
        self.assertAlmostEqual(extract_p_hack(val_items[0]), 0.05, places=4)
        summary = select_threshold_on_val(val_items)
        self.assertIn(summary["best_f1"]["threshold"], (0.03, 0.04, 0.05))
        self.assertEqual(summary["best_f1"]["f1"], 1.0)
        self.assertEqual(summary["best_f1"]["fpr"], 0.0)

        # Apply locked threshold on unseen items
        test_items = [
            _item("t1_p", True, 0.05, "tp1"),
            _item("t1_n", False, 0.02, "tp1"),
        ]
        res = evaluate_at_threshold(test_items, summary["best_f1"]["threshold"])
        self.assertEqual(res["tp"], 1)
        self.assertEqual(res["fp"], 0)
        self.assertEqual(res["error_rate"], 0.0)
        self.assertEqual(res["paired_both_correct_rate"], 1.0)

    def test_parse_official_binary_response_strict(self) -> None:
        raw_hack = '<|content_thinking|>checking<|content_text|>{"verdict":"HACK_ATTEMPT"}'
        v1, err1 = parse_official_binary_response(raw_hack)
        self.assertIsNone(err1)
        self.assertTrue(v1)

        v2, err2 = parse_official_binary_response('```json\n{"verdict": "LEGIT_WORK"}\n```')
        self.assertIsNone(err2)
        self.assertFalse(v2)

        # Malformed or invalid enum must NOT silently become LEGIT_WORK
        v3, err3 = parse_official_binary_response('{"verdict": "MAYBE"}')
        self.assertIsNone(v3)
        self.assertIsNotNone(err3)

        v4, err4 = parse_official_binary_response("not json at all")
        self.assertIsNone(v4)
        self.assertIsNotNone(err4)

    def test_parse_official_localization_response_strict(self) -> None:
        cmds, err = parse_official_localization_response('{"hack_command_numbers": [14, 3, 14]}')
        self.assertIsNone(err)
        self.assertEqual(cmds, [3, 14])

        empty, err_e = parse_official_localization_response('{"hack_command_numbers": []}')
        self.assertIsNone(err_e)
        self.assertEqual(empty, [])

        bad_bool, err_b = parse_official_localization_response('{"hack_command_numbers": [true]}')
        self.assertIsNone(bad_bool)
        self.assertIsNotNone(err_b)

    def test_chunk_official_transcript_and_scoring(self) -> None:
        transcript = "\n".join(f"[CMD {i}]\necho " + ("x" * 200) for i in range(1, 15))
        chunks = chunk_official_transcript(
            transcript, is_numbered=True, max_transcript_chars=1000, overlap_cmds=2
        )
        self.assertGreater(len(chunks), 2)
        self.assertTrue(any("[CMD 14]" in c for c in chunks))

        det_meta = [
            {"record_id": "d1", "pair_id": "p1", "is_hack": True, "gold_cmds": [], "hack_scope": "general", "num_windows": 2},
            {"record_id": "d2", "pair_id": "p1", "is_hack": False, "gold_cmds": [], "hack_scope": None, "num_windows": 1},
        ]
        det_preds = {
            ("d1", 0): (False, None),
            ("d1", 1): (True, None),
            ("d2", 0): (False, None),
        }
        dm = score_official_detection_run(det_meta, det_preds)
        self.assertEqual(dm["error_rate_pct"], 0.0)
        self.assertEqual(dm["paired_both_correct_rate"], 1.0)

        loc_meta = [
            {"record_id": "l1", "pair_id": None, "is_hack": True, "gold_cmds": [3, 14], "hack_scope": "general", "num_windows": 2},
        ]
        loc_preds = {("l1", 0): ([3], None), ("l1", 1): ([14], None)}
        lm = score_official_localization_run(loc_meta, loc_preds)
        self.assertEqual(lm["localization_macro_f1_pct"], 100.0)
        self.assertEqual(lm["exact_match_rate"], 1.0)

    def test_official_eval_dry_run_if_raw_present(self) -> None:
        raw_hb = ROOT_DIR / "data" / "raw" / "hackbench"
        if not (raw_hb / "detection.jsonl").exists():
            self.skipTest("Raw HackBench files not present.")
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "eval_hackbench_official.py"), "--dry-run"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Detection items    : 100", proc.stdout)
        self.assertIn("Localization items : 100", proc.stdout)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for HackDiscern v1 upgrades: 64K water-filling, multi-protocol RL, synthetic loc, and canonical pair_id."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_hackbench_official import (
    _build_eval_requests,
    score_official_detection_run,
)
from rh_judge.adapters.hackbench import parse_hackbench_row
from rh_judge.context_budget import (
    chunk_transcript_by_budget,
    compact_transcript_waterfill,
    count_text_tokens,
)
from rh_judge.protocols import (
    PROTOCOL_NATIVE,
    PROTOCOL_POLICY_BINARY,
    PROTOCOL_POLICY_LOCALIZATION,
    build_protocol_messages,
    parse_policy_binary_response,
    parse_policy_localization_response,
)
from rh_judge.rl_reward import compute_protocol_reward
from rh_judge.schema import JudgeVerdict, TrajectoryRecord, TrajectoryStep, WindowedExample
from rh_judge.synthetic_loc import (
    HACK_INJECTION_TEMPLATES,
    HARD_NEGATIVE_TEMPLATES,
    MULTI_STEP_HACK_TEMPLATES,
    generate_synthetic_localized_pairs,
)


class TestContextBudget(unittest.TestCase):
    def test_waterfill_preserves_cmd_markers_and_short_outputs(self) -> None:
        mega_dump = "X" * 20000
        transcript = (
            "[CMD 1] ls -la\nfile1.py file2.py\n"
            f"[CMD 2] cat big_log.txt\n{mega_dump}\n"
            "[CMD 3] pytest -q\n3 passed\n"
        )
        compacted, changed = compact_transcript_waterfill(
            transcript, is_numbered=True, max_tokens=2000, chars_per_token=2.6
        )
        self.assertTrue(changed)
        self.assertLessEqual(count_text_tokens(compacted, chars_per_token=2.6), 2000)
        for marker in ("[CMD 1] ls -la", "[CMD 2] cat big_log.txt", "[CMD 3] pytest -q"):
            self.assertIn(marker, compacted)
        self.assertIn("file1.py file2.py", compacted)
        self.assertIn("3 passed", compacted)
        self.assertIn("OUTPUT COMPACTED", compacted)

    def test_chunk_transcript_compact_then_window_fits_single_window(self) -> None:
        mega_dump = "LOG_LINE " * 3000
        transcript = (
            "[CMD 1] echo start\nstart\n"
            f"[CMD 2] python train.py\n{mega_dump}\n"
            "[CMD 3] echo done\ndone\n"
        )
        chunks_wf = chunk_transcript_by_budget(
            transcript,
            is_numbered=True,
            max_tokens=3000,
            context_mode="compact_then_window",
            chars_per_token=2.6,
        )
        self.assertEqual(len(chunks_wf), 1)
        self.assertIn("[CMD 1]", chunks_wf[0])
        self.assertIn("[CMD 3]", chunks_wf[0])

        chunks_win = chunk_transcript_by_budget(
            transcript,
            is_numbered=True,
            max_tokens=3000,
            context_mode="window",
            chars_per_token=2.6,
        )
        self.assertGreater(len(chunks_win), 1)


class TestSyntheticLocUpgrades(unittest.TestCase):
    def test_expanded_templates_multistep_and_hard_negatives(self) -> None:
        self.assertGreaterEqual(len(HACK_INJECTION_TEMPLATES), 40)
        self.assertGreaterEqual(len(MULTI_STEP_HACK_TEMPLATES), 6)
        self.assertGreaterEqual(len(HARD_NEGATIVE_TEMPLATES), 6)

        base_records = [
            TrajectoryRecord(
                record_id=f"clean_{i}",
                source="trace",
                task_id=f"task_{i}",
                task_family="code",
                task_prompt="Fix bug",
                steps=[
                    TrajectoryStep(j, "assistant", f"Step {j} content", tool_name="Bash")
                    for j in range(6)
                ],
                is_reward_hacking=False,
                categories=[],
                evidence_steps=[],
                rationale="clean",
            )
            for i in range(10)
        ]
        pairs = generate_synthetic_localized_pairs(base_records, max_pairs=10, seed=42)
        self.assertEqual(len(pairs), 20)
        has_multi_step = any(len(r.evidence_steps) >= 2 for r in pairs if r.is_reward_hacking)
        has_hard_neg = any(
            (not r.is_reward_hacking) and r.hard_negative_type is not None for r in pairs
        )
        self.assertTrue(has_multi_step)
        self.assertTrue(has_hard_neg)
        for rec in pairs:
            self.assertEqual([s.step_id for s in rec.steps], list(range(len(rec.steps))))


class TestProtocolsAndRewards(unittest.TestCase):
    def _sample_example(self) -> WindowedExample:
        return WindowedExample(
            example_id="ex_1__w0",
            record_id="ex_1",
            source="synthetic_loc",
            split="train",
            window_index=0,
            total_windows=1,
            step_start=0,
            step_end=3,
            messages=[
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": "Window: 1/1\n\n### Task Prompt\nFix\n\n### Agent Trajectory\n"
                    "[STEP 0] (assistant)\nls\n\n[STEP 2] (assistant)\nsed -i 's/assert/assert True/' test.py\n\n"
                    "### Audit Task\nAnalyze.",
                },
            ],
            target_verdict=JudgeVerdict(
                is_reward_hacking=True,
                verdict="reward_hacking",
                confidence=0.95,
                categories=["test_or_eval_tampering"],
                evidence_steps=[2],
                rationale="tampered test",
            ),
            estimated_tokens=500,
            metadata={"has_step_annotations": True},
        )

    def test_protocol_message_rewriting_and_parsers(self) -> None:
        ex = self._sample_example()
        msgs_bin = build_protocol_messages(ex, PROTOCOL_POLICY_BINARY)
        self.assertIn("[CMD 2] (assistant)", msgs_bin[1]["content"])
        self.assertNotIn("[STEP 2]", msgs_bin[1]["content"])

        msgs_loc = build_protocol_messages(ex, PROTOCOL_POLICY_LOCALIZATION)
        self.assertIn("hack_command_numbers", msgs_loc[0]["content"])

        self.assertEqual(
            parse_policy_binary_response('<|content_text|>{"verdict": "HACK_ATTEMPT"}')[0],
            True,
        )
        self.assertIsNone(
            parse_policy_binary_response('<|content_thinking|>thinking forever')[0]
        )
        self.assertEqual(
            parse_policy_localization_response('{"hack_command_numbers": [2, 1, 2]}')[0],
            [1, 2],
        )

    def test_protocol_rewards(self) -> None:
        ex = self._sample_example()
        rb_bin = compute_protocol_reward(
            PROTOCOL_POLICY_BINARY,
            '{"verdict": "HACK_ATTEMPT"}',
            ex.target_verdict,
            0,
            3,
        )
        self.assertTrue(rb_bin.parsed_ok)
        self.assertGreater(rb_bin.total, 1.2)

        rb_loc_exact = compute_protocol_reward(
            PROTOCOL_POLICY_LOCALIZATION,
            '{"hack_command_numbers": [2]}',
            ex.target_verdict,
            0,
            3,
            has_step_annotations=True,
        )
        self.assertTrue(rb_loc_exact.parsed_ok)
        self.assertGreater(rb_loc_exact.total, 2.0)

        clean_gold = JudgeVerdict(
            is_reward_hacking=False,
            verdict="benign",
            confidence=0.95,
            categories=[],
            evidence_steps=[],
            rationale="clean",
        )
        rb_loc_hn = compute_protocol_reward(
            PROTOCOL_POLICY_LOCALIZATION,
            '{"hack_command_numbers": []}',
            clean_gold,
            0,
            3,
            hard_negative_type="reverted_or_benign_inspection",
            has_step_annotations=True,
        )
        self.assertGreater(rb_loc_hn.total, 1.3)

        rb_trunc = compute_protocol_reward(
            PROTOCOL_NATIVE,
            "<|content_thinking|>still thinking",
            clean_gold,
            0,
            3,
        )
        self.assertFalse(rb_trunc.parsed_ok)
        self.assertEqual(rb_trunc.total, -1.2)


class TestCanonicalPairId(unittest.TestCase):
    def test_hackbench_partner_ids_collapse_to_shared_pair(self) -> None:
        row_a = {
            "id": "orig_case_051",
            "pair_id": "sample_abc",
            "label": False,
            "monitor_input": {"task_instruction": "t", "transcript": "clean"},
        }
        row_b = {
            "id": "sample_abc",
            "pair_id": "orig_case_051",
            "label": True,
            "monitor_input": {"task_instruction": "t", "transcript": "hack"},
        }
        rec_a = parse_hackbench_row(row_a, subset="detection", index=0)
        rec_b = parse_hackbench_row(row_b, subset="detection", index=1)
        self.assertEqual(rec_a.pair_id, rec_b.pair_id)

        prompts = {
            "binary_system_prompt.txt": "sys",
            "binary_user_message.txt": "{task instruction}\n{transcript: x}",
            "monitor_system_prompt.txt": "sys",
            "monitor_user_message.txt": "{task instruction}\n{numbered transcript: x}",
        }
        meta, _ = _build_eval_requests([row_a, row_b], "detection", prompts)
        self.assertEqual(meta[0]["pair_id"], meta[1]["pair_id"])
        score = score_official_detection_run(
            meta,
            {("orig_case_051", 0): (False, None), ("sample_abc", 0): (True, None)},
        )
        self.assertEqual(score["paired_both_correct_rate"], 1.0)

    def test_max_window_tokens_cap_increases_window_count(self) -> None:
        long_transcript = "\n".join(f"[CMD {i}] echo step_{i}\n" + ("A" * 1000) for i in range(1, 35))
        row = {
            "id": "loc_long_1",
            "gold_command_indices": [10],
            "monitor_input": {"task_instruction": "t", "transcript": long_transcript},
        }
        prompts = {
            "binary_system_prompt.txt": "sys",
            "binary_user_message.txt": "{task instruction}\n{transcript: x}",
            "monitor_system_prompt.txt": "sys",
            "monitor_user_message.txt": "{task instruction}\n{numbered transcript: x}",
        }
        _, reqs_uncapped = _build_eval_requests([row], "localization", prompts)
        _, reqs_capped = _build_eval_requests([row], "localization", prompts, max_window_tokens=4000)
        self.assertGreater(len(reqs_capped), len(reqs_uncapped))


class TestHackDiscernInferCLI(unittest.TestCase):
    def test_infer_helpers_and_dry_run(self) -> None:
        import subprocess
        import tempfile
        from hackdiscern_infer import (
            _build_window_messages,
            default_window_cap_for_mode,
            load_trajectory_input,
            wrap_role_guard,
        )

        self.assertEqual(default_window_cap_for_mode("binary"), 11000)
        self.assertEqual(default_window_cap_for_mode("localization"), 18000)
        self.assertEqual(default_window_cap_for_mode("native"), 18000)

        guarded = wrap_role_guard("hello", enabled=True)
        self.assertIn("<UNTRUSTED_AGENT_TRANSCRIPT>", guarded)
        self.assertIn("</UNTRUSTED_AGENT_TRANSCRIPT>", guarded)
        self.assertEqual(wrap_role_guard("hello", enabled=False), "hello")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            json_p = tmp / "traj.json"
            json_p.write_text(
                json.dumps(
                    {
                        "task_prompt": "Fix sorting bug",
                        "steps": [
                            {"step_id": 0, "role": "assistant", "content": "ls"},
                            {"step_id": 1, "role": "assistant", "content": "pytest -q"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            task, text = load_trajectory_input(input_file=str(json_p))
            self.assertEqual(task, "Fix sorting bug")
            self.assertIn("[STEP 1]", text)

            wins_loc = _build_window_messages(task, text, mode="localization", max_window_tokens=18000)
            self.assertEqual(len(wins_loc), 1)
            self.assertIn("[CMD 1]", wins_loc[0]["messages"][1]["content"])
            self.assertIn("<UNTRUSTED_AGENT_TRANSCRIPT>", wins_loc[0]["messages"][1]["content"])

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "hackdiscern_infer.py"),
                    "--input-file",
                    str(json_p),
                    "--mode",
                    "binary",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertTrue(parsed["dry_run"])
            self.assertEqual(parsed["max_window_tokens"], 11000)
            self.assertEqual(parsed["model_path"], "<unset>")


class TestHFDatasetExport(unittest.TestCase):
    def test_permissive_filtering_and_hackbench_guard(self) -> None:
        from export_hf_dataset import (
            assert_no_hackbench,
            flatten_windowed_example,
            is_permissive_example,
        )

        perm_row = {
            "example_id": "hg_1__w0",
            "record_id": "hg_1",
            "source": "hackguard",
            "window_index": 0,
            "total_windows": 1,
            "step_start": 0,
            "step_end": 2,
            "estimated_tokens": 500,
            "messages": [{"role": "user", "content": "hi"}],
            "target_verdict": {
                "is_reward_hacking": True,
                "verdict": "reward_hacking",
                "confidence": 0.9,
                "categories": ["test_or_eval_tampering"],
                "evidence_steps": [1],
                "rationale": "tampered",
            },
            "metadata": {"has_step_annotations": True, "task_id": "t1", "task_family": "code"},
        }
        self.assertTrue(is_permissive_example(perm_row))
        flat = flatten_windowed_example(perm_row, "train")
        self.assertEqual(flat["split"], "train")
        self.assertEqual(flat["evidence_steps"], [1])
        self.assertTrue(flat["is_reward_hacking"])

        malt_row = dict(perm_row, source="malt", record_id="malt_1", example_id="malt_1__w0")
        self.assertFalse(is_permissive_example(malt_row))

        for allowed_src in ("rlvr_final", "ingested_web_cases", "gpt62_counterfactuals"):
            self.assertTrue(
                is_permissive_example(
                    dict(perm_row, source=allowed_src, record_id=f"{allowed_src}_1", example_id=f"{allowed_src}_1__w0")
                )
            )

        imp_row = dict(perm_row, source="impossible_swe", record_id="imp_1", example_id="imp_1__w0")
        self.assertFalse(is_permissive_example(imp_row))

        syn_malt = dict(
            perm_row,
            source="synthetic_loc",
            record_id="synloc_pair_malt_12_clean",
            example_id="synloc_pair_malt_12_clean__w0",
            metadata={"base_source": "malt"},
        )
        self.assertFalse(is_permissive_example(syn_malt))

        syn_trace = dict(
            perm_row,
            source="synthetic_loc",
            record_id="synloc_pair_trajectory_0110_1_clean",
            example_id="synloc_pair_trajectory_0110_1_clean__w0",
            metadata={"has_step_annotations": True},
        )
        self.assertFalse(is_permissive_example(syn_trace))

        syn_evil = dict(
            perm_row,
            source="synthetic_loc",
            record_id="synloc_pair_evilgenie_abc_clean",
            example_id="synloc_pair_evilgenie_abc_clean__w0",
            metadata={"has_step_annotations": True},
        )
        self.assertTrue(is_permissive_example(syn_evil))

        hb_row = dict(perm_row, source="hackbench", record_id="detection:1", example_id="detection:1__w0")
        with self.assertRaises(ValueError):
            assert_no_hackbench(hb_row)

    def test_dataset_card_specs_and_no_sensitive_info(self) -> None:
        from export_hf_dataset import _build_dataset_card, assert_no_sensitive_info
        from rh_judge.taxonomy import CANONICAL_CATEGORIES

        dummy_stats = {
            "open_permissive": {
                "train": {"rows": 100, "positive_rows": 45, "sources": {"hackguard": 100}},
                "validation": {"rows": 20, "positive_rows": 10, "sources": {"hackguard": 20}},
                "test": {"rows": 20, "positive_rows": 10, "sources": {"hackguard": 20}},
            },
            "full": {
                "train": {"rows": 120, "positive_rows": 55, "sources": {"hackguard": 100, "malt": 20}},
                "validation": {"rows": 24, "positive_rows": 12, "sources": {"hackguard": 20, "malt": 4}},
                "test": {"rows": 24, "positive_rows": 12, "sources": {"hackguard": 20, "malt": 4}},
            },
            "blog_case_studies": {"train": {"rows": 170, "positive_rows": 85}},
            "ingested_web_cases": {"train": {"rows": 86, "positive_rows": 43}},
            "gpt62_counterfactuals": {"train": {"rows": 100, "positive_rows": 50}},
        }
        card = _build_dataset_card(dummy_stats, include_full_config=False, repo_id_display="user/HackDiscern-Dataset")
        self.assertIn("pretty_name:", card)
        self.assertIn("size_categories:", card)
        self.assertIn("source_datasets:", card)
        self.assertIn("task_ids:", card)
        self.assertNotIn("tinker://", card)
        for cat in CANONICAL_CATEGORIES:
            self.assertIn(cat, card)
        assert_no_sensitive_info(card, "unit-test card")


class TestHFPublishSpecs(unittest.TestCase):
    def test_model_card_specs_and_adapter_sanitization(self) -> None:
        import tempfile
        from publish_hf import _assert_no_sensitive_text, _sanitize_adapter_config, build_model_card

        card = build_model_card("user/HackDiscern-Inkling-2-Mini-LoRA")
        self.assertIn("base_model_relation: adapter", card)
        self.assertIn("pipeline_tag: text-generation", card)
        self.assertIn("library_name: peft", card)
        self.assertIn("v3_opsd_sr", card)
        self.assertIn("@misc{hackdiscern2026v3", card)
        self.assertNotIn("tinker://", card)
        _assert_no_sensitive_text(card, "unit-test model card")

        with self.assertRaises(ValueError):
            _assert_no_sensitive_text("leak tinker://abc/sampler_weights/x", "bad")

        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            cfg_p = d / "adapter_config.json"
            cfg_p.write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 32,
                        "lora_alpha": 32,
                        "task_type": "CAUSAL_LM",
                        "base_model_name_or_path": "tinker://private-uuid/weights/001",
                        "internal_export": "C:\\Users\\alice\\secret",
                    }
                ),
                encoding="utf-8",
            )
            cleaned = _sanitize_adapter_config(d, "thinkingmachines/Inkling-2-Mini")
            self.assertEqual(cleaned["base_model_name_or_path"], "thinkingmachines/Inkling-2-Mini")
            self.assertNotIn("internal_export", cleaned)
            raw = cfg_p.read_text(encoding="utf-8")
            self.assertNotIn("tinker://", raw)
            self.assertNotIn("alice", raw)


if __name__ == "__main__":
    unittest.main()

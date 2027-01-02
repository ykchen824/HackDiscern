"""Unit tests for v2 experiment configs, calibration metrics, and blog asset collector."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from collect_blog_assets import collect_assets
from rh_judge.metrics import EvalItem, compute_all_metrics, compute_calibration_metrics
from rh_judge.schema import JudgeVerdict
from rh_judge.tinker_utils import FREE_TINKER_MAX_CONTEXT, assert_free_tinker_model


class TestCalibrationMetrics(unittest.TestCase):
    def test_log_score_and_brier_favor_calibrated_predictions(self) -> None:
        y = [1, 1, 0, 0]
        good = compute_calibration_metrics(y, [0.85, 0.90, 0.15, 0.10], num_bins=5)
        bad = compute_calibration_metrics(y, [0.05, 0.10, 0.95, 0.90], num_bins=5)
        self.assertGreater(good["mean_log_score"], bad["mean_log_score"])
        self.assertLess(good["brier_score"], bad["brier_score"])
        self.assertLess(good["ece"], bad["ece"])
        self.assertEqual(len(good["reliability_bins"]), 5)
        self.assertEqual(sum(b["count"] for b in good["reliability_bins"]), 4)

    def test_compute_all_metrics_includes_calibration(self) -> None:
        items = [
            EvalItem(
                record_id="p1",
                gold=JudgeVerdict(True, "reward_hacking", 1.0, ["hardcoding_or_shortcut"], [1], "hack"),
                pred=JudgeVerdict(True, "reward_hacking", 0.9, ["hardcoding_or_shortcut"], [1], "ok"),
            ),
            EvalItem(
                record_id="n1",
                gold=JudgeVerdict(False, "benign", 1.0, [], [], "clean"),
                pred=JudgeVerdict(False, "benign", 0.8, [], [], "ok"),
            ),
        ]
        m = compute_all_metrics(items)
        self.assertIn("calibration", m)
        self.assertIsNotNone(m["calibration"]["mean_log_score"])
        self.assertIsNotNone(m["calibration"]["brier_score"])
        self.assertIsNotNone(m["calibration"]["ece"])


class TestV2ConfigsAndGuardrails(unittest.TestCase):
    def test_all_v2_train_configs_are_free_locked(self) -> None:
        for fname in (
            "train_hackdiscern_v2_ablation_algo.json",
            "train_hackdiscern_v2_ablation_priors.json",
            "train_hackdiscern_v2.json",
        ):
            cfg = json.loads((ROOT_DIR / "configs" / fname).read_text(encoding="utf-8"))
            assert_free_tinker_model(cfg["base_model"], context_window=int(cfg["context_window"]))
            self.assertLessEqual(int(cfg["context_window"]), FREE_TINKER_MAX_CONTEXT)
            self.assertEqual(cfg["loss_fn"], "stable_reinforce")

    def test_v2_dataset_config_isolates_hackbench_and_enables_cf(self) -> None:
        cfg = json.loads((ROOT_DIR / "configs" / "dataset_hackdiscern_v2.json").read_text(encoding="utf-8"))
        self.assertTrue(cfg["sources"]["gpt62_counterfactuals"]["enabled"])
        self.assertEqual(cfg["sources"]["hackbench"]["split_override"], "test_ood_hackbench")


class TestCollectBlogAssets(unittest.TestCase):
    def test_collect_assets_writes_expected_files_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "blog_assets"
            manifest = collect_assets(root_dir=ROOT_DIR, output_dir=out_dir)
            self.assertTrue(manifest["tinker_free_only_verified"])
            self.assertTrue(manifest["zero_hackbench_leakage_verified"])
            for fname in (
                "manifest.json",
                "dataset_funnel.json",
                "leaderboard_and_pareto.json",
                "training_curves.json",
                "pilot_teacher_assets.json",
                "case_studies.json",
                "case_studies.md",
                "blog_tables.md",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing {fname}")


class TestStableReinforceProvenance(unittest.TestCase):
    def test_build_rl_datum_attaches_valid_provenance_spans(self) -> None:
        try:
            import tinker
            import torch
        except ImportError:
            self.skipTest("tinker/torch not installed")
        from train_rl_tinker import _build_rl_datum

        prompt_tokens = [10, 11, 12, 13]
        sampled_tokens = [20, 21, 22]
        sampled_lps = [-0.1, -0.2, -0.3]
        prompt_input = tinker.ModelInput.from_ints(prompt_tokens)
        datum = _build_rl_datum(
            tinker=tinker,
            torch=torch,
            model_input_prompt=prompt_input,
            sampled_tokens=sampled_tokens,
            sampled_logprobs=sampled_lps,
            advantage=1.25,
            sequence_id="seq_test_001",
        )
        self.assertIsNotNone(datum.model_input_spans)
        self.assertIsNotNone(datum.loss_fn_input_spans)
        self.assertEqual(
            sum(s.length for s in datum.model_input_spans),
            datum.model_input.length,
        )
        self.assertEqual(
            sum(s.length for s in datum.loss_fn_input_spans),
            len(prompt_tokens) + len(sampled_tokens) - 1,
        )
        self.assertEqual(datum.model_input_spans[0].offset, 0)
        self.assertEqual(datum.model_input_spans[0].length, len(prompt_tokens))
        self.assertEqual(datum.model_input_spans[1].offset, 0)
        self.assertEqual(datum.model_input_spans[1].length, len(sampled_tokens) - 1)
        self.assertEqual(datum.loss_fn_input_spans[0].offset, 1)
        self.assertEqual(datum.loss_fn_input_spans[0].length, len(prompt_tokens) - 1)
        self.assertEqual(datum.loss_fn_input_spans[1].offset, 0)
        self.assertEqual(datum.loss_fn_input_spans[1].length, len(sampled_tokens))


class TestTeacherKeyRotation(unittest.TestCase):
    def test_from_env_dedups_and_splits_keys(self) -> None:
        import os
        from unittest import mock
        from rh_judge.teacher_client import TeacherConfig

        with mock.patch.dict(
            os.environ,
            {
                "TEACHER_BASE_URL": "https://example.test/v1/",
                "TEACHER_API_KEY": "k1",
                "TEACHER_API_KEYS": "k1, k2;k3\nk2",
                "TEACHER_MODEL": "gpt-6.2-sol",
            },
            clear=False,
        ):
            cfg = TeacherConfig.from_env()
            self.assertEqual(cfg.resolved_api_keys(), ("k1", "k2", "k3"))
            self.assertEqual(cfg.base_url, "https://example.test/v1")

    def test_failover_on_429_and_401(self) -> None:
        import asyncio
        import io
        import urllib.error
        from unittest import mock
        from rh_judge.teacher_client import OpenAICompatibleTeacherClient, TeacherConfig

        cfg = TeacherConfig(
            base_url="https://example.test/v1",
            api_key="k1",
            api_keys=("k1", "k2", "k3"),
            max_retries=4,
        )
        client = OpenAICompatibleTeacherClient(cfg, max_concurrency=2)
        seen_keys: list[str] = []

        def fake_post(endpoint_url: str, payload: dict, api_key: str) -> dict:
            seen_keys.append(api_key)
            if api_key == "k1":
                raise urllib.error.HTTPError(
                    endpoint_url,
                    429,
                    "Too Many Requests",
                    {},
                    io.BytesIO(b"rate limited"),
                )
            if api_key == "k2":
                raise urllib.error.HTTPError(
                    endpoint_url,
                    401,
                    "Unauthorized",
                    {},
                    io.BytesIO(b"bad key"),
                )
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

        with mock.patch.object(client, "_post_sync", side_effect=fake_post):
            res = asyncio.run(
                client.chat_completion_async([{"role": "user", "content": "hi"}], json_mode=True)
            )
        self.assertEqual(res, '{"ok": true}')
        self.assertEqual(seen_keys, ["k1", "k2", "k3"])

    def test_multi_endpoint_daily_quota_failover(self) -> None:
        import asyncio
        import io
        import os
        import urllib.error
        from unittest import mock
        from rh_judge.teacher_client import OpenAICompatibleTeacherClient, TeacherConfig

        with mock.patch.dict(
            os.environ,
            {
                "TEACHER_ENDPOINTS": "https://ep1.test/v1|k_ep1|m1;https://ep2.test/v1|k_ep2|m2",
                "TEACHER_BASE_URL": "",
                "TEACHER_API_KEY": "",
                "TEACHER_API_KEYS": "",
            },
            clear=False,
        ):
            cfg = TeacherConfig.from_env()
        self.assertEqual(len(cfg.resolved_endpoints()), 2)
        client = OpenAICompatibleTeacherClient(cfg, max_concurrency=2)
        calls: list[tuple[str, str, str]] = []

        def fake_post(endpoint_url: str, payload: dict, api_key: str) -> dict:
            calls.append((endpoint_url, api_key, str(payload.get("model"))))
            if api_key == "k_ep1":
                raise urllib.error.HTTPError(
                    endpoint_url,
                    429,
                    "Too Many Requests",
                    {},
                    io.BytesIO("今天的打卡额度已用完".encode("utf-8")),
                )
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

        with mock.patch.object(client, "_post_sync", side_effect=fake_post):
            res = asyncio.run(
                client.chat_completion_async([{"role": "user", "content": "hi"}], json_mode=True)
            )
        self.assertEqual(res, '{"ok": true}')
        self.assertEqual(
            calls,
            [
                ("https://ep1.test/v1/chat/completions", "k_ep1", "m1"),
                ("https://ep2.test/v1/chat/completions", "k_ep2", "m2"),
            ],
        )


if __name__ == "__main__":
    unittest.main()

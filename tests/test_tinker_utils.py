"""Unit tests for Tinker utility helpers (no live Tinker API required)."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rh_judge.tinker_utils import (
    _shrink_user_message,
    async_call_with_backoff,
    await_tinker_future,
    compute_weighted_cross_entropy_loss,
    fit_generation_prompt_to_budget,
    is_retryable_tinker_error,
    resolve_tokenizer_model_name,
)


class TestTinkerUtils(unittest.TestCase):
    def test_resolve_tokenizer_model_name(self) -> None:
        self.assertEqual(
            resolve_tokenizer_model_name("thinkingmachines/Inkling-2-Mini:peft:65536:free"),
            "thinkingmachines/Inkling-2-Mini",
        )
        self.assertEqual(
            resolve_tokenizer_model_name("thinkingmachines/Inkling-2-Mini", "custom/tok"),
            "custom/tok",
        )

    def test_compute_weighted_cross_entropy_loss(self) -> None:
        result = SimpleNamespace(
            loss_fn_outputs=[
                {"logprobs": [-1.0, -2.0, -0.5]},
                {"logprobs": [-0.5, -1.5]},
            ]
        )
        batch = [
            SimpleNamespace(loss_fn_inputs={"weights": [0.0, 1.0, 1.0]}),
            SimpleNamespace(loss_fn_inputs={"weights": [0.0, 1.0]}),
        ]
        # Weighted NLL = -(-2.0*1 - 0.5*1 - 1.5*1) / 3 = 4.0 / 3
        loss = compute_weighted_cross_entropy_loss(result, batch)
        self.assertIsNotNone(loss)
        assert loss is not None
        self.assertAlmostEqual(loss, 4.0 / 3.0, places=5)

    def test_is_retryable_tinker_error(self) -> None:
        self.assertTrue(is_retryable_tinker_error(RuntimeError("HTTP 429 rate limit exceeded")))
        self.assertTrue(is_retryable_tinker_error(TimeoutError("Request timeout")))
        self.assertFalse(is_retryable_tinker_error(ValueError("Invalid base_model")))

    def test_shrink_user_message_and_fit_budget(self) -> None:
        msgs = [
            {"role": "system", "content": "SYS_HEAD"},
            {"role": "user", "content": "TASK_START " + ("x" * 4000) + " AUDIT_END"},
        ]
        shrunk = _shrink_user_message(msgs, keep_ratio=0.5)
        self.assertEqual(shrunk[0]["content"], "SYS_HEAD")
        self.assertIn("TASK_START", shrunk[1]["content"])
        self.assertIn("AUDIT_END", shrunk[1]["content"])
        self.assertIn("MIDDLE TRUNCATED", shrunk[1]["content"])

        class FakeRenderer:
            def build_generation_prompt(self, messages, effort=0.0):
                total_chars = sum(len(m["content"]) for m in messages)
                return SimpleNamespace(length=total_chars)

        out = fit_generation_prompt_to_budget(
            msgs,
            renderer=FakeRenderer(),
            max_prompt_tokens=1500,
        )
        self.assertLessEqual(out.length, 1500)

    def test_await_tinker_future_and_async_backoff(self) -> None:
        class FakeAsyncFuture:
            def result(self):
                raise AssertionError("Sync result() should not be called inside async!")

            async def result_async(self):
                return "ok_async"

        res = asyncio.run(await_tinker_future(FakeAsyncFuture()))
        self.assertEqual(res, "ok_async")

        attempts = {"n": 0}

        async def flaky():
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise RuntimeError("429 rate limit")
            return "recovered"

        out = asyncio.run(async_call_with_backoff(flaky, max_attempts=3, base_delay_sec=0.01))
        self.assertEqual(out, "recovered")
        self.assertEqual(attempts["n"], 2)


if __name__ == "__main__":
    unittest.main()

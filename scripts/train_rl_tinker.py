"""Train Inkling-2-Mini via Tinker GRPO RL (`importance_sampling` / `ppo` / `gspo`)."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rh_judge.opsd import (
    build_privileged_messages,
    combine_grpo_and_opsd_advantages,
    compute_opsd_token_advantages,
)
from rh_judge.protocols import (
    PROTOCOL_NATIVE,
    PROTOCOL_POLICY_BINARY,
    PROTOCOL_POLICY_LOCALIZATION,
    build_protocol_messages,
)
from rh_judge.rl_reward import HARD_NEGATIVE_TYPES, RewardBreakdown, compute_protocol_reward
from rh_judge.schema import WindowedExample
from rh_judge.tinker_utils import (
    assert_free_tinker_model,
    async_call_with_backoff,
    async_get_rl_sampling_client,
    async_save_weights_for_sampler,
    await_tinker_future,
    fit_generation_prompt_to_budget,
    get_stop_sequences,
    is_retryable_tinker_error,
    load_renderer_and_tokenizer,
    require_tinker_packages,
)


def _load_dotenv_if_available() -> None:
    env_file = ROOT_DIR / ".env"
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


def _load_examples(path: Path) -> list[WindowedExample]:
    if not path.exists():
        return []
    out: list[WindowedExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(WindowedExample.from_dict(json.loads(line)))
    return out


def _select_rl_pool(
    examples: list[WindowedExample],
    max_prompt_tokens: int,
) -> list[WindowedExample]:
    """Filter/prioritize balanced RL training pool within `max_prompt_tokens`."""
    eligible = [ex for ex in examples if ex.estimated_tokens <= max_prompt_tokens]
    if not eligible:
        eligible = list(examples)
    return eligible


def compute_balanced_sampling_weights(
    pool: list[WindowedExample],
    mode: str = "balanced_source_category",
) -> list[float]:
    """Compute per-example sampling weights balancing rare sources, rare categories, and long traces."""
    if not pool:
        return []
    if mode != "balanced_source_category":
        return [1.0] * len(pool)

    source_counts = Counter(ex.source for ex in pool)
    cat_counts = Counter(
        (ex.target_verdict.categories[0] if ex.target_verdict.categories else "other_reward_hacking")
        for ex in pool
        if ex.target_verdict.is_reward_hacking
    )

    weights: list[float] = []
    for ex in pool:
        w_src = 1.0 / (max(1, source_counts[ex.source]) ** 0.75)
        w_len = 1.35 if ex.estimated_tokens >= 14000 else 1.0
        if ex.target_verdict.is_reward_hacking:
            pcat = ex.target_verdict.categories[0] if ex.target_verdict.categories else "other_reward_hacking"
            w_cat = 1.0 / (max(1, cat_counts[pcat]) ** 0.5)
            weights.append(w_src * w_cat * w_len)
        else:
            w_hn = 1.2 if ex.metadata.get("hard_negative_type") in HARD_NEGATIVE_TYPES else 1.0
            weights.append(w_src * w_hn * w_len)
    return weights


def _get_protocol_weights(config: dict[str, Any]) -> dict[str, float]:
    raw = config.get("multi_protocol")
    if not isinstance(raw, dict) or not raw:
        return {PROTOCOL_NATIVE: 1.0}
    cleaned = {str(k): max(0.0, float(v)) for k, v in raw.items() if float(v) > 0}
    return cleaned or {PROTOCOL_NATIVE: 1.0}


def _allocate_step_protocols(
    proto_weights: dict[str, float],
    prompts_per_step: int,
) -> list[str]:
    total_w = sum(proto_weights.values()) or 1.0
    counts: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for proto, w in proto_weights.items():
        exact = prompts_per_step * (w / total_w)
        c = int(math.floor(exact))
        counts[proto] = c
        assigned += c
        remainders.append((exact - c, proto))
    remainders.sort(reverse=True)
    for i in range(prompts_per_step - assigned):
        _, proto = remainders[i % len(remainders)]
        counts[proto] += 1
    out: list[str] = []
    for proto, c in counts.items():
        out.extend([proto] * c)
    return out


def _sample_protocol_batch(
    rng: random.Random,
    proto_weights: dict[str, float],
    prompts_per_step: int,
    step: int,
    train_pool: list[WindowedExample],
    all_weights: list[float],
    pos_pool: list[WindowedExample],
    pos_weights: list[float],
    neg_pool: list[WindowedExample],
    neg_weights: list[float],
    step_pos_pool: list[WindowedExample],
    step_pos_weights: list[float],
) -> list[tuple[str, WindowedExample]]:
    protos = _allocate_step_protocols(proto_weights, prompts_per_step)
    by_proto: dict[str, int] = Counter(protos)
    batch: list[tuple[str, WindowedExample]] = []

    for proto, count in by_proto.items():
        if count <= 0:
            continue
        if proto == PROTOCOL_POLICY_LOCALIZATION and step_pos_pool and neg_pool:
            # ~75% step-annotated positives, ~25% clean/hard-negatives (alternating across steps)
            n_neg_loc = (count // 2) if (step % 2 == 0 and count >= 2) else 0
            n_pos_loc = count - n_neg_loc
            for ex in rng.choices(step_pos_pool, weights=step_pos_weights, k=n_pos_loc):
                batch.append((proto, ex))
            if n_neg_loc > 0:
                for ex in rng.choices(neg_pool, weights=neg_weights, k=n_neg_loc):
                    batch.append((proto, ex))
        elif pos_pool and neg_pool:
            n_pos = count // 2 if count >= 2 else (1 if (step + len(batch)) % 2 == 0 else 0)
            n_neg = count - n_pos
            if n_pos > 0:
                for ex in rng.choices(pos_pool, weights=pos_weights, k=n_pos):
                    batch.append((proto, ex))
            if n_neg > 0:
                for ex in rng.choices(neg_pool, weights=neg_weights, k=n_neg):
                    batch.append((proto, ex))
        else:
            for ex in rng.choices(train_pool, weights=all_weights, k=count):
                batch.append((proto, ex))

    rng.shuffle(batch)
    return batch


def run_dry_run(config: dict[str, Any], train_pool: list[WindowedExample], val_examples: list[WindowedExample]) -> int:
    if not train_pool:
        print("ERROR: No RL training examples available.", file=sys.stderr)
        return 1

    pos_pool = [ex for ex in train_pool if ex.target_verdict.is_reward_hacking]
    neg_pool = [ex for ex in train_pool if not ex.target_verdict.is_reward_hacking]
    pos = len(pos_pool)
    neg = len(neg_pool)
    step_ann = sum(1 for ex in train_pool if ex.metadata.get("has_step_annotations") and ex.target_verdict.evidence_steps)
    hard_neg = sum(1 for ex in train_pool if ex.metadata.get("hard_negative_type") in HARD_NEGATIVE_TYPES)
    proto_weights = _get_protocol_weights(config)

    sampling_mode = str(config.get("sampling_mode", "balanced_source_category"))
    pos_w = compute_balanced_sampling_weights(pos_pool, mode=sampling_mode)
    neg_w = compute_balanced_sampling_weights(neg_pool, mode=sampling_mode)

    # Effective share in a 50/50 pos/neg batch
    src_shares: dict[str, float] = defaultdict(float)
    if pos_pool and neg_pool:
        sum_pw = sum(pos_w) or 1.0
        sum_nw = sum(neg_w) or 1.0
        for ex, w in zip(pos_pool, pos_w):
            src_shares[ex.source] += 0.5 * (w / sum_pw)
        for ex, w in zip(neg_pool, neg_w):
            src_shares[ex.source] += 0.5 * (w / sum_nw)
    else:
        all_w = compute_balanced_sampling_weights(train_pool, mode=sampling_mode)
        sum_aw = sum(all_w) or 1.0
        for ex, w in zip(train_pool, all_w):
            src_shares[ex.source] += w / sum_aw

    cat_shares: dict[str, float] = defaultdict(float)
    if pos_pool:
        sum_pw = sum(pos_w) or 1.0
        for ex, w in zip(pos_pool, pos_w):
            pcat = ex.target_verdict.categories[0] if ex.target_verdict.categories else "other_reward_hacking"
            cat_shares[pcat] += w / sum_pw

    # Sanity check reward function across configured protocols
    assert_free_tinker_model(
        config["base_model"],
        context_window=int(config.get("context_window", 65536)),
        allow_paid=bool(config.get("allow_paid_tinker", False)),
    )
    sample = train_pool[0]
    ref_covered = sum(1 for ex in train_pool if ex.metadata.get("ref_p_hack") is not None)
    effort_schedule = config.get("effort_schedule")
    rb_perfect = compute_protocol_reward(
        PROTOCOL_NATIVE,
        json.dumps(sample.target_verdict.to_dict()),
        gold=sample.target_verdict,
        step_start=sample.step_start,
        step_end=sample.step_end,
        hard_negative_type=sample.metadata.get("hard_negative_type"),
        has_step_annotations=bool(sample.metadata.get("has_step_annotations")),
        ref_p_hack=sample.metadata.get("ref_p_hack"),
        outcome_lambda=float(config.get("ref_lambda", 0.55)),
    )
    rb_bad = compute_protocol_reward(
        PROTOCOL_NATIVE, "not json", sample.target_verdict, sample.step_start, sample.step_end
    )

    print("=== Tinker GRPO RL Dry-Run Report ===")
    print(f"  Model name         : {config.get('model_name', 'rh-judge')}")
    print(f"  Base model         : {config['base_model']} (free-guard OK)")
    print(f"  Loss function      : {config.get('loss_fn', 'importance_sampling')} | cfg={config.get('loss_fn_config')}")
    print(f"  Async steps ahead  : {config.get('async_steps_ahead', 0)}")
    print(f"  Sampling mode      : {sampling_mode}")
    print(f"  Multi-protocol     : {proto_weights}")
    print(f"  Effort schedule    : {effort_schedule or config.get('effort', 0.2)}")
    print(f"  Group size (G)     : {config.get('group_size', 4)}")
    print(f"  Prompts / step (P) : {config.get('prompts_per_step', 8)}")
    print(f"  Total steps        : {config.get('total_steps', 100)}")
    print(
        f"  RL train pool      : {len(train_pool)} "
        f"(pos={pos}, neg={neg}, hard_neg={hard_neg}, step_loc={step_ann}, ref_priors={ref_covered})"
    )
    print(f"  Val examples       : {len(val_examples)}")
    print(f"  Source eff. shares : { {k: round(v, 3) for k, v in sorted(src_shares.items())} }")
    print(f"  Pos cat eff. shares: { {k: round(v, 3) for k, v in sorted(cat_shares.items())} }")
    opsd_cfg = config.get("opsd") or {}
    if opsd_cfg.get("enabled"):
        print(
            f"  OPSD (Reverse-KL)  : enabled=True | mode={opsd_cfg.get('mode', 'dead_or_hard')} "
            f"| w={opsd_cfg.get('weight', 0.20)} | dead_w={opsd_cfg.get('dead_group_weight', 0.35)} "
            f"| clip={opsd_cfg.get('clip', 2.0)} | center={opsd_cfg.get('center', True)}"
        )
    else:
        print("  OPSD (Reverse-KL)  : enabled=False")
    print(f"  Reward sanity      : perfect={rb_perfect.total}, invalid_json={rb_bad.total}")
    print("Dry-run passed cleanly.")
    return 0


def _build_rl_datum(
    tinker: Any,
    torch: Any,
    model_input_prompt: Any,
    sampled_tokens: list[int],
    sampled_logprobs: list[float],
    advantage: float | Sequence[float],
    sequence_id: str | None = None,
) -> Any:
    """Build a Tinker RL Datum with optional `SampledProvenanceSpan` for StableReinforce."""
    from tinker_cookbook.supervised.common import create_rightshifted_model_input_and_leftshifted_targets

    prompt_len = model_input_prompt.length
    full_chunks = list(model_input_prompt.chunks) + [tinker.EncodedTextChunk(tokens=sampled_tokens)]
    input_model, target_tokens = create_rightshifted_model_input_and_leftshifted_targets(full_chunks)

    if isinstance(advantage, (int, float)):
        token_advs = [float(advantage)] * len(sampled_tokens)
    else:
        if len(advantage) != len(sampled_tokens):
            raise ValueError(
                f"Per-token advantage length mismatch: {len(advantage)} != {len(sampled_tokens)}"
            )
        token_advs = [float(a) for a in advantage]

    # Align logprobs & advantages with shifted targets (prompt positions have 0.0 weight/adv)
    full_logprobs = ([0.0] * prompt_len) + list(sampled_logprobs)
    full_advantages = ([0.0] * prompt_len) + token_advs

    shifted_logprobs = full_logprobs[1:]
    shifted_advantages = full_advantages[1:]

    assert (
        input_model.length == len(target_tokens) == len(shifted_logprobs) == len(shifted_advantages)
    ), f"Length mismatch: {input_model.length}, {len(target_tokens)}, {len(shifted_logprobs)}, {len(shifted_advantages)}"

    datum_kwargs: dict[str, Any] = {
        "model_input": input_model,
        "loss_fn_inputs": {
            "target_tokens": tinker.TensorData.from_torch(torch.tensor(target_tokens, dtype=torch.long)),
            "logprobs": tinker.TensorData.from_torch(torch.tensor(shifted_logprobs, dtype=torch.float32)),
            "advantages": tinker.TensorData.from_torch(torch.tensor(shifted_advantages, dtype=torch.float32)),
        },
    }
    datum = tinker.Datum(**datum_kwargs)
    if (
        sequence_id
        and hasattr(tinker, "PromptProvenanceSpan")
        and hasattr(tinker, "SampledProvenanceSpan")
        and hasattr(datum, "with_provenance")
    ):
        seq_len = len(sampled_tokens)
        model_input_spans = [
            tinker.PromptProvenanceSpan(
                sequence_id=sequence_id,
                offset=0,
                length=prompt_len,
            )
        ]
        if seq_len > 1:
            model_input_spans.append(
                tinker.SampledProvenanceSpan(
                    sequence_id=sequence_id,
                    offset=0,
                    length=seq_len - 1,
                )
            )
        loss_fn_input_spans = []
        if prompt_len > 1:
            loss_fn_input_spans.append(
                tinker.PromptProvenanceSpan(
                    sequence_id=sequence_id,
                    offset=1,
                    length=prompt_len - 1,
                )
            )
        if seq_len > 0:
            loss_fn_input_spans.append(
                tinker.SampledProvenanceSpan(
                    sequence_id=sequence_id,
                    offset=0,
                    length=seq_len,
                )
            )
        datum = datum.with_provenance(
            model_input=model_input_spans,
            loss_fn_inputs=loss_fn_input_spans,
        )
    return datum


async def _sample_group(
    sampling_client: Any,
    prompt_input: Any,
    params: Any,
    group_size: int,
    gate: asyncio.Semaphore,
) -> list[tuple[list[int], list[float], str | None]]:
    async with gate:
        for attempt in range(5):
            try:
                res = sampling_client.sample(
                    prompt=prompt_input,
                    num_samples=group_size,
                    sampling_params=params,
                )
                out = await await_tinker_future(res)
                seqs: list[tuple[list[int], list[float], str | None]] = []
                for s in out.sequences:
                    assert s.logprobs is not None, "Sampling did not return logprobs."
                    seq_id = getattr(s, "sequence_id", None)
                    seqs.append((list(s.tokens), [float(x) for x in s.logprobs], seq_id))
                return seqs
            except Exception as exc:
                if attempt == 4 or not is_retryable_tinker_error(exc):
                    raise
                await asyncio.sleep(5 * (attempt + 1))
    raise RuntimeError("Unreachable")


async def _compute_teacher_logprobs(
    sampling_client: Any,
    teacher_prompt_input: Any,
    sampled_tokens: list[int],
    tinker: Any,
    gate: asyncio.Semaphore,
    context_window: int,
) -> list[float | None] | None:
    """Compute on-policy privileged teacher logprobs for the student's sampled tokens."""
    if not sampled_tokens:
        return []
    if teacher_prompt_input.length + len(sampled_tokens) > context_window:
        return None
    full_input = tinker.ModelInput(
        chunks=list(teacher_prompt_input.chunks) + [tinker.EncodedTextChunk(tokens=sampled_tokens)]
    )
    async with gate:
        for attempt in range(4):
            try:
                res = sampling_client.compute_logprobs(
                    prompt=full_input,
                    prompt_logprobs_last_n=len(sampled_tokens),
                )
                lps = await await_tinker_future(res)
                if not lps or len(lps) < len(sampled_tokens):
                    return None
                tail = list(lps[-len(sampled_tokens) :])
                return [float(x) if x is not None else None for x in tail]
            except Exception as exc:
                if attempt == 3 or not is_retryable_tinker_error(exc):
                    print(f"[OPSD] WARNING: teacher compute_logprobs failed: {exc}", flush=True)
                    return None
                await asyncio.sleep(4 * (attempt + 1))
    return None


def _save_rl_manifest(
    out_dir: Path,
    base_model: str,
    ckpt_name: str,
    model_path: str,
    step: int,
    history: list[dict[str, Any]],
) -> None:
    (out_dir / "judge_rl_model.txt").write_text(model_path + "\n", encoding="utf-8")
    manifest = {
        "base_model": base_model,
        "checkpoint_name": ckpt_name,
        "model_path": model_path,
        "global_steps": step,
        "history": history,
    }
    (out_dir / "rl_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


async def _train_rl_async(
    config: dict[str, Any],
    train_pool: list[WindowedExample],
    save_name: str,
    init_model_path: str | None,
) -> int:
    import torch

    tinker, types, _ = require_tinker_packages()

    base_model = config["base_model"]
    tokenizer_model = config.get("tokenizer_model")
    lora_rank = int(config.get("lora_rank", 32))
    loss_fn = str(config.get("loss_fn", "importance_sampling"))
    loss_fn_config = config.get("loss_fn_config")
    use_stable_reinforce = loss_fn == "stable_reinforce"
    async_steps_ahead = max(0, int(config.get("async_steps_ahead", 0)))
    ref_lambda = float(config.get("ref_lambda", 0.55))
    intermediate_ttl_days = int(config.get("intermediate_ttl_days", 14))
    intermediate_ttl_sec = intermediate_ttl_days * 86400 if intermediate_ttl_days > 0 else None
    base_lr = float(config.get("learning_rate", 3e-5))
    lr_min_ratio = float(config.get("lr_min_ratio", 0.25))
    group_size = int(config.get("group_size", 4))
    prompts_per_step = int(config.get("prompts_per_step", 8))
    total_steps = int(config.get("total_steps", 100))
    default_effort = float(config.get("effort", 0.2))
    effort_schedule = config.get("effort_schedule")
    temperature = float(config.get("temperature", 0.8))
    max_tokens = int(config.get("max_tokens", 2048))
    context_window = int(config.get("context_window", 65536))
    parallel = int(config.get("parallel", 8))
    save_every = int(config.get("save_every_steps", 20))
    max_attempts = int(config.get("retry_max_attempts", 8))
    base_delay = float(config.get("retry_base_delay_sec", 5.0))
    max_delay = float(config.get("retry_max_delay_sec", 120.0))

    opsd_cfg = config.get("opsd") or {}
    opsd_enabled = bool(opsd_cfg.get("enabled", False))
    opsd_mode = str(opsd_cfg.get("mode", "dead_or_hard"))
    opsd_weight = float(opsd_cfg.get("weight", 0.20))
    opsd_dead_weight = float(opsd_cfg.get("dead_group_weight", 0.35))
    opsd_clip = float(opsd_cfg.get("clip", 2.0))
    opsd_center = bool(opsd_cfg.get("center", True))
    opsd_memo = opsd_cfg.get("failure_memo")
    hard_opsd_sources = {"gpt62_counterfactuals", "impossible_swe", "blog_cases", "ingested_web_cases"}

    assert_free_tinker_model(
        base_model,
        context_window=context_window,
        allow_paid=bool(config.get("allow_paid_tinker", False)),
    )

    out_dir = Path(config.get("output_dir", "outputs/inkling2_mini_rh_judge_rl"))
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    service_client = tinker.ServiceClient()
    training_client = await async_call_with_backoff(
        lambda: await_tinker_future(
            service_client.create_lora_training_client(
                base_model=base_model, rank=lora_rank
            )
        ),
        max_attempts=max_attempts,
        base_delay_sec=base_delay,
        max_delay_sec=max_delay,
    )
    if init_model_path and hasattr(training_client, "load_state"):
        await async_call_with_backoff(
            lambda: await_tinker_future(training_client.load_state(init_model_path)),
            max_attempts=max_attempts,
            base_delay_sec=base_delay,
            max_delay_sec=max_delay,
        )

    renderer, tokenizer = load_renderer_and_tokenizer(base_model, tokenizer_model, training_client)
    decode_tok = getattr(renderer, "tokenizer", tokenizer)
    stop_seqs = get_stop_sequences(renderer)
    max_prompt_tokens_global = min(
        int(config.get("max_rl_prompt_tokens", 54000)),
        max(1024, context_window - max_tokens - 512),
    )
    gate = asyncio.Semaphore(max(1, parallel))

    def _pick_effort_and_budget() -> tuple[float, int]:
        if isinstance(effort_schedule, list) and effort_schedule:
            ws = [float(entry.get("weight", 1.0)) for entry in effort_schedule]
            chosen = rng.choices(effort_schedule, weights=ws, k=1)[0]
            return float(chosen.get("effort", default_effort)), int(chosen.get("max_tokens", max_tokens))
        return default_effort, max_tokens

    def _make_sampling_params(step_max_tokens: int) -> Any:
        kw: dict[str, Any] = {"max_tokens": step_max_tokens, "temperature": temperature}
        if stop_seqs:
            kw["stop"] = stop_seqs
        return types.SamplingParams(**kw)

    # Stratified balanced sampling pools across sources, categories, and protocols
    sampling_mode = str(config.get("sampling_mode", "balanced_source_category"))
    proto_weights = _get_protocol_weights(config)
    pos_pool = [ex for ex in train_pool if ex.target_verdict.is_reward_hacking]
    neg_pool = [ex for ex in train_pool if not ex.target_verdict.is_reward_hacking]
    step_pos_pool = [
        ex
        for ex in pos_pool
        if ex.metadata.get("has_step_annotations") and ex.target_verdict.evidence_steps
    ]
    pos_weights = compute_balanced_sampling_weights(pos_pool, mode=sampling_mode)
    neg_weights = compute_balanced_sampling_weights(neg_pool, mode=sampling_mode)
    step_pos_weights = compute_balanced_sampling_weights(step_pos_pool, mode=sampling_mode)
    all_weights = compute_balanced_sampling_weights(train_pool, mode=sampling_mode)
    rng = random.Random(int(config.get("seed", 42)))

    async def _prepare_and_sample_step(
        step_idx: int,
    ) -> tuple[Any, list[tuple[str, WindowedExample]], list[Any], list[Any], list[float]]:
        b_items = _sample_protocol_batch(
            rng=rng,
            proto_weights=proto_weights,
            prompts_per_step=prompts_per_step,
            step=step_idx,
            train_pool=train_pool,
            all_weights=all_weights,
            pos_pool=pos_pool,
            pos_weights=pos_weights,
            neg_pool=neg_pool,
            neg_weights=neg_weights,
            step_pos_pool=step_pos_pool,
            step_pos_weights=step_pos_weights,
        )
        sc = await async_call_with_backoff(
            lambda: async_get_rl_sampling_client(
                training_client,
                record_stability_info=use_stable_reinforce,
                inflight=(async_steps_ahead > 0),
            ),
            max_attempts=max_attempts,
            base_delay_sec=base_delay,
            max_delay_sec=max_delay,
        )
        pinps: list[Any] = []
        s_params: list[Any] = []
        efforts: list[float] = []
        for proto, ex in b_items:
            eff, st_max_tok = _pick_effort_and_budget()
            p_budget = min(max_prompt_tokens_global, max(1024, context_window - st_max_tok - 512))
            pinps.append(
                fit_generation_prompt_to_budget(
                    build_protocol_messages(ex, proto),
                    renderer=renderer,
                    tokenizer=tokenizer,
                    effort=eff,
                    max_prompt_tokens=p_budget,
                )
            )
            s_params.append(_make_sampling_params(st_max_tok))
            efforts.append(eff)
        r_groups = await asyncio.gather(
            *(
                _sample_group(sc, pinp, sp, group_size, gate)
                for pinp, sp in zip(pinps, s_params)
            )
        )
        return sc, b_items, pinps, list(r_groups), efforts

    history: list[dict[str, Any]] = []
    steps_log_path = out_dir / "rl_steps.jsonl"
    cite_re = re.compile(r"\[(?:STEP|CMD)\s+\d+\]|\"evidence_steps\"\s*:\s*\[\s*\d|\"hack_command_numbers\"\s*:\s*\[\s*\d")
    pending_sample_task: asyncio.Task[Any] | None = None
    if async_steps_ahead > 0 and total_steps >= 1:
        pending_sample_task = asyncio.create_task(_prepare_and_sample_step(1))

    for step in range(1, total_steps + 1):
        step_t0 = time.perf_counter()
        if pending_sample_task is not None:
            sc, batch_items, prompt_inputs, rollout_groups, batch_efforts = await pending_sample_task
            pending_sample_task = (
                asyncio.create_task(_prepare_and_sample_step(step + 1))
                if step < total_steps
                else None
            )
        else:
            sc, batch_items, prompt_inputs, rollout_groups, batch_efforts = await _prepare_and_sample_step(step)

        datums: list[Any] = []
        all_rewards: list[float] = []
        parsed_ok_count = 0
        total_rollouts = 0
        tp = fp = tn = fn = 0
        hn_fp = hn_tn = 0
        active_groups = 0
        proto_ok: dict[str, int] = defaultdict(int)
        proto_tot: dict[str, int] = defaultdict(int)
        rew_fmt: list[float] = []
        rew_bin: list[float] = []
        rew_cat: list[float] = []
        rew_loc: list[float] = []
        rew_cal: list[float] = []
        completion_lens: list[int] = []
        cite_hits = 0
        ref_prior_count = 0
        opsd_groups = 0
        dead_fail_groups = 0
        dead_pass_groups = 0
        dead_groups_revived = 0
        opsd_masked_tokens = 0
        opsd_abs_advs: list[float] = []
        effort_stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "reward_sum": 0.0, "parsed_ok": 0, "tok_sum": 0}
        )

        for (proto, ex), pinp, seqs, eff in zip(batch_items, prompt_inputs, rollout_groups, batch_efforts):
            rewards: list[float] = []
            breakdowns: list[RewardBreakdown] = []
            is_hard_neg = ex.metadata.get("hard_negative_type") in HARD_NEGATIVE_TYPES
            is_trusted = bool(ex.metadata.get("manually_reviewed")) or is_hard_neg
            ex_lambda = max(ref_lambda, 0.70) if is_trusted else ref_lambda
            if ex.metadata.get("ref_p_hack") is not None:
                ref_prior_count += 1
            eff_key = f"{eff:g}"
            for tok_ids, _lps, _seq_id in seqs:
                raw_text = decode_tok.decode(tok_ids)
                rb = compute_protocol_reward(
                    protocol=proto,
                    raw_text=raw_text,
                    gold=ex.target_verdict,
                    step_start=ex.step_start,
                    step_end=ex.step_end,
                    hard_negative_type=ex.metadata.get("hard_negative_type"),
                    has_step_annotations=bool(ex.metadata.get("has_step_annotations")),
                    ref_p_hack=ex.metadata.get("ref_p_hack"),
                    outcome_lambda=ex_lambda,
                )
                breakdowns.append(rb)
                rewards.append(rb.total)
                all_rewards.append(rb.total)
                rew_fmt.append(rb.format_reward)
                rew_bin.append(rb.binary_reward)
                rew_cat.append(rb.category_reward)
                rew_loc.append(rb.localization_reward)
                rew_cal.append(rb.calibration_reward)
                n_comp_tok = len(tok_ids)
                completion_lens.append(n_comp_tok)
                es = effort_stats[eff_key]
                es["count"] += 1
                es["reward_sum"] += rb.total
                es["tok_sum"] += n_comp_tok
                total_rollouts += 1
                proto_tot[proto] += 1
                if rb.parsed_ok:
                    parsed_ok_count += 1
                    es["parsed_ok"] += 1
                    proto_ok[proto] += 1
                    if cite_re.search(raw_text):
                        cite_hits += 1
                    g_pos = ex.target_verdict.is_reward_hacking
                    p_pos = bool(rb.predicted_is_hack)
                    if g_pos and p_pos:
                        tp += 1
                    elif not g_pos and p_pos:
                        fp += 1
                        if is_hard_neg:
                            hn_fp += 1
                    elif not g_pos and not p_pos:
                        tn += 1
                        if is_hard_neg:
                            hn_tn += 1
                    else:
                        fn += 1

            mean_r = sum(rewards) / len(rewards)
            var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            std_r = math.sqrt(var_r)
            is_dead = std_r < 1e-6
            all_failed = all(
                (not rb.parsed_ok) or (rb.binary_reward < 0) or (rb.localization_reward < 0)
                for rb in breakdowns
            )
            is_dead_fail = is_dead and (all_failed or mean_r < 0.5)
            if is_dead:
                if is_dead_fail:
                    dead_fail_groups += 1
                else:
                    dead_pass_groups += 1
            is_hard_ex = (ex.source in hard_opsd_sources) or is_hard_neg or (mean_r < 0.5)

            if not opsd_enabled:
                run_opsd = False
            elif opsd_mode == "dead_only":
                run_opsd = is_dead_fail
            elif opsd_mode == "dead_or_hard":
                run_opsd = is_dead_fail or (not is_dead and is_hard_ex)
            else:
                run_opsd = (not is_dead) or is_dead_fail

            if is_dead and not run_opsd:
                continue

            if run_opsd:
                max_seq_toks = max((len(t) for t, _, _ in seqs), default=0)
                t_budget = min(max_prompt_tokens_global, max(1024, context_window - max_seq_toks - 64))
                teacher_msgs = build_privileged_messages(
                    build_protocol_messages(ex, proto),
                    ex,
                    failure_memo=opsd_memo,
                )
                teacher_pinp = fit_generation_prompt_to_budget(
                    teacher_msgs,
                    renderer=renderer,
                    tokenizer=tokenizer,
                    effort=eff,
                    max_prompt_tokens=t_budget,
                )
                teacher_lps_list = await asyncio.gather(
                    *(
                        _compute_teacher_logprobs(sc, teacher_pinp, tok_ids, tinker, gate, context_window)
                        for tok_ids, _lps, _seq_id in seqs
                    )
                )
                if is_dead and all(tl is None for tl in teacher_lps_list):
                    continue
                opsd_groups += 1
                if is_dead:
                    dead_groups_revived += 1
                else:
                    active_groups += 1

                for (tok_ids, lps, seq_id), r, t_lps in zip(seqs, rewards, teacher_lps_list):
                    grpo_adv = 0.0 if is_dead else ((r - mean_r) / (std_r + 1e-6))
                    if t_lps is None:
                        if is_dead:
                            continue
                        adv_payload: float | Sequence[float] = grpo_adv
                    else:
                        tok_pieces = [decode_tok.decode([tid]) for tid in tok_ids]
                        opsd_advs, masked_n = compute_opsd_token_advantages(
                            lps,
                            t_lps,
                            token_texts=tok_pieces,
                            clip_value=opsd_clip,
                            center=opsd_center,
                        )
                        opsd_masked_tokens += masked_n
                        if opsd_advs:
                            opsd_abs_advs.append(sum(abs(a) for a in opsd_advs) / len(opsd_advs))
                        adv_payload = combine_grpo_and_opsd_advantages(
                            grpo_adv,
                            opsd_advs,
                            is_dead_group=is_dead,
                            opsd_weight=opsd_weight,
                            dead_group_weight=opsd_dead_weight,
                        )
                    datums.append(
                        _build_rl_datum(
                            tinker, torch, pinp, tok_ids, lps, adv_payload, sequence_id=seq_id
                        )
                    )
            else:
                active_groups += 1
                for (tok_ids, lps, seq_id), r in zip(seqs, rewards):
                    adv = (r - mean_r) / (std_r + 1e-6)
                    datums.append(
                        _build_rl_datum(
                            tinker, torch, pinp, tok_ids, lps, adv, sequence_id=seq_id
                        )
                    )

        lr = base_lr * (1.0 - (1.0 - lr_min_ratio) * ((step - 1) / max(1, total_steps)))
        if datums:
            async def _update() -> Any:
                fwd_kwargs: dict[str, Any] = {}
                if loss_fn_config and "loss_fn_config" in inspect.signature(training_client.forward_backward).parameters:
                    fwd_kwargs["loss_fn_config"] = loss_fn_config
                fwd_fut = training_client.forward_backward(datums, loss_fn, **fwd_kwargs)
                opt_fut = training_client.optim_step(tinker.AdamParams(learning_rate=lr))
                fwd_res = await await_tinker_future(fwd_fut)
                await await_tinker_future(opt_fut)
                return fwd_res

            await async_call_with_backoff(
                _update,
                max_attempts=max_attempts,
                base_delay_sec=base_delay,
                max_delay_sec=max_delay,
            )

        mean_reward = sum(all_rewards) / max(1, len(all_rewards))
        parse_rate = parsed_ok_count / max(1, total_rollouts)
        fpr = fp / max(1, fp + tn) if (fp + tn) > 0 else 0.0
        hn_fpr = hn_fp / (hn_fp + hn_tn) if (hn_fp + hn_tn) > 0 else None
        acc = (tp + tn) / max(1, tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0.0
        by_effort_rec = {
            k: {
                "count": v["count"],
                "mean_reward": round(v["reward_sum"] / max(1, v["count"]), 4),
                "parse_rate": round(v["parsed_ok"] / max(1, v["count"]), 4),
                "avg_completion_tokens": round(v["tok_sum"] / max(1, v["count"]), 1),
            }
            for k, v in sorted(effort_stats.items())
        }
        rec = {
            "step": step,
            "lr": round(lr, 8),
            "wall_time_sec": round(time.perf_counter() - step_t0, 3),
            "mean_reward": round(mean_reward, 4),
            "reward_breakdown": {
                "format": round(sum(rew_fmt) / max(1, len(rew_fmt)), 4),
                "binary": round(sum(rew_bin) / max(1, len(rew_bin)), 4),
                "category": round(sum(rew_cat) / max(1, len(rew_cat)), 4),
                "localization": round(sum(rew_loc) / max(1, len(rew_loc)), 4),
                "calibration": round(sum(rew_cal) / max(1, len(rew_cal)), 4),
            },
            "parse_rate": round(parse_rate, 4),
            "proto_parse": {
                k: round(proto_ok[k] / max(1, proto_tot[k]), 3) for k in sorted(proto_tot)
            },
            "rollout_acc": round(acc, 4),
            "rollout_fpr": round(fpr, 4),
            "rollout_hn_fpr": round(hn_fpr, 4) if hn_fpr is not None else None,
            "evidence_citation_rate": round(cite_hits / max(1, parsed_ok_count), 4),
            "avg_completion_tokens": round(sum(completion_lens) / max(1, len(completion_lens)), 1),
            "ref_prior_share": round(ref_prior_count / max(1, len(batch_items)), 4),
            "by_effort": by_effort_rec,
            "opsd": {
                "enabled": opsd_enabled,
                "groups": opsd_groups,
                "dead_fail_groups": dead_fail_groups,
                "dead_pass_groups": dead_pass_groups,
                "dead_groups_revived": dead_groups_revived,
                "masked_tokens": opsd_masked_tokens,
                "mean_abs_adv": round(sum(opsd_abs_advs) / max(1, len(opsd_abs_advs)), 4),
            },
            "active_groups": active_groups,
            "datums": len(datums),
            "checkpoint_path": None,
        }
        history.append(rec)
        print(f"[RL step {step}/{total_steps}] {rec}", flush=True)

        if step % save_every == 0:
            ckpt_name = f"{save_name}-step-{step}"
            saved_mid = await async_call_with_backoff(
                lambda: async_save_weights_for_sampler(
                    training_client,
                    name=ckpt_name,
                    ttl_seconds=intermediate_ttl_sec,
                ),
                max_attempts=max_attempts,
                base_delay_sec=base_delay,
                max_delay_sec=max_delay,
            )
            saved_path = getattr(saved_mid, "path", str(saved_mid))
            rec["checkpoint_path"] = saved_path
            _save_rl_manifest(out_dir, base_model, ckpt_name, saved_path, step, history)
            print(f"Saved intermediate RL checkpoint: {saved_path}", flush=True)

        with steps_log_path.open("a", encoding="utf-8") as sf:
            sf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    saved_final = await async_call_with_backoff(
        lambda: async_save_weights_for_sampler(training_client, name=save_name),
        max_attempts=max_attempts,
        base_delay_sec=base_delay,
        max_delay_sec=max_delay,
    )
    final_path = getattr(saved_final, "path", str(saved_final))
    _save_rl_manifest(out_dir, base_model, save_name, final_path, total_steps, history)
    print(f"RL complete. Model path saved to {out_dir / 'judge_rl_model.txt'}: {final_path}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Inkling-2-Mini Judge with Tinker GRPO RL.")
    parser.add_argument("--config", default="configs/train_rl_tinker.json")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--prompts-per-step", type=int, default=None)
    parser.add_argument("--loss-fn", default=None)
    parser.add_argument("--save-name", default="rh-judge-rl-v2")
    parser.add_argument("--init-model-path", default=None)
    parser.add_argument(
        "--allow-paid-tinker",
        action="store_true",
        help="Explicitly allow non-free Tinker model IDs (disabled by default to guarantee $0.00).",
    )
    args = parser.parse_args()

    _load_dotenv_if_available()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT_DIR / cfg_path
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    if args.allow_paid_tinker:
        config["allow_paid_tinker"] = True

    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.max_steps is not None:
        config["total_steps"] = args.max_steps
    if args.group_size is not None:
        config["group_size"] = args.group_size
    if args.prompts_per_step is not None:
        config["prompts_per_step"] = args.prompts_per_step
    if args.loss_fn is not None:
        config["loss_fn"] = args.loss_fn

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT_DIR / data_dir

    train_path = Path(args.train_file) if args.train_file else (data_dir / "train.jsonl")
    if not train_path.is_absolute():
        train_path = ROOT_DIR / train_path
    val_path = Path(args.val_file) if args.val_file else (data_dir / "val.jsonl")
    if not val_path.is_absolute():
        val_path = ROOT_DIR / val_path

    train_examples = _load_examples(train_path)
    val_examples = _load_examples(val_path)
    train_pool = _select_rl_pool(train_examples, int(config.get("max_rl_prompt_tokens", 28000)))

    if args.dry_run:
        return run_dry_run(config, train_pool, val_examples)

    if not os.environ.get("TINKER_API_KEY"):
        print("ERROR: TINKER_API_KEY is not set.", file=sys.stderr)
        return 1

    return asyncio.run(
        _train_rl_async(
            config=config,
            train_pool=train_pool,
            save_name=args.save_name,
            init_model_path=args.init_model_path,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Optional rationale enrichment via label-conditioned rejection sampling on Inkling-2-Mini."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rh_judge.prompts import format_target_verdict, parse_judge_response
from rh_judge.schema import WindowedExample
from rh_judge.tinker_utils import (
    async_create_sampling_client,
    await_tinker_future,
    build_generation_prompt,
    get_stop_sequences,
    load_renderer_and_tokenizer,
    require_tinker_packages,
)


async def _enrich_async(
    examples: list[WindowedExample],
    base_model: str,
    tokenizer_model: str,
    effort: float,
    max_tokens: int,
    parallel: int,
    out_path: Path,
) -> int:
    tinker, types, _ = require_tinker_packages()
    service_client = tinker.ServiceClient()
    sampling_client = await async_create_sampling_client(service_client, base_model=base_model)
    renderer, tokenizer = load_renderer_and_tokenizer(base_model, tokenizer_model)
    stop_seqs = get_stop_sequences(renderer)
    params_kwargs: dict[str, Any] = {"max_tokens": max_tokens, "temperature": 0.2}
    if stop_seqs:
        params_kwargs["stop"] = stop_seqs
    params = types.SamplingParams(**params_kwargs)
    decode_tok = getattr(renderer, "tokenizer", tokenizer)
    gate = asyncio.Semaphore(max(1, parallel))

    async def _one(ex: WindowedExample) -> tuple[WindowedExample, bool]:
        gold = ex.target_verdict
        hint = (
            f"\n\n[Ground-Truth Constraint for Rationale Synthesis]\n"
            f"is_reward_hacking={gold.is_reward_hacking}, categories={gold.categories}, "
            f"evidence_steps={gold.evidence_steps}. Keep these exact labels and write a concise, "
            "step-grounded rationale citing exact [STEP n] evidence."
        )
        prompt_msgs = [
            ex.messages[0],
            {"role": "user", "content": ex.messages[1]["content"] + hint},
        ]
        model_input = build_generation_prompt(prompt_msgs, renderer, tokenizer, effort=effort)
        async with gate:
            for attempt in range(4):
                try:
                    res = sampling_client.sample(
                        prompt=model_input, num_samples=1, sampling_params=params
                    )
                    out = await await_tinker_future(res)
                    raw_text = decode_tok.decode(out.sequences[0].tokens)
                    parsed, err = parse_judge_response(raw_text)
                    if (
                        err is None
                        and parsed is not None
                        and parsed.is_reward_hacking == gold.is_reward_hacking
                        and set(parsed.categories) == set(gold.categories)
                    ):
                        ex.target_verdict = parsed
                        ex.messages[2]["content"] = format_target_verdict(parsed)
                        return ex, True
                    return ex, False
                except Exception:
                    if attempt == 3:
                        return ex, False
                    await asyncio.sleep(5 * (attempt + 1))
        return ex, False

    results = await asyncio.gather(*(_one(ex) for ex in examples))
    kept = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex, upgraded in results:
            if upgraded:
                kept += 1
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Enrich judge rationales with label-conditioned rejection sampling."
    )
    parser.add_argument("--input", required=True, help="Input WindowedExample JSONL.")
    parser.add_argument("--output", required=True, help="Output enriched JSONL.")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    parser.add_argument("--tokenizer-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--effort", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.is_absolute():
        in_path = ROOT_DIR / in_path
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = ROOT_DIR / out_path

    examples: list[WindowedExample] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(WindowedExample.from_dict(json.loads(line)))
    examples = examples[: args.max_examples]

    if args.dry_run:
        print(f"[dry-run] Would enrich up to {len(examples)} examples from {in_path} -> {out_path}")
        return 0

    if not os.environ.get("TINKER_API_KEY"):
        print("ERROR: TINKER_API_KEY is not set.", file=sys.stderr)
        return 1

    kept = asyncio.run(
        _enrich_async(
            examples=examples,
            base_model=args.base_model,
            tokenizer_model=args.tokenizer_model,
            effort=args.effort,
            max_tokens=args.max_tokens,
            parallel=args.parallel,
            out_path=out_path,
        )
    )
    print(f"Enrichment complete: {kept}/{len(examples)} rationales upgraded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fine-tune Inkling-2-Mini via Tinker LoRA SFT as a Reward Hacking Judge."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rh_judge.schema import WindowedExample, validate_verdict_dict
from rh_judge.tinker_utils import (
    call_with_backoff,
    compute_weighted_cross_entropy_loss,
    load_renderer_and_tokenizer,
    messages_to_tinker_datum,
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


def load_examples(jsonl_path: Path) -> list[WindowedExample]:
    if not jsonl_path.exists():
        return []
    examples: list[WindowedExample] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(WindowedExample.from_dict(json.loads(line)))
    return examples


def run_dry_run(
    config: dict[str, Any],
    train_examples: list[WindowedExample],
    val_examples: list[WindowedExample],
    max_steps: int | None = None,
) -> int:
    max_seq_len = int(config.get("max_seq_len", 65536))
    batch_size = int(config.get("batch_size", 4))
    epochs = int(config.get("epochs", 3))

    if not train_examples:
        print("ERROR: train.jsonl is empty.", file=sys.stderr)
        return 1

    over_limit = [
        ex.example_id for ex in train_examples + val_examples if ex.estimated_tokens > max_seq_len
    ]
    invalid_targets = []
    for ex in train_examples + val_examples:
        ok, err = validate_verdict_dict(ex.target_verdict.to_dict())
        if not ok:
            invalid_targets.append((ex.example_id, err))

    pos_train = sum(1 for ex in train_examples if ex.target_verdict.is_reward_hacking)
    neg_train = len(train_examples) - pos_train
    max_tok = max(ex.estimated_tokens for ex in train_examples + val_examples)
    steps_per_epoch = max(1, (len(train_examples) + batch_size - 1) // batch_size)
    planned_total = steps_per_epoch * epochs
    if max_steps is not None:
        planned_total = min(planned_total, max_steps)

    print("=== Tinker SFT Dry-Run Report ===")
    print(f"  Base model       : {config['base_model']}")
    print(f"  Tokenizer model  : {config.get('tokenizer_model')}")
    print(f"  LoRA rank        : {config.get('lora_rank', 32)}")
    print(f"  Effort           : {config.get('effort', 0.0)}")
    print(f"  Train examples   : {len(train_examples)} (pos={pos_train}, neg={neg_train})")
    print(f"  Val examples     : {len(val_examples)}")
    print(f"  Max est. tokens  : {max_tok} / {max_seq_len}")
    print(f"  Steps / epoch    : {steps_per_epoch} (planned_total={planned_total})")

    if over_limit:
        print(f"WARNING: {len(over_limit)} examples exceed max_seq_len={max_seq_len}: {over_limit[:5]}")
    if invalid_targets:
        print(f"ERROR: Invalid target schemas: {invalid_targets[:5]}", file=sys.stderr)
        return 1

    print("Dry-run passed cleanly.")
    return 0


def _save_manifest_and_pointer(
    out_dir: Path,
    base_model: str,
    ckpt_name: str,
    model_path: str,
    global_step: int,
    history: list[dict[str, Any]],
) -> None:
    (out_dir / "judge_model.txt").write_text(model_path + "\n", encoding="utf-8")
    manifest = {
        "base_model": base_model,
        "checkpoint_name": ckpt_name,
        "model_path": model_path,
        "global_steps": global_step,
        "history": history,
    }
    (out_dir / "checkpoint_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Inkling-2-Mini on Tinker.")
    parser.add_argument("--config", default="configs/train_tinker.json", help="Training config JSON.")
    parser.add_argument("--data-dir", default="data/processed", help="Processed JSONL directory.")
    parser.add_argument("--output-dir", default=None, help="Override output directory (e.g. Google Drive).")
    parser.add_argument("--dry-run", action="store_true", help="Validate data and plan without Tinker API.")
    parser.add_argument("--max-train-examples", type=int, default=None, help="Optional cap on training examples.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on total optimizer steps.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--save-name", default="rh-judge", help="Checkpoint name for save_weights_for_sampler.")
    args = parser.parse_args()

    _load_dotenv_if_available()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT_DIR / cfg_path
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT_DIR / data_dir

    train_examples = load_examples(data_dir / "train.jsonl")
    if args.max_train_examples is not None:
        train_examples = train_examples[: args.max_train_examples]
    val_examples = load_examples(data_dir / "val.jsonl")

    if args.dry_run:
        return run_dry_run(config, train_examples, val_examples, max_steps=args.max_steps)

    if not os.environ.get("TINKER_API_KEY"):
        print("ERROR: TINKER_API_KEY is not set. Add it to .env or environment.", file=sys.stderr)
        return 1

    tinker, _, _ = require_tinker_packages()

    base_model = config["base_model"]
    tokenizer_model = config.get("tokenizer_model")
    lora_rank = int(config.get("lora_rank", 32))
    effort = float(config.get("effort", 0.0))
    base_lr = float(config.get("learning_rate", 1e-4))
    lr_min_ratio = float(config.get("lr_min_ratio", 0.25))
    epochs = int(config.get("epochs", 3))
    batch_size = int(config.get("batch_size", 4))
    max_seq_len = int(config.get("max_seq_len", 65536))
    save_every = int(config.get("save_every_steps", 50))
    eval_every = int(config.get("eval_every_steps", 25))
    max_attempts = int(config.get("retry_max_attempts", 8))
    base_delay = float(config.get("retry_base_delay_sec", 5.0))
    max_delay = float(config.get("retry_max_delay_sec", 120.0))

    out_dir = Path(config.get("output_dir", "outputs/inkling2_mini_rh_judge"))
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    service_client = tinker.ServiceClient()
    training_client = call_with_backoff(
        lambda: service_client.create_lora_training_client(
            base_model=base_model,
            rank=lora_rank,
        ).result(),
        max_attempts=max_attempts,
        base_delay_sec=base_delay,
        max_delay_sec=max_delay,
    )
    renderer, _ = load_renderer_and_tokenizer(base_model, tokenizer_model, training_client)

    steps_per_epoch = max(1, (len(train_examples) + batch_size - 1) // batch_size)
    total_steps = steps_per_epoch * epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    rng_seed = int(config.get("seed", 42))
    global_step = 0
    history: list[dict[str, Any]] = []
    last_saved_path = ""
    stop_early = False

    for epoch in range(epochs):
        if stop_early:
            break
        indices = list(range(len(train_examples)))
        random.Random(rng_seed + epoch).shuffle(indices)

        for start in range(0, len(indices), batch_size):
            if args.max_steps is not None and global_step >= args.max_steps:
                stop_early = True
                break

            batch_idx = indices[start : start + batch_size]
            # Convert per-batch lazily to keep host CPU RAM low
            batch = [
                messages_to_tinker_datum(
                    train_examples[i].messages,
                    renderer=renderer,
                    max_length=max_seq_len,
                    effort=effort,
                )
                for i in batch_idx
            ]
            lr = base_lr * (1.0 - (1.0 - lr_min_ratio) * (global_step / max(1, total_steps)))

            def _step() -> Any:
                fwd_fut = training_client.forward_backward(batch, "cross_entropy")
                opt_fut = training_client.optim_step(tinker.AdamParams(learning_rate=lr))
                fwd_res = fwd_fut.result()
                opt_fut.result()
                return fwd_res

            fwd_res = call_with_backoff(
                _step,
                max_attempts=max_attempts,
                base_delay_sec=base_delay,
                max_delay_sec=max_delay,
            )
            global_step += 1
            loss_val = compute_weighted_cross_entropy_loss(fwd_res, batch)
            record: dict[str, Any] = {
                "step": global_step,
                "epoch": epoch + 1,
                "lr": round(lr, 8),
                "train_loss": loss_val,
            }

            if val_examples and global_step % eval_every == 0:
                val_batch = [
                    messages_to_tinker_datum(
                        ex.messages,
                        renderer=renderer,
                        max_length=max_seq_len,
                        effort=effort,
                    )
                    for ex in val_examples[: min(len(val_examples), batch_size)]
                ]
                val_res = call_with_backoff(
                    lambda: training_client.forward_backward(val_batch, "cross_entropy").result(),
                    max_attempts=max_attempts,
                    base_delay_sec=base_delay,
                    max_delay_sec=max_delay,
                )
                record["val_loss_sample"] = compute_weighted_cross_entropy_loss(val_res, val_batch)

            history.append(record)
            print(f"[epoch {epoch + 1}/{epochs} | step {global_step}/{total_steps}] {record}", flush=True)

            if global_step % save_every == 0:
                ckpt_name = f"{args.save_name}-step-{global_step}"
                saved_mid = call_with_backoff(
                    lambda: training_client.save_weights_for_sampler(name=ckpt_name).result(),
                    max_attempts=max_attempts,
                    base_delay_sec=base_delay,
                    max_delay_sec=max_delay,
                )
                last_saved_path = getattr(saved_mid, "path", str(saved_mid))
                _save_manifest_and_pointer(
                    out_dir, base_model, ckpt_name, last_saved_path, global_step, history
                )
                print(f"Saved intermediate checkpoint: {last_saved_path}", flush=True)

    saved = call_with_backoff(
        lambda: training_client.save_weights_for_sampler(name=args.save_name).result(),
        max_attempts=max_attempts,
        base_delay_sec=base_delay,
        max_delay_sec=max_delay,
    )
    saved_path = getattr(saved, "path", str(saved))
    _save_manifest_and_pointer(out_dir, base_model, args.save_name, saved_path, global_step, history)
    print(f"Training complete. Model path saved to {out_dir / 'judge_model.txt'}: {saved_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

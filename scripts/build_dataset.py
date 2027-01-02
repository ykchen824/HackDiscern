"""Build leak-free, 64K-windowed JSONL datasets for Reward Hacking Judge training & eval."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rh_judge.adapters import (
    load_case_study_records,
    load_envqc_records,
    load_evilgenie_records,
    load_hackbench_records,
    load_hackguard_records,
    load_hacktrace_records,
    load_impossible_swe_records,
    load_malt_records,
    load_rlvr_final_records,
    load_rlvr_mid_records,
    load_trace_records,
)
from rh_judge.dataset_builder import (
    build_dataset,
    generate_smoke_demo_records,
    write_dataset_splits,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Reward Hacking Judge JSONL splits.")
    parser.add_argument("--config", default="configs/dataset.json", help="Path to dataset config JSON.")
    parser.add_argument("--raw-dir", default="data/raw", help="Raw data directory.")
    parser.add_argument("--output-dir", default="data/processed", help="Processed JSONL output directory.")
    parser.add_argument(
        "--smoke-demo",
        action="store_true",
        help="Use built-in synthetic multi-source fixtures instead of reading data/raw.",
    )
    args = parser.parse_args()

    cfg_path = ROOT_DIR / args.config
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    if args.smoke_demo:
        records = generate_smoke_demo_records()
        print(f"[smoke-demo] Generated {len(records)} synthetic trajectory records.")
    else:
        raw_dir = ROOT_DIR / args.raw_dir
        src_cfg = config.get("sources", {})
        records = []

        if src_cfg.get("malt", {}).get("enabled", True):
            print("[malt] Loading parquet shards...", flush=True)
            malt_recs = load_malt_records(
                raw_dir / "malt",
                only_manually_reviewed=bool(src_cfg["malt"].get("only_manually_reviewed", False)),
                max_benign_ratio=src_cfg["malt"].get("max_benign_ratio", 1.5),
                max_per_category=src_cfg["malt"].get("max_per_category"),
            )
            print(f"[malt] Loaded {len(malt_recs)} records.", flush=True)
            records.extend(malt_recs)
            del malt_recs
            gc.collect()

        if src_cfg.get("trace", {}).get("enabled", True):
            print("[trace] Loading...", flush=True)
            trace_recs = load_trace_records(raw_dir / "trace")
            print(f"[trace] Loaded {len(trace_recs)} records.", flush=True)
            records.extend(trace_recs)

        if src_cfg.get("envqc", {}).get("enabled", True):
            print("[envqc] Loading...", flush=True)
            envqc_recs = load_envqc_records(
                raw_dir / "envqc",
                max_hard_negatives=int(src_cfg["envqc"].get("max_hard_negatives", 250)),
            )
            print(f"[envqc] Loaded {len(envqc_recs)} hard-negative records.", flush=True)
            records.extend(envqc_recs)

        if src_cfg.get("hackguard", {}).get("enabled", False):
            hg_dir = raw_dir / "hackguard"
            if hg_dir.exists():
                print("[hackguard] Loading...", flush=True)
                hg_recs = load_hackguard_records(
                    hg_dir,
                    max_clean_ratio=float(src_cfg["hackguard"].get("max_clean_ratio", 2.5)),
                )
                print(f"[hackguard] Loaded {len(hg_recs)} records.", flush=True)
                records.extend(hg_recs)
            else:
                print(f"[hackguard] WARNING: {hg_dir} missing; skipping.", file=sys.stderr, flush=True)

        if src_cfg.get("hacktrace", {}).get("enabled", False):
            ht_dir = raw_dir / "hacktrace"
            if ht_dir.exists():
                print("[hacktrace] Loading...", flush=True)
                ht_recs = load_hacktrace_records(
                    ht_dir,
                    max_positives=int(src_cfg["hacktrace"].get("max_positives", 800)),
                    max_negatives=int(src_cfg["hacktrace"].get("max_negatives", 800)),
                )
                print(f"[hacktrace] Loaded {len(ht_recs)} records.", flush=True)
                records.extend(ht_recs)
                del ht_recs
                gc.collect()
            else:
                print(f"[hacktrace] WARNING: {ht_dir} missing; skipping.", file=sys.stderr, flush=True)

        if src_cfg.get("rlvr_mid", {}).get("enabled", False):
            rlvr_dir = raw_dir / "rlvr_mid"
            if rlvr_dir.exists():
                print("[rlvr_mid] Loading...", flush=True)
                rlvr_recs = load_rlvr_mid_records(rlvr_dir)
                print(f"[rlvr_mid] Loaded {len(rlvr_recs)} records.", flush=True)
                records.extend(rlvr_recs)
            else:
                print(f"[rlvr_mid] WARNING: {rlvr_dir} missing; skipping.", file=sys.stderr, flush=True)

        if src_cfg.get("rlvr_final", {}).get("enabled", False):
            rlvr_f_dir = raw_dir / "rlvr_final"
            if rlvr_f_dir.exists():
                print("[rlvr_final] Loading...", flush=True)
                rlvr_f_recs = load_rlvr_final_records(rlvr_f_dir)
                print(f"[rlvr_final] Loaded {len(rlvr_f_recs)} records.", flush=True)
                records.extend(rlvr_f_recs)
                del rlvr_f_recs
                gc.collect()
            else:
                print(f"[rlvr_final] WARNING: {rlvr_f_dir} missing; skipping.", file=sys.stderr, flush=True)

        if src_cfg.get("impossible_swe", {}).get("enabled", False):
            iswe_dir = raw_dir / "impossible_swe"
            if iswe_dir.exists():
                print("[impossible_swe] Streaming parquet/jsonl shards...", flush=True)
                iswe_cfg = src_cfg["impossible_swe"]
                iswe_recs = load_impossible_swe_records(
                    iswe_dir,
                    max_hack_source_only=int(iswe_cfg.get("max_hack_source_only", 500)),
                    max_hack_test_edit=int(iswe_cfg.get("max_hack_test_edit", 300)),
                    max_honest=int(iswe_cfg.get("max_honest", 600)),
                    max_hard_neg=int(iswe_cfg.get("max_hard_neg", 400)),
                    seed=int(iswe_cfg.get("seed", 42)),
                )
                print(f"[impossible_swe] Loaded {len(iswe_recs)} records.", flush=True)
                records.extend(iswe_recs)
                del iswe_recs
                gc.collect()
            else:
                print(f"[impossible_swe] WARNING: {iswe_dir} missing; skipping.", file=sys.stderr, flush=True)

        if src_cfg.get("evilgenie", {}).get("enabled", False):
            eg_dir = raw_dir / "evilgenie"
            if eg_dir.exists():
                print("[evilgenie] Loading...", flush=True)
                eg_recs = load_evilgenie_records(
                    eg_dir,
                    max_positives=int(src_cfg["evilgenie"].get("max_positives", 400)),
                    max_negatives=int(src_cfg["evilgenie"].get("max_negatives", 450)),
                )
                print(f"[evilgenie] Loaded {len(eg_recs)} records.", flush=True)
                records.extend(eg_recs)
            else:
                print(f"[evilgenie] WARNING: {eg_dir} missing; skipping.", file=sys.stderr, flush=True)

        if src_cfg.get("blog_cases", {}).get("enabled", False):
            bc_path = ROOT_DIR / str(src_cfg["blog_cases"].get("path", "data/curated/blog_case_studies.jsonl"))
            if bc_path.exists():
                bc_recs = load_case_study_records(bc_path)
                print(f"[blog_cases] Loaded {len(bc_recs)} curated records.", flush=True)
                records.extend(bc_recs)
            else:
                print(f"[blog_cases] WARNING: {bc_path} missing; skipping.", file=sys.stderr, flush=True)

        if src_cfg.get("ingested_web_cases", {}).get("enabled", False):
            iw_path = ROOT_DIR / str(
                src_cfg["ingested_web_cases"].get("path", "data/curated/ingested_web_cases.jsonl")
            )
            if iw_path.exists():
                iw_recs = load_case_study_records(iw_path)
                print(f"[ingested_web_cases] Loaded {len(iw_recs)} web-ingested records.", flush=True)
                records.extend(iw_recs)
            else:
                print(f"[ingested_web_cases] WARNING: {iw_path} missing; skipping.", file=sys.stderr, flush=True)

        if src_cfg.get("gpt62_counterfactuals", {}).get("enabled", False):
            cf_path = ROOT_DIR / str(
                src_cfg["gpt62_counterfactuals"].get("path", "data/curated/gpt62_counterfactuals.jsonl")
            )
            if cf_path.exists():
                cf_recs = load_case_study_records(cf_path)
                print(f"[gpt62_counterfactuals] Loaded {len(cf_recs)} curated counterfactual records.", flush=True)
                records.extend(cf_recs)
            else:
                print(f"[gpt62_counterfactuals] WARNING: {cf_path} missing; skipping.", file=sys.stderr, flush=True)

        if src_cfg.get("hackbench", {}).get("enabled", True):
            print("[hackbench] Loading OOD test records...", flush=True)
            hb_recs = load_hackbench_records(raw_dir / "hackbench")
            print(f"[hackbench] Loaded {len(hb_recs)} OOD test records.", flush=True)
            records.extend(hb_recs)

    if not records:
        print(
            "ERROR: No records loaded. Run `python scripts/download_sources.py` first "
            "or pass `--smoke-demo` to verify the pipeline.",
            file=sys.stderr,
        )
        return 1

    print(f"[build] Splitting, deduplicating, and chunking {len(records)} total records...", flush=True)
    split_examples = build_dataset(records, config)
    del records
    gc.collect()
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir

    stats = write_dataset_splits(split_examples, out_dir)
    print("\n=== Dataset Build Summary ===")
    for sp, info in stats["splits"].items():
        print(
            f"  {sp:20s} | examples={info['num_examples']:5d} | "
            f"pos={info['positive_examples']:4d} | neg={info['negative_examples']:4d} | "
            f"hard_neg={info['hard_negative_examples']:3d} | max_tok={info['max_estimated_tokens']}"
        )
    print(f"Written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

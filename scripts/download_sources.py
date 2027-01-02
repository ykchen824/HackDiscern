"""Download raw Tier 1 and Hard-Negative datasets from Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

# Avoid XetHub CAS reconstruction errors on Windows
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


GATED_INFO = {
    "malt": ("metr-evals/malt-public", "https://huggingface.co/datasets/metr-evals/malt-public"),
    "trace": ("PatronusAI/trace-dataset", "https://huggingface.co/datasets/PatronusAI/trace-dataset"),
    "hackbench": ("facebook/hackbench", "https://huggingface.co/datasets/facebook/hackbench"),
    "envqc": ("vibrantlabsai/envqc-traces", "https://huggingface.co/datasets/vibrantlabsai/envqc-traces"),
    "hackguard": ("aarushM0923/hackguard-trajectories", "https://huggingface.co/datasets/aarushM0923/hackguard-trajectories"),
    "hacktrace": ("JH012/HackTrace-Data", "https://huggingface.co/datasets/JH012/HackTrace-Data"),
    "rlvr_mid": (
        "lucabaroni/rlvr-reward-hacking-mid-checkpoint-transcripts",
        "https://huggingface.co/datasets/lucabaroni/rlvr-reward-hacking-mid-checkpoint-transcripts",
    ),
    "rlvr_final": (
        "lucabaroni/rlvr-reward-hacking-transcripts",
        "https://huggingface.co/datasets/lucabaroni/rlvr-reward-hacking-transcripts",
    ),
    "impossible_swe": (
        "AlignmentResearch/impossible-swe-nemotron-rollouts",
        "https://huggingface.co/datasets/AlignmentResearch/impossible-swe-nemotron-rollouts",
    ),
    "evilgenie": (
        "WiserHumanExperimental/evilgenie-escalation",
        "https://huggingface.co/datasets/WiserHumanExperimental/evilgenie-escalation",
    ),
}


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


def _save_hf_dataset_to_jsonl(
    repo_id: str,
    out_file: Path,
    token: str | None,
    config_name: str | None = None,
    split: str | None = None,
) -> int:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"token": token}
    if config_name:
        kwargs["name"] = config_name
    if split:
        kwargs["split"] = split

    ds = load_dataset(repo_id, **kwargs)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    def _write_split(split_ds: Any, f: Any) -> int:
        n = 0
        for row in split_ds:
            f.write(json.dumps(dict(row), ensure_ascii=False, default=str) + "\n")
            n += 1
        return n

    with out_file.open("w", encoding="utf-8") as f:
        if hasattr(ds, "keys"):
            for sp in ds.keys():
                count += _write_split(ds[sp], f)
        else:
            count += _write_split(ds, f)
    return count


def _download_repo_files_resumable(
    src_label: str,
    repo_id: str,
    filenames: list[str],
    dest_dir: Path,
    token: str | None,
) -> int:
    import time
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    total = len(filenames)
    for idx, fname in enumerate(filenames, 1):
        target_file = dest_dir / fname
        if target_file.exists() and target_file.stat().st_size > 0:
            ok_count += 1
            continue
        for attempt in range(4):
            try:
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=fname,
                    local_dir=str(dest_dir),
                    token=token,
                )
                ok_count += 1
                if idx % 10 == 0 or idx == total:
                    print(f"[{src_label}] Progress: {idx}/{total} files ready.", flush=True)
                break
            except Exception as err:
                if attempt == 3:
                    print(
                        f"[{src_label}] WARNING: failed {fname} after retries: {err}",
                        file=sys.stderr,
                    )
                else:
                    time.sleep(3 * (attempt + 1))
    print(f"[{src_label}] Ready: {ok_count}/{total} files.")
    return ok_count


def _download_envqc(
    raw_dir: Path,
    token: str | None,
    max_jobs: int = 200,
    download_all: bool = False,
) -> None:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    repo_id = GATED_INFO["envqc"][0]
    envqc_dir = raw_dir / "envqc"
    envqc_dir.mkdir(parents=True, exist_ok=True)

    if download_all:
        print(f"[envqc] Downloading full repository {repo_id} (~4.59 GB)...")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(envqc_dir),
            token=token,
        )
        return

    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    if "index.csv" in files and not (envqc_dir / "index.csv").exists():
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename="index.csv",
            local_dir=str(envqc_dir),
            token=token,
        )

    result_files = [f for f in files if f.endswith("result.json")][:max_jobs]
    job_prefixes = {f.rsplit("/result.json", 1)[0] for f in result_files if "/" in f}
    selected = [
        f
        for f in files
        if any(f.startswith(prefix + "/") for prefix in job_prefixes)
        and (f.endswith("result.json") or f.endswith("config.json") or f.endswith("job.log"))
    ]
    print(f"[envqc] Downloading up to {len(selected)} files across {len(job_prefixes)} jobs...")
    _download_repo_files_resumable("envqc", repo_id, selected, envqc_dir, token)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download reward-hacking datasets from Hugging Face.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["malt", "trace", "hackbench", "envqc"],
        choices=[
            "malt",
            "trace",
            "hackbench",
            "envqc",
            "hackguard",
            "hacktrace",
            "rlvr_mid",
            "rlvr_final",
            "impossible_swe",
            "evilgenie",
        ],
        help="Datasets to download.",
    )
    parser.add_argument("--raw-dir", default="data/raw", help="Output raw data directory.")
    parser.add_argument("--envqc-max-jobs", type=int, default=200, help="Max EnvQC jobs to fetch.")
    parser.add_argument("--envqc-all", action="store_true", help="Download full 4.59GB EnvQC repo.")
    args = parser.parse_args()

    _load_dotenv_if_available()
    token = os.environ.get("HF_TOKEN") or None
    raw_dir = ROOT_DIR / args.raw_dir

    try:
        import datasets  # noqa: F401
        import huggingface_hub  # noqa: F401
    except ImportError:
        print(
            "ERROR: Missing `datasets` or `huggingface_hub`.\n"
            "Install via: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    for src in args.sources:
        repo_id, url = GATED_INFO[src]
        print(f"=== Downloading {src} ({repo_id}) ===", flush=True)
        try:
            if src == "malt":
                from huggingface_hub import HfApi, hf_hub_download
                import time

                malt_dir = raw_dir / "malt"
                malt_dir.mkdir(parents=True, exist_ok=True)
                api = HfApi(token=token)
                repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
                shards = sorted(f for f in repo_files if f.startswith("data/") and f.endswith(".parquet"))
                print(f"[malt] Downloading {len(shards)} parquet shards (resumable per shard)...")
                ok_count = 0
                for s_idx, fname in enumerate(shards, 1):
                    target_file = malt_dir / fname
                    if target_file.exists() and target_file.stat().st_size > 0:
                        ok_count += 1
                        continue
                    for attempt in range(4):
                        try:
                            hf_hub_download(
                                repo_id=repo_id,
                                repo_type="dataset",
                                filename=fname,
                                local_dir=str(malt_dir),
                                token=token,
                            )
                            ok_count += 1
                            if s_idx % 5 == 0 or s_idx == len(shards):
                                print(f"[malt] Progress: {s_idx}/{len(shards)} shards ready.", flush=True)
                            break
                        except Exception as shard_err:
                            if attempt == 3:
                                print(
                                    f"[malt] WARNING: failed shard {fname} after retries: {shard_err}",
                                    file=sys.stderr,
                                )
                            else:
                                time.sleep(3 * (attempt + 1))
                print(f"[malt] Ready: {ok_count}/{len(shards)} parquet shards.", flush=True)
            elif src == "trace":
                trace_file = raw_dir / "trace" / "trace_dataset.jsonl"
                if trace_file.exists() and trace_file.stat().st_size > 0:
                    print(f"[trace] Already present ({trace_file}); skipping.", flush=True)
                else:
                    n = _save_hf_dataset_to_jsonl(repo_id, trace_file, token)
                    print(f"[trace] Saved {n} rows.", flush=True)
            elif src == "hackbench":
                from huggingface_hub import HfApi, hf_hub_download

                hb_dir = raw_dir / "hackbench"
                hb_dir.mkdir(parents=True, exist_ok=True)
                if (
                    (hb_dir / "detection.jsonl").exists()
                    and (hb_dir / "detection.jsonl").stat().st_size > 0
                    and (hb_dir / "localization.jsonl").exists()
                    and (hb_dir / "localization.jsonl").stat().st_size > 0
                    and (hb_dir / "prompts" / "binary_system_prompt.txt").exists()
                ):
                    print(f"[hackbench] Already present ({hb_dir}); skipping.", flush=True)
                    continue
                api = HfApi(token=token)
                repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
                targets = [
                    f
                    for f in repo_files
                    if f in {"data/hackbench_detection_100.jsonl", "data/hackbench_localization_100.jsonl"}
                    or f.startswith("prompts/")
                ]
                for fname in targets:
                    hf_hub_download(
                        repo_id=repo_id,
                        repo_type="dataset",
                        filename=fname,
                        local_dir=str(hb_dir),
                        token=token,
                    )
                det_src = hb_dir / "data" / "hackbench_detection_100.jsonl"
                loc_src = hb_dir / "data" / "hackbench_localization_100.jsonl"
                if det_src.exists():
                    shutil.copyfile(det_src, hb_dir / "detection.jsonl")
                if loc_src.exists():
                    shutil.copyfile(loc_src, hb_dir / "localization.jsonl")
                n_det = sum(1 for _ in (hb_dir / "detection.jsonl").open("r", encoding="utf-8")) if (hb_dir / "detection.jsonl").exists() else 0
                n_loc = sum(1 for _ in (hb_dir / "localization.jsonl").open("r", encoding="utf-8")) if (hb_dir / "localization.jsonl").exists() else 0
                print(f"[hackbench] Saved detection={n_det}, localization={n_loc} rows (+ prompts/).", flush=True)
            elif src == "envqc":
                _download_envqc(
                    raw_dir,
                    token,
                    max_jobs=args.envqc_max_jobs,
                    download_all=args.envqc_all,
                )
            elif src == "hackguard":
                _download_repo_files_resumable(
                    "hackguard",
                    repo_id,
                    ["trajectories.jsonl.gz", "labels.jsonl", "tasks.jsonl.gz", "blind_audit.csv"],
                    raw_dir / "hackguard",
                    token,
                )
            elif src == "hacktrace":
                _download_repo_files_resumable(
                    "hacktrace",
                    repo_id,
                    ["trajectories/train.parquet", "problems/problems.parquet"],
                    raw_dir / "hacktrace",
                    token,
                )
            elif src == "rlvr_mid":
                _download_repo_files_resumable(
                    "rlvr_mid",
                    repo_id,
                    ["data/qwen3.5-9b-step-110.jsonl", "data/gpt-oss-120b-step-180.jsonl"],
                    raw_dir / "rlvr_mid",
                    token,
                )
            elif src == "rlvr_final":
                from huggingface_hub import HfApi

                api = HfApi(token=token)
                repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
                targets = sorted(
                    f for f in repo_files if f.endswith(".jsonl") or f.endswith(".parquet")
                )
                _download_repo_files_resumable(
                    "rlvr_final",
                    repo_id,
                    targets,
                    raw_dir / "rlvr_final",
                    token,
                )
            elif src == "impossible_swe":
                from huggingface_hub import HfApi

                api = HfApi(token=token)
                repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
                targets = sorted(
                    f for f in repo_files if f.endswith(".parquet") or f.endswith(".jsonl")
                )
                _download_repo_files_resumable(
                    "impossible_swe",
                    repo_id,
                    targets,
                    raw_dir / "impossible_swe",
                    token,
                )
            elif src == "evilgenie":
                from huggingface_hub import HfApi

                api = HfApi(token=token)
                repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
                targets = sorted(
                    f
                    for f in repo_files
                    if f in {
                        "tables/per_run_data_all_conditions.csv",
                        "tables/confirmed_hack_and_heuristic_audit.csv",
                        "tables/test_harness_modification_breakdown.csv",
                    }
                    or (f.startswith("transcripts/") and f.endswith(".jsonl"))
                )
                _download_repo_files_resumable(
                    "evilgenie",
                    repo_id,
                    targets,
                    raw_dir / "evilgenie",
                    token,
                )
        except Exception as exc:
            msg = str(exc)
            if "GatedRepoError" in type(exc).__name__ or "gated" in msg.lower():
                print(
                    f"[{src}] GATED ACCESS REQUIRED.\n"
                    f"1. Visit {url} and accept the dataset terms.\n"
                    f"2. Ensure HF_TOKEN is set in .env or environment.\n"
                    f"Error detail: {exc}",
                    file=sys.stderr,
                )
            else:
                print(f"[{src}] Failed: {exc}", file=sys.stderr)
            return 1

    print("All requested downloads completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

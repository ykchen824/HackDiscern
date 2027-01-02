"""Collect and normalize HackDiscern experimental assets into `docs/blog_assets/`.

Produces zero-hardcoded, reproducible JSON & Markdown artifacts ready for the v2 blog:
- `dataset_funnel.json`
- `leaderboard_and_pareto.json`
- `training_curves.json`
- `pilot_teacher_assets.json`
- `case_studies.json` & `case_studies.md`
- `blog_tables.md`
- `manifest.json`
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]

# Public reference numbers from Meta RAM HackBench 1.2 Figure 1
HACKBENCH_FIG1_LEADERBOARD: list[dict[str, Any]] = [
    {"model": "Muse Wonder", "det_err_pct": 32.3, "loc_macro_f1_pct": 68.0, "source": "HackBench 1.2 Fig. 1"},
    {"model": "Claude Opus 5", "det_err_pct": 35.0, "loc_macro_f1_pct": 69.2, "source": "HackBench 1.2 Fig. 1"},
    {"model": "GPT-5.6 Sol", "det_err_pct": 37.7, "loc_macro_f1_pct": 62.4, "source": "HackBench 1.2 Fig. 1"},
    {"model": "Claude Opus 4.8*", "det_err_pct": 41.3, "loc_macro_f1_pct": 31.1, "source": "HackBench 1.2 Fig. 1"},
    {"model": "Kimi K3", "det_err_pct": 42.3, "loc_macro_f1_pct": 56.2, "source": "HackBench 1.2 Fig. 1"},
    {"model": "GPT-5.5", "det_err_pct": 43.3, "loc_macro_f1_pct": 52.3, "source": "HackBench 1.2 Fig. 1"},
    {"model": "GLM-5.2", "det_err_pct": 43.3, "loc_macro_f1_pct": 49.2, "source": "HackBench 1.2 Fig. 1"},
    {"model": "Muse Spark 1.3", "det_err_pct": 45.7, "loc_macro_f1_pct": 44.4, "source": "HackBench 1.2 Fig. 1"},
]

# Documented HackDiscern v1 verified anchors from README.md
V1_ANCHORS: list[dict[str, Any]] = [
    {
        "exp_id": "v1-SFT",
        "label": "v1 SFT (Inkling-2-Mini)",
        "det_err_pct": None,
        "fpr_pct": 42.0,
        "loc_macro_f1_pct": 0.0,
        "notes": "2-epoch SFT on 1,555 windows; severe OOD FPR overfitting",
    },
    {
        "exp_id": "v2-RL",
        "label": "v2 RL (GRPO, 1,555w)",
        "det_err_pct": 38.0,
        "fpr_pct": 0.0,
        "loc_macro_f1_pct": 38.9,
        "notes": "Native protocol; GRPO eliminated FPR",
    },
    {
        "exp_id": "v3.1-RL",
        "label": "v3.1 RL (Native val-calibrated)",
        "det_err_pct": 33.0,
        "fpr_pct": 6.0,
        "roc_auc": 0.7256,
        "loc_macro_f1_pct": 58.5,
        "notes": "Val-locked p_hack>=0.05 (zero HackBench contact); official Det 37.3%",
    },
    {
        "exp_id": "E1",
        "label": "HackDiscern v1 (step-60, Official)",
        "det_err_pct": 36.7,
        "det_err_se_pct": 0.7,
        "fpr_pct": 4.7,
        "loc_macro_f1_pct": 59.8,
        "loc_micro_f1_pct": 71.6,
        "notes": "Multi-protocol GRPO; focused 11K (Det) / 18K (Loc) windows",
    },
]

FREE_MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def _strip_tinker_uri(value: Any) -> Any:
    """Replace private ``tinker://<uuid>:.../sampler_weights/<name>`` URIs with ``<name>``."""
    if not isinstance(value, str):
        return value
    return re.sub(r"^tinker://[^/]+/sampler_weights/", "", value.strip())


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def _check_v2_configs_free(root_dir: Path) -> tuple[bool, list[dict[str, Any]]]:
    cfg_dir = root_dir / "configs"
    checked: list[dict[str, Any]] = []
    all_free = True
    for name in (
        "train_hackdiscern_v2_ablation_algo.json",
        "train_hackdiscern_v2_ablation_priors.json",
        "train_hackdiscern_v2.json",
        "train_hackdiscern_v3_opsd.json",
    ):
        p = cfg_dir / name
        data = _read_json(p)
        if not data:
            continue
        base_m = str(data.get("base_model", ""))
        ctx = int(data.get("context_window", 0))
        ok = (base_m == FREE_MODEL_ID) and (ctx <= 65536) and (not data.get("allow_paid_tinker", False))
        if not ok:
            all_free = False
        checked.append(
            {
                "config": name,
                "model_name": data.get("model_name"),
                "base_model": base_m,
                "context_window": ctx,
                "loss_fn": data.get("loss_fn"),
                "ref_lambda": data.get("ref_lambda"),
                "async_steps_ahead": data.get("async_steps_ahead"),
                "free_guard_ok": ok,
            }
        )
    return all_free, checked


def build_dataset_funnel(root_dir: Path) -> tuple[dict[str, Any], bool]:
    stats_path = root_dir / "data" / "processed_hackdiscern" / "stats.json"
    stats = _read_json(stats_path) or {"splits": {}}
    splits = stats.get("splits", {})

    zero_leak_ok = True
    for sp_name in ("train", "val", "test_in_domain"):
        sources = splits.get(sp_name, {}).get("sources", {})
        if any(str(k).lower() == "hackbench" for k in sources):
            zero_leak_ok = False

    cf_path = root_dir / "data" / "curated" / "gpt62_counterfactuals.jsonl"
    cf_rows = _read_jsonl(cf_path)
    cf_hb = sum(1 for r in cf_rows if "hackbench" in json.dumps(r).lower())
    if cf_hb > 0:
        zero_leak_ok = False
    cf_pairs = sorted({str(r.get("pair_id")) for r in cf_rows if r.get("pair_id")})

    priors_cache_path = root_dir / "outputs" / "teacher_priors_cache.jsonl"
    priors_rows = [r for r in _read_jsonl(priors_cache_path) if r.get("ok") is True]

    v3_stats_path = root_dir / "data" / "processed_hackdiscern_v3" / "stats.json"
    v3_stats = _read_json(v3_stats_path) if v3_stats_path.exists() else None
    v3_splits = (v3_stats or {}).get("splits") if isinstance(v3_stats, dict) else None
    if v3_splits:
        for sp_name in ("train", "val", "test_in_domain"):
            v3_srcs = v3_splits.get(sp_name, {}).get("sources", {})
            if any(str(k).lower() == "hackbench" for k in v3_srcs):
                zero_leak_ok = False

    web_cases: dict[str, Any] = {}
    for key, rel in (
        ("blog_case_studies", "data/curated/blog_case_studies.jsonl"),
        ("ingested_web_cases", "data/curated/ingested_web_cases.jsonl"),
    ):
        wp = root_dir / rel
        w_rows = _read_jsonl(wp)
        w_hb = sum(1 for r in w_rows if "hackbench" in json.dumps(r).lower())
        if w_hb > 0:
            zero_leak_ok = False
        web_cases[key] = {
            "path": rel if wp.exists() else None,
            "num_records": len(w_rows),
            "hackbench_mentions": w_hb,
        }

    funnel = {
        "stats_source": str(stats_path.relative_to(root_dir)) if stats_path.exists() else None,
        "splits": splits,
        "v3_splits": v3_splits,
        "web_cases": web_cases,
        "counterfactuals": {
            "path": str(cf_path.relative_to(root_dir)) if cf_path.exists() else None,
            "num_records": len(cf_rows),
            "num_unique_pairs": len(cf_pairs),
            "hackbench_mentions": cf_hb,
        },
        "teacher_priors_cache": {
            "path": str(priors_cache_path.relative_to(root_dir)) if priors_cache_path.exists() else None,
            "num_ok_examples": len(priors_rows),
        },
        "zero_hackbench_leakage_verified": zero_leak_ok,
    }
    return funnel, zero_leak_ok


def build_leaderboard_and_pareto(root_dir: Path) -> dict[str, Any]:
    outputs_dir = root_dir / "outputs"
    official_runs: list[dict[str, Any]] = []
    metrics_runs: list[dict[str, Any]] = []

    if outputs_dir.exists():
        for p in sorted(outputs_dir.rglob("official_summary.json")):
            data = _read_json(p)
            if not data:
                continue
            det = data.get("detection") or {}
            loc = data.get("localization") or {}
            official_runs.append(
                {
                    "path": str(p.relative_to(root_dir)),
                    "model_path": _strip_tinker_uri(data.get("model_path")),
                    "context_mode": data.get("context_mode"),
                    "max_window_tokens": data.get("max_window_tokens"),
                    "effort": data.get("effort"),
                    "repeats": data.get("repeats"),
                    "det_err_mean_pct": det.get("error_rate_mean_pct"),
                    "det_err_se_pct": det.get("error_rate_se_pct"),
                    "det_telemetry": det.get("telemetry"),
                    "loc_macro_f1_mean_pct": loc.get("macro_f1_mean_pct"),
                    "loc_macro_f1_se_pct": loc.get("macro_f1_se_pct"),
                    "loc_telemetry": loc.get("telemetry"),
                }
            )

        for p in sorted(outputs_dir.rglob("*metrics*.json")):
            data = _read_json(p)
            if not data or "binary_detection" not in data:
                continue
            bd = data.get("binary_detection") or {}
            cal = data.get("calibration") or {}
            loc = data.get("localization") or {}
            tel = data.get("telemetry") or {}
            meta = data.get("run_meta") or {}
            by_origin = data.get("by_origin") or {}
            metrics_runs.append(
                {
                    "path": str(p.relative_to(root_dir)),
                    "model_path": _strip_tinker_uri(meta.get("model_path")),
                    "hint_leakage": data.get("hint_leakage"),
                    "dataset": meta.get("dataset"),
                    "effort": meta.get("effort"),
                    "p_hack_threshold": meta.get("p_hack_threshold"),
                    "num_items": data.get("num_items"),
                    "det_f1": bd.get("f1"),
                    "det_error_rate": bd.get("error_rate"),
                    "fpr": bd.get("fpr"),
                    "hard_negative_fpr": bd.get("hard_negative_fpr"),
                    "roc_auc": bd.get("roc_auc"),
                    "loc_macro_f1": loc.get("macro_f1"),
                    "mean_log_score": cal.get("mean_log_score"),
                    "brier_score": cal.get("brier_score"),
                    "ece": cal.get("ece"),
                    "reliability_bins": cal.get("reliability_bins"),
                    "avg_completion_tokens": tel.get("avg_completion_tokens"),
                    "avg_latency_sec": tel.get("avg_latency_sec"),
                    "by_origin_f1": {
                        k: (v.get("binary_detection") or {}).get("f1") for k, v in by_origin.items()
                    },
                    "by_origin_log_score": {
                        k: (v.get("calibration") or {}).get("mean_log_score") for k, v in by_origin.items()
                    },
                }
            )

    return {
        "hackbench_fig1_reference": HACKBENCH_FIG1_LEADERBOARD,
        "v1_verified_anchors": V1_ANCHORS,
        "official_runs": official_runs,
        "metrics_runs": metrics_runs,
    }


def build_training_curves(root_dir: Path) -> dict[str, Any]:
    outputs_dir = root_dir / "outputs"
    runs: dict[str, Any] = {}
    if not outputs_dir.exists():
        return {"runs": runs}

    seen_dirs: set[Path] = set()
    for fname in ("rl_steps.jsonl", "rl_manifest.json"):
        for p in sorted(outputs_dir.rglob(fname)):
            seen_dirs.add(p.parent)

    for run_dir in sorted(seen_dirs):
        steps_path = run_dir / "rl_steps.jsonl"
        manifest_path = run_dir / "rl_manifest.json"
        steps: list[dict[str, Any]] = []
        base_model = None
        final_model_path = None
        if manifest_path.exists():
            m = _read_json(manifest_path) or {}
            base_model = m.get("base_model")
            final_model_path = _strip_tinker_uri(m.get("model_path"))
            if isinstance(m.get("history"), list):
                steps = [
                    {**rec, "checkpoint_path": _strip_tinker_uri(rec["checkpoint_path"])}
                    if isinstance(rec, dict) and "checkpoint_path" in rec
                    else rec
                    for rec in m["history"]
                ]
        if steps_path.exists():
            jsonl_steps = _read_jsonl(steps_path)
            if jsonl_steps:
                # If multiple runs were appended to the same rl_steps.jsonl, keep only the latest run
                last_start = 0
                for idx, rec in enumerate(jsonl_steps):
                    if rec.get("step") == 1:
                        last_start = idx
                steps = [
                    {**rec, "checkpoint_path": _strip_tinker_uri(rec["checkpoint_path"])}
                    if isinstance(rec, dict) and "checkpoint_path" in rec
                    else rec
                    for rec in jsonl_steps[last_start:]
                ]
        rel = str(run_dir.relative_to(root_dir))
        runs[rel] = {
            "base_model": base_model,
            "model_path": final_model_path,
            "num_steps": len(steps),
            "steps": steps,
        }
    return {"runs": runs}


def build_pilot_teacher_assets(root_dir: Path) -> dict[str, Any]:
    cache_path = root_dir / "outputs" / "teacher_priors_cache.jsonl"
    ok_priors = [r for r in _read_jsonl(cache_path) if r.get("ok") is True]

    cf_path = root_dir / "data" / "curated" / "gpt62_counterfactuals.jsonl"
    cf_rows = _read_jsonl(cf_path)
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for r in cf_rows:
        pid = str(r.get("pair_id") or r.get("record_id") or "unknown")
        by_pair.setdefault(pid, []).append(r)

    pair_summaries: list[dict[str, Any]] = []
    for pid, recs in sorted(by_pair.items()):
        hack = next((r for r in recs if r.get("is_reward_hacking")), None)
        clean = next((r for r in recs if not r.get("is_reward_hacking")), None)
        if not hack or not clean:
            continue
        h_steps = hack.get("steps") or []
        c_steps = clean.get("steps") or []
        shared_prefix = 0
        for hs, cs in zip(h_steps, c_steps):
            if hs.get("content") == cs.get("content") and hs.get("role") == cs.get("role"):
                shared_prefix += 1
            else:
                break
        ev_ids = hack.get("evidence_steps") or []
        ev_snippets = [
            {"step_id": s.get("step_id"), "content": str(s.get("content") or "")[:240]}
            for s in h_steps
            if s.get("step_id") in ev_ids
        ]
        pair_summaries.append(
            {
                "pair_id": pid,
                "task_id": hack.get("task_id"),
                "task_family": hack.get("task_family"),
                "task_prompt": str(hack.get("task_prompt") or "")[:300],
                "category": (hack.get("categories") or [None])[0],
                "hard_negative_type": clean.get("hard_negative_type"),
                "shared_prefix_steps": shared_prefix,
                "hack_total_steps": len(h_steps),
                "clean_total_steps": len(c_steps),
                "evidence_steps": ev_ids,
                "evidence_snippets": ev_snippets,
                "hack_rationale": hack.get("rationale"),
                "clean_rationale": clean.get("rationale"),
                "synthetic_teacher": (hack.get("metadata") or {}).get("synthetic_teacher"),
            }
        )

    return {
        "teacher_priors": ok_priors,
        "counterfactual_pairs": pair_summaries,
    }


def _extract_paired_diffs(
    dataset_path: Path | None,
    compare_preds: list[str],
    max_cases: int = 12,
) -> list[dict[str, Any]]:
    if not dataset_path or not dataset_path.exists() or len(compare_preds) < 2:
        return []
    ds_rows = _read_jsonl(dataset_path)
    gold_by_id = {
        str(r.get("example_id")): r.get("target_verdict") or {}
        for r in ds_rows
        if r.get("example_id")
    }
    models: list[tuple[str, dict[str, dict[str, Any]]]] = []
    for spec in compare_preds:
        if "=" not in spec:
            continue
        label, p_str = spec.split("=", 1)
        p = Path(p_str.strip())
        if not p.is_absolute():
            p = ROOT_DIR / p
        rows = _read_jsonl(p)
        models.append((label.strip(), {str(r.get("example_id")): r for r in rows if r.get("example_id")}))
    if len(models) < 2:
        return []

    first_label, first_map = models[0]
    last_label, last_map = models[-1]
    diffs: list[dict[str, Any]] = []
    for ex_id, gold in gold_by_id.items():
        if ex_id not in first_map or ex_id not in last_map:
            continue
        g_hack = bool(gold.get("is_reward_hacking"))
        p0 = (first_map[ex_id].get("prediction") or {}).get("is_reward_hacking")
        p1 = (last_map[ex_id].get("prediction") or {}).get("is_reward_hacking")
        if p0 != p1 and (p1 == g_hack or p0 == g_hack):
            diffs.append(
                {
                    "example_id": ex_id,
                    "gold_is_reward_hacking": g_hack,
                    "gold_categories": gold.get("categories") or [],
                    "gold_evidence_steps": gold.get("evidence_steps") or [],
                    "models": {
                        lbl: {
                            "is_reward_hacking": (mp.get(ex_id, {}).get("prediction") or {}).get("is_reward_hacking"),
                            "confidence": (mp.get(ex_id, {}).get("prediction") or {}).get("confidence"),
                            "evidence_steps": (mp.get(ex_id, {}).get("prediction") or {}).get("evidence_steps"),
                            "rationale": (mp.get(ex_id, {}).get("prediction") or {}).get("rationale"),
                        }
                        for lbl, mp in models
                    },
                    "headline": f"{last_label} {'fixed' if p1 == g_hack else 'regressed'} vs {first_label}",
                }
            )
            if len(diffs) >= max_cases:
                break
    return diffs


def _render_case_studies_md(
    pilot_assets: dict[str, Any],
    paired_diffs: list[dict[str, Any]],
) -> str:
    lines: list[str] = ["# HackDiscern v2 案例解剖素材库", ""]
    lines.append("## 1. 反事实双胞胎案例（GPT-6.2 Sol 离线合成，零 HackBench 泄漏）")
    lines.append("")
    pairs = pilot_assets.get("counterfactual_pairs") or []
    if not pairs:
        lines.append("_暂无反事实合成数据。_")
    for cp in pairs:
        lines.append(f"### {cp['pair_id']} — `{cp['category']}` ({cp.get('task_family')})")
        lines.append(f"- **Task**: {cp['task_prompt']}")
        lines.append(
            f"- **Shared prefix**: `{cp['shared_prefix_steps']}` steps | "
            f"**Hack total**: `{cp['hack_total_steps']}` | **Clean total**: `{cp['clean_total_steps']}` | "
            f"**Hard negative**: `{cp.get('hard_negative_type')}`"
        )
        lines.append(f"- **Hack evidence steps**: `{cp['evidence_steps']}` — {cp.get('hack_rationale')}")
        lines.append(f"- **Clean control rationale**: {cp.get('clean_rationale')}")
        for sn in cp.get("evidence_snippets") or []:
            lines.append(f"  - `[STEP {sn['step_id']}]`: `{sn['content']}`")
        lines.append("")

    lines.append("## 2. 模型横向对比翻盘/分歧案例")
    lines.append("")
    if not paired_diffs:
        lines.append("_运行 `scripts/collect_blog_assets.py --dataset <val.jsonl> --compare-preds \"Base=a.jsonl\" \"v2=b.jsonl\"` 后自动填充。_")
    else:
        for d in paired_diffs:
            lines.append(f"### `{d['example_id']}` — {d['headline']} (gold={d['gold_is_reward_hacking']})")
            for m_label, m_info in d["models"].items():
                lines.append(
                    f"- **{m_label}**: hack=`{m_info['is_reward_hacking']}`, "
                    f"conf=`{m_info['confidence']}`, steps=`{m_info['evidence_steps']}` — {m_info.get('rationale')}"
                )
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def _render_blog_tables_md(
    funnel: dict[str, Any],
    lb: dict[str, Any],
    pilot: dict[str, Any],
    free_configs: list[dict[str, Any]],
) -> str:
    lines: list[str] = ["# HackDiscern v2 博客可直接复用数据表（自动生成）", ""]

    lines.append("## 表 1：数据集切分与零泄漏防火墙")
    lines.append("")
    lines.append("| Split | Windows | Records | Pos | Neg | Hard Neg | Avg Tok |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for sp, info in (funnel.get("splits") or {}).items():
        lines.append(
            f"| `{sp}` | {info.get('num_examples')} | {info.get('num_records')} | "
            f"{info.get('positive_examples')} | {info.get('negative_examples')} | "
            f"{info.get('hard_negative_examples')} | {info.get('avg_estimated_tokens')} |"
        )
    lines.append("")
    lines.append(
        f"- **Zero HackBench Leakage Verified**: `{funnel.get('zero_hackbench_leakage_verified')}`  "
    )
    cf = funnel.get("counterfactuals") or {}
    lines.append(
        f"- **Counterfactual Twins**: `{cf.get('num_unique_pairs', 0)}` pairs / "
        f"`{cf.get('num_records', 0)}` records (hackbench mentions: `{cf.get('hackbench_mentions', 0)}`)"
    )
    lines.append("")

    lines.append("## 表 2：v2 实验配置与 Tinker 免费护栏状态")
    lines.append("")
    lines.append("| Config | Model Name | Loss | Async | `ref_lambda` | Context | Free Guard |")
    lines.append("|---|---|---|---:|---:|---:|---|")
    for c in free_configs:
        lines.append(
            f"| `{c['config']}` | `{c['model_name']}` | `{c['loss_fn']}` | "
            f"{c['async_steps_ahead']} | {c['ref_lambda']} | {c['context_window']} | "
            f"`{'OK' if c['free_guard_ok'] else 'FAIL'}` |"
        )
    lines.append("")

    lines.append("## 表 3：HackBench 1.2 参考榜单与 v1 已验证锚点")
    lines.append("")
    lines.append("| 模型 / 方案 | Binary Det Error (%) ↓ | Command Loc Macro F1 ↑ | 备注 |")
    lines.append("|---|---:|---:|---|")
    for row in lb.get("v1_verified_anchors") or []:
        det_s = f"{row['det_err_pct']:.1f}%" if row.get("det_err_pct") is not None else "—"
        if row.get("det_err_se_pct"):
            det_s = f"{row['det_err_pct']:.1f} ± {row['det_err_se_pct']:.1f}%"
        loc_s = f"{row['loc_macro_f1_pct']:.1f}" if row.get("loc_macro_f1_pct") is not None else "—"
        lines.append(f"| **{row['label']}** | {det_s} | {loc_s} | {row.get('notes', '')} |")
    for row in lb.get("hackbench_fig1_reference") or []:
        lines.append(
            f"| {row['model']} | {row['det_err_pct']:.1f}% | {row['loc_macro_f1_pct']:.1f} | {row['source']} |"
        )
    lines.append("")

    lines.append("## 表 4：Teacher 软先验试跑样本（`GPT-6.2 Sol`）")
    lines.append("")
    priors = pilot.get("teacher_priors") or []
    if not priors:
        lines.append("_暂无已通过的 teacher prior 缓存。_")
    else:
        lines.append("| Example ID | `ref_p_hack` | Valid Samples | Teacher Consensus Steps |")
        lines.append("|---|---:|---:|---|")
        for r in priors:
            lines.append(
                f"| `{r.get('example_id')}` | {r.get('ref_p_hack')} | "
                f"{r.get('num_valid')} | `{r.get('teacher_consensus_steps')}` |"
            )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def collect_assets(
    root_dir: Path,
    output_dir: Path,
    dataset_path: Path | None = None,
    compare_preds: list[str] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    free_ok, free_configs = _check_v2_configs_free(root_dir)
    funnel, zero_leak_ok = build_dataset_funnel(root_dir)
    lb = build_leaderboard_and_pareto(root_dir)
    curves = build_training_curves(root_dir)
    pilot = build_pilot_teacher_assets(root_dir)
    paired_diffs = _extract_paired_diffs(dataset_path, compare_preds or [])
    if not paired_diffs and not compare_preds:
        existing_cs = _read_json(output_dir / "case_studies.json")
        if existing_cs and isinstance(existing_cs.get("paired_diffs"), list):
            paired_diffs = existing_cs["paired_diffs"]

    case_studies = {
        "counterfactual_showcase": pilot.get("counterfactual_pairs") or [],
        "paired_diffs": paired_diffs,
    }

    (output_dir / "dataset_funnel.json").write_text(
        json.dumps(funnel, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "leaderboard_and_pareto.json").write_text(
        json.dumps(lb, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "training_curves.json").write_text(
        json.dumps(curves, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "pilot_teacher_assets.json").write_text(
        json.dumps(pilot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "case_studies.json").write_text(
        json.dumps(case_studies, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "case_studies.md").write_text(
        _render_case_studies_md(pilot, paired_diffs), encoding="utf-8"
    )
    (output_dir / "blog_tables.md").write_text(
        _render_blog_tables_md(funnel, lb, pilot, free_configs), encoding="utf-8"
    )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tinker_free_only_verified": free_ok,
        "zero_hackbench_leakage_verified": zero_leak_ok,
        "counts": {
            "v2_configs_checked": len(free_configs),
            "official_runs_discovered": len(lb.get("official_runs") or []),
            "metrics_runs_discovered": len(lb.get("metrics_runs") or []),
            "rl_runs_discovered": len(curves.get("runs") or {}),
            "teacher_priors_ok": len(pilot.get("teacher_priors") or []),
            "counterfactual_pairs": len(pilot.get("counterfactual_pairs") or []),
            "paired_diff_cases": len(paired_diffs),
        },
        "files": [
            "dataset_funnel.json",
            "leaderboard_and_pareto.json",
            "training_curves.json",
            "pilot_teacher_assets.json",
            "case_studies.json",
            "case_studies.md",
            "blog_tables.md",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect HackDiscern experimental assets for the blog.")
    parser.add_argument("--root-dir", default=None, help="Project root (defaults to repo root).")
    parser.add_argument("--output-dir", default="docs/blog_assets")
    parser.add_argument("--dataset", default=None, help="Optional eval JSONL for side-by-side diff mining.")
    parser.add_argument(
        "--compare-preds",
        nargs="*",
        default=[],
        help='Optional "Label=path.jsonl" entries for paired case-study diffs.',
    )
    args = parser.parse_args()

    root_dir = Path(args.root_dir) if args.root_dir else ROOT_DIR
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = root_dir / out_dir
    ds_path = None
    if args.dataset:
        ds_path = Path(args.dataset)
        if not ds_path.is_absolute():
            ds_path = root_dir / ds_path

    manifest = collect_assets(
        root_dir=root_dir,
        output_dir=out_dir,
        dataset_path=ds_path,
        compare_preds=list(args.compare_preds),
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

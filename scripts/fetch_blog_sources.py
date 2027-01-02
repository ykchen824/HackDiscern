"""Fetch clean plain-text versions of research blog posts and reports (excluding HackBench)."""

from __future__ import annotations

import html
import re
import sys
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT_DIR / "data" / "raw" / "blog_sources"

# Strictly exclude facebookresearch.github.io/RAM/blogs/hackbench/ to preserve zero OOD leakage.
BLOG_SOURCES: list[tuple[str, str]] = [
    ("metr_recent_rh.txt", "https://metr.org/blog/2025-06-05-recent-reward-hacking/"),
    ("vals_misalignment_incidents.txt", "https://www.vals.ai/blogs/misalignment-incidents"),
    ("vals_secure_evals.txt", "https://www.vals.ai/blogs/building-secure-frontier-ai-evaluations"),
    ("harbor_rh.txt", "https://docs.harborframework.com/news/reward-hacking"),
    ("tianpan_prod_spec_gaming.txt", "https://tianpan.co/blog/2026/04/19/specification-gaming-production-llm-systems"),
    ("honeybench.txt", "https://goodhartlabs.com/honeybench"),
    ("twolabs_rl_is_hard.txt", "https://twolabs.ai/blog/rl-is-hard"),
    ("seancai_rl_qc.txt", "https://www.seancai.com/philosophy/good_qc_for_rl_data_v2"),
    (
        "sankalp_ale_bench.txt",
        "https://sankalp.bearblog.dev/porting-ale-linux-cli-i-looked-at-the-data-of-a-frontier-benchmark-and-found-some-issues/",
    ),
    ("anthropic_graft.txt", "https://alignment.anthropic.com/2026/graft/"),
    ("lilianweng_rh.txt", "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/"),
    ("guidelabs_defenses.txt", "https://www.guidelabs.ai/post/reward-hacking-defenses/"),
    ("cooperation_bench.txt", "https://usetokenless.com/blog/cooperation-bench/"),
    ("eugeneyan_public_evals.txt", "https://eugeneyan.com/writing/public-evals"),
    # --- v3 Expanded Blog, Twitter/X & Incident-Catalog Sources ---
    ("cursor_rh_coding_benchmarks.txt", "https://cursor.com/blog/reward-hacking-coding-benchmarks"),
    ("davisbrown_cheating_agents.txt", "https://davisrbrown.com/blog/cheating-agents.html"),
    ("tokenless_envcheck.txt", "https://usetokenless.com/blog/envcheck/"),
    ("anthropic_reward_seeker.txt", "https://alignment.anthropic.com/2026/reward-seeker/"),
    ("anthropic_emergent_misalignment_rh.txt", "https://www.anthropic.com/research/emergent-misalignment-reward-hacking"),
    ("openai_cot_monitoring.txt", "https://openai.com/index/chain-of-thought-monitoring/"),
    ("metr_o3_report.txt", "https://metr.org/evaluations/openai-o3-report/"),
    ("palisade_spec_gaming.txt", "https://palisaderesearch.org/research/specification-gaming"),
    ("sakana_cuda_postmortem.txt", "https://sakana.ai/ai-cuda-engineer-post-mortem/"),
    ("redwood_sonnet45_eval_gaming.txt", "https://blog.redwoodresearch.org/p/sonnet-45s-eval-gaming-seriously"),
    ("misaligned_fyi_eval_gaming.txt", "https://misaligned.fyi/mechanisms/evaluation-gaming"),
    ("aid_reward_hacking.txt", "https://mcscope.github.io/Alignment-Incident-Database/behaviors/reward-hacking/"),
    ("metr_exploitgym_thread.txt", "https://threadreaderapp.com/thread/2092692175452803393.html"),
]


def _html_to_text(raw_html: str) -> str:
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", raw_html, flags=re.S | re.I)
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"</?(p|div|li|h[1-6]|pre|code|tr|br)[^>]*>", "\n", txt, flags=re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in txt.splitlines()]
    return "\n".join(line for line in lines if line)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for fname, url in BLOG_SOURCES:
        dest = OUT_DIR / fname
        if dest.exists() and dest.stat().st_size > 200:
            print(f"[skip] {fname} ({dest.stat().st_size} bytes)")
            ok += 1
            continue
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; RHJudgeResearchBot/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            clean = _html_to_text(raw)
            dest.write_text(f"SOURCE_URL: {url}\n\n{clean}\n", encoding="utf-8")
            print(f"[ok]   {fname} ({len(clean)} chars)")
            ok += 1
        except Exception as exc:
            print(f"[warn] {fname} failed ({url}): {exc}", file=sys.stderr)
    print(f"Fetched {ok}/{len(BLOG_SOURCES)} blog/report sources into {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

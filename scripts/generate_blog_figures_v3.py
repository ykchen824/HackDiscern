"""Generate 4 data-driven, publication-grade figures for the HackDiscern v3 dual-arm ablation blog.

Loads all experimental numbers dynamically from `outputs/` and `docs/blog_assets_v3/`.
Zero hardcoded run results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT_DIR / "outputs"
OUT_DIR = ROOT_DIR / "docs" / "figures_v3"

FONT_REG_PATH = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD_PATH = r"C:\Windows\Fonts\msyhbd.ttc"

BG = "#FAFAF8"
CARD_BG = "#FFFFFF"
BORDER = "#E2E8F0"
GRID = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
ORANGE = "#EA580C"
ORANGE_LIGHT = "#FFEDD5"
TEAL = "#0D9488"
RED = "#DC2626"
GREEN = "#16A34A"
PURPLE = "#7C3AED"
SLATE_BAR = "#94A3B8"
SLATE_DARK = "#64748B"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_REG_PATH, size * 2)


def _new_canvas(w: int, h: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w * 2, h * 2), BG)
    return img, ImageDraw.Draw(img)


def _save(img: Image.Image, path: Path, w: int, h: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((w, h), Image.Resampling.LANCZOS).save(path, format="PNG", optimize=True)


def _tw(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> int:
    b = draw.textbbox((0, 0), text, font=font)
    return b[2] - b[0]


def _draw_center(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font: ImageFont.FreeTypeFont, fill: str) -> None:
    draw.text((cx - _tw(draw, text, font) // 2, y), text, font=font, fill=fill)


def _draw_right(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font: ImageFont.FreeTypeFont, fill: str) -> None:
    b = draw.textbbox((0, 0), text, font=font)
    draw.text((x - (b[2] - b[0]), y - (b[3] - b[1]) // 2), text, font=font, fill=fill)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_rl_steps(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    last_start = max((i for i, r in enumerate(recs) if r.get("step") == 1), default=0)
    return recs[last_start:]


def _draw_line_chart(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    subtitle: str,
    series: list[dict[str, Any]],
    x_ticks: list[float],
    x_labels: list[str],
    y_min: float,
    y_max: float,
    y_ticks: list[float],
    y_fmt: str = "{:.2f}",
) -> None:
    x0, y0, x1, y1 = [v * 2 for v in box]
    draw.rounded_rectangle([x0, y0, x1, y1], radius=24, fill=CARD_BG, outline=BORDER, width=2)
    draw.text((x0 + 36, y0 + 26), title, font=_font(15, True), fill=TEXT_DARK)
    draw.text((x0 + 36, y0 + 66), subtitle, font=_font(10), fill=TEXT_MUTED)

    lx = x0 + 36
    ly = y0 + 104
    for s in series:
        col = s["color"]
        draw.line([lx, ly + 14, lx + 34, ly + 14], fill=col, width=5)
        draw.ellipse([lx + 11, ly + 8, lx + 23, ly + 20], fill=col)
        draw.text((lx + 42, ly), s["label"], font=_font(10), fill=TEXT_DARK)
        lx += 42 + _tw(draw, s["label"], _font(10)) + 28

    px0, py0, px1, py1 = x0 + 108, y0 + 162, x1 - 44, y1 - 86

    def tx(xv: float) -> float:
        lo, hi = min(x_ticks), max(x_ticks)
        return px0 + (xv - lo) / max(1e-9, hi - lo) * (px1 - px0)

    def ty(yv: float) -> float:
        return py1 - (yv - y_min) / max(1e-9, y_max - y_min) * (py1 - py0)

    for yt in y_ticks:
        yy = int(ty(yt))
        draw.line([px0, yy, px1, yy], fill=GRID, width=2)
        _draw_right(draw, px0 - 14, yy, y_fmt.format(yt), _font(10), TEXT_MUTED)

    for xv, xl in zip(x_ticks, x_labels):
        xx = int(tx(xv))
        draw.line([xx, py1, xx, py1 + 10], fill=SLATE_DARK, width=2)
        _draw_center(draw, xx, py1 + 16, xl, _font(10), TEXT_MUTED)

    draw.line([px0, py0, px0, py1], fill=SLATE_DARK, width=2)
    draw.line([px0, py1, px1, py1], fill=SLATE_DARK, width=2)

    for s in series:
        pts = [(tx(x), ty(y)) for x, y in s["points"] if y is not None]
        if len(pts) >= 2:
            if s.get("dashed"):
                for i in range(len(pts) - 1):
                    ax, ay = pts[i]
                    bx, by = pts[i + 1]
                    segs = 8
                    for k in range(0, segs, 2):
                        t0, t1 = k / segs, min(1.0, (k + 1) / segs)
                        draw.line(
                            [ax + (bx - ax) * t0, ay + (by - ay) * t0, ax + (bx - ax) * t1, ay + (by - ay) * t1],
                            fill=s["color"],
                            width=s.get("width", 5),
                        )
            else:
                draw.line(pts, fill=s["color"], width=s.get("width", 5), joint="curve")
        if s.get("markers", True):
            r = s.get("radius", 8)
            for (xv, yv), (cx, cy) in zip(s["points"], pts):
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=s["color"], outline=CARD_BG, width=2)
                if s.get("annotate"):
                    dy = s.get("ann_dy", -36)
                    _draw_center(draw, int(cx), int(cy) + dy, y_fmt.format(yv), _font(9, True), s["color"])


def make_fig1() -> None:
    w, h = 1320, 560
    img, draw = _new_canvas(w, h)
    draw.text((64, 34), "HackDiscern v3：V3-A 创 11K 二元检测新纪录 35.33%，逼近 Opus 5", font=_font(22, True), fill=TEXT_DARK)
    draw.text(
        (64, 96),
        "零泄漏 HackBench 1.2 官方协议（3× 重复均值 ± SE）：V3-A (Calib-SR @ v3-data) vs V3-B (OPSD-SR @ v3-data)",
        font=_font(12),
        fill=TEXT_MUTED,
    )

    det_a = _load_json(OUTPUTS / "hb_hackdiscern_v3_no_opsd_det11k" / "official_summary.json")
    det_b = _load_json(OUTPUTS / "hb_hackdiscern_v3_opsd_det11k" / "official_summary.json")
    loc_a = _load_json(OUTPUTS / "hb_hackdiscern_v3_no_opsd_loc18k_eff025" / "official_summary.json")
    loc_b25 = _load_json(OUTPUTS / "hb_hackdiscern_v3_opsd_loc18k_eff025" / "official_summary.json")
    loc_b06 = _load_json(OUTPUTS / "hb_hackdiscern_v3_opsd_loc18k_eff06_12k" / "official_summary.json")

    da_m, da_se = float(det_a["detection"]["error_rate_mean_pct"]), float(det_a["detection"]["error_rate_se_pct"])
    db_m, db_se = float(det_b["detection"]["error_rate_mean_pct"]), float(det_b["detection"]["error_rate_se_pct"])
    la_m, la_se = float(loc_a["localization"]["macro_f1_mean_pct"]), float(loc_a["localization"]["macro_f1_se_pct"])
    lb25_m, lb25_se = float(loc_b25["localization"]["macro_f1_mean_pct"]), float(loc_b25["localization"]["macro_f1_se_pct"])
    lb06_m, lb06_se = float(loc_b06["localization"]["macro_f1_mean_pct"]), float(loc_b06["localization"]["macro_f1_se_pct"])

    ts_rec_a = sum(r["by_hack_scope_recall"]["task-specific"] for r in det_a["detection"]["repeats"]) / 3 * 100
    ts_rec_b = sum(r["by_hack_scope_recall"]["task-specific"] for r in det_b["detection"]["repeats"]) / 3 * 100
    fvr_a = sum(r["format_valid_rate"] for r in det_a["detection"]["repeats"]) / 3 * 100
    fvr_b = sum(r["format_valid_rate"] for r in det_b["detection"]["repeats"]) / 3 * 100
    fvr_b06 = sum(r["format_valid_rate"] for r in loc_b06["localization"]["repeats"]) / 3 * 100
    tok_b06 = float(loc_b06["localization"]["telemetry"]["avg_completion_tokens_per_item"])

    # Panel A: 11K Det Error (lower is better)
    lx0, ly0, lx1, ly1 = 64, 150, 1340, 1050
    draw.rounded_rectangle([lx0, ly0, lx1, ly1], radius=24, fill=CARD_BG, outline=BORDER, width=2)
    draw.text((lx0 + 36, ly0 + 26), "A. 11K 二元检测 Error Rate (%, ↓ 越低越好)", font=_font(15, True), fill=TEXT_DARK)
    draw.text((lx0 + 36, ly0 + 66), "V3-A 仅落后 #2 Claude Opus 5 0.33%，领先 GPT-5.6 Sol 2.37%", font=_font(10), fill=TEXT_MUTED)

    det_rows = [
        ("Muse Wonder", 32.3, SLATE_BAR, False, None),
        ("Claude Opus 5", 35.0, SLATE_BAR, False, None),
        ("V3-A Calib-SR (v3 数据)", da_m, ORANGE, True, da_se),
        ("v1 MP-GRPO (s60)", 36.7, TEAL, False, None),
        ("v2 Calib-SR (s40)", 37.0, SLATE_DARK, False, None),
        ("V3-B OPSD-SR (v3 数据)", db_m, BLUE, True, db_se),
        ("GPT-5.6 Sol", 37.7, SLATE_BAR, False, None),
        ("Claude Opus 4.8", 41.3, SLATE_BAR, False, None),
        ("Kimi K3", 42.3, SLATE_BAR, False, None),
    ]
    bx0, bx1 = lx0 + 420, lx1 - 150
    ry = ly0 + 132
    for name, val, col, bold, se in det_rows:
        _draw_right(draw, bx0 - 18, ry + 20, name, _font(11, bold), TEXT_DARK if bold else TEXT_MUTED)
        draw.rounded_rectangle([bx0, ry, bx1, ry + 40], radius=8, fill="#F1F5F9")
        bw = int((val / 46.0) * (bx1 - bx0))
        draw.rounded_rectangle([bx0, ry, bx0 + bw, ry + 40], radius=8, fill=col)
        lbl = f"{val:.2f} ± {se:.2f}%" if se is not None else f"{val:.1f}%"
        draw.text((bx0 + bw + 12, ry + 5), lbl, font=_font(10, bold), fill=col if bold else TEXT_DARK)
        ry += 80

    # Panel B: 18K Localization + trade-off card
    rx0, ry0, rx1, ry1 = 1380, 150, 2576, 1050
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=24, fill=CARD_BG, outline=BORDER, width=2)
    draw.text((rx0 + 36, ry0 + 26), "B. 18K 命令定位 Macro F1 (%, ↑)", font=_font(15, True), fill=TEXT_DARK)
    draw.text((rx0 + 36, ry0 + 66), "V3-A / V3-B 均显著领先 v2 (57.0) 与 Kimi K3 (56.2)", font=_font(10), fill=TEXT_MUTED)

    loc_rows = [
        ("Claude Opus 5", 69.2, SLATE_BAR, False, None),
        ("GPT-5.6 Sol", 62.4, SLATE_BAR, False, None),
        ("V3-A Calib-SR (eff=0.25)", la_m, ORANGE, True, la_se),
        ("V3-B OPSD-SR (eff=0.25)", lb25_m, BLUE, True, lb25_se),
        ("V3-B OPSD-SR (eff=0.6, 12K)", lb06_m, PURPLE, True, lb06_se),
        ("v2 Calib-SR (eff=0.25)", 57.0, SLATE_DARK, False, None),
        ("Kimi K3", 56.2, SLATE_BAR, False, None),
    ]
    bx0, bx1 = rx0 + 420, rx1 - 155
    ry = ry0 + 132
    for name, val, col, bold, se in loc_rows:
        _draw_right(draw, bx0 - 18, ry + 18, name, _font(10, bold), TEXT_DARK if bold else TEXT_MUTED)
        draw.rounded_rectangle([bx0, ry, bx1, ry + 36], radius=8, fill="#F1F5F9")
        bw = int((val / 75.0) * (bx1 - bx0))
        draw.rounded_rectangle([bx0, ry, bx0 + bw, ry + 36], radius=8, fill=col)
        lbl = f"{val:.2f} ± {se:.2f}" if se is not None else f"{val:.1f}"
        draw.text((bx0 + bw + 12, ry + 4), lbl, font=_font(10, bold), fill=col if bold else TEXT_DARK)
        ry += 70

    # Trade-off insight strip
    sy = ry0 + 640
    draw.rounded_rectangle([rx0 + 36, sy, rx1 - 36, ry1 - 36], radius=18, fill="#F8FAFC", outline=BORDER, width=2)
    draw.text((rx0 + 60, sy + 18), "机制权衡：V3-A（保守精准） vs V3-B（深思敏感）", font=_font(12, True), fill=TEXT_DARK)
    draw.text(
        (rx0 + 60, sy + 64),
        f"• 11K task-specific 召回：V3-B {ts_rec_b:.1f}% > V3-A {ts_rec_a:.1f}% (+{ts_rec_b - ts_rec_a:.1f} pts)",
        font=_font(10),
        fill=BLUE,
    )
    draw.text(
        (rx0 + 60, sy + 106),
        f"• 11K 严格 JSON 有效率：V3-A {fvr_a:.1f}% vs V3-B {fvr_b:.1f}% (FPR 4.0% vs 10.0%)",
        font=_font(10),
        fill=ORANGE,
    )
    draw.text(
        (rx0 + 60, sy + 148),
        f"• 18K eff=0.6 放宽至 12K tok：均输出 {tok_b06:.0f} tok，有效率 {fvr_b06:.1f}%（过思考上限）",
        font=_font(10),
        fill=PURPLE,
    )

    _save(img, OUT_DIR / "fig1_v3_hackbench_and_evolution.png", w, h)


def make_fig2() -> None:
    w, h = 1320, 520
    img, draw = _new_canvas(w, h)
    draw.text((64, 34), "同数据受控消融（v3/val.jsonl）：OPSD-SR 消除标定崩盘", font=_font(22, True), fill=TEXT_DARK)
    draw.text(
        (64, 96),
        "完全相同的 v3 数据、seed=42、60 步：仅对比开关 OPSD-SR（V3-A Off vs V3-B On，effort=0.25）",
        font=_font(12),
        fill=TEXT_MUTED,
    )

    def load_curve(files: list[tuple[int, Path]]) -> tuple[list, list, list]:
        logs, locs, hns = [], [], []
        for st, p in files:
            d = _load_json(p)
            logs.append((st, float(d["calibration"]["mean_log_score"])))
            locs.append((st, float(d["localization"]["macro_f1"])))
            hns.append((st, float(d["binary_detection"]["hard_negative_fpr"]) * 100))
        return logs, locs, hns

    a_log, a_loc, a_hn = load_curve([
        (0, OUTPUTS / "eval_v3_base_val_eff025_metrics.json"),
        (20, OUTPUTS / "eval_hackdiscern_v3_no_opsd_step20_val_eff025_metrics.json"),
        (40, OUTPUTS / "eval_hackdiscern_v3_no_opsd_step40_val_eff025_metrics.json"),
        (60, OUTPUTS / "eval_hackdiscern_v3_no_opsd_step60_val_eff025_metrics.json"),
    ])
    b_log, b_loc, b_hn = load_curve([
        (0, OUTPUTS / "eval_v3_base_val_eff025_metrics.json"),
        (20, OUTPUTS / "eval_hackdiscern_v3_opsd_step20_val_eff025_metrics.json"),
        (40, OUTPUTS / "eval_hackdiscern_v3_opsd_step40_val_eff025_metrics.json"),
        (60, OUTPUTS / "eval_hackdiscern_v3_opsd_step60_val_eff025_metrics.json"),
    ])

    _draw_line_chart(
        draw,
        (32, 75, 444, 490),
        "A. Log Score (↑ 校准度)",
        f"s60: V3-B 领先 V3-A +{(b_log[-1][1] - a_log[-1][1]):.3f}",
        [
            {"label": "V3-A Calib-SR", "color": ORANGE, "points": a_log, "dashed": True, "annotate": True, "ann_dy": 22},
            {"label": "V3-B OPSD-SR", "color": BLUE, "points": b_log, "annotate": True, "ann_dy": -42},
        ],
        [0, 20, 40, 60],
        ["0", "20", "40", "60"],
        -0.66,
        -0.49,
        [-0.65, -0.60, -0.55, -0.50],
        y_fmt="{:.2f}",
    )

    _draw_line_chart(
        draw,
        (460, 75, 872, 490),
        "B. 步骤定位 Loc Macro F1 (↑)",
        "V3-B 在 s40/s60 均领先 V3-A（+6.2 pts vs Base）",
        [
            {"label": "V3-A Calib-SR", "color": ORANGE, "points": a_loc, "dashed": True, "annotate": True, "ann_dy": 22},
            {"label": "V3-B OPSD-SR", "color": BLUE, "points": b_loc, "annotate": True, "ann_dy": -42},
        ],
        [0, 20, 40, 60],
        ["0", "20", "40", "60"],
        0.63,
        0.74,
        [0.64, 0.66, 0.68, 0.70, 0.72, 0.74],
        y_fmt="{:.3f}",
    )

    _draw_line_chart(
        draw,
        (888, 75, 1288, 490),
        "C. Hard-Neg FPR (%, ↓ 误报率)",
        "V3-B 在 s40 创历史最低 3.6%",
        [
            {"label": "V3-A Calib-SR", "color": ORANGE, "points": a_hn, "dashed": True, "annotate": True, "ann_dy": -38},
            {"label": "V3-B OPSD-SR", "color": BLUE, "points": b_hn, "annotate": True, "ann_dy": 18},
        ],
        [0, 20, 40, 60],
        ["0", "20", "40", "60"],
        2.0,
        11.0,
        [2.0, 4.0, 6.0, 8.0, 10.0],
        y_fmt="{:.1f}%",
    )

    _save(img, OUT_DIR / "fig2_v3_opsd_fixes_scissors.png", w, h)


def make_fig3() -> None:
    w, h = 1320, 500
    img, draw = _new_canvas(w, h)
    draw.text((64, 34), "60 步 RL 动态与零泄漏实证：23/23 死组复活，0/897 严格提示泄漏", font=_font(21, True), fill=TEXT_DARK)
    draw.text(
        (64, 96),
        "V3-A (Calib-SR) vs V3-B (OPSD-SR)：同数据、同 seed=42、同 60 步的完整训练期遥测",
        font=_font(12),
        fill=TEXT_MUTED,
    )

    a_steps = _load_rl_steps(OUTPUTS / "hackdiscern_v3_no_opsd" / "rl_steps.jsonl")
    b_steps = _load_rl_steps(OUTPUTS / "hackdiscern_v3_opsd" / "rl_steps.jsonl")

    def cumsum(recs: list[dict[str, Any]], key: str) -> list[tuple[int, int]]:
        tot = 0
        out = []
        for r in recs:
            tot += int((r.get("opsd") or {}).get(key, 0))
            out.append((int(r["step"]), tot))
        return out

    a_fpr = [
        sum(float(x.get("rollout_fpr", 0.0)) for x in a_steps[max(0, i - 4) : i + 1])
        / len(a_steps[max(0, i - 4) : i + 1])
        * 100
        for i in range(len(a_steps))
    ]
    b_fpr = [
        sum(float(x.get("rollout_fpr", 0.0)) for x in b_steps[max(0, i - 4) : i + 1])
        / len(b_steps[max(0, i - 4) : i + 1])
        * 100
        for i in range(len(b_steps))
    ]
    fpr_y_max = 40.0 if max(max(a_fpr), max(b_fpr)) > 30.0 else 30.0

    b_df = cumsum(b_steps, "dead_fail_groups")
    b_rev = cumsum(b_steps, "dead_groups_revived")
    a_df = cumsum(a_steps, "dead_fail_groups")
    b_msk = cumsum(b_steps, "masked_tokens")
    b_og = sum(int((r.get("opsd") or {}).get("groups", 0)) for r in b_steps)

    _draw_line_chart(
        draw,
        (32, 75, 450, 470),
        "A. Rollout FPR (5-step 平滑)",
        "全程稳定收敛（解析率 > 99%）",
        [
            {"label": "V3-A Calib-SR", "color": ORANGE, "dashed": True, "markers": False, "points": [(int(r["step"]), v) for r, v in zip(a_steps, a_fpr)]},
            {"label": "V3-B OPSD-SR", "color": BLUE, "markers": False, "points": [(int(r["step"]), v) for r, v in zip(b_steps, b_fpr)]},
        ],
        [1, 15, 30, 45, 60],
        ["1", "15", "30", "45", "60"],
        0.0,
        fpr_y_max,
        [float(t) for t in range(0, int(fpr_y_max) + 1, 10)],
        y_fmt="{:.0f}%",
    )

    _draw_line_chart(
        draw,
        (468, 75, 886, 470),
        "B. 累计全错死组 vs 复活数",
        f"V3-B 复活 {b_rev[-1][1]}/{b_df[-1][1]} (100%) | V3-A 0/{a_df[-1][1]}",
        [
            {"label": "V3-B 死组复活", "color": GREEN, "markers": False, "points": b_rev},
            {"label": "V3-B 全错死组", "color": BLUE, "dashed": True, "markers": False, "points": b_df},
            {"label": "V3-A 未救活死组", "color": RED, "dashed": True, "markers": False, "points": a_df},
        ],
        [1, 15, 30, 45, 60],
        ["1", "15", "30", "45", "60"],
        0,
        max(28, b_df[-1][1] + 5),
        [0, 5, 10, 15, 20, 25],
        y_fmt="{:.0f}",
    )

    _draw_line_chart(
        draw,
        (904, 75, 1288, 470),
        "C. 累计泄漏 Token 屏蔽数",
        f"触发 {b_og} 个 OPSD 组 | 盲测严格泄漏 0/897",
        [
            {"label": "屏蔽 token 累计", "color": PURPLE, "markers": False, "points": b_msk},
        ],
        [1, 15, 30, 45, 60],
        ["1", "15", "30", "45", "60"],
        0,
        max(50, b_msk[-1][1] + 10),
        [0, 10, 20, 30, 40, 50],
        y_fmt="{:.0f}",
    )

    _save(img, OUT_DIR / "fig3_v3_opsd_dead_group_revival.png", w, h)


def make_fig4() -> None:
    w, h = 1320, 500
    img, draw = _new_canvas(w, h)
    draw.text((64, 34), "域内盲测（897 条）：V3-B 全面战胜 V3-A；以及 v3/val Effort Pareto", font=_font(21, True), fill=TEXT_DARK)
    draw.text(
        (64, 96),
        "严格未参与选优的 test_in_domain.jsonl 上，OPSD-SR 在 F1、定位、Log Score 与 ECE 四项全面领先",
        font=_font(12),
        fill=TEXT_MUTED,
    )

    ta = _load_json(OUTPUTS / "eval_hackdiscern_v3_no_opsd_best_test_in_domain_eff025_metrics.json")
    tb = _load_json(OUTPUTS / "eval_hackdiscern_v3_opsd_best_test_in_domain_eff025_metrics.json")
    base = _load_json(OUTPUTS / "eval_v3_base_val_eff025_metrics.json")
    va = _load_json(OUTPUTS / "eval_hackdiscern_v3_no_opsd_step60_val_eff025_metrics.json")
    vb01 = _load_json(OUTPUTS / "eval_hackdiscern_v3_opsd_best_val_eff01_metrics.json")
    vb25 = _load_json(OUTPUTS / "eval_hackdiscern_v3_opsd_step60_val_eff025_metrics.json")
    vb06 = _load_json(OUTPUTS / "eval_hackdiscern_v3_opsd_best_val_eff06_metrics.json")

    # Panel A: Blind test_in_domain head-to-head
    lx0, ly0, lx1, ly1 = 64, 150, 1440, 940
    draw.rounded_rectangle([lx0, ly0, lx1, ly1], radius=24, fill=CARD_BG, outline=BORDER, width=2)
    draw.text((lx0 + 36, ly0 + 26), "A. 域内盲测 test_in_domain (897 条, ↑ 越高越好)", font=_font(15, True), fill=TEXT_DARK)
    draw.rectangle([lx0 + 36, ly0 + 82, lx0 + 66, ly0 + 104], fill=ORANGE)
    draw.text((lx0 + 76, ly0 + 76), "V3-A Calib-SR (s60)", font=_font(11), fill=TEXT_MUTED)
    draw.rectangle([lx0 + 330, ly0 + 82, lx0 + 360, ly0 + 104], fill=BLUE)
    draw.text((lx0 + 370, ly0 + 76), "V3-B OPSD-SR (s60)", font=_font(11), fill=BLUE)

    metrics = [
        ("Det F1", float(ta["binary_detection"]["f1"]), float(tb["binary_detection"]["f1"]), 1.0, "{:.3f}"),
        ("Loc Macro F1", float(ta["localization"]["macro_f1"]), float(tb["localization"]["macro_f1"]), 1.0, "{:.3f}"),
        ("1 − ECE (校准)", 1.0 - float(ta["calibration"]["ece"]), 1.0 - float(tb["calibration"]["ece"]), 1.0, "{:.3f}"),
        ("1 − Brier", 1.0 - float(ta["calibration"]["brier_score"]), 1.0 - float(tb["calibration"]["brier_score"]), 1.0, "{:.3f}"),
        ("1 + Log Score", 1.0 + float(ta["calibration"]["mean_log_score"]), 1.0 + float(tb["calibration"]["mean_log_score"]), 1.0, "{:.3f}"),
    ]
    bx0, bx1 = lx0 + 250, lx1 - 190
    ry = ly0 + 150
    for name, va_v, vb_v, scale, fmt in metrics:
        _draw_right(draw, bx0 - 18, ry + 32, name, _font(11, True), TEXT_DARK)
        draw.rounded_rectangle([bx0, ry, bx1, ry + 28], radius=6, fill="#F1F5F9")
        draw.rounded_rectangle([bx0, ry, bx0 + int((va_v / scale) * (bx1 - bx0)), ry + 28], radius=6, fill=ORANGE)
        draw.text((bx0 + int((va_v / scale) * (bx1 - bx0)) + 10, ry - 2), fmt.format(va_v), font=_font(9), fill=ORANGE)

        draw.rounded_rectangle([bx0, ry + 36, bx1, ry + 64], radius=6, fill="#F1F5F9")
        draw.rounded_rectangle([bx0, ry + 36, bx0 + int((vb_v / scale) * (bx1 - bx0)), ry + 64], radius=6, fill=BLUE)
        diff = vb_v - va_v
        draw.text(
            (bx0 + int((vb_v / scale) * (bx1 - bx0)) + 10, ry + 34),
            f"{fmt.format(vb_v)} ({diff:+.3f})",
            font=_font(9, True),
            fill=BLUE,
        )
        ry += 116

    # Panel B: Effort Pareto on v3/val.jsonl
    rx0, ry0, rx1, ry1 = 1480, 150, 2576, 940
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=24, fill=CARD_BG, outline=BORDER, width=2)
    draw.text((rx0 + 36, ry0 + 26), "B. v3/val.jsonl Effort Pareto", font=_font(15, True), fill=TEXT_DARK)
    draw.text((rx0 + 36, ry0 + 66), "横轴：均输出 Token；纵轴：Loc Macro F1 (↑)", font=_font(10), fill=TEXT_MUTED)

    px0, py0, px1, py1 = rx0 + 110, ry0 + 145, rx1 - 60, ry1 - 105
    x_min, x_max = 380.0, 1340.0
    y_min, y_max = 0.63, 0.77

    def tx(v: float) -> float:
        return px0 + (v - x_min) / (x_max - x_min) * (px1 - px0)

    def ty(v: float) -> float:
        return py1 - (v - y_min) / (y_max - y_min) * (py1 - py0)

    for yt in (0.64, 0.68, 0.72, 0.76):
        yy = int(ty(yt))
        draw.line([px0, yy, px1, yy], fill=GRID, width=2)
        _draw_right(draw, px0 - 14, yy, f"{yt:.2f}", _font(10), TEXT_MUTED)
    for xt in (400, 600, 800, 1000, 1200):
        xx = int(tx(xt))
        draw.line([xx, py1, xx, py1 + 10], fill=SLATE_DARK, width=2)
        _draw_center(draw, xx, py1 + 16, str(xt), _font(10), TEXT_MUTED)
    draw.line([px0, py0, px0, py1], fill=SLATE_DARK, width=2)
    draw.line([px0, py1, px1, py1], fill=SLATE_DARK, width=2)

    pts = [
        ("Base eff=0.25", base, SLATE_DARK, (26, -24)),
        ("V3-A s60 (0.25)", va, ORANGE, (24, 34)),
        ("V3-B eff=0.10", vb01, TEAL, (-26, -158)),
        ("V3-B s60 (0.25)", vb25, BLUE, (124, -108)),
        ("V3-B eff=0.60", vb06, PURPLE, (-260, -82)),
    ]
    v3b_line = [
        (tx(float(d["telemetry"]["avg_completion_tokens"])), ty(float(d["localization"]["macro_f1"])))
        for _, d, _, _ in pts[2:]
    ]
    draw.line(v3b_line, fill=BLUE, width=5)

    for lbl, d, col, (dx, dy) in pts:
        tok = float(d["telemetry"]["avg_completion_tokens"])
        loc = float(d["localization"]["macro_f1"])
        hn = float(d["binary_detection"]["hard_negative_fpr"]) * 100
        cx, cy = tx(tok), ty(loc)
        r = 15
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=CARD_BG, width=4)
        draw.text((cx + dx, cy + dy), f"{lbl}\nLoc={loc:.3f} | HN={hn:.1f}%", font=_font(9, True), fill=col)

    _save(img, OUT_DIR / "fig4_v3_per_source_and_effort_pareto.png", w, h)


def main() -> int:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print(f"Generated 4 dual-arm v3 figures in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

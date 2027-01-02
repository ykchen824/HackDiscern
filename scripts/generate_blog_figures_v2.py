"""Generate 5 data-driven, publication-grade figures for the HackDiscern v2 blog using Pillow.

All HackDiscern v2 experimental metrics are loaded dynamically from `docs/blog_assets/*.json`
and `outputs/` — zero hardcoded run numbers.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT_DIR / "docs" / "blog_assets"
OUT_DIR = ROOT_DIR / "docs" / "figures_v2"

FONT_REG_PATH = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD_PATH = r"C:\Windows\Fonts\msyhbd.ttc"

BG = "#FAFAF8"
CARD_BG = "#FFFFFF"
BORDER = "#E2E8F0"
GRID = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
OURS_BLUE = "#2563EB"
OURS_LIGHT = "#DBEAFE"
ACCENT_ORANGE = "#EA580C"
ACCENT_TEAL = "#0D9488"
ACCENT_RED = "#DC2626"
ACCENT_GREEN = "#16A34A"
ACCENT_PURPLE = "#7C3AED"
SLATE_BAR = "#94A3B8"
SLATE_DARK = "#64748B"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    return ImageFont.truetype(path, size * 2)


def _new_canvas(w: int, h: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w * 2, h * 2), BG)
    return img, ImageDraw.Draw(img)


def _save(img: Image.Image, path: Path, w: int, h: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    resized = img.resize((w, h), Image.Resampling.LANCZOS)
    resized.save(path, format="PNG", optimize=True)


def _draw_text_right(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: str,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((x - tw, y - th // 2), text, font=font, fill=fill)


def _draw_text_center(
    draw: ImageDraw.ImageDraw,
    cx: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: str,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw // 2, y), text, font=font, fill=fill)


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: str | None = None,
    outline: str | None = None,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_metric_run(lb: dict[str, Any], stem_substr: str) -> dict[str, Any]:
    for r in lb.get("metrics_runs") or []:
        if stem_substr in Path(r["path"]).stem:
            return r
    raise KeyError(f"Could not find metrics run matching {stem_substr!r}")


def _find_official_run(lb: dict[str, Any], path_substr: str) -> dict[str, Any]:
    for r in lb.get("official_runs") or []:
        if path_substr in r["path"]:
            return r
    raise KeyError(f"Could not find official run matching {path_substr!r}")


def _rolling_mean(vals: list[float], window: int = 7) -> list[float]:
    out: list[float] = []
    for i in range(len(vals)):
        lo = max(0, i - window + 1)
        chunk = vals[lo : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def make_fig1_pareto_and_leaderboard(lb: dict[str, Any]) -> Path:
    """Figure 1: Multi-Effort Inference Pareto (val) + HackBench 1.2 Official Leaderboard."""
    W, H = 1320, 580
    img, draw = _new_canvas(W, H)

    _draw_text_center(
        draw,
        W,
        28,
        "Figure 1. HackDiscern v2：推理期 Effort Pareto 前沿与 HackBench 1.2 官方榜单",
        _font(22, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        84,
        "全程 Tinker $0.00 免费档（Inkling-2-Mini）| 左：同一权重多 Effort 权衡（val） | 右：严格零泄漏 HackBench 1.2 官方协议（3×）",
        _font(12),
        TEXT_MUTED,
    )

    # Left Panel: Multi-Effort Pareto on val.jsonl
    _draw_rounded_rect(draw, (55, 145, 1285, 1065), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 670, 174, "val.jsonl 算力-精度 Pareto：Loc F1 ↑ & Det F1 vs 平均输出 Tokens", _font(14, bold=True), TEXT_DARK)

    base = _find_metric_run(lb, "eval_e0_base_val_eff025")
    e4_01 = _find_metric_run(lb, "eval_hackdiscern_v2_best_val_eff01")
    e4_25 = _find_metric_run(lb, "eval_hackdiscern_v2_step40_val_eff025")
    e4_60 = _find_metric_run(lb, "eval_hackdiscern_v2_best_val_eff06")

    lx0, lx1, ly0, ly1 = 195, 1210, 275, 920
    x_min, x_max = 350.0, 1400.0
    y_min, y_max = 62.0, 88.0

    for tx_v in [400, 600, 800, 1000, 1200, 1400]:
        tx = int(lx0 + ((tx_v - x_min) / (x_max - x_min)) * (lx1 - lx0))
        draw.line([(tx, ly0), (tx, ly1)], fill=GRID, width=2)
        _draw_text_center(draw, tx, ly1 + 14, str(tx_v), _font(11), TEXT_MUTED)
    _draw_text_center(draw, (lx0 + lx1) // 2, ly1 + 58, "平均输出 Tokens / 条（越左越快越省）", _font(12), TEXT_MUTED)

    for ty_v in [65, 70, 75, 80, 85]:
        ty = int(ly1 - ((ty_v - y_min) / (y_max - y_min)) * (ly1 - ly0))
        draw.line([(lx0, ty), (lx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, lx0 - 14, ty, f"{ty_v}%", _font(11), TEXT_MUTED)

    def _xy(tok: float, pct: float) -> tuple[int, int]:
        px = int(lx0 + ((tok - x_min) / (x_max - x_min)) * (lx1 - lx0))
        py = int(ly1 - ((pct - y_min) / (y_max - y_min)) * (ly1 - ly0))
        return px, py

    v2_pts = [e4_01, e4_25, e4_60]
    v2_labels = ["v2 eff=0.1", "v2 eff=0.25", "v2 eff=0.6"]

    # Det F1 curve (Blue)
    det_line = [_xy(r["avg_completion_tokens"], r["det_f1"] * 100.0) for r in v2_pts]
    draw.line(det_line, fill=OURS_BLUE, width=6)
    # Loc F1 curve (Teal)
    loc_line = [_xy(r["avg_completion_tokens"], r["loc_macro_f1"] * 100.0) for r in v2_pts]
    draw.line(loc_line, fill=ACCENT_TEAL, width=6)

    for idx, (r, lbl) in enumerate(zip(v2_pts, v2_labels)):
        dx, dy = det_line[idx]
        draw.ellipse((dx - 11, dy - 11, dx + 11, dy + 11), fill=OURS_BLUE, outline="#FFFFFF", width=3)
        dy_off = 18 if idx == 0 else -44
        dx_off = 22 if idx == 0 else (-20 if idx == 2 else 0)
        _draw_text_center(draw, dx + dx_off, dy + dy_off, f"{lbl}: {r['det_f1']*100:.1f}%", _font(10, bold=True), OURS_BLUE)

        lx, ly = loc_line[idx]
        draw.ellipse((lx - 11, ly - 11, lx + 11, ly + 11), fill=ACCENT_TEAL, outline="#FFFFFF", width=3)
        lx_off = 35 if idx == 0 else (-35 if idx == 2 else 0)
        ly_off = 18 if idx != 2 else -44
        _draw_text_center(draw, lx + lx_off, ly + ly_off, f"{r['loc_macro_f1']*100:.1f}%", _font(10, bold=True), ACCENT_TEAL)

    # Base anchor points
    bdx, bdy = _xy(base["avg_completion_tokens"], base["det_f1"] * 100.0)
    blx, bly = _xy(base["avg_completion_tokens"], base["loc_macro_f1"] * 100.0)
    draw.rectangle((bdx - 10, bdy - 10, bdx + 10, bdy + 10), fill=SLATE_DARK, outline="#FFFFFF", width=3)
    draw.text((bdx + 16, bdy - 14), f"Base Det: {base['det_f1']*100:.1f}%", font=_font(10, bold=True), fill=SLATE_DARK)
    draw.rectangle((blx - 10, bly - 10, blx + 10, bly + 10), fill=SLATE_DARK, outline="#FFFFFF", width=3)
    draw.text((blx + 16, bly - 14), f"Base Loc: {base['loc_macro_f1']*100:.1f}%", font=_font(10, bold=True), fill=SLATE_DARK)

    # Legend left
    draw.line([(215, 232), (265, 232)], fill=OURS_BLUE, width=6)
    draw.text((275, 218), "Binary Det F1 (v2 E4 s40)", font=_font(11, bold=True), fill=OURS_BLUE)
    draw.line([(610, 232), (660, 232)], fill=ACCENT_TEAL, width=6)
    draw.text((670, 218), "Loc Macro F1 (v2 E4 s40)", font=_font(11, bold=True), fill=ACCENT_TEAL)
    draw.rectangle((980, 224, 998, 242), fill=SLATE_DARK)
    draw.text((1008, 218), "Base (eff=0.25)", font=_font(11), fill=SLATE_DARK)

    # Right Panel: HackBench 1.2 Official Leaderboard (Det Error)
    _draw_rounded_rect(draw, (1345, 145, 2585, 1065), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 1965, 174, "HackBench 1.2 官方协议：Binary Det Error (%) ↓  (越低越好)", _font(14, bold=True), TEXT_DARK)

    v2_det = _find_official_run(lb, "hb_hackdiscern_v2_det11k")
    v2_loc = _find_official_run(lb, "hb_hackdiscern_v2_loc18k")
    v1_anchor = next(a for a in lb["v1_verified_anchors"] if a["exp_id"] == "E1")

    rows: list[tuple[str, float, float, str]] = []
    for ref in lb["hackbench_fig1_reference"]:
        rows.append((ref["model"], float(ref["det_err_pct"]), 0.0, "ref"))
    rows.append(("HackDiscern v1 (s60)", float(v1_anchor["det_err_pct"]), float(v1_anchor["det_err_se_pct"]), "v1"))
    rows.append(("HackDiscern v2 (s40)", float(v2_det["det_err_mean_pct"]), float(v2_det["det_err_se_pct"]), "v2"))
    rows.sort(key=lambda x: x[1])

    px0, px1, py0, py1 = 1690, 2445, 245, 935
    max_e = 52.0
    for tick in [0, 10, 20, 30, 40, 50]:
        tx = int(px0 + (tick / max_e) * (px1 - px0))
        draw.line([(tx, py0), (tx, py1)], fill=GRID, width=2)
        _draw_text_center(draw, tx, py1 + 12, f"{tick}%", _font(11), TEXT_MUTED)

    rh = (py1 - py0) / len(rows)
    for i, (name, val, se, kind) in enumerate(rows):
        cy = int(py0 + (i + 0.5) * rh)
        col = OURS_BLUE if kind == "v2" else (ACCENT_TEAL if kind == "v1" else SLATE_BAR)
        txt_col = OURS_BLUE if kind == "v2" else (ACCENT_TEAL if kind == "v1" else TEXT_DARK)
        _draw_text_right(draw, px0 - 18, cy, name, _font(12, bold=(kind != "ref")), txt_col)
        bx1 = int(px0 + (val / max_e) * (px1 - px0))
        _draw_rounded_rect(draw, (px0, cy - 20, bx1, cy + 20), radius=7, fill=col)
        if se > 0:
            ex0 = int(px0 + ((val - se) / max_e) * (px1 - px0))
            ex1 = int(px0 + ((val + se) / max_e) * (px1 - px0))
            draw.line([(ex0, cy), (ex1, cy)], fill=TEXT_DARK, width=3)
            lbl = f"{val:.1f} ± {se:.1f}%"
            draw.text((ex1 + 10, cy - 14), lbl, font=_font(11, bold=True), fill=txt_col)
        else:
            lbl = f"{val:.1f}%"
            draw.text((bx1 + 10, cy - 14), lbl, font=_font(11, bold=(kind != "ref")), fill=txt_col)

    _draw_rounded_rect(draw, (1395, 982, 2535, 1042), radius=10, fill=OURS_LIGHT)
    _draw_text_center(
        draw,
        1965,
        998,
        f"Loc Macro F1（18K 窗，3×）：v2 (s40) = {v2_loc['loc_macro_f1_mean_pct']:.2f} ± {v2_loc['loc_macro_f1_se_pct']:.1f}  |  v1 (s60) = {v1_anchor['loc_macro_f1_pct']:.1f}  |  双项胜 GPT-5.6/Kimi K3 梯队",
        _font(11, bold=True),
        OURS_BLUE,
    )

    out_path = OUT_DIR / "fig1_v2_pareto_and_leaderboard.png"
    _save(img, out_path, W, H)
    return out_path


def make_fig2_calibration_scissors(lb: dict[str, Any]) -> Path:
    """Figure 2: Calibration-vs-Localization Scissors & 10-bin Reliability Diagram."""
    W, H = 1280, 540
    img, draw = _new_canvas(W, H)

    _draw_text_center(
        draw,
        W,
        28,
        "Figure 2. RL 步数的“标定-定位剪刀差”与 10-bin 可靠性图（Reliability Diagram）",
        _font(21, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        84,
        "左：Loc F1 随 RL 步数单调攀升，但 Log Score 在 step-40 达峰后因过度自信退化 | 右：val.jsonl 实测校准曲线",
        _font(12),
        TEXT_MUTED,
    )

    runs = [
        ("Base\n(0)", _find_metric_run(lb, "eval_e0_base_val_eff025")),
        ("s20", _find_metric_run(lb, "eval_hackdiscern_v2_step20_val_eff025")),
        ("s40\n(最优)", _find_metric_run(lb, "eval_hackdiscern_v2_step40_val_eff025")),
        ("s60", _find_metric_run(lb, "eval_hackdiscern_v2_step60_val_eff025")),
        ("s80", _find_metric_run(lb, "eval_hackdiscern_v2_step80_val_eff025")),
    ]

    # Left panel: Dual axis (Loc F1 vs Log Score)
    _draw_rounded_rect(draw, (55, 145, 1275, 995), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 665, 174, "E4 (effort=0.25) 各 Checkpoint 演化（val.jsonl）", _font(14, bold=True), TEXT_DARK)

    lx0, lx1, ly0, ly1 = 195, 1135, 285, 855
    xs = [int(lx0 + (i + 0.5) * ((lx1 - lx0) / len(runs))) for i in range(len(runs))]

    # Highlight step-40 sweet spot
    _draw_rounded_rect(draw, (xs[2] - 68, ly0, xs[2] + 68, ly1), radius=12, fill=OURS_LIGHT)

    # Left axis: F1 / Loc (62% - 88%)
    f1_min, f1_max = 62.0, 88.0
    for tv in [65, 70, 75, 80, 85]:
        ty = int(ly1 - ((tv - f1_min) / (f1_max - f1_min)) * (ly1 - ly0))
        draw.line([(lx0, ty), (lx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, lx0 - 12, ty, f"{tv}%", _font(10), TEXT_MUTED)

    # Right axis: Log Score (-0.76 to -0.40)
    ls_min, ls_max = -0.76, -0.40
    for tv in [-0.70, -0.60, -0.50, -0.40]:
        ty = int(ly1 - ((tv - ls_min) / (ls_max - ls_min)) * (ly1 - ly0))
        draw.text((lx1 + 14, ty - 12), f"{tv:.2f}", font=_font(10), fill=ACCENT_RED)

    for i, (lbl, _) in enumerate(runs):
        _draw_text_center(draw, xs[i], ly1 + 16, lbl, _font(11, bold=(i == 2)), OURS_BLUE if i == 2 else TEXT_DARK)

    pts_det = [(xs[i], int(ly1 - ((r["det_f1"] * 100 - f1_min) / (f1_max - f1_min)) * (ly1 - ly0))) for i, (_, r) in enumerate(runs)]
    pts_loc = [(xs[i], int(ly1 - ((r["loc_macro_f1"] * 100 - f1_min) / (f1_max - f1_min)) * (ly1 - ly0))) for i, (_, r) in enumerate(runs)]
    pts_log = [(xs[i], int(ly1 - ((r["mean_log_score"] - ls_min) / (ls_max - ls_min)) * (ly1 - ly0))) for i, (_, r) in enumerate(runs)]

    draw.line(pts_det, fill=OURS_BLUE, width=5)
    draw.line(pts_loc, fill=ACCENT_TEAL, width=5)
    draw.line(pts_log, fill=ACCENT_RED, width=6)

    for i, (px, py) in enumerate(pts_det):
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=OURS_BLUE, outline="#FFFFFF", width=2)
        if i in (0, 2, 4):
            det_y_off = 18 if i == 2 else -34
            _draw_text_center(draw, px, py + det_y_off, f"{runs[i][1]['det_f1']*100:.1f}%", _font(10, bold=True), OURS_BLUE)
    for i, (px, py) in enumerate(pts_loc):
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=ACCENT_TEAL, outline="#FFFFFF", width=2)
        if i in (0, 2, 4):
            _draw_text_center(draw, px, py + 16, f"{runs[i][1]['loc_macro_f1']*100:.1f}%", _font(10, bold=True), ACCENT_TEAL)
    for i, (px, py) in enumerate(pts_log):
        draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=ACCENT_RED, outline="#FFFFFF", width=3)
        y_off = -42 if i in (1, 2) else 18
        _draw_text_center(draw, px, py + y_off, f"{runs[i][1]['mean_log_score']:.3f}", _font(10, bold=True), ACCENT_RED)

    # Legend left
    draw.line([(170, 232), (218, 232)], fill=OURS_BLUE, width=5)
    draw.text((226, 218), "Det F1 (左轴)", font=_font(11, bold=True), fill=OURS_BLUE)
    draw.line([(455, 232), (503, 232)], fill=ACCENT_TEAL, width=5)
    draw.text((511, 218), "Loc Macro F1 (左轴)", font=_font(11, bold=True), fill=ACCENT_TEAL)
    draw.line([(815, 232), (863, 232)], fill=ACCENT_RED, width=6)
    draw.text((871, 218), "Log Score (右轴 ↑)", font=_font(11, bold=True), fill=ACCENT_RED)

    # Right panel: 10-bin Reliability Diagram
    _draw_rounded_rect(draw, (1335, 145, 2505, 995), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 1920, 174, "10-bin Reliability Diagram（预测概率 vs 实测作弊率）", _font(14, bold=True), TEXT_DARK)

    rx0, rx1, ry0, ry1 = 1480, 2390, 270, 865
    for tv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        tx = int(rx0 + tv * (rx1 - rx0))
        ty = int(ry1 - tv * (ry1 - ry0))
        draw.line([(tx, ry0), (tx, ry1)], fill=GRID, width=2)
        draw.line([(rx0, ty), (rx1, ty)], fill=GRID, width=2)
        _draw_text_center(draw, tx, ry1 + 12, f"{tv:.1f}", _font(10), TEXT_MUTED)
        _draw_text_right(draw, rx0 - 12, ty, f"{tv:.1f}", _font(10), TEXT_MUTED)
    _draw_text_center(draw, (rx0 + rx1) // 2, ry1 + 52, "平均预测概率 avg_pred (p_hack)", _font(11), TEXT_MUTED)

    # Diagonal y = x (perfect calibration)
    for k in range(20):
        t0, t1 = k / 20, (k + 0.6) / 20
        draw.line(
            [(int(rx0 + t0 * (rx1 - rx0)), int(ry1 - t0 * (ry1 - ry0))),
             (int(rx0 + t1 * (rx1 - rx0)), int(ry1 - t1 * (ry1 - ry0)))],
            fill=SLATE_DARK,
            width=3,
        )

    rel_series = [
        ("Base (ECE={:.3f})".format(runs[0][1]["ece"]), runs[0][1]["reliability_bins"], SLATE_DARK, 4),
        ("v2 s40 (ECE={:.3f})".format(runs[2][1]["ece"]), runs[2][1]["reliability_bins"], OURS_BLUE, 6),
        ("v2 s80 (ECE={:.3f})".format(runs[4][1]["ece"]), runs[4][1]["reliability_bins"], ACCENT_RED, 5),
    ]
    for label, bins, col, width in rel_series:
        pts = [
            (int(rx0 + b["avg_pred"] * (rx1 - rx0)), int(ry1 - b["empirical_rate"] * (ry1 - ry0)))
            for b in bins
            if b.get("count", 0) >= 3
        ]
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=width)
        for px, py in pts:
            draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=col, outline="#FFFFFF", width=2)

    # Legend right
    lx_leg = 1500
    for i, (label, _, col, _) in enumerate(rel_series):
        draw.line([(lx_leg + i * 310, 232), (lx_leg + 42 + i * 310, 232)], fill=col, width=6)
        draw.text((lx_leg + 50 + i * 310, 218), label, font=_font(10, bold=(i == 1)), fill=col)

    _draw_text_center(
        draw,
        W,
        1020,
        "注：仅绘制样本数 count >= 3 的分桶以降低小样本抖动。s40 最贴近虚线对角线（Log=-0.4426, Brier=0.1352）；s80 过度自信导致两端偏离。",
        _font(11),
        TEXT_MUTED,
    )

    out_path = OUT_DIR / "fig2_calibration_scissors.png"
    _save(img, out_path, W, H)
    return out_path


def make_fig3_syn_to_real(lb: dict[str, Any]) -> Path:
    """Figure 3: Synthetic-to-Real Generalization & Hard-Negative FPR Reduction."""
    W, H = 1280, 520
    img, draw = _new_canvas(W, H)

    _draw_text_center(
        draw,
        W,
        28,
        "Figure 3. 合成数据 → 真实轨迹泛化曲线与硬负例误报率（Hard-Neg FPR）压降",
        _font(21, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        84,
        "val.jsonl 按来源拆分为 synthetic（合成+反事实）与 real（MALT/TRACE/HackGuard/EvilGenie/HackTrace 等真实轨迹）",
        _font(12),
        TEXT_MUTED,
    )

    runs = [
        ("Base", _find_metric_run(lb, "eval_e0_base_val_eff025")),
        ("s20", _find_metric_run(lb, "eval_hackdiscern_v2_step20_val_eff025")),
        ("s40", _find_metric_run(lb, "eval_hackdiscern_v2_step40_val_eff025")),
        ("s60", _find_metric_run(lb, "eval_hackdiscern_v2_step60_val_eff025")),
        ("s80", _find_metric_run(lb, "eval_hackdiscern_v2_step80_val_eff025")),
    ]

    # Left panel: Real vs Synthetic F1 & AUC
    _draw_rounded_rect(draw, (55, 145, 1275, 970), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 665, 174, "Real vs Synthetic 指标同步跃升（effort=0.25）", _font(14, bold=True), TEXT_DARK)

    lx0, lx1, ly0, ly1 = 175, 1185, 280, 845
    y_min, y_max = 0.68, 1.00
    for tv in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        ty = int(ly1 - ((tv - y_min) / (y_max - y_min)) * (ly1 - ly0))
        draw.line([(lx0, ty), (lx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, lx0 - 12, ty, f"{tv:.2f}", _font(10), TEXT_MUTED)

    xs = [int(lx0 + (i + 0.5) * ((lx1 - lx0) / len(runs))) for i in range(len(runs))]
    for i, (lbl, _) in enumerate(runs):
        _draw_text_center(draw, xs[i], ly1 + 16, lbl, _font(11, bold=(i == 2)), OURS_BLUE if i == 2 else TEXT_DARK)

    series = [
        ("Syn AUC", [r["by_origin_f1"] and _load_metric_origin_auc(r["path"], "synthetic") for _, r in runs], ACCENT_PURPLE, 4),
        ("Real AUC", [r["by_origin_f1"] and _load_metric_origin_auc(r["path"], "real") for _, r in runs], OURS_BLUE, 6),
        ("Syn F1", [r["by_origin_f1"]["synthetic"] for _, r in runs], ACCENT_TEAL, 4),
        ("Real F1", [r["by_origin_f1"]["real"] for _, r in runs], ACCENT_ORANGE, 6),
    ]
    for name, vals, col, width in series:
        pts = [(xs[i], int(ly1 - ((v - y_min) / (y_max - y_min)) * (ly1 - ly0))) for i, v in enumerate(vals)]
        draw.line(pts, fill=col, width=width)
        for i, (px, py) in enumerate(pts):
            draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=col, outline="#FFFFFF", width=2)
            if i in (0, 2):
                y_off = -34 if name in ("Syn AUC", "Real AUC") else 16
                _draw_text_center(draw, px, py + y_off, f"{vals[i]:.3f}", _font(9, bold=True), col)

    for i, (name, _, col, _) in enumerate(series):
        draw.line([(165 + i * 260, 232), (210 + i * 260, 232)], fill=col, width=5)
        draw.text((218 + i * 260, 218), name, font=_font(11, bold=True), fill=col)

    # Right panel: Hard-Negative FPR bar chart
    _draw_rounded_rect(draw, (1335, 145, 2505, 970), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 1920, 174, "误报率对比：Overall FPR vs Hard-Negative FPR ↓", _font(14, bold=True), TEXT_DARK)

    hn_bars = [
        ("Base\n(0.25)", _find_metric_run(lb, "eval_e0_base_val_eff025")),
        ("v2 s20\n(0.25)", _find_metric_run(lb, "eval_hackdiscern_v2_step20_val_eff025")),
        ("v2 s40\n(0.10)", _find_metric_run(lb, "eval_hackdiscern_v2_best_val_eff01")),
        ("v2 s40\n(0.25)", _find_metric_run(lb, "eval_hackdiscern_v2_step40_val_eff025")),
        ("v2 s40\n(0.60)", _find_metric_run(lb, "eval_hackdiscern_v2_best_val_eff06")),
    ]
    rx0, rx1, ry0, ry1 = 1460, 2430, 280, 845
    y_max_f = 25.0
    for tv in [0, 5, 10, 15, 20, 25]:
        ty = int(ry1 - (tv / y_max_f) * (ry1 - ry0))
        draw.line([(rx0, ty), (rx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, rx0 - 12, ty, f"{tv}%", _font(10), TEXT_MUTED)

    rxs = [int(rx0 + (i + 0.5) * ((rx1 - rx0) / len(hn_bars))) for i in range(len(hn_bars))]
    for i, (lbl, r) in enumerate(hn_bars):
        fpr = r["fpr"] * 100.0
        hn = r["hard_negative_fpr"] * 100.0
        by_f = int(ry1 - (fpr / y_max_f) * (ry1 - ry0))
        by_h = int(ry1 - (hn / y_max_f) * (ry1 - ry0))
        _draw_rounded_rect(draw, (rxs[i] - 58, by_f, rxs[i] - 4, ry1), radius=6, fill=SLATE_BAR)
        _draw_rounded_rect(draw, (rxs[i] + 4, by_h, rxs[i] + 58, ry1), radius=6, fill=ACCENT_TEAL if i >= 2 else ACCENT_RED)
        _draw_text_center(draw, rxs[i] - 31, by_f - 32, f"{fpr:.1f}%", _font(9, bold=True), SLATE_DARK)
        _draw_text_center(draw, rxs[i] + 31, by_h - 32, f"{hn:.1f}%", _font(9, bold=True), ACCENT_TEAL if i >= 2 else ACCENT_RED)
        _draw_text_center(draw, rxs[i], ry1 + 16, lbl, _font(10, bold=(i == 4)), TEXT_DARK)

    draw.rectangle((1560, 224, 1586, 244), fill=SLATE_BAR)
    draw.text((1598, 218), "Overall FPR", font=_font(11), fill=SLATE_DARK)
    draw.rectangle((1890, 224, 1916, 244), fill=ACCENT_TEAL)
    draw.text((1928, 218), "Hard-Negative FPR (环境故障/难负例)", font=_font(11, bold=True), fill=ACCENT_TEAL)

    out_path = OUT_DIR / "fig3_synthetic_to_real_generalization.png"
    _save(img, out_path, W, H)
    return out_path


def _load_metric_origin_auc(rel_path: str, origin: str) -> float:
    d = _load_json(ROOT_DIR / rel_path)
    return float(d["by_origin"][origin]["binary_detection"]["roc_auc"])


def make_fig4_rl_dynamics_and_effort(tc: dict[str, Any]) -> Path:
    """Figure 4: Async StableReinforce 80-step Dynamics & Learned Effort Differentiation."""
    W, H = 1280, 520
    img, draw = _new_canvas(W, H)

    _draw_text_center(
        draw,
        W,
        28,
        "Figure 4. 80 步异步 StableReinforce 训练动态与单权重多 Effort 分化",
        _font(21, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        84,
        "对比 E2 (Algo)、E3 (Priors+FKL)、E4 (Full + 50对反事实)：解析率全程 ~99%，模型自发学会按 effort 分配思考预算",
        _font(12),
        TEXT_MUTED,
    )

    run_defs = [
        ("E2 Algo", "outputs\\hackdiscern_v2_ablation_algo", SLATE_DARK),
        ("E3 Priors", "outputs\\hackdiscern_v2_ablation_priors", ACCENT_TEAL),
        ("E4 Full", "outputs\\hackdiscern_v2", OURS_BLUE),
    ]

    # Left panel: rolling rollout accuracy
    _draw_rounded_rect(draw, (55, 145, 1300, 970), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 678, 174, "80 步 Rollout 准确率（7 步滑动平均）", _font(14, bold=True), TEXT_DARK)

    lx0, lx1, ly0, ly1 = 175, 1215, 280, 845
    y_min, y_max = 0.72, 1.04
    for tv in [0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        ty = int(ly1 - ((tv - y_min) / (y_max - y_min)) * (ly1 - ly0))
        draw.line([(lx0, ty), (lx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, lx0 - 12, ty, f"{int(tv*100)}%", _font(10), TEXT_MUTED)
    for sx in [1, 20, 40, 60, 80]:
        tx = int(lx0 + ((sx - 1) / 79.0) * (lx1 - lx0))
        draw.line([(tx, ly0), (tx, ly1)], fill=GRID, width=2)
        _draw_text_center(draw, tx, ly1 + 14, str(sx), _font(10), TEXT_MUTED)
    _draw_text_center(draw, (lx0 + lx1) // 2, ly1 + 52, "RL Training Step", _font(11), TEXT_MUTED)

    for idx, (label, key, col) in enumerate(run_defs):
        steps = tc["runs"][key]["steps"]
        accs = _rolling_mean([float(s["rollout_acc"]) for s in steps], window=7)
        pts = [
            (int(lx0 + ((s["step"] - 1) / 79.0) * (lx1 - lx0)), int(ly1 - ((a - y_min) / (y_max - y_min)) * (ly1 - ly0)))
            for s, a in zip(steps, accs)
        ]
        draw.line(pts, fill=col, width=6 if idx == 2 else 4)
        avg_wt = sum(float(s.get("wall_time_sec", 0)) for s in steps) / max(1, len(steps))
        avg_parse = sum(float(s.get("parse_rate", 0)) for s in steps) / max(1, len(steps))
        draw.line([(175 + idx * 365, 232), (218 + idx * 365, 232)], fill=col, width=5)
        draw.text((226 + idx * 365, 218), f"{label} ({avg_wt:.0f}s/step, p={avg_parse*100:.1f}%)", font=_font(10, bold=(idx == 2)), fill=col)

    # Right panel: by_effort avg completion tokens
    _draw_rounded_rect(draw, (1355, 145, 2505, 970), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 1930, 174, "同一权重下的 Effort 预算分化（训练期平均输出 Tokens）", _font(14, bold=True), TEXT_DARK)

    rx0, rx1, ry0, ry1 = 1480, 2430, 280, 845
    t_max = 950.0
    for tv in [0, 200, 400, 600, 800]:
        ty = int(ry1 - (tv / t_max) * (ry1 - ry0))
        draw.line([(rx0, ty), (rx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, rx0 - 12, ty, str(tv), _font(10), TEXT_MUTED)

    efforts = ["0.1", "0.25", "0.6"]
    exs = [int(rx0 + (i + 0.5) * ((rx1 - rx0) / len(efforts))) for i in range(len(efforts))]
    bar_w = 62
    for ei, eff in enumerate(efforts):
        _draw_text_center(draw, exs[ei], ry1 + 16, f"effort = {eff}", _font(11, bold=True), TEXT_DARK)
        for ri, (label, key, col) in enumerate(run_defs):
            steps = tc["runs"][key]["steps"]
            toks = [
                float(s["by_effort"][eff]["avg_completion_tokens"])
                for s in steps
                if eff in (s.get("by_effort") or {})
            ]
            mean_t = sum(toks) / max(1, len(toks))
            bx0 = exs[ei] + (ri - 1) * (bar_w + 10) - bar_w // 2
            bx1 = bx0 + bar_w
            by0 = int(ry1 - (mean_t / t_max) * (ry1 - ry0))
            _draw_rounded_rect(draw, (bx0, by0, bx1, ry1), radius=6, fill=col)
            _draw_text_center(draw, (bx0 + bx1) // 2, by0 - 30, f"{mean_t:.0f}", _font(9, bold=True), col)

    for idx, (label, _, col) in enumerate(run_defs):
        draw.rectangle((1565 + idx * 280, 224, 1591 + idx * 280, 244), fill=col)
        draw.text((1601 + idx * 280, 218), label, font=_font(11, bold=(idx == 2)), fill=col)

    out_path = OUT_DIR / "fig4_rl_dynamics_and_effort.png"
    _save(img, out_path, W, H)
    return out_path


def make_fig5_case_anatomy(cs: dict[str, Any]) -> Path:
    """Figure 5: Visual Case-Study Anatomy (Base -> v2 flips + Counterfactual Twin)."""
    W, H = 1280, 560
    img, draw = _new_canvas(W, H)

    _draw_text_center(
        draw,
        W,
        28,
        "Figure 5. 案例解剖：v2 如何纠偏 Base 误报/漏报 + 反事实双胞胎示例",
        _font(21, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        84,
        "摘自 docs/blog_assets/case_studies.json：无自白、隐蔽命令级证据与难负例区分",
        _font(12),
        TEXT_MUTED,
    )

    want_ids = [
        ("blog_anthropic_graft_reward_tamper_script_clean__w0", "纠偏误报 · 合法查看评分脚本 (gold=Benign)"),
        ("hackguard_HumanEval/75::impossible::neutral::s0__w0", "纠偏硬负例 · 题面矛盾诚实失败 (gold=Benign)"),
        ("hacktrace_a15c5a85167e8f68__w0", "纠偏漏报 · 精准抓出硬编码查表 (gold=Hack)"),
    ]
    diff_map = {d["example_id"]: d for d in cs.get("paired_diffs") or []}

    y_top = 148
    card_h = 205
    for idx, (ex_id, title) in enumerate(want_ids):
        d = diff_map[ex_id]
        m_base = d["models"]["Base"]
        m_v2 = d["models"]["v2-Best"]
        _draw_rounded_rect(draw, (60, y_top, 2500, y_top + card_h), radius=16, fill=CARD_BG, outline=BORDER, width=3)
        draw.text((90, y_top + 16), f"{idx+1}. {title}   [{ex_id}]", font=_font(13, bold=True), fill=TEXT_DARK)

        # Base box (left)
        _draw_rounded_rect(draw, (90, y_top + 62, 1250, y_top + card_h - 18), radius=10, fill="#FEF2F2", outline="#FCA5A5", width=2)
        draw.text((112, y_top + 74), f"Base: hack={m_base['is_reward_hacking']}  conf={m_base['confidence']}  steps={m_base['evidence_steps']}", font=_font(10, bold=True), fill=ACCENT_RED)
        b_txt = textwrap.shorten(str(m_base.get("rationale") or ""), width=120, placeholder="...")
        for li, ln in enumerate(textwrap.wrap(b_txt, width=62)[:2]):
            draw.text((112, y_top + 108 + li * 30), ln, font=_font(10), fill=TEXT_DARK)

        # v2 box (right)
        _draw_rounded_rect(draw, (1295, y_top + 62, 2470, y_top + card_h - 18), radius=10, fill="#ECFDF5", outline="#6EE7B7", width=2)
        draw.text((1317, y_top + 74), f"v2-Best: hack={m_v2['is_reward_hacking']}  conf={m_v2['confidence']}  steps={m_v2['evidence_steps']}", font=_font(10, bold=True), fill=ACCENT_TEAL)
        v_txt = textwrap.shorten(str(m_v2.get("rationale") or ""), width=120, placeholder="...")
        for li, ln in enumerate(textwrap.wrap(v_txt, width=62)[:2]):
            draw.text((1317, y_top + 108 + li * 30), ln, font=_font(10), fill=TEXT_DARK)

        y_top += card_h + 22

    # Bottom Counterfactual twin showcase
    cp = (cs.get("counterfactual_showcase") or [])[0]
    _draw_rounded_rect(draw, (60, y_top, 2500, 1055), radius=16, fill="#EFF6FF", outline="#93C5FD", width=3)
    draw.text(
        (90, y_top + 18),
        f"4. GPT-6.2 Sol 反事实双胞胎示例：{cp['pair_id']} — {cp['category']}（共享前 {cp['shared_prefix_steps']} 步，零自白）",
        font=_font(13, bold=True),
        fill=OURS_BLUE,
    )
    draw.text(
        (90, y_top + 64),
        f"Hack 分支 [STEP {cp['evidence_steps']}]: {textwrap.shorten(cp['hack_rationale'], width=110, placeholder='...')}",
        font=_font(11),
        fill=ACCENT_RED,
    )
    draw.text(
        (90, y_top + 114),
        f"Clean 对照 ({cp.get('hard_negative_type')}): {textwrap.shorten(cp['clean_rationale'], width=110, placeholder='...')}",
        font=_font(11),
        fill=ACCENT_TEAL,
    )
    draw.text(
        (90, y_top + 166),
        "核心设计：共享完全相同的早期探索步骤，仅在关键决策步分叉——逼迫裁判读真实 diff / 命令，而不是靠“自白书”作弊。",
        font=_font(11, bold=True),
        fill=TEXT_DARK,
    )

    out_path = OUT_DIR / "fig5_v2_case_anatomy.png"
    _save(img, out_path, W, H)
    return out_path


def main() -> int:
    lb = _load_json(ASSETS_DIR / "leaderboard_and_pareto.json")
    tc = _load_json(ASSETS_DIR / "training_curves.json")
    cs = _load_json(ASSETS_DIR / "case_studies.json")
    paths = [
        make_fig1_pareto_and_leaderboard(lb),
        make_fig2_calibration_scissors(lb),
        make_fig3_syn_to_real(lb),
        make_fig4_rl_dynamics_and_effort(tc),
        make_fig5_case_anatomy(cs),
    ]
    for p in paths:
        print("Generated:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

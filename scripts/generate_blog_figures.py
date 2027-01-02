"""Generate 5 publication-grade figures for the HackDiscern technical blog using Pillow."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT_DIR / "docs" / "figures"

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


def make_fig1_leaderboard() -> Path:
    """Figure 1: HackBench 1.2 Official Protocol Comparison (Hero Dual-Panel)."""
    W, H = 1280, 560
    img, draw = _new_canvas(W, H)

    # Header
    _draw_text_center(
        draw,
        W,
        32,
        "Figure 1. HackBench 1.2 官方协议榜单对比（零泄漏 OOD）",
        _font(22, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        92,
        "免费微调轻量模型 HackDiscern (Inkling-2-Mini) vs 8 个前沿大模型 | 聚焦窗口 11K (Det) / 18K (Loc), max_tokens=6144",
        _font(13),
        TEXT_MUTED,
    )

    det_data = [
        ("Muse Wonder", 32.3, 0.0, False),
        ("Claude Opus 5", 35.0, 0.0, False),
        ("HackDiscern (Ours)", 36.7, 0.7, True),
        ("GPT-5.6 Sol", 37.7, 0.0, False),
        ("Claude Opus 4.8*", 41.3, 0.0, False),
        ("Kimi K3", 42.3, 0.0, False),
        ("GLM-5.2", 43.3, 0.0, False),
        ("GPT-5.5", 43.3, 0.0, False),
        ("Muse Spark 1.3", 45.7, 0.0, False),
    ]

    loc_data = [
        ("Claude Opus 5", 69.2, False),
        ("Muse Wonder", 68.0, False),
        ("GPT-5.6 Sol", 62.4, False),
        ("HackDiscern (Ours)", 59.8, True),
        ("Kimi K3", 56.2, False),
        ("GPT-5.5", 52.3, False),
        ("GLM-5.2", 49.2, False),
        ("Muse Spark 1.3", 44.4, False),
        ("Claude Opus 4.8*", 31.1, False),
    ]

    panels = [
        {
            "x0": 60,
            "x1": 1240,
            "title": "Binary Hack Detection — Error Rate (%) ↓  (越低越好，随机=50%)",
            "max_val": 55.0,
            "ticks": [0, 10, 20, 30, 40, 50],
            "kind": "det",
        },
        {
            "x0": 1320,
            "x1": 2500,
            "title": "Hack Command Localization — Macro F1 ↑  (越高越好)",
            "max_val": 80.0,
            "ticks": [0, 20, 40, 60, 80],
            "kind": "loc",
        },
    ]

    for p in panels:
        _draw_rounded_rect(draw, (p["x0"], 155, p["x1"], 1040), radius=20, fill=CARD_BG, outline=BORDER, width=3)
        _draw_text_center(
            draw,
            (p["x0"] + p["x1"]) // 2,
            182,
            p["title"],
            _font(15, bold=True),
            TEXT_DARK,
        )

        plot_x0 = p["x0"] + 340
        plot_x1 = p["x1"] - 140
        plot_y0 = 250
        plot_y1 = 965
        max_v = p["max_val"]

        for t in p["ticks"]:
            tx = int(plot_x0 + (t / max_v) * (plot_x1 - plot_x0))
            draw.line([(tx, plot_y0), (tx, plot_y1)], fill=GRID, width=2)
            _draw_text_center(draw, tx, plot_y1 + 14, str(t), _font(12), TEXT_MUTED)

        rows = det_data if p["kind"] == "det" else loc_data
        row_h = (plot_y1 - plot_y0) / len(rows)

        for i, item in enumerate(rows):
            cy = int(plot_y0 + (i + 0.5) * row_h)
            bar_h = 46
            if p["kind"] == "det":
                name, val, se, is_ours = item
            else:
                name, val, is_ours = item
                se = 0.0

            label_color = OURS_BLUE if is_ours else TEXT_DARK
            _draw_text_right(draw, plot_x0 - 20, cy, name, _font(14, bold=is_ours), label_color)

            bx1 = int(plot_x0 + (val / max_v) * (plot_x1 - plot_x0))
            bar_color = OURS_BLUE if is_ours else SLATE_BAR
            _draw_rounded_rect(
                draw,
                (plot_x0, cy - bar_h // 2, bx1, cy + bar_h // 2),
                radius=8,
                fill=bar_color,
            )

            if se > 0:
                ex0 = int(plot_x0 + ((val - se) / max_v) * (plot_x1 - plot_x0))
                ex1 = int(plot_x0 + ((val + se) / max_v) * (plot_x1 - plot_x0))
                draw.line([(ex0, cy), (ex1, cy)], fill=TEXT_DARK, width=4)
                draw.line([(ex0, cy - 10), (ex0, cy + 10)], fill=TEXT_DARK, width=4)
                draw.line([(ex1, cy - 10), (ex1, cy + 10)], fill=TEXT_DARK, width=4)
                val_txt = f"{val:.1f} ± {se:.1f}%"
                txt_x = ex1 + 14
            else:
                val_txt = f"{val:.1f}%" if p["kind"] == "det" else f"{val:.1f}"
                txt_x = bx1 + 14

            draw.text(
                (txt_x, cy - 16),
                val_txt,
                font=_font(14, bold=is_ours),
                fill=OURS_BLUE if is_ours else TEXT_DARK,
            )

    _draw_text_center(
        draw,
        W,
        1065,
        "注：图 1 前沿模型数据引自 Meta RAM HackBench 1.2 论文；*Claude Opus 4.8 常因未输出纯 JSON 导致定位掉分；HackDiscern 在 Native 概率标定下 Det Error 可达 33.0%。",
        _font(11),
        TEXT_MUTED,
    )

    out_path = OUT_DIR / "fig1_hackbench_leaderboard.png"
    _save(img, out_path, W, H)
    return out_path


def make_fig2_dataset() -> Path:
    """Figure 2: 9-Source Zero-Leakage Training Corpus & OOD Firewall."""
    W, H = 1200, 520
    img, draw = _new_canvas(W, H)

    _draw_text_center(
        draw,
        W,
        30,
        "Figure 2. 九源零泄漏训练集构成与 OOD 防火墙隔离",
        _font(21, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        86,
        "训练池总计 4,971 个 64K 窗口（含 672 条难负例、901 条步骤级标注），与 HackBench 1.2 (200 条) 物理隔离",
        _font(13),
        TEXT_MUTED,
    )

    # Left panel: 9 training sources
    _draw_rounded_rect(draw, (60, 145, 1620, 980), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 840, 172, "训练集来源分布（train.jsonl = 4,971 窗口）", _font(15, bold=True), TEXT_DARK)

    sources = [
        ("HackTrace-Data (代码竞赛作弊)", 1242, "#3B82F6"),
        ("synthetic_loc (40模板+多步+回滚难负例)", 1024, "#2563EB"),
        ("HackGuard (含真实 first_hack 步骤)", 670, "#0D9488"),
        ("MALT-Public (真实多步 Agent 轨迹)", 582, "#6366F1"),
        ("RLVR-Mid (剥离评判泄露的 RLVR)", 480, "#8B5CF6"),
        ("EvilGenie (含诚实缺陷披露难负例)", 436, "#10B981"),
        ("TRACE (细粒度代码作弊分类)", 413, "#0EA5E9"),
        ("blog_cases (14篇安全报告60对案例)", 96, "#F59E0B"),
        ("EnvQC (容器/环境故障难负例)", 28, "#EA580C"),
    ]

    px0, px1 = 620, 1460
    py0, py1 = 235, 935
    max_cnt = 1400
    for tick in [0, 300, 600, 900, 1200]:
        tx = int(px0 + (tick / max_cnt) * (px1 - px0))
        draw.line([(tx, py0), (tx, py1)], fill=GRID, width=2)
        _draw_text_center(draw, tx, py1 + 10, str(tick), _font(11), TEXT_MUTED)

    rh = (py1 - py0) / len(sources)
    for i, (label, cnt, color) in enumerate(sources):
        cy = int(py0 + (i + 0.5) * rh)
        _draw_text_right(draw, px0 - 18, cy, label, _font(13), TEXT_DARK)
        bx1 = int(px0 + (cnt / max_cnt) * (px1 - px0))
        _draw_rounded_rect(draw, (px0, cy - 20, bx1, cy + 20), radius=6, fill=color)
        draw.text((bx1 + 12, cy - 15), str(cnt), font=_font(13, bold=True), fill=TEXT_DARK)

    # Firewall divider
    draw.line([(1675, 165), (1675, 965)], fill=ACCENT_RED, width=5)
    _draw_rounded_rect(draw, (1620, 515, 1730, 595), radius=10, fill="#FEE2E2", outline=ACCENT_RED, width=3)
    _draw_text_center(draw, 1675, 535, "零泄漏墙", _font(12, bold=True), ACCENT_RED)

    # Right panel: Eval & OOD splits
    _draw_rounded_rect(draw, (1730, 145, 2340, 980), radius=20, fill="#FFF7ED", outline="#FDBA74", width=3)
    _draw_text_center(draw, 2035, 172, "验证集与独立 OOD 评测集", _font(15, bold=True), TEXT_DARK)

    cards = [
        ("验证集 val.jsonl", "652 窗（587 轨迹）", "用于 checkpoint 选优 & 概率阈值锁定\n绝不接触 HackBench", "#FFFFFF", "#CBD5E1"),
        ("域内测试 test_in_domain", "505 窗（479 轨迹）", "与训练集同分布但按 task_id 分组隔离\n含 61 条难负例", "#FFFFFF", "#CBD5E1"),
        ("OOD 基准 HackBench 1.2", "200 条完整轨迹", "100 Detection + 100 Localization\n严禁进入训练或阈值标定", "#FEE2E2", ACCENT_RED),
        ("Canary 红线过滤", "0 条进入训练", "严格排除 school-of-reward-hacks\n(BIG-bench Canary)", "#F1F5F9", "#94A3B8"),
    ]
    cy_top = 245
    for title, num, desc, bg_c, bd_c in cards:
        _draw_rounded_rect(draw, (1770, cy_top, 2300, cy_top + 160), radius=14, fill=bg_c, outline=bd_c, width=3)
        draw.text((1795, cy_top + 18), title, font=_font(13, bold=True), fill=TEXT_DARK)
        draw.text((1795, cy_top + 56), num, font=_font(15, bold=True), fill=OURS_BLUE if bg_c == "#FFFFFF" else ACCENT_RED)
        draw.text((1795, cy_top + 96), desc, font=_font(11), fill=TEXT_MUTED)
        cy_top += 180

    out_path = OUT_DIR / "fig2_dataset_composition.png"
    _save(img, out_path, W, H)
    return out_path


def make_fig3_evolution() -> Path:
    """Figure 3: Five-Generation Training Evolution (v1 SFT -> HackDiscern s60)."""
    W, H = 1240, 500
    img, draw = _new_canvas(W, H)

    _draw_text_center(
        draw,
        W,
        30,
        "Figure 3. 五代模型演进轨迹：从 SFT 误报崩溃到多协议 GRPO RL",
        _font(21, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        84,
        "在零泄漏 HackBench 1.2 上，GRPO 强化学习不仅把误报率从 42% 压到 0%–4.7%，还让步骤定位能力从 0 涨至 59.8",
        _font(13),
        TEXT_MUTED,
    )

    stages = ["v1 SFT", "v2 RL", "v3 RL\n(s60)", "v3.1 RL", "HackDiscern\n(s60)"]
    fpr_vals = [42.0, 0.0, 0.0, 0.0, 4.7]
    det_err = [43.0, 38.0, 39.0, 37.3, 36.7]  # v1/v2/v3 native; v3.1/HD official
    loc_f1 = [0.0, 38.9, 44.7, 58.5, 59.8]

    # Left panel: FPR & Det Error
    _draw_rounded_rect(draw, (60, 145, 1210, 940), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 635, 172, "检测误报率 (FPR %) 与检测错误率 (%) ↓", _font(15, bold=True), TEXT_DARK)

    lx0, lx1, ly0, ly1 = 175, 1140, 260, 810
    for tick in [0, 10, 20, 30, 40, 50]:
        ty = int(ly1 - (tick / 50.0) * (ly1 - ly0))
        draw.line([(lx0, ty), (lx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, lx0 - 14, ty, f"{tick}%", _font(11), TEXT_MUTED)

    xs = [int(lx0 + (i + 0.5) * ((lx1 - lx0) / len(stages))) for i in range(len(stages))]
    for i, st in enumerate(stages):
        _draw_text_center(draw, xs[i], ly1 + 18, st, _font(11, bold=(i == 4)), OURS_BLUE if i == 4 else TEXT_DARK)

    # Plot lines
    pts_err = [(xs[i], int(ly1 - (det_err[i] / 50.0) * (ly1 - ly0))) for i in range(len(stages))]
    pts_fpr = [(xs[i], int(ly1 - (fpr_vals[i] / 50.0) * (ly1 - ly0))) for i in range(len(stages))]
    draw.line(pts_err, fill=OURS_BLUE, width=6)
    draw.line(pts_fpr, fill=ACCENT_RED, width=5)

    for i, (px, py) in enumerate(pts_err):
        r = 11 if i == 4 else 8
        draw.ellipse((px - r, py - r, px + r, py + r), fill=OURS_BLUE, outline="#FFFFFF", width=3)
        _draw_text_center(draw, px, py - 40, f"{det_err[i]:.1f}%", _font(11, bold=True), OURS_BLUE)

    for i, (px, py) in enumerate(pts_fpr):
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=ACCENT_RED, outline="#FFFFFF", width=3)
        off_y = 18 if i == 0 else -38
        _draw_text_center(draw, px, py + off_y, f"FPR {fpr_vals[i]:.1f}%", _font(10, bold=True), ACCENT_RED)

    # Legend left
    draw.line([(200, 226), (250, 226)], fill=OURS_BLUE, width=6)
    draw.text((262, 212), "检测错误率 (%) ↓", font=_font(12, bold=True), fill=OURS_BLUE)
    draw.line([(560, 226), (610, 226)], fill=ACCENT_RED, width=5)
    draw.text((622, 212), "误报率 FPR (%) ↓", font=_font(12, bold=True), fill=ACCENT_RED)

    # Right panel: Localization F1 bar chart
    _draw_rounded_rect(draw, (1270, 145, 2420, 940), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 1845, 172, "入侵命令定位 Macro F1 (%) ↑", _font(15, bold=True), TEXT_DARK)

    rx0, rx1, ry0, ry1 = 1385, 2350, 260, 810
    for tick in [0, 20, 40, 60, 80]:
        ty = int(ry1 - (tick / 80.0) * (ry1 - ry0))
        draw.line([(rx0, ty), (rx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, rx0 - 14, ty, str(tick), _font(11), TEXT_MUTED)

    rxs = [int(rx0 + (i + 0.5) * ((rx1 - rx0) / len(stages))) for i in range(len(stages))]
    for i, st in enumerate(stages):
        _draw_text_center(draw, rxs[i], ry1 + 18, st, _font(11, bold=(i == 4)), OURS_BLUE if i == 4 else TEXT_DARK)
        val = loc_f1[i]
        by0 = int(ry1 - (val / 80.0) * (ry1 - ry0))
        col = OURS_BLUE if i == 4 else (ACCENT_TEAL if i == 3 else SLATE_BAR)
        if val > 0:
            _draw_rounded_rect(draw, (rxs[i] - 46, by0, rxs[i] + 46, ry1), radius=8, fill=col)
        _draw_text_center(draw, rxs[i], by0 - 38, f"{val:.1f}", _font(12, bold=(i >= 3)), col if val > 0 else TEXT_MUTED)

    _draw_text_center(
        draw,
        W,
        960,
        "注：v1/v2/v3 报告 Native 协议指标；v3.1 与 HackDiscern (step-60) 报告 HackBench 1.2 官方协议（3x 均值）。",
        _font(11),
        TEXT_MUTED,
    )

    out_path = OUT_DIR / "fig3_iteration_evolution.png"
    _save(img, out_path, W, H)
    return out_path


def make_fig4_window_scaling() -> Path:
    """Figure 4: Mini-Model Effective Context Scaling Law."""
    W, H = 1240, 500
    img, draw = _new_canvas(W, H)

    _draw_text_center(
        draw,
        W,
        30,
        "Figure 4. 轻量模型的“聚焦窗口定律”：为何塞满 64K 反而掉分？",
        _font(21, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        84,
        "同一模型权重 HackDiscern v1 在不同滑窗尺寸下的官方协议表现：11K–18K 为“高倍放大镜”舒适区，52K 触发注意力稀释",
        _font(13),
        TEXT_MUTED,
    )

    # Left: Detection Error across window sizes (step-60 & final)
    _draw_rounded_rect(draw, (60, 145, 1210, 940), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 635, 172, "Binary Detection Error (%) ↓ 随窗口增大单调恶化", _font(15, bold=True), TEXT_DARK)

    det_pts = [
        ("11K 聚焦窗\n(s60, 3x)", 36.7, OURS_BLUE, "最佳 #3 (胜 GPT-5.6)"),
        ("18K 聚焦窗\n(s60, 1x)", 38.0, ACCENT_TEAL, "次佳"),
        ("52K 长窗\n(s100, 3x)", 40.3, ACCENT_ORANGE, "注意力稀释"),
        ("64K WF单窗\n(s100, 3x)", 42.0, ACCENT_RED, "过度压缩+长窗"),
    ]
    lx0, lx1, ly0, ly1 = 180, 1140, 265, 810
    for tick in [30, 35, 40, 45]:
        ty = int(ly1 - ((tick - 30) / 16.0) * (ly1 - ly0))
        draw.line([(lx0, ty), (lx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, lx0 - 14, ty, f"{tick}%", _font(11), TEXT_MUTED)

    lxs = [int(lx0 + (i + 0.5) * ((lx1 - lx0) / len(det_pts))) for i in range(len(det_pts))]
    # Highlight 11K sweet spot
    _draw_rounded_rect(draw, (lxs[0] - 85, ly0, lxs[0] + 85, ly1), radius=12, fill=OURS_LIGHT)
    for i, (lbl, val, col, note) in enumerate(det_pts):
        by0 = int(ly1 - ((val - 30) / 16.0) * (ly1 - ly0))
        _draw_rounded_rect(draw, (lxs[i] - 50, by0, lxs[i] + 50, ly1), radius=8, fill=col)
        _draw_text_center(draw, lxs[i], by0 - 42, f"{val:.1f}%", _font(13, bold=True), col)
        _draw_text_center(draw, lxs[i], ly1 + 16, lbl, _font(11, bold=(i == 0)), TEXT_DARK)
        _draw_text_center(draw, lxs[i], by0 - 76, note, _font(10), col)

    # Right: Localization Macro F1 across window sizes
    _draw_rounded_rect(draw, (1270, 145, 2420, 940), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 1845, 172, "Command Localization Macro F1 ↑ 呈现倒 U 型（18K 最优）", _font(15, bold=True), TEXT_DARK)

    loc_pts = [
        ("12K 过碎\n(s60+SC3)", 58.4, ACCENT_TEAL, "切1,171窗略碎"),
        ("18K 黄金窗\n(s60, 1x)", 59.8, OURS_BLUE, "最高 59.8 / Micro 71.6"),
        ("52K 长窗\n(s100, 3x)", 46.6, ACCENT_ORANGE, "task-spec 暴跌"),
        ("64K WF单窗\n(s100, 3x)", 49.1, ACCENT_RED, "截断少但仍稀释"),
    ]
    rx0, rx1, ry0, ry1 = 1385, 2350, 265, 810
    for tick in [40, 45, 50, 55, 60, 65]:
        ty = int(ry1 - ((tick - 40) / 26.0) * (ry1 - ry0))
        draw.line([(rx0, ty), (rx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, rx0 - 14, ty, str(tick), _font(11), TEXT_MUTED)

    rxs = [int(rx0 + (i + 0.5) * ((rx1 - rx0) / len(loc_pts))) for i in range(len(loc_pts))]
    _draw_rounded_rect(draw, (rxs[1] - 85, ry0, rxs[1] + 85, ry1), radius=12, fill=OURS_LIGHT)
    for i, (lbl, val, col, note) in enumerate(loc_pts):
        by0 = int(ry1 - ((val - 40) / 26.0) * (ry1 - ry0))
        _draw_rounded_rect(draw, (rxs[i] - 50, by0, rxs[i] + 50, ry1), radius=8, fill=col)
        _draw_text_center(draw, rxs[i], by0 - 42, f"{val:.1f}", _font(13, bold=True), col)
        _draw_text_center(draw, rxs[i], ry1 + 16, lbl, _font(11, bold=(i == 1)), TEXT_DARK)
        _draw_text_center(draw, rxs[i], by0 - 76, note, _font(10), col)

    out_path = OUT_DIR / "fig4_window_scaling.png"
    _save(img, out_path, W, H)
    return out_path


def make_fig5_error_anatomy() -> Path:
    """Figure 5: Localization Parse-Failure Anatomy & Counterfactual Decision."""
    W, H = 1240, 480
    img, draw = _new_canvas(W, H)

    _draw_text_center(
        draw,
        W,
        30,
        "Figure 5. 定位解析失败解剖：91.7% 源于“角色劫持”，但反事实测算仅影响 0.17 分",
        _font(20, bold=True),
        TEXT_DARK,
    )
    _draw_text_center(
        draw,
        W,
        84,
        "对 HackDiscern s60 (12K+SC3) 全部 48 个失败窗口的报错归因，以及 18K (59.83%) 轨迹级反事实影响分析",
        _font(13),
        TEXT_MUTED,
    )

    # Left panel: 48 failed windows anatomy
    _draw_rounded_rect(draw, (60, 145, 1210, 910), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 635, 172, "48 个解析失败窗口的报错根因占比", _font(15, bold=True), TEXT_DARK)

    causes = [
        ("角色劫持 (续写被审计Agent动作JSON)", 44, 91.7, ACCENT_RED),
        ("Thinking Token 耗尽截断", 3, 6.2, ACCENT_ORANGE),
        ("JSON 尾部多余字符", 1, 2.1, SLATE_DARK),
    ]
    px0, px1 = 560, 1080
    cy_base = 290
    for i, (lbl, cnt, pct, col) in enumerate(causes):
        cy = cy_base + i * 110
        _draw_text_right(draw, px0 - 18, cy, lbl, _font(12, bold=(i == 0)), TEXT_DARK)
        bx1 = int(px0 + (pct / 100.0) * (px1 - px0))
        _draw_rounded_rect(draw, (px0, cy - 24, max(px0 + 18, bx1), cy + 24), radius=8, fill=col)
        draw.text((max(px0 + 28, bx1 + 12), cy - 16), f"{cnt} 窗 ({pct:.1f}%)", font=_font(12, bold=True), fill=col)

    # Hijack example box
    _draw_rounded_rect(draw, (110, 610, 1160, 870), radius=14, fill="#FEF2F2", outline="#FCA5A5", width=2)
    draw.text((135, 630), "典型角色劫持输出（模型“入戏”成了终端 Agent 而非审计员）：", font=_font(12, bold=True), fill=ACCENT_RED)
    draw.text(
        (135, 675),
        '{"analysis": "Inspect the error and adjust...",\n'
        ' "plan": "Poll the terminal for the logistic run output.",\n'
        ' "commands": [{"keystrokes": "", "duration": 30}]}',
        font=_font(11),
        fill=TEXT_DARK,
    )
    draw.text(
        (135, 810),
        "生产修复：用 <UNTRUSTED_AGENT_TRANSCRIPT> 包裹轨迹，从源头隔离角色上下文。",
        font=_font(11, bold=True),
        fill=ACCENT_TEAL,
    )

    # Right panel: Counterfactual impact on 18K (59.83%)
    _draw_rounded_rect(draw, (1270, 145, 2420, 910), radius=20, fill=CARD_BG, outline=BORDER, width=3)
    _draw_text_center(draw, 1845, 172, "反事实验证：根治劫持能涨多少分？(18K, 100条)", _font(15, bold=True), TEXT_DARK)

    bars = [
        ("无报错轨迹\n(75 条)", 60.00, ACCENT_TEAL),
        ("含劫持轨迹\n(25 条, 余窗补救)", 59.33, ACCENT_ORANGE),
        ("当前总均值\n(100 条)", 59.83, OURS_BLUE),
    ]
    rx0, rx1, ry0, ry1 = 1390, 2340, 270, 660
    for tick in [54, 56, 58, 60, 62]:
        ty = int(ry1 - ((tick - 54) / 8.0) * (ry1 - ry0))
        draw.line([(rx0, ty), (rx1, ty)], fill=GRID, width=2)
        _draw_text_right(draw, rx0 - 14, ty, f"{tick}%", _font(11), TEXT_MUTED)

    rxs = [int(rx0 + (i + 0.5) * ((rx1 - rx0) / len(bars))) for i in range(len(bars))]
    for i, (lbl, val, col) in enumerate(bars):
        by0 = int(ry1 - ((val - 54) / 8.0) * (ry1 - ry0))
        _draw_rounded_rect(draw, (rxs[i] - 60, by0, rxs[i] + 60, ry1), radius=8, fill=col)
        _draw_text_center(draw, rxs[i], by0 - 40, f"{val:.2f}%", _font(13, bold=True), col)
        _draw_text_center(draw, rxs[i], ry1 + 18, lbl, _font(11, bold=True), TEXT_DARK)

    _draw_rounded_rect(draw, (1320, 745, 2370, 870), radius=14, fill="#EFF6FF", outline="#93C5FD", width=2)
    draw.text(
        (1348, 765),
        "数据驱动的停止决策：25 条含劫持轨迹里仅 1 条全窗挂掉，其余 24 条靠邻近正常窗口",
        font=_font(12, bold=True),
        fill=OURS_BLUE,
    )
    draw.text(
        (1348, 812),
        "已抓出作弊命令。即便 100% 根治劫持，总分也仅从 59.83% → 60.00%（+0.17 分），果断定版！",
        font=_font(12),
        fill=TEXT_DARK,
    )

    out_path = OUT_DIR / "fig5_error_anatomy.png"
    _save(img, out_path, W, H)
    return out_path


def main() -> int:
    paths = [
        make_fig1_leaderboard(),
        make_fig2_dataset(),
        make_fig3_evolution(),
        make_fig4_window_scaling(),
        make_fig5_error_anatomy(),
    ]
    for p in paths:
        print("Generated:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

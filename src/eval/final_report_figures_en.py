"""Hình cho báo cáo tổng kết bản tiếng Anh (docs/Final_report_Project_2.md). Vẽ đúng khổ in (rộng 16 cm = bề rộng chữ của trang Word), nên cỡ chữ trong
hình là cỡ chữ thật trên giấy. Sơ đồ: đen trắng, góc vuông, Times New Roman, mũi tên vuông góc.

Chạy từ gốc repo:
    python -X utf8 -m src.eval.final_report_figures_en
Số liệu lấy qua các hàm đọc kết quả của final_report_figures (bản tiếng Việt), và được đối chiếu với
docs/img/tong_ket/so_lieu.json ở cuối lượt chạy. Script chỉ đọc kết quả.
"""

import json
import statistics as st
import sys
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from PIL import Image

from src.eval import final_report_figures as V  # chỉ dùng hàm đọc kết quả; module này đặt rcParams riêng nên phải import trước
from src.eval.final_report_figures import SETS, jl, judged, pct

OUT = Path("docs/img/report_en")
CM = 1 / 2.54
LW = 0.8
BLUE, ORANGE, DARK, MID, LIGHT = "#2b5c8a", "#c0652a", "#4d4d4d", "#9a9a9a", "#d9d9d9"
DIV = LinearSegmentedColormap.from_list("div", [ORANGE, "#efcdb6", "#f5f5f5", "#b9cce0", BLUE])
NAME = {"textvqa": "TextVQA", "docvqa": "DocVQA", "vitextvqa": "ViTextVQA", "visr_bench_vi": "VisR-Bench"}
KIND = {"textvqa": "English, scene", "docvqa": "English, document", "vitextvqa": "Vietnamese, scene",
        "visr_bench_vi": "Vietnamese, document"}
PAGE = "04520097db669156861e11f50b026e22_p8_v24"  # trang công báo dùng ở nhiều hình
NUM = {}
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 10, "axes.linewidth": 0.7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "black", "text.color": "black",
                     "axes.labelcolor": "black", "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.titlesize": 10,
                     "figure.dpi": 100})


def save(fig, name: str, tight: bool = False):
    fig.savefig(OUT / f"{name}.png", dpi=300, facecolor="white", **({"bbox_inches": "tight", "pad_inches": 0.03} if tight else {}))
    plt.close(fig)
    print("ghi", name)


def plot(h: float, nrows: int = 1, ncols: int = 1, w: float = 16, **kw):
    """Biểu đồ rộng w cm, cao h cm."""
    return plt.subplots(nrows, ncols, figsize=(w * CM, h * CM), layout="constrained", **kw)


def sgn(x: float) -> str:
    return ("+" if x > 0.04 else "−" if x < -0.04 else "") + f"{abs(x):.1f}"


def canvas(w: float, h: float):
    """Trục tọa độ tính bằng cm."""
    fig = plt.figure(figsize=(w * CM, h * CM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w), ax.set_ylim(0, h), ax.axis("off")
    return fig, ax


def rect(ax, x, y, w, h, **kw):
    ax.add_patch(Rectangle((x, y), w, h, fc=kw.get("fc", "white"), ec="black", lw=LW, ls=kw.get("ls", "-")))


def line(ax, *pts, ls="-"):
    ax.plot(*zip(*pts), color="black", lw=LW, ls=ls, solid_capstyle="butt", solid_joinstyle="miter")


def arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.36", color="black",
                                                   lw=LW, shrinkA=0, shrinkB=0, mutation_scale=10))


def text(ax, x, y, s, **kw):
    kw = dict(ha="center", va="center", fontsize=10, linespacing=1.2) | kw
    return ax.text(x, y, s, **kw)


def arms(ax, x, y, rows, dx=0.75, gap=0.62, lead=0.4):
    """Danh sách nhánh trong một cột: mã đậm bên trái, mô tả (có thể nhiều dòng) bên phải, thẳng đường chân chữ.
    Trả về y của dòng kế tiếp."""
    for code, *desc in rows:
        text(ax, x, y, code, ha="left", va="baseline", fontweight="bold", fontsize=9.5)
        for k, d in enumerate(desc):
            text(ax, x + dx, y - k * lead, d, ha="left", va="baseline", fontsize=9.5)
        y -= (len(desc) - 1) * lead + gap
    return y


def fig_design():
    """Sơ đồ thiết kế thí nghiệm: nhánh nào được thử, nhánh nào dừng ở dev, nhánh nào vào test."""
    W, H = 16.0, 12.3
    fig, ax = canvas(W, H)
    rect(ax, 4.2, 11.0, 7.6, 1.2)
    text(ax, 8, 11.85, "Baseline (B0)", fontweight="bold")
    text(ax, 8, 11.37, "Qwen2.5-VL-3B, one page image per question", fontsize=9.5)

    # (x, bề rộng, đáy khung, tên cột); hai cột bên rộng bằng nhau để trục giữa nằm đúng x = 8
    top, bus_in, bus_out = 9.8, 10.4, 5.05
    cols = [(0.05, 3.9, 7.7, "Higher resolution"), (4.35, 7.3, 5.6, "Attention-guided cropping"),
            (12.05, 3.9, 5.6, "LoRA fine-tuning")]
    left, right = cols[0][0] + cols[0][1] / 2, cols[2][0] + cols[2][1] / 2
    line(ax, (8, 11.0), (8, bus_in)), line(ax, (left, bus_in), (right, bus_in)), line(ax, (left, bus_out), (right, bus_out))
    for x, w, bot, name in cols:
        rect(ax, x, bot, w, top - bot)
        line(ax, (x, top - 0.65), (x + w, top - 0.65))
        text(ax, x + w / 2, top - 0.34, name, fontweight="bold")
        arrow(ax, (x + w / 2, bus_in), (x + w / 2, top))
        line(ax, (x + w / 2, bot), (x + w / 2, bus_out))
    y0, dash = top - 1.12, 6.95
    arms(ax, 0.2, y0, [("B1a", "Pixel limit doubled", "for the whole page")], dx=0.85)
    arms(ax, 4.55, y0, [("C3", "ViCrop: attention of one full layer"), ("C4", "HAVC: heads selected on English text"),
                        ("C5", "HAVC: heads selected on Vietnamese text", "(proposed)")], gap=0.52)
    arms(ax, 12.2, y0, [("C6", "12 layers with", "the selected heads"), ("C7", "All 36 layers")])
    for x, w, *_ in cols[1:]:
        line(ax, (x, dash), (x + w, dash), ls=(0, (4, 3)))
    text(ax, 4.55, dash - 0.45, "Controls", ha="left", va="baseline", fontsize=9.5, style="italic")
    arms(ax, 6.2, dash - 0.45, [("R", "random box"), ("O", "ground-truth box")], dx=0.55, gap=0.48)
    text(ax, 12.2, dash - 0.35, "Training sets", ha="left", va="baseline", fontsize=9.5, style="italic")
    arms(ax, 12.2, dash - 0.76, [("v1", "19,913 questions"), ("v2", "8,000 questions")], gap=0.4)

    arrow(ax, (8, bus_out), (8, 4.6))
    rect(ax, 4.2, 3.25, 7.6, 1.35)
    text(ax, 8, 4.22, "Development set: 1,151 questions", fontweight="bold")
    text(ax, 8, 3.68, "Select settings and analyze errors", fontsize=9.5)
    rect(ax, 12.75, 3.25, 3.2, 1.35, ls=(0, (4, 3)))
    text(ax, 14.35, 3.925, "Not run on test:\nC3, C6, R, O", fontsize=9.5)
    arrow(ax, (11.8, 3.925), (12.75, 3.925))

    arrow(ax, (8, 3.25), (8, 1.95))
    text(ax, 8.2, 2.6, "Settings, code, and data locked", ha="left", fontsize=9.5, style="italic")
    rect(ax, 2.6, 0.1, 10.8, 1.85)
    text(ax, 8, 1.6, "Test set: 2,080 questions, run once", fontweight="bold")
    text(ax, 8, 1.07, "B0, B1a, C4, C5, C7 (v2), and Vintern-3B as a reference model", fontsize=9.5)
    text(ax, 8, 0.53, "Primary comparison: C5 vs. C4", fontsize=9.5)
    save(fig, "fig_experiment_design")


def head(ax, x, y, w, h, title, body=(), fs=9.5, lead=0.42):
    """Khung có tiêu đề đậm và các dòng chữ, căn giữa theo cả khối."""
    rect(ax, x, y, w, h)
    n = len(body)
    top = y + h / 2 + (n * lead) / 2
    text(ax, x + w / 2, top, title, fontweight="bold")
    for i, b in enumerate(body):
        text(ax, x + w / 2, top - 0.06 - (i + 1) * lead, b, fontsize=fs)


def visr_page():
    r = jl("data/qa/visr_bench_vi_v2.jsonl")[PAGE]
    return r, Image.open(V.find_visr_image(r["image"])).convert("RGB")


def attention_maps():
    m3, mh = {}, {}
    for f in Path("results/_shards/c3sweep").glob("maps_shard*.npz"):
        m3.update(np.load(f))
    for f in Path("results/_shards/sweep").glob("maps_shard*.npz"):
        mh.update(np.load(f))
    return m3, mh


def draw_map(ax, img, m, box, extent, lw=1.2):
    """Ảnh xám phủ bản đồ attention (đỏ) và hộp crop (xanh), vẽ vào khung extent = (x0, x1, y0, y1)."""
    x0, x1, y0, y1 = extent
    m = m.astype(float)
    ax.imshow(img.convert("L"), cmap="gray", vmin=0, vmax=255, extent=extent, aspect="auto", zorder=1)
    ax.imshow(np.clip(m / np.percentile(m, 99.5), 0, 1), cmap="Reds", alpha=0.5, extent=extent, aspect="auto",
              interpolation="nearest", zorder=2)
    kx, ky = (x1 - x0) / img.width, (y1 - y0) / img.height
    ax.add_patch(Rectangle((x0 + box[0] * kx, y1 - box[3] * ky), (box[2] - box[0]) * kx, (box[3] - box[1]) * ky,
                           fill=False, ec=BLUE, lw=lw, zorder=4))


# ---- sơ đồ ----
def fig_vlm():
    W, H = 16.0, 3.9
    fig, ax = canvas(W, H)
    parts = [("Page image", ["resized to at most", "802,816 pixels"]), ("Image cells", ["28 × 28 pixels each,", "at most 1,024 tokens"]),
             ("Vision encoder", ["one vector", "per image token"]), ("Language model", ["36 layers × 16 heads,", "attends to image tokens"]),
             ("Answer", ["generated one", "token at a time"])]
    ws, x = (2.85, 2.95, 2.55, 3.25, 2.2), 0.05
    for i, ((t, b), w) in enumerate(zip(parts, ws)):
        head(ax, x, 1.75, w, 2.05, t, b, fs=9)
        if i == 3:
            arrow(ax, (x + w / 2, 0.95), (x + w / 2, 1.75))
            text(ax, x + w / 2, 0.55, "Question (text tokens)", fontsize=9.5)
        if i < 4:
            arrow(ax, (x + w, 2.775), (x + w + 0.52, 2.775))
        x += w + 0.52
    save(fig, "fig_vlm")


def fig_evaluation():
    W, H = 16.0, 5.3
    fig, ax = canvas(W, H)
    head(ax, 0.05, 1.75, 3.5, 1.8, "All variants", ["same questions,", "same prompt"])
    head(ax, 4.5, 1.75, 4.3, 1.8, "LLM judge (Qwen3.8-27B)", ["sees question, gold answer,", "and prediction; no image"])
    arrow(ax, (3.55, 2.65), (4.5, 2.65))
    line(ax, (8.8, 2.65), (10.15, 2.65)), line(ax, (10.15, 1.1), (10.15, 4.2))
    text(ax, 9.47, 2.9, "correct /", fontsize=9, style="italic"), text(ax, 9.47, 2.38, "incorrect", fontsize=9, style="italic")
    head(ax, 11.0, 3.2, 4.95, 2.0, "Development set (1,151)", ["select settings,", "analyze errors"])
    head(ax, 11.0, 0.1, 4.95, 2.0, "Test set (2,080), run once", ["McNemar test, bootstrap,", "Holm correction"])
    arrow(ax, (10.15, 4.2), (11.0, 4.2)), arrow(ax, (10.15, 1.1), (11.0, 1.1))
    save(fig, "fig_evaluation")


def fig_crop():
    """Quy trình crop với trang, bản đồ attention và hộp thật của một câu dev."""
    r, img = visr_page()
    m3, mh = attention_maps()
    rows = {b: jl(p + "dev_sweep_s0.45_visr_bench_vi.jsonl")[PAGE] for b, p in
            (("C3", "results/C3_vicrop/"), ("C4", "results/C4_havc_en/"), ("C5", "results/C5_havc_vi/"))}
    maps = {"C3": m3[PAGE], "C4": mh[PAGE + "__C4"], "C5": mh[PAGE + "__C5"]}
    W, H = 16.0, 10.2
    fig, ax = canvas(W, H)
    k = img.height / img.width
    text(ax, 1.35, 7.95, "Page + question", fontweight="bold")
    ax.imshow(img, extent=(0.1, 2.6, 7.55 - 2.5 * k, 7.55), aspect="auto", zorder=1), rect(ax, 0.1, 7.55 - 2.5 * k, 2.5, 2.5 * k, fc="none")
    mid = 7.55 - 2.5 * k / 2
    text(ax, 3.4, mid + 0.55, "Pass 1", fontsize=9.5, style="italic")
    text(ax, 3.4, mid + 0.22, "attention", fontsize=9)
    line(ax, (2.6, mid), (4.2, mid)), line(ax, (4.2, 8.6), (4.2, 2.6))
    names = [("C3", "C3 (ViCrop)", ["layer 22, mean of all heads,", "divided by the map of a", "general question"]),
             ("C4", "C4 (HAVC)", ["top 8 of 35 expert heads", "selected on English text"]),
             ("C5", "C5 (HAVC, proposed)", ["top 8 of 44 expert heads", "selected on Vietnamese text"])]
    mw = 1.95
    for i, (b, t, body) in enumerate(names):
        y = 8.6 - i * 3.0
        head(ax, 4.8, y - 1.0, 4.25, 2.0, t, body, fs=9, lead=0.4)
        arrow(ax, (4.2, y), (4.8, y))
        e = (9.65, 9.65 + mw, y - mw * k / 2, y + mw * k / 2)
        draw_map(ax, img, maps[b], rows[b]["bbox"], e), rect(ax, e[0], e[2], mw, mw * k, fc="none")
        arrow(ax, (9.05, y), (9.65, y)), line(ax, (9.65 + mw, y), (12.15, y))
    line(ax, (12.15, 8.6), (12.15, 2.6)), arrow(ax, (12.15, 5.6), (12.85, 5.6))
    text(ax, 14.4, 7.75, "Pass 2", style="italic", fontsize=9.5)
    text(ax, 14.4, 7.33, "Page +", fontweight="bold"), text(ax, 14.4, 6.9, "enlarged crop", fontweight="bold")
    ax.imshow(img, extent=(12.95, 14.05, 5.6 - 0.55 * k, 5.6 + 0.55 * k), aspect="auto", zorder=1), rect(ax, 12.95, 5.6 - 0.55 * k, 1.1, 1.1 * k, fc="none")
    ax.imshow(img.crop(rows["C5"]["bbox"]), extent=(14.2, 15.9, 4.75, 6.45), aspect="auto", zorder=1), rect(ax, 14.2, 4.75, 1.7, 1.7, fc="none")
    arrow(ax, (14.4, 4.55), (14.4, 3.45))
    head(ax, 13.2, 2.55, 2.4, 0.9, "Answer")
    line(ax, (0.05, 0.98), (15.95, 0.98), ls=(0, (4, 3)))
    text(ax, 0.1, 0.62, "Controls with the same crop size and input format:", ha="left", fontsize=9.5, style="italic")
    text(ax, 0.1, 0.2, r"$\bf{R}$  box at a random position          $\bf{O}$  box on the annotated evidence (uses the labels; oracle upper bound)",
         ha="left", fontsize=9.5)
    save(fig, "fig_crop_pipeline")


def fig_lora():
    layers = set(V.find_key(json.load(open("results/C6_lora_heads/c6_v2_D/train_config.json", encoding="utf-8")), "layers"))
    NUM["c6_layers"] = sorted(layers)
    W, H = 16.0, 5.6
    fig, ax = canvas(W, H)
    text(ax, 0.95, 5.35, "Language-model layers 0–35 (dark: LoRA attached)", ha="left", fontsize=9.5, style="italic")
    for y, name, on, note in ((4.45, "C6", layers, "12 layers, 2.46 M parameters"), (3.6, "C7", set(range(36)), "36 layers, 7.37 M parameters")):
        text(ax, 0.1, y + 0.27, name, ha="left", fontweight="bold")
        for i in range(36):
            ax.add_patch(Rectangle((0.95 + i * 0.27, y), 0.21, 0.54, fc="#333333" if i in on else "white", ec="black", lw=0.5))
        text(ax, 11.0, y + 0.27, note, ha="left", fontsize=9.5)
    head(ax, 0.05, 0.1, 6.6, 2.5, "Training set v1", ["19,913 questions, median answer 3 words", "6% of answers have 13 or more words", "2,489 steps, checkpoint at step 829"])
    head(ax, 9.35, 0.1, 6.6, 2.5, "Training set v2", ["8,000 questions, median answer 4 words", "33% of answers have 13 or more words", "1,000 steps, checkpoint at step 333"])
    arrow(ax, (6.65, 1.35), (9.35, 1.35))
    text(ax, 8, 1.72, "same LoRA", fontsize=9.5, style="italic"), text(ax, 8, 0.98, "new data", fontsize=9.5, style="italic")
    text(ax, 8, 0.6, "and schedule", fontsize=9.5, style="italic")
    save(fig, "fig_lora")


# ---- ảnh thật ----
def fig_resolution():
    r, im = visr_page()
    w, h = im.size
    x0, y0, *_ = r["evidence_bbox"][0]
    cx0, cy0 = max(0, x0 - 10), max(0, y0 - 10)
    region = (cx0, cy0, min(w, cx0 + int(w * .40)), min(h, cy0 + int(h * .062)))
    fig, axes = plot(10.2, 3, 1)
    for ax, (name, budget) in zip(axes, (("Original page", None), ("B0, at most 1,024 image tokens", 1024 * 784),
                                         ("B1a, at most 2,048 image tokens", 2048 * 784))):
        s = 1.0 if budget is None else min(1.0, (budget / (w * h)) ** .5)
        small = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        c = small.crop(tuple(round(v * s) for v in region))
        ax.imshow(c, interpolation="nearest", aspect="equal")
        ax.set_title(f"{name}: {small.size[0]:,} × {small.size[1]:,} pixels", loc="left")
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
        if budget:
            for gx in range(int(28 - region[0] * s % 28), c.size[0], 28):
                ax.axvline(gx - .5, color=ORANGE, lw=.6, alpha=.8)
            for gy in range(int(28 - region[1] * s % 28), c.size[1], 28):
                ax.axhline(gy - .5, color=ORANGE, lw=.6, alpha=.8)
    save(fig, "fig_resolution")


# Bản dịch câu hỏi, đáp án của hai ví dụ tiếng Việt ở hình bốn bộ dữ liệu (dữ liệu gốc giữ nguyên tiếng Việt).
GLOSS = {"vitextvqa": "(What is the title of this book? / A mystery is forever a mystery)",
         "visr_bench_vi": "(Which reports use the wind value? / reports for aircraft taking off and landing; METAR and SPECI reports)"}


def fig_datasets():
    pub, visr = V.sample_rows()
    items = [("textvqa", pub["textvqa"]["textvqa_34665"]), ("docvqa", pub["docvqa"]["docvqa_51140"]),
             ("vitextvqa", pub["vitextvqa"]["vitextvqa_11179"]), ("visr_bench_vi", visr[PAGE])]
    fig, axes = plot(13.2, 2, 2, w=14.5, height_ratios=(1, 1.3))
    for ax, (d, r) in zip(axes.flat, items):
        p = Path(r["image"]) if Path(r["image"]).exists() else V.find_visr_image(r["image"])
        ax.imshow(Image.open(p).convert("RGB")), ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
        ax.set_title(f"{NAME[d]} ({KIND[d]})", fontweight="bold")
        fill = lambda t: textwrap.fill(t, 50)
        lab = fill("Q: " + r["question"]) + "\n" + fill("A: " + r["answer"])
        if d in GLOSS:
            lab += "\n" + fill(GLOSS[d])
        ax.set_xlabel(lab, fontsize=9)
    save(fig, "fig_datasets")


def fig_attention():
    r, page = visr_page()
    m3, mh = attention_maps()
    t = V.sample_rows()[0]["textvqa"]["textvqa_34665"]
    data = [("textvqa", "textvqa_34665", Image.open(t["image"]).convert("RGB"), []), ("visr_bench_vi", PAGE, page, r["evidence_bbox"])]
    ratios = [im.height / im.width for _, _, im, _ in data]
    fig, axs = plot(5.85 * sum(ratios) + 1.4, 2, 2, w=12, height_ratios=ratios)
    for i, (d, q, im, ev) in enumerate(data):
        for j, (b, p, m, name) in enumerate((("C3", "results/C3_vicrop", m3[q], "C3 (ViCrop)"), ("C5", "results/C5_havc_vi", mh[q + "__C5"], "C5 (HAVC)"))):
            ax = axs[i, j]
            draw_map(ax, im, m, jl(f"{p}/dev_sweep_s0.45_{d}.jsonl")[q]["bbox"], (0, im.width, 0, im.height), 1.8)
            for e in ev:
                ax.add_patch(Rectangle((e[0], im.height - e[3]), e[2] - e[0], e[3] - e[1], fill=False, ec="#1b7a1b", lw=1.6, ls="--", zorder=5))
            ax.set_aspect("equal"), ax.set_xlim(0, im.width), ax.set_ylim(0, im.height), ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{NAME[d]}, {name}")
            for s in ax.spines.values():
                s.set_visible(False)
    save(fig, "fig_attention_maps")


# ---- biểu đồ ----
def fig_sources():
    lab = {"viet_cs_vqa": "Computer science books", "seavision": "SEA-Vision documents", "viinfographicvqa": "Infographics", "charttablevivqa": "Charts and tables",
           "mtvqa_vi": "MTVQA (scenes, documents)", "vitextvqa": "ViTextVQA (scenes)"}
    _, src = V.answer_lengths()
    fig, axes = plot(5.4, 1, 2, sharey=True)
    for ax, n in zip(axes, ("Train v1", "Train v2")):
        tot = sum(src[n].values())
        NUM[f"nguon {n}"] = {k: src[n][k] for k in lab}
        vals = [100 * src[n][k] / tot for k in lab]
        ax.barh(range(len(lab)), vals, color=[DARK] * 2 + [LIGHT] * 4, ec="black", lw=0.5, height=.62)
        for i, x in enumerate(vals):
            ax.text(x + .8, i, f"{x:.0f}", va="center", fontsize=9)
        ax.set_title(f"{n[6:]} ({tot:,} questions)", loc="left", fontweight="bold")
        ax.set_yticks(range(len(lab)), list(lab.values())), ax.set_xlim(0, 52), ax.set_xlabel("Share of questions (%)")
    axes[0].invert_yaxis()
    save(fig, "fig_train_sources")


def fig_lengths():
    data, _ = V.answer_lengths()
    bins, names = [(1, 3), (4, 12), (13, 39), (40, 10**6)], ["1–3 words", "4–12 words", "13–39 words", "40 or more words"]
    cols = ["#f2f2f2", "#c4c4c4", "#858585", "#333333"]
    lab = {"VisR-Bench dev": "VisR-Bench, dev", "VisR-Bench test": "VisR-Bench, test", "Train v2": "Training set v2", "Train v1": "Training set v1"}
    fig, ax = plot(5.0)
    for i, (n, L) in enumerate(data.items()):
        sh, left = [100 * sum(a <= x <= b for x in L) / len(L) for a, b in bins], 0
        NUM[f"do_dai {n}"] = {"n": len(L), "trung_vi": st.median(L), "ti_le": [round(x, 1) for x in sh]}
        for k, x in enumerate(sh):
            ax.barh(i, x, left=left, color=cols[k], ec="black", lw=0.5, height=.65, label=names[k] if i == 0 else None)
            if x >= 3:
                ax.text(left + x / 2, i, f"{x:.0f}" if x >= 10 else f"{x:.1f}", ha="center", va="center", fontsize=9, color="white" if k > 1 else "black")
            left += x
    ax.set_yticks(range(len(data)), [lab[n] for n in data]), ax.set_xlim(0, 100), ax.set_xlabel("Share of answers by length (%)")
    fig.legend(*ax.get_legend_handles_labels(), ncol=4, loc="outside upper center", frameon=False, fontsize=9)
    save(fig, "fig_answer_lengths")


def fig_b0():
    visr, g = jl("data/qa/visr_bench_vi_v2.jsonl"), judged("B0", "dev", "visr_bench_vi")
    groups = {"By dataset": [(f"{NAME[d]} ({KIND[d]})", list(judged("B0", "dev", d).values())) for d in SETS],
              "VisR-Bench by answer form": [(n, [g[q] for q in g if visr[q]["answer_form"] == k]) for k, n in (("short", "Short"), ("list", "List"), ("long", "Long"))],
              "VisR-Bench by question type": [(n, [g[q] for q in g if visr[q]["question_type"] == k]) for k, n in (("small_detail", "Small detail"), ("text", "Text"), ("table", "Table"))]}
    fig, axes = plot(9.6, 3, 1, height_ratios=(4, 3, 3))
    for ax, (t, rows) in zip(axes, groups.items()):
        vals = [pct(v) for _, v in rows]
        ax.barh(range(len(rows)), vals, color=MID, ec="black", lw=0.5, height=.62)
        for i, ((_, v), x) in enumerate(zip(rows, vals)):
            ax.text(x + 1, i, f"{x:.1f}  (n = {len(v)})", va="center", fontsize=9)
        ax.set_yticks(range(len(rows)), [n for n, _ in rows]), ax.invert_yaxis(), ax.set_xlim(0, 108), ax.set_xticks([])
        ax.spines["bottom"].set_visible(False), ax.set_title(t, loc="left", fontweight="bold")
    save(fig, "fig_baseline")


def fig_heads():
    from src.diagnosis.analyze_heads import hits, load
    fig, ax = plot(6.6)
    for n, p, c, ls, mk in (("English text", "results/C4_havc_en/diagnosis_en.npz", BLUE, "-", "o"), ("Vietnamese text", "results/C5_havc_vi/diagnosis_vi.npz", ORANGE, "--", "s")):
        d = load(p)
        y = hits(d)[d["correct"].astype(bool)].mean(0).max(1)
        NUM[f"head tot nhat {n}"] = [int(y.argmax()), round(float(y.max()), 2)]
        ax.plot(range(len(y)), y, color=c, ls=ls, marker=mk, ms=3.2, lw=1.2, label=n)
        ax.annotate(f"{y.max():.2f}", (y.argmax(), y.max()), textcoords="offset points", xytext=(6, 4 if c == BLUE else -10), fontsize=9)
    ax.axhline(0.01, color=DARK, lw=.8, ls=":"), ax.text(26.5, 0.03, "chance ≈ 0.01", fontsize=9)
    ax.set_xlabel("Layer"), ax.set_ylabel("Hit rate of the best head"), ax.set_ylim(0, 1), ax.set_xlim(-.5, 35.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.39, 1.02), fontsize=9)
    save(fig, "fig_head_hit_rate")


def fig_overlap():
    o = json.load(open("docs/img/tong_ket/so_lieu.json", encoding="utf-8"))["trung_C4_C5_test"]
    n = same = ans = jd = 0
    for d in SETS:
        a, b = jl(f"results/C4_havc_en/test_sweep_s0.45_{d}.jsonl"), jl(f"results/C5_havc_vi/test_sweep_s0.45_{d}.jsonl")
        ja, jb = judged("C4", "test", d), judged("C5", "test", d)
        for q in a:
            n, same, ans, jd = n + 1, same + (a[q]["bbox"] == b[q]["bbox"]), ans + (a[q]["pred"] == b[q]["pred"]), jd + (ja[q] == jb[q])
    NUM["trung_C4_C5_test"] = {"n": n, "cung_hop": same, "cung_tra_loi": ans, "cung_dung_sai": jd}
    assert NUM["trung_C4_C5_test"] == o, (NUM["trung_C4_C5_test"], o)
    vals = [("Expert heads of C4 also in C5 (33 of 35)", 100 * 33 / 35), ("Identical crop box", 100 * same / n),
            ("Identical answer text", 100 * ans / n), ("Same verdict (both correct or both wrong)", 100 * jd / n)]
    fig, ax = plot(4.2)
    for i, (_, x) in enumerate(vals):
        ax.barh(i, 100, color="white", ec="black", lw=.5, height=.55), ax.barh(i, x, color=MID, ec="black", lw=.5, height=.55)
        ax.text(101, i, f"{x:.1f}%", va="center", fontsize=9.5)
    ax.set_yticks(range(4), [t for t, _ in vals]), ax.invert_yaxis(), ax.set_xticks([]), ax.set_xlim(0, 113), ax.spines["bottom"].set_visible(False)
    save(fig, "fig_c4_c5_overlap")


def fig_coverage():
    c5 = jl("results/C5_havc_vi/dev_sweep_s0.45_visr_bench_vi.jsonl")
    G = {b: judged(b, "dev", "visr_bench_vi") for b in ("B0", "B1a", "R", "C5", "O")}
    grp = lambda q: 0 if (c := c5[q]["evidence_coverage"]) >= .999 else (2 if c <= .001 else 1)
    keys = ["phu 'Hộp chứa trọn\\nvùng đáp án'", "phu 'Hộp chứa\\nmột phần'", "phu 'Hộp trượt\\nhẳn'"]
    names = ["Box covers all evidence", "Box covers part of it", "Box misses it"]
    style = {"B0": ("white", None, "B0, baseline"), "B1a": (LIGHT, None, "B1a, higher resolution"), "R": ("white", "////", "R, random box"),
             "C5": (BLUE, None, "C5, attention box"), "O": (DARK, None, "O, evidence box")}
    fig, ax = plot(7.0)
    for k in range(3):
        S = [q for q in G["B0"] if grp(q) == k]
        NUM[keys[k]] = {"n": len(S)} | {b: round(pct([G[b][q] for q in S]), 1) for b in G}
        for j, b in enumerate(G):
            x, (c, hat, lab) = pct([G[b][q] for q in S]), style[b]
            ax.bar(k + (j - 2) * .165, x, width=.15, color=c, ec="black", lw=.6, hatch=hat, label=lab if k == 0 else None)
            ax.text(k + (j - 2) * .165, x + 1.2, f"{x:.0f}", ha="center", fontsize=9)
        names[k] += f"\n(n = {len(S)})"
    ax.set_xticks(range(3), names), ax.set_ylim(0, 85), ax.set_ylabel("Correct (%)"), ax.tick_params(axis="x", length=0)
    fig.legend(*ax.get_legend_handles_labels(), ncol=5, loc="outside upper center", frameon=False, fontsize=8.8, columnspacing=1.0, handletextpad=.5)
    save(fig, "fig_coverage")


def fig_forms():
    visr = jl("data/qa/visr_bench_vi_v2.jsonl")
    bs = [("B0", "white", None), ("C7 v1", LIGHT, None), ("C7 v2", DARK, None), ("C5", BLUE, None)]
    fig, ax = plot(6.2)
    ns = []
    for j, f in enumerate(("short", "list")):
        for i, (b, c, hat) in enumerate(bs):
            g = judged(b, "dev", "visr_bench_vi")
            v = [g[q] for q in g if visr[q]["answer_form"] == f]
            x = j + (i - 1.5) * .19
            ax.bar(x, pct(v), width=.17, color=c, ec="black", lw=.6, hatch=hat, label=(b + (" (crop)" if b == "C5" else "")) if j == 0 else None)
            ax.text(x, pct(v) + 1.2, f"{pct(v):.1f}", ha="center", fontsize=9)
        ns.append(len(v))
    ax.set_xticks((0, 1), (f"Short answers (n = {ns[0]})", f"List answers (n = {ns[1]})")), ax.set_ylim(0, 82), ax.set_ylabel("Correct (%)")
    ax.tick_params(axis="x", length=0), ax.legend(frameon=False, ncol=1, loc="upper right", fontsize=9)
    save(fig, "fig_answer_forms")


def fig_steps():
    fig, ax = plot(6.4)
    get = lambda f, d: pct([r["judge"] for r in jl(f"results/C7_lora_full/dev_v2_{f}_{d}_judge.jsonl").values()])
    for k, c, mk, n, off in (("D", "black", "o", "D: mean loss per example", 6), ("DT", MID, "s", "DT: mean loss per token", -13)):
        y = [(get(f"{k}_step{s}", "vitextvqa") + get(f"{k}_step{s}", "visr_bench_vi")) / 2 for s in (333, 667, 1000)]
        NUM[f"buoc {k}"] = [round(v, 1) for v in y]
        ax.plot((333, 667, 1000), y, color=c, lw=1.4, marker=mk, ms=5, label=n)
        for x, v in zip((333, 667, 1000), y):
            ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 6 if k == "DT" and x == 1000 else -13 if k == "D" and x == 1000 else off), ha="center", fontsize=9)
    b = (pct(list(judged("B0", "dev", "vitextvqa").values())) + pct(list(judged("B0", "dev", "visr_bench_vi").values()))) / 2
    ax.axhline(b, color="black", lw=.8, ls="--"), ax.text(1105, b - .15, f"B0: {b:.1f}", va="top", ha="right", fontsize=9)
    ax.set_xticks((333, 667, 1000)), ax.set_xlim(290, 1110), ax.set_ylim(57, 65), ax.set_xlabel("Training step")
    ax.set_ylabel("Mean of the two\nVietnamese sets, dev (%)"), ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    save(fig, "fig_training_steps")


def fig_forest():
    files = [("visr_short", "VisR-Bench, short\n(primary metric)"), ("visr_all", "VisR-Bench, all"), ("vitextvqa", "ViTextVQA"), ("textvqa", "TextVQA"), ("docvqa", "DocVQA")]
    comps = [("C5", "C4", "C5 vs. C4 (primary)"), ("C5", "B0", "C5 vs. B0"), ("C5", "B1a", "C5 vs. B1a"), ("C7v2", "B0", "C7 v2 vs. B0")]
    fig, axes = plot(7.2, 1, 4, sharey=True)
    for ax, (b, a, t) in zip(axes, comps):
        for i, (f, _) in enumerate(files):
            d = json.load(open(f"results/stats/test_{f}.json", encoding="utf-8"))
            r = next(x for x in [d["primary"]] + d["secondary"] if x["B"] == b and x["A"] == a)["metrics"]["judge"]
            m, (lo, hi) = r["bootstrap"]["diff"] * 100, [100 * v for v in r["bootstrap"]["ci95"]]
            sig = r.get("p_holm", r["mcnemar"]["p"]) < .05
            ax.plot([lo, hi], [i, i], color="black", lw=1.1), ax.plot(m, i, "o", ms=5.5, mec="black", mfc="black" if sig else "white", mew=1)
            ax.text(m, i - .24, sgn(m), ha="center", fontsize=9, zorder=5, bbox={"fc": "white", "ec": "none", "pad": .4})
        ax.axvline(0, color=MID, lw=.8, zorder=0), ax.set_title(t, fontweight="bold", fontsize=9.5), ax.set_xlim(-8, 13), ax.set_xticks((-5, 0, 5, 10))
        ax.set_yticks(range(len(files)), [n for _, n in files], fontsize=9), ax.tick_params(axis="x", labelsize=9)
    axes[0].set_ylim(4.5, -.6), fig.supxlabel("Difference in percentage points", fontsize=10)
    save(fig, "fig_test_differences")


def fig_reference():
    m = lambda x: pct([r["judge"] for r in jl(f"results/REF_models/dev_{x}_author_visr_bench_vi_judge.jsonl").values()])
    P = lambda b: pct(list(judged(b, "dev", "visr_bench_vi").values()))
    rows = [("InternVL2.5-1B → Vintern-1B", m("internvl-1b"), m("vintern-1b")), ("Qwen2-VL-2B → EraX-2B", m("qwen2vl-2b"), m("erax-2b")),
            ("Qwen2-VL-7B → EraX-7B", m("qwen2vl-7b"), m("erax-7b")), ("Qwen2.5-VL-3B → C7 v2 (LoRA, this project)", P("B0"), P("C7 v2")),
            ("Qwen2.5-VL-3B → C5 (crop, this project)", P("B0"), P("C5"))]
    NUM["tham_chieu_visr_dev"] = [[round(a, 1), round(b, 1)] for _, a, b in rows]
    fig, ax = plot(5.8)
    for i, (_, a, b) in enumerate(rows):
        c = MID if i < 3 else BLUE
        ax.plot([a, b], [i, i], color=c, lw=1.6, zorder=1), ax.plot(a, i, "o", ms=6, mfc="white", mec="black", mew=1), ax.plot(b, i, "o", ms=6, mfc=DARK if i < 3 else BLUE, mec="black", mew=.6)
        ax.text(a - 1.3, i, f"{a:.1f}", ha="right", va="center", fontsize=9), ax.text(b + 1.3, i, f"{b:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]), ax.invert_yaxis(), ax.set_xlim(4, 72), ax.set_xlabel("Correct on VisR-Bench dev (%)")
    save(fig, "fig_reference_models")


def heat(ax, M, rows, cols, vmax):
    norm = TwoSlopeNorm(0, -vmax, vmax)
    ax.imshow(M, cmap=DIV, norm=norm, aspect="auto")
    for i, r in enumerate(M):
        for j, x in enumerate(r):
            ax.text(j, i, sgn(x), ha="center", va="center", fontsize=9.5, color="white" if abs(x) > .72 * vmax else "black")
    ax.set_xticks(range(len(cols)), cols, fontsize=9), ax.set_yticks(range(len(rows)), rows, fontsize=9.5), ax.xaxis.tick_top()
    ax.tick_params(length=0, which="both")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - .5 for x in range(1, len(cols))], minor=True), ax.set_yticks([y - .5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", lw=1.5)


def fig_dev_sets():
    lab = {"B1a": "B1a, higher resolution", "R": "R, random box", "C3": "C3, ViCrop", "C4": "C4, HAVC, English heads", "C5": "C5, HAVC, Vietnamese heads",
           "C6 v1": "C6 v1, LoRA, 12 layers", "C7 v1": "C7 v1, LoRA, 36 layers", "C6 v2": "C6 v2, LoRA, 12 layers", "C7 v2": "C7 v2, LoRA, 36 layers"}
    base = {d: pct(list(judged("B0", "dev", d).values())) for d in SETS}
    M = [[pct(list(judged(b, "dev", d).values())) - base[d] for d in SETS] for b in lab]
    NUM["dev_B0"], NUM["dev_tang"] = {d: round(base[d], 1) for d in SETS}, {b: [round(x, 1) for x in r] for b, r in zip(lab, M)}
    fig, ax = plot(9.0)
    heat(ax, M, list(lab.values()), [f"{NAME[d]}\n{KIND[d]}\nB0 = {base[d]:.1f}" for d in SETS], 14)
    save(fig, "fig_dev_by_dataset")


def fig_types():
    visr = jl("data/qa/visr_bench_vi_v2.jsonl")
    keys = [("answer_form", "short", "Short"), ("answer_form", "list", "List"), ("question_type", "small_detail", "Small detail"),
            ("question_type", "text", "Text"), ("question_type", "table", "Table")]
    for split, order, h in (("dev", ["B1a", "C3", "C4", "C5", "C6 v1", "C7 v1", "C6 v2", "C7 v2"], 8.4), ("test", ["B1a", "C4", "C5", "C7 v2"], 5.4)):
        G = {b: judged(b, split, "visr_bench_vi") for b in ["B0"] + order}
        S = [[q for q in G["B0"] if visr[q][k] == v] for k, v, _ in keys]
        base = [pct([G["B0"][q] for q in s]) for s in S]
        M = [[pct([G[b][q] for q in s]) - x for s, x in zip(S, base)] for b in order]
        NUM[f"visr_{split}_tang"] = {b: [round(x, 1) for x in r] for b, r in zip(order, M)}
        fig, ax = plot(h)
        heat(ax, M, order, [f"{n}\nn = {len(s)}\nB0 = {x:.1f}" for (_, _, n), s, x in zip(keys, S, base)], 28)
        ax.axvline(1.5, color="black", lw=.8)
        save(fig, f"fig_{split}_by_type")


def copy_examples():
    """Hai ảnh ví dụ không có chữ chèn thêm, dùng lại từ phụ lục mẫu tuần 7."""
    for n, name in ((36, "fig_example_crop"), (28, "fig_example_truncated")):
        Image.open(f"docs/img/mau_tuan_7/{n}.jpg").convert("RGB").save(OUT / f"{name}.jpg", quality=92)


def check_numbers():
    old = json.load(open("docs/img/tong_ket/so_lieu.json", encoding="utf-8"))
    old["tham_chieu_visr_dev"] = list(old["tham_chieu_visr_dev"].values())
    new = json.loads(json.dumps(NUM))
    both = [k for k in new if k in old]
    bad = [k for k in both if new[k] != old[k]]
    print(f"đối chiếu số liệu: {len(both)} nhóm trùng khóa, lệch: {bad}; chỉ có ở bản này: {[k for k in new if k not in old]}")
    assert not bad


def main() -> None:
    """Không tham số: vẽ mọi hình rồi đối chiếu số liệu. Có tham số (tên hàm): chỉ vẽ lại các hình đó."""
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        for n in sys.argv[1:]:
            globals()[n]()
        return
    for f in (fig_design, fig_vlm, fig_evaluation, fig_crop, fig_lora, fig_resolution, fig_datasets, fig_attention, fig_sources, fig_lengths,
              fig_b0, fig_heads, fig_overlap, fig_coverage, fig_forms, fig_steps, fig_forest, fig_reference, fig_dev_sets, fig_types,
              copy_examples, check_numbers):
        f()


if __name__ == "__main__":
    main()

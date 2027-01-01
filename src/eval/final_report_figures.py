"""Vẽ hình cho báo cáo tổng kết ĐA2 (docs/Bao_cao_tong_ket_Do_an_2.md) từ các file kết quả đã lưu.

Chạy từ gốc repo:  python -X utf8 -m src.eval.final_report_figures
Hình ghi vào docs/img/tong_ket/. Script chỉ đọc kết quả, không chọn cấu hình nào. Số dùng trong bài cũng được in ra
và ghi vào docs/img/tong_ket/so_lieu.json để đối chiếu.
"""

import json
import statistics as st
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

OUT = Path("docs/img/tong_ket")
SETS = ["textvqa", "docvqa", "vitextvqa", "visr_bench_vi"]
SET_VI = {"textvqa": "TextVQA\n(Anh, cảnh)", "docvqa": "DocVQA\n(Anh, tài liệu)",
          "vitextvqa": "ViTextVQA\n(Việt, cảnh)", "visr_bench_vi": "VisR-Bench\n(Việt, tài liệu)"}
PATHS = {
    "B0": "B0_base/{}_", "B1a": "B1_preproc/{}_b1a_", "R": "R_random_crop/{}_", "O": "O_oracle_crop/{}_",
    "C3": "C3_vicrop/{}_sweep_s0.45_", "C4": "C4_havc_en/{}_sweep_s0.45_", "C5": "C5_havc_vi/{}_sweep_s0.45_",
    "C6 v1": "C6_lora_heads/{}_step829_", "C7 v1": "C7_lora_full/{}_step829_",
    "C6 v2": "C6_lora_heads/{}_v2_D_step333_", "C7 v2": "C7_lora_full/{}_v2_D_step333_",
}
BLUE, ORANGE, GREEN, GRAY, INK, SOFT = "#2f6fb0", "#d9762b", "#3a8f6b", "#8a8f98", "#22262c", "#eef2f7"
DIV = LinearSegmentedColormap.from_list("div", ["#c8601c", "#f3cfb3", "#f4f4f4", "#b5cfe8", "#2f6fb0"])
NUM = {}

plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b9bec6", "text.color": INK, "axes.labelcolor": INK, "figure.dpi": 100})


def jl(p):
    return {r["qid"]: r for r in (json.loads(x) for x in open(p, encoding="utf-8") if x.strip())}


def judged(b, split, d):
    p = Path("results") / (PATHS[b].format(split) + d + "_judge.jsonl")
    return {q: r["judge"] for q, r in jl(p).items()} if p.exists() else None


def vi(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def pct(v):
    return 100 * sum(v) / len(v)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("ghi", name)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body="", fc=SOFT, ec=BLUE, ts=10.5, bs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.3))
    if body:
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=ts, fontweight="bold")
        ax.text(x + w / 2, y + (h - 5) / 2, body, ha="center", va="center", fontsize=bs, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, fontweight="bold", linespacing=1.3)


def arrow(ax, a, b, color="#59606b", style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, lw=1.4, color=color, shrinkA=0, shrinkB=0))


def fig_roadmap():
    fig, ax = canvas(10, 6.4)
    steps = [
        ("Bước 0. Model gốc (B0)", "Qwen2.5-VL-3B đọc nguyên trang.\nCâu hỏi: sai ở đâu?", BLUE),
        ("Bước 1. Ảnh nét hơn (B1a)", "Gấp đôi số điểm ảnh.\nCâu hỏi: chỉ thiếu độ nét thôi à?", BLUE),
        ("Bước 2. Crop theo attention (C3, C4, C5)", "Phóng to đúng vùng model chú ý.\nCâu hỏi: chọn vùng có quan trọng không?", ORANGE),
        ("Bước 3. Fine-tune nhẹ (C6, C7)", "Train LoRA trên dữ liệu tiếng Việt.\nCâu hỏi: dạy thêm có hơn nhìn kỹ hơn không?", GREEN),
        ("Bước 4. Test một lần", "5 nhánh và 1 model tham chiếu,\ncấu hình đã khóa.", GRAY),
    ]
    finds = ["Yếu nhất ở trang tiếng Việt,\ncâu bảng và câu nhiều ý",
             "Tăng rõ trên trang tài liệu;\nkhông đổi ở ảnh nhỏ",
             "HAVC hơn ViCrop ở tiếng Việt;\nhead tiếng Việt ≈ head tiếng Anh",
             "Trả lời gọn hơn nhưng hay\nthiếu ý ở câu liệt kê",
             "Crop hơn model gốc;\nC5 không hơn C4"]
    for i, ((t, b, c), f) in enumerate(zip(steps, finds)):
        y = 82 - i * 19.5
        box(ax, 1, y, 53, 15.5, t, b, ec=c)
        ax.add_patch(FancyBboxPatch((63, y), 36, 15.5, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec="#c9ced6", lw=1))
        ax.text(81, y + 7.75, f, ha="center", va="center", fontsize=9.5, linespacing=1.35)
        arrow(ax, (54.5, y + 7.75), (62.5, y + 7.75), "#a7adb7")
        if i < 4:
            arrow(ax, (27.5, y - 0.3), (27.5, y - 3.7))
    ax.text(27.5, 99.8, "Việc làm và câu hỏi đặt ra", ha="center", fontsize=10, color="#59606b")
    ax.text(81, 99.8, "Điều rút ra", ha="center", fontsize=10, color="#59606b")
    save(fig, "h01_lo_trinh")


def sample_rows():
    pub = {d: jl(f"data/qa/public/{d}.jsonl") for d in SETS[:3]}
    visr = jl("data/qa/visr_bench_vi_v2.jsonl")
    return pub, visr


def find_visr_image(rel):
    for base in ("data/raw/visr_bench_vi", "data/raw", "."):
        p = Path(base) / rel
        if p.exists():
            return p
    raise FileNotFoundError(rel)


def fig_datasets():
    pub, visr = sample_rows()
    items = [("textvqa", pub["textvqa"]["textvqa_34665"]), ("docvqa", pub["docvqa"]["docvqa_51140"]),
             ("vitextvqa", pub["vitextvqa"]["vitextvqa_11179"]),
             ("visr_bench_vi", visr["04520097db669156861e11f50b026e22_p8_v24"])]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 10.4))
    for ax, (d, r) in zip(axes.flat, items):
        p = Path(r["image"]) if Path(r["image"]).exists() else find_visr_image(r["image"])
        im = Image.open(p).convert("RGB")
        ax.imshow(im)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True), s.set_color("#c9ced6")
        ax.set_title(SET_VI[d].replace("\n", " "), fontsize=11, fontweight="bold", loc="center")
        q = textwrap.fill("Hỏi: " + r["question"], 52) + "\n" + textwrap.fill("Đáp án: " + r["answer"], 52)
        ax.set_xlabel(q, fontsize=9)
    fig.tight_layout(h_pad=2)
    save(fig, "h02_bon_bo_du_lieu")


def fig_resolution():
    """Cùng một vùng chữ: ảnh gốc, ảnh sau khi thu về 1.024 token (B0), 2.048 token (B1a)."""
    _, visr = sample_rows()
    r = visr["04520097db669156861e11f50b026e22_p8_v24"]
    im = Image.open(find_visr_image(r["image"])).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = r["evidence_bbox"][0]
    cx0, cy0 = max(0, x0 - 10), max(0, y0 - 10)
    region = (cx0, cy0, min(w, cx0 + int(w * .40)), min(h, cy0 + int(h * .062)))
    fig, axes = plt.subplots(3, 1, figsize=(9, 5.6))
    info = {}
    for ax, (name, budget) in zip(axes, [("Ảnh gốc", None), ("Model gốc B0: tối đa 1.024 ô ảnh", 1024 * 784),
                                         ("B1a: tối đa 2.048 ô ảnh", 2048 * 784)]):
        s = 1.0 if budget is None else min(1.0, (budget / (w * h)) ** .5)
        small = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        c = small.crop(tuple(round(v * s) for v in region))
        ax.imshow(c, interpolation="nearest", aspect="equal")
        ax.set_title(f"{name}: trang {small.size[0]} × {small.size[1]} điểm ảnh", fontsize=10, loc="left")
        ax.set_xticks([]), ax.set_yticks([])
        if budget:
            ox, oy = region[0] * s, region[1] * s
            for gx in range(int(28 - ox % 28), c.size[0], 28):
                ax.axvline(gx - .5, color=ORANGE, lw=.6, alpha=.75)
            for gy in range(int(28 - oy % 28), c.size[1], 28):
                ax.axhline(gy - .5, color=ORANGE, lw=.6, alpha=.75)
        info[name] = small.size
    NUM["do_phan_giai"] = info
    fig.tight_layout()
    save(fig, "h03_do_phan_giai")


def fig_vlm():
    fig, ax = canvas(10, 2.7)
    y, hh = 20, 60
    parts = [("Ảnh trang", "thu nhỏ còn tối đa\n802.816 điểm ảnh", BLUE), ("Chia ô 28 × 28", "mỗi ô thành\n1 token ảnh\n(tối đa 1.024)", BLUE),
             ("Bộ mã hóa ảnh", "biến ô ảnh\nthành vector", BLUE), ("Phần ngôn ngữ", "36 layer × 16 head\nattention nhìn lại\ncác token ảnh", ORANGE),
             ("Câu trả lời", "sinh từng\ntoken một", GREEN)]
    for i, (t, b, c) in enumerate(parts):
        x = 1 + i * 20
        box(ax, x, y, 17, hh, t, b, ec=c, ts=10)
        if i < 4:
            arrow(ax, (x + 17.3, y + hh / 2), (x + 19.8, y + hh / 2))
    ax.text(69.5, 0, "Câu hỏi đi vào ở đây", ha="center", va="center", fontsize=9)
    arrow(ax, (69.5, 6), (69.5, 19.3))
    save(fig, "h04_vlm")


def fig_crop():
    fig, ax = canvas(10, 5.6)
    box(ax, 1, 64, 17, 26, "Trang + câu hỏi", "Lượt 1: model đọc,\nlấy attention", ec=BLUE)
    rows = [("C3 (ViCrop)", "Attention của cả layer 22,\nchia cho attention của câu hỏi chung", 78, GRAY),
            ("C4 (HAVC)", "35 head biết đọc chữ, chọn bằng\nảnh chữ tiếng Anh; gộp 8 head tốt nhất", 53, ORANGE),
            ("C5 (đề xuất)", "Như C4, nhưng 44 head chọn bằng\nảnh chữ tiếng Việt có dấu", 28, ORANGE)]
    for t, b, y, c in rows:
        box(ax, 26, y, 34, 20, t, b, ec=c)
        arrow(ax, (18.3, 77), (25.6, y + 10))
        arrow(ax, (60.4, y + 10), (67.2, 63))
    box(ax, 67.6, 51, 14, 24, "Hộp crop", "vùng attention\nđậm nhất", ec=BLUE)
    box(ax, 85, 51, 14, 24, "Lượt 2", "ảnh gốc +\nvùng phóng to\n→ trả lời", ec=GREEN)
    arrow(ax, (81.9, 63), (84.7, 63))
    ax.add_patch(FancyBboxPatch((1, 2), 98, 18, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec="#c9ced6", lw=1))
    ax.text(50, 11, "Hai đối chứng dùng cùng cỡ hộp và cùng cách đưa ảnh:   R = đặt hộp ngẫu nhiên   ·   "
                    "O = đặt hộp đúng vùng\nchứa đáp án (dùng nhãn, chỉ để biết trần của cách này)", ha="center", va="center", fontsize=9.5, linespacing=1.5)
    save(fig, "h05_pipeline_crop")


def fig_lora():
    fig, ax = canvas(10, 4.6)
    layers = NUM["c6_layers"]
    for row, (name, on, note) in enumerate([("C6", set(layers), "12 layer · 2,46 triệu tham số train"), ("C7", set(range(36)), "36 layer · 7,37 triệu tham số train")]):
        y = 80 - row * 24
        ax.text(1, y + 4, name, fontsize=12, fontweight="bold", va="center")
        for i in range(36):
            ax.add_patch(Rectangle((7 + i * 1.75, y), 1.45, 8, fc=GREEN if i in on else "#e3e6eb", ec="none"))
        ax.text(72, y + 4, note, fontsize=9.5, va="center")
    ax.text(7, 92, "36 layer của phần ngôn ngữ (trái: layer 0). Ô xanh: có gắn LoRA", fontsize=9.5, color="#59606b")
    box(ax, 1, 3, 46, 36, "Dữ liệu v1", "19.913 câu · đáp án trung vị 3 từ\n6% đáp án từ 13 từ trở lên\nlịch 2.489 bước, dùng bước 829", ec=GRAY)
    box(ax, 53, 3, 46, 36, "Dữ liệu v2", "8.000 câu · đáp án trung vị 4 từ\n33% đáp án từ 13 từ trở lên\nlịch 1.000 bước, dùng bước 333", ec=GREEN)
    arrow(ax, (47.4, 21), (52.6, 21))
    ax.text(50, 44, "Khác nhau giữa v1 và v2: dữ liệu và lịch train. Kỹ thuật LoRA giữ nguyên.", ha="center", fontsize=9.8, fontweight="bold")
    save(fig, "h06_lora")


def fig_eval():
    fig, ax = canvas(10, 3.0)
    parts = [("Mọi nhánh", "cùng câu hỏi,\ncùng prompt", BLUE), ("LLM-judge", "Qwen3.8-27B so\ncâu trả lời với đáp án\n(không xem ảnh)", ORANGE),
             ("Đúng / sai\ntừng câu", "", GRAY), ("Dev: 1.151 câu", "chọn cấu hình,\nphân tích lỗi", BLUE), ("Test: 2.080 câu", "chạy một lần,\nkiểm định", GREEN)]
    xs = [1, 21, 45, 66, 66]
    ys = [30, 30, 30, 55, 5]
    ws = [16, 20, 14, 33, 33]
    for (t, b, c), x, y, w in zip(parts, xs, ys, ws):
        box(ax, x, y, w, 40, t, b, ec=c, ts=10)
    arrow(ax, (17.3, 50), (20.7, 50)), arrow(ax, (41.3, 50), (44.7, 50))
    arrow(ax, (59.3, 52), (65.6, 74)), arrow(ax, (59.3, 48), (65.6, 26))
    save(fig, "h07_danh_gia")


def answer_lengths():
    w = lambda x: len(x.split())
    v = jl("data/qa/visr_bench_vi_v2.jsonl").values()
    src = {}
    out = {"VisR-Bench dev": [w(r["answer"]) for r in v if r["split"] == "dev"],
           "VisR-Bench test": [w(r["answer"]) for r in v if r["split"] == "test"]}
    for n, p in (("Train v2", "lora_train_v2"), ("Train v1", "lora_train")):
        rows = [json.loads(x) for x in open(f"data/processed/{p}/train.jsonl", encoding="utf-8")]
        out[n] = [w(r["answer"]) for r in rows]
        src[n] = Counter(r["source"] for r in rows)
    return out, src


def fig_lengths():
    data, src = answer_lengths()
    bins = [(1, 3), (4, 12), (13, 39), (40, 10**6)]
    names = ["1–3 từ", "4–12 từ", "13–39 từ", "từ 40 từ"]
    cols = ["#dfe8f2", "#a9c6e3", "#5f97cb", "#1f4e80"]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    for i, (n, L) in enumerate(data.items()):
        left = 0
        sh = [100 * sum(a <= x <= b for x in L) / len(L) for a, b in bins]
        NUM[f"do_dai {n}"] = {"n": len(L), "trung_vi": st.median(L), "ti_le": [round(x, 1) for x in sh]}
        for k, x in enumerate(sh):
            ax.barh(i, x, left=left, color=cols[k], edgecolor="white", lw=1.5, label=names[k] if i == 0 else None)
            if x >= 3:
                ax.text(left + x / 2, i, vi(x, 0 if x >= 10 else 1), ha="center", va="center", fontsize=9, color="white" if k > 1 else INK)
            left += x
    ax.set_yticks(range(len(data)), list(data))
    ax.set_xlim(0, 100), ax.set_xlabel("Tỉ lệ câu theo số từ của đáp án (%)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False, fontsize=9)
    save(fig, "h08_do_dai_dap_an")

    lab = {"viet_cs_vqa": "Sách tin học", "seavision": "Trang tài liệu SEA-Vision", "viinfographicvqa": "Infographic", "charttablevivqa": "Biểu đồ, bảng",
           "mtvqa_vi": "MTVQA (ảnh cảnh, tài liệu)", "vitextvqa": "ViTextVQA (ảnh cảnh)"}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.9), sharey=True)
    for ax, n in zip(axes, ("Train v1", "Train v2")):
        tot = sum(src[n].values())
        vals = [100 * src[n][k] / tot for k in lab]
        NUM[f"nguon {n}"] = {k: src[n][k] for k in lab}
        ax.barh(range(len(lab)), vals, color=[ORANGE, ORANGE] + [BLUE] * 4, height=.62)
        for i, x in enumerate(vals):
            ax.text(x + .8, i, vi(x, 0), va="center", fontsize=9)
        ax.set_title(f"{n} ({tot:,} câu)".replace(",", "."), fontsize=10.5, loc="left", fontweight="bold")
        ax.set_yticks(range(len(lab)), list(lab.values())), ax.set_xlim(0, 52), ax.set_xlabel("% số câu")
    axes[0].invert_yaxis()
    save(fig, "h09_nguon_train")


def fig_b0():
    visr = jl("data/qa/visr_bench_vi_v2.jsonl")
    g = judged("B0", "dev", "visr_bench_vi")
    groups = {"Theo bộ dữ liệu": [(SET_VI[d].replace("\n", " "), list(judged("B0", "dev", d).values())) for d in SETS],
              "VisR-Bench theo dạng đáp án": [(n, [g[q] for q in g if visr[q]["answer_form"] == k]) for k, n in (("short", "Ngắn"), ("list", "Liệt kê nhiều ý"), ("long", "Dài"))],
              "VisR-Bench theo loại câu hỏi": [(n, [g[q] for q in g if visr[q]["question_type"] == k]) for k, n in (("small_detail", "Chi tiết nhỏ"), ("text", "Văn bản"), ("table", "Bảng"))]}
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 5.6), gridspec_kw={"height_ratios": [4, 3, 3], "hspace": .55})
    for ax, (t, rows) in zip(axes, groups.items()):
        vals = [pct(v) for _, v in rows]
        ax.barh(range(len(rows)), vals, color=BLUE, height=.6)
        for i, ((n, v), x) in enumerate(zip(rows, vals)):
            ax.text(x + 1, i, f"{vi(x)}  ({len(v)} câu)", va="center", fontsize=9)
        ax.set_yticks(range(len(rows)), [n for n, _ in rows]), ax.invert_yaxis()
        ax.set_xlim(0, 110), ax.set_xticks([]), ax.spines["bottom"].set_visible(False)
        ax.set_title(t, fontsize=10.5, loc="left", fontweight="bold")
    save(fig, "h10_b0_yeu_o_dau")


def fig_coverage():
    visr = jl("data/qa/visr_bench_vi_v2.jsonl")
    c5 = jl("results/C5_havc_vi/dev_sweep_s0.45_visr_bench_vi.jsonl")
    G = {b: judged(b, "dev", "visr_bench_vi") for b in ("B0", "B1a", "R", "C5", "O")}
    qs = list(G["B0"])

    def grp(q):
        c = c5[q]["evidence_coverage"]
        return 0 if c >= .999 else (2 if c <= .001 else 1)
    names = ["Hộp chứa trọn\nvùng đáp án", "Hộp chứa\nmột phần", "Hộp trượt\nhẳn"]
    fig, ax = plt.subplots(figsize=(9, 3.7))
    cols = {"B0": "#c4c9d1", "B1a": "#7f8792", "R": "#f0c9a8", "C5": ORANGE, "O": BLUE}
    lab = {"B0": "B0 model gốc", "B1a": "B1a gấp đôi điểm ảnh", "R": "R hộp ngẫu nhiên", "C5": "C5 hộp theo attention", "O": "O hộp đúng đáp án"}
    for k in range(3):
        S = [q for q in qs if grp(q) == k]
        NUM[f"phu {names[k]!r}"] = {"n": len(S)} | {b: round(pct([G[b][q] for q in S]), 1) for b in G}
        for j, b in enumerate(G):
            x = pct([G[b][q] for q in S])
            ax.bar(k + (j - 2) * .165, x, width=.15, color=cols[b], label=lab[b] if k == 0 else None)
            ax.text(k + (j - 2) * .165, x + 1.2, vi(x, 0), ha="center", fontsize=8.5)
        names[k] += f"\n({len(S)} câu)"
    ax.set_xticks(range(3), names), ax.set_ylim(0, 95), ax.set_ylabel("Tỉ lệ đúng (%)")
    ax.legend(ncol=3, frameon=False, fontsize=8.8, loc="upper right")
    save(fig, "h11_phu_bang_chung")


def heat(ax, M, rows, cols, fmt, norm, annotate_color=True):
    ax.imshow(M, cmap=DIV, norm=norm, aspect="auto")
    for i, r in enumerate(M):
        for j, x in enumerate(r):
            if x is None or x != x:
                continue
            ax.text(j, i, fmt(x), ha="center", va="center", fontsize=9.5, color="white" if abs(x) > .72 * norm.vmax else INK)
    ax.set_xticks(range(len(cols)), cols, fontsize=9), ax.set_yticks(range(len(rows)), rows, fontsize=9.5)
    ax.xaxis.tick_top(), ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - .5 for x in range(1, len(cols))], minor=True), ax.set_yticks([y - .5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", lw=2), ax.tick_params(which="minor", length=0)


def sgn(x):
    return ("+" if x > 0.04 else "−" if x < -0.04 else "") + vi(abs(x))


def fig_dev_heat():
    order = ["B1a", "R", "C3", "C4", "C5", "C6 v1", "C7 v1", "C6 v2", "C7 v2"]
    lab = {"B1a": "B1a  nét hơn", "R": "R  crop ngẫu nhiên", "C3": "C3  ViCrop", "C4": "C4  HAVC, head tiếng Anh", "C5": "C5  HAVC, head tiếng Việt",
           "C6 v1": "C6 v1  LoRA 12 layer", "C7 v1": "C7 v1  LoRA 36 layer", "C6 v2": "C6 v2  LoRA 12 layer", "C7 v2": "C7 v2  LoRA 36 layer"}
    base = {d: pct(list(judged("B0", "dev", d).values())) for d in SETS}
    M = [[pct(list(judged(b, "dev", d).values())) - base[d] for d in SETS] for b in order]
    NUM["dev_B0"] = {d: round(base[d], 1) for d in SETS}
    NUM["dev_tang"] = {b: [round(x, 1) for x in r] for b, r in zip(order, M)}
    fig, ax = plt.subplots(figsize=(8.4, 5))
    heat(ax, M, [lab[b] for b in order], [SET_VI[d] + f"\nB0 {vi(base[d])}" for d in SETS], sgn, TwoSlopeNorm(0, -14, 14))
    save(fig, "h12_dev_theo_bo")


def visr_groups(split, order):
    visr = jl("data/qa/visr_bench_vi_v2.jsonl")
    keys = [("answer_form", "short", "Ngắn"), ("answer_form", "list", "Liệt kê"), ("question_type", "small_detail", "Chi tiết\nnhỏ"),
            ("question_type", "text", "Văn bản"), ("question_type", "table", "Bảng")]
    G = {b: judged(b, split, "visr_bench_vi") for b in ["B0"] + order}
    M, cols = [], []
    for b in order:
        M.append([])
        for k, v, n in keys:
            S = [q for q in G["B0"] if visr[q][k] == v]
            M[-1].append(pct([G[b][q] for q in S]) - pct([G["B0"][q] for q in S]))
    for k, v, n in keys:
        S = [q for q in G["B0"] if visr[q][k] == v]
        cols.append(f"{n}\n{len(S)} câu\nB0 {vi(pct([G['B0'][q] for q in S]))}")
    NUM[f"visr_{split}_tang"] = {b: [round(x, 1) for x in r] for b, r in zip(order, M)}
    return M, cols


def fig_types():
    for split, order, name, h in (("dev", ["B1a", "C3", "C4", "C5", "C6 v1", "C7 v1", "C6 v2", "C7 v2"], "h13_dev_theo_loai", 4.7),
                                  ("test", ["B1a", "C4", "C5", "C7 v2"], "h17_test_theo_loai", 3.0)):
        M, cols = visr_groups(split, order)
        fig, ax = plt.subplots(figsize=(8.4, h))
        heat(ax, M, order, cols, sgn, TwoSlopeNorm(0, -28, 28))
        save(fig, name)


def fig_steps():
    fig, ax = plt.subplots(figsize=(8, 3.3))
    mean = lambda f: (pct([r["judge"] for r in jl(f"results/C7_lora_full/dev_v2_{f}_vitextvqa_judge.jsonl").values()]) +
                      pct([r["judge"] for r in jl(f"results/C7_lora_full/dev_v2_{f}_visr_bench_vi_judge.jsonl").values()])) / 2
    for k, c, n, off in (("D", GREEN, "D: loss trung bình theo mẫu", 7), ("DT", GRAY, "DT: loss trung bình theo token", -14)):
        y = [mean(f"{k}_step{s}") for s in (333, 667, 1000)]
        NUM[f"buoc {k}"] = [round(v, 1) for v in y]
        ax.plot([333, 667, 1000], y, color=c, lw=2, marker="o", ms=7, label=n)
        for x, v in zip((333, 667, 1000), y):
            ax.annotate(vi(v), (x, v), textcoords="offset points", xytext=(0, off), ha="center", fontsize=9)
    b = (pct(list(judged("B0", "dev", "vitextvqa").values())) + pct(list(judged("B0", "dev", "visr_bench_vi").values()))) / 2
    ax.axhline(b, color=INK, lw=1, ls="--")
    ax.text(1105, b - .15, f"B0 {vi(b)}", va="top", ha="right", fontsize=9)
    ax.set_xticks([333, 667, 1000]), ax.set_xlim(290, 1110), ax.set_ylim(57, 65)
    ax.set_xlabel("Bước train"), ax.set_ylabel("Trung bình hai bộ\ntiếng Việt, dev (%)")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    save(fig, "h14_buoc_train")


def fig_forest():
    files = [("visr_short", "VisR-Bench đáp án ngắn\n(chỉ số chính)"), ("visr_all", "VisR-Bench mọi dạng"), ("vitextvqa", "ViTextVQA"), ("textvqa", "TextVQA"), ("docvqa", "DocVQA")]
    comps = [("C5", "C4", "C5 so với C4 (chính)", BLUE), ("C5", "B0", "C5 so với B0", ORANGE), ("C5", "B1a", "C5 so với B1a", GRAY), ("C7v2", "B0", "C7 v2 so với B0", GREEN)]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), sharey=True)
    for ax, (b, a, t, c) in zip(axes, comps):
        for i, (f, _) in enumerate(files):
            d = json.load(open(f"results/stats/test_{f}.json", encoding="utf-8"))
            r = next(x for x in [d["primary"]] + d["secondary"] if x["B"] == b and x["A"] == a)["metrics"]["judge"]
            m, (lo, hi) = r["bootstrap"]["diff"] * 100, [100 * v for v in r["bootstrap"]["ci95"]]
            sig = r.get("p_holm", r["mcnemar"]["p"]) < .05
            ax.plot([lo, hi], [i, i], color=c, lw=2.2)
            ax.plot(m, i, "o", ms=8, color=c, mfc=c if sig else "white", mew=1.8)
            ax.text(m, i - .27, sgn(m), ha="center", fontsize=8.8, zorder=5,
                    bbox={"fc": "white", "ec": "none", "pad": .6})
        ax.axvline(0, color="#59606b", lw=1)
        ax.set_title(t, fontsize=10, fontweight="bold"), ax.set_xlim(-8, 13), ax.set_xlabel("điểm %")
        ax.set_yticks(range(len(files)), [n for _, n in files], fontsize=9)
    axes[0].set_ylim(4.5, -.6)
    save(fig, "h15_test_kiem_dinh")


def fig_reference():
    def m(model, mode, d="visr_bench_vi"):
        return pct([r["judge"] for r in jl(f"results/REF_models/dev_{model}_{mode}_{d}_judge.jsonl").values()])
    pairs = [("InternVL2.5-1B → Vintern-1B", "internvl-1b", "vintern-1b"), ("Qwen2-VL-2B → EraX-2B", "qwen2vl-2b", "erax-2b"), ("Qwen2-VL-7B → EraX-7B", "qwen2vl-7b", "erax-7b")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    rows = [(n, m(a, "author"), m(b, "author")) for n, a, b in pairs]
    P = lambda b: pct(list(judged(b, "dev", "visr_bench_vi").values()))
    rows += [("Qwen2.5-VL-3B → C7 v2 (LoRA của đồ án)", P("B0"), P("C7 v2")), ("Qwen2.5-VL-3B → C5 (crop, không train)", P("B0"), P("C5"))]
    NUM["tham_chieu_visr_dev"] = {n: [round(a, 1), round(b, 1)] for n, a, b in rows}
    for i, (n, a, b) in enumerate(rows):
        c = GREEN if i < 3 else ORANGE
        ax.plot([a, b], [i, i], color=c, lw=2.5, alpha=.5)
        ax.plot(a, i, "o", ms=8, color="white", mec=GRAY, mew=1.8), ax.plot(b, i, "o", ms=9, color=c)
        ax.text(a - 1.3, i, vi(a), ha="right", va="center", fontsize=9), ax.text(b + 1.3, i, vi(b), ha="left", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]), ax.invert_yaxis(), ax.set_xlim(4, 73)
    ax.set_xlabel("Tỉ lệ đúng trên VisR-Bench dev (%). Vòng rỗng: bản gốc; vòng đặc: sau khi can thiệp")
    save(fig, "h16_tham_chieu")


def fig_overlap():
    def iou(a, b):
        w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
    same_box = same_ans = same_j = n = 0
    for d in SETS:
        a, b = jl(f"results/C4_havc_en/test_sweep_s0.45_{d}.jsonl"), jl(f"results/C5_havc_vi/test_sweep_s0.45_{d}.jsonl")
        ja, jb = judged("C4", "test", d), judged("C5", "test", d)
        for q in a:
            n += 1
            same_box += iou(a[q]["bbox"], b[q]["bbox"]) == 1
            same_ans += a[q]["pred"] == b[q]["pred"]
            same_j += ja[q] == jb[q]
    NUM["trung_C4_C5_test"] = {"n": n, "cung_hop": same_box, "cung_tra_loi": same_ans, "cung_dung_sai": same_j}
    vals = [("Trùng danh sách head\n(33 trên 35 head của C4)", 100 * 33 / 35), ("Cắt đúng cùng một hộp", 100 * same_box / n), ("Trả lời giống hệt từng ký tự", 100 * same_ans / n), ("Cùng đúng hoặc cùng sai", 100 * same_j / n)]
    fig, ax = plt.subplots(figsize=(8, 2.5))
    for i, (t, x) in enumerate(vals):
        ax.barh(i, 100, color="#edf0f4", height=.55), ax.barh(i, x, color=BLUE, height=.55)
        ax.text(101, i, vi(x) + "%", va="center", fontsize=9.5)
    ax.set_yticks(range(4), [t for t, _ in vals]), ax.invert_yaxis(), ax.set_xticks([]), ax.set_xlim(0, 112)
    ax.spines["bottom"].set_visible(False)
    save(fig, "h18_trung_c4_c5")


def more_numbers():
    for split in ("dev", "test"):
        for d in ("vitextvqa", "textvqa", "docvqa", "visr_bench_vi"):
            a, b = jl(f"results/B0_base/{split}_{d}.jsonl"), jl(f"results/B1_preproc/{split}_b1a_{d}.jsonl")
            small = sum(r["image_size"][0] * r["image_size"][1] <= 1024 * 784 for r in a.values())
            NUM[f"anh_nho_hon_tran {split} {d}"] = [small, len(a), "tra loi trung B0-B1a", sum(a[q]["pred"] == b[q]["pred"] for q in a)]


def find_key(x, k):
    """Giá trị đầu tiên của khóa k trong dict lồng nhau."""
    if isinstance(x, dict):
        if k in x:
            return x[k]
        for v in x.values():
            if (r := find_key(v, k)) is not None:
                return r
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    NUM["c6_layers"] = find_key(json.load(open("results/C6_lora_heads/c6_v2_D/train_config.json", encoding="utf-8")), "layers")
    for f in (fig_roadmap, fig_datasets, fig_resolution, fig_vlm, fig_crop, fig_lora, fig_eval, fig_lengths, fig_b0, fig_coverage,
              fig_dev_heat, fig_types, fig_steps, fig_forest, fig_reference, fig_overlap, more_numbers):
        f()
    (OUT / "so_lieu.json").write_text(json.dumps(NUM, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(NUM, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()

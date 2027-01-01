"""Hình (PDF vector) và bảng (LaTeX) cho bài báo docs/paper/, sinh thẳng từ file kết quả đã lưu.

Chạy từ gốc repo:
    python -X utf8 -m src.eval.paper_assets                # mọi hình và bảng
    python -X utf8 -m src.eval.paper_assets fig_teaser     # chỉ các hàm nêu tên
Hình vẽ đúng khổ in của template CVPR (một cột 3,25 in; hai cột 6,875 in) nên cỡ chữ trong hình là cỡ chữ thật.
Script chỉ đọc kết quả, không chọn cấu hình nào. Các số dùng trong lời văn được ghi vào docs/paper/numbers.json.
"""

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from src.eval import final_report_figures as V
from src.eval import final_report_figures_en as E  # dùng attention_maps, draw_map, visr_page; đặt rcParams nên import trước
from src.eval.final_report_figures import SETS, jl, judged, pct

ROOT = Path("docs/paper")
FIG, TAB = ROOT / "fig", ROOT / "tab"
COL, FULL = 3.25, 6.875
BLUE, ORANGE, GREEN, DARK, MID, LIGHT = "#2b5c8a", "#c0652a", "#1b7a1b", "#4d4d4d", "#9a9a9a", "#d9d9d9"
NAME = {"B0": "Base", "B1a": r"2$\times$ pixels", "R": "Random crop", "C3": "ViCrop", "C4": "HAVC-En", "C5": "HAVC-Vi", "O": "Oracle crop",
        "C6 v1": "LoRA-12", "C7 v1": "LoRA-36", "C6 v2": "LoRA-12", "C7 v2": "LoRA-36", "C7v2": "LoRA-36", "VIN": "Vintern-3B"}
PLAIN = NAME | {"B1a": "2× pixels"}
TEASER = "1225fe01034696face7a22142703a29c_p2_v6"  # câu dev: phím * hay phím #
NUM = {}
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlepad": 4})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", dpi=300, facecolor="white")
    plt.close(fig)
    print("ghi", name)


def table(name, lines):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("% Sinh bằng src/eval/paper_assets.py, không sửa tay.\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("ghi", name)


def canvas(w, h):
    """Trục tọa độ tính bằng inch."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w), ax.set_ylim(0, h), ax.axis("off")
    return fig, ax


def frame(ax, e, **kw):
    ax.add_patch(Rectangle((e[0], e[2]), e[1] - e[0], e[3] - e[2], fill=False, **({"ec": "black", "lw": .6, "zorder": 6} | kw)))


def box_on(ax, e, size, b, **kw):
    """Vẽ hộp b (điểm ảnh, gốc trên trái) lên ảnh cỡ size đặt ở khung e = (x0, x1, y0, y1)."""
    kx, ky = (e[1] - e[0]) / size[0], (e[3] - e[2]) / size[1]
    ax.add_patch(Rectangle((e[0] + b[0] * kx, e[3] - b[3] * ky), (b[2] - b[0]) * kx, (b[3] - b[1]) * ky, fill=False, **({"lw": 1.2, "zorder": 5} | kw)))


def model_size(w, h, max_pixels, f=28):
    """Cỡ ảnh thật sự vào model: làm tròn theo bội số của 28 như smart_resize của Qwen2.5-VL."""
    W, H = round(w / f) * f, round(h / f) * f
    if W * H > max_pixels:
        b = (w * h / max_pixels) ** .5
        W, H = int(w / b // f) * f, int(h / b // f) * f
    return W, H


def view(img, region, max_pixels, crop=None):
    """Vùng chữ region như model nhìn thấy: từ cả trang, hoặc từ vùng cắt crop đã phóng to."""
    x0, y0 = (crop[0], crop[1]) if crop else (0, 0)
    src = img.crop(crop) if crop else img
    w, h = src.size
    if crop:
        r = (max_pixels / (w * h)) ** .5
        w2, h2 = model_size(round(w * r), round(h * r), max_pixels)
    else:
        w2, h2 = model_size(w, h, max_pixels)
    s = src.resize((w2, h2), Image.BICUBIC)
    kx, ky = w2 / w, h2 / h
    return s.crop((round((region[0] - x0) * kx), round((region[1] - y0) * ky), round((region[2] - x0) * kx), round((region[3] - y0) * ky))), (w2, h2)


# ---- hình ----
def fig_teaser():
    r = jl("data/qa/visr_bench_vi_v2.jsonl")[TEASER]
    img = Image.open(V.find_visr_image(r["image"])).convert("RGB")
    bb = {b: jl(f"results/{p}/dev_sweep_s0.45_visr_bench_vi.jsonl")[TEASER]["bbox"] for b, p in (("C3", "C3_vicrop"), ("C4", "C4_havc_en"), ("C5", "C5_havc_vi"))}
    g = {b: judged(b, "dev", "visr_bench_vi")[TEASER] for b in ("B0", "B1a", "C3", "C4", "C5", "C7 v2")}
    assert bb["C4"] == bb["C5"] and g == {"B0": 0, "B1a": 1, "C3": 0, "C4": 1, "C5": 1, "C7 v2": 0}, (bb, g)
    page = img.crop((120, 0, 1700, 2000))  # bỏ lề trái và chân trang
    sh = lambda b: (b[0] - 120, b[1], b[2] - 120, b[3])
    W, H = COL, 2.24
    fig, ax = canvas(W, H)
    w = 1.5
    h = w * page.height / page.width
    e = (0.02, 0.02 + w, H - .02 - h, H - .02)
    ax.imshow(page, extent=e, aspect="auto", zorder=1), frame(ax, e)
    box_on(ax, e, page.size, sh(bb["C3"]), ec=ORANGE, ls="--"), box_on(ax, e, page.size, sh(bb["C5"]), ec=BLUE, lw=1.5)
    box_on(ax, e, page.size, sh(r["evidence_bbox"][0]), ec=GREEN, lw=1)
    tag = dict(fontsize=7.5, zorder=8, bbox={"fc": "white", "ec": "none", "pad": .8})
    ax.text(.24, e[3] - .1, "HAVC (En = Vi)", color=BLUE, va="center", **tag)
    ax.text(1.0, e[2] + .17, "ViCrop", color=ORANGE, va="center", **tag)
    reg = (462, 430, 900, 500)
    y = H - .02
    for lab, c in (("Base: whole page, 1,024 tokens", None), ("HAVC: enlarged crop", bb["C5"])):
        v, size = view(img, reg, 1024 * 784, c)
        vh = 1.6 * (reg[3] - reg[1]) / (reg[2] - reg[0])
        ax.text(1.62, y - .07, lab, fontsize=8, va="center")
        ex = (1.62, 3.22, y - .15 - vh, y - .15)
        ax.imshow(v, extent=ex, aspect="auto", interpolation="nearest", zorder=1), frame(ax, ex)
        NUM[f"teaser {lab}"] = {"ca_anh": size, "vung": v.size}
        y = ex[2] - .06
    ax.text(1.62, y - .05, "Q: How do I unlock with a code?", fontsize=8, va="center", style="italic")
    ax.text(1.62, y - .2, "Gold: enter the code, press  *", fontsize=8, va="center", style="italic")
    ax.text(.02, e[2] - .1, "Green box: annotated evidence", fontsize=8, va="center")
    for i, (n, a, ok) in enumerate((("Base", "press  #", 0), ("2× pixels", "press  *", 1), ("ViCrop", "press  #", 0), ("HAVC-En", "press  *", 1),
                                    ("HAVC-Vi", "press  *", 1), ("LoRA-36", "press  #", 0))):
        yy = y - .4 - i * .138
        ax.text(1.62, yy, n, fontsize=8, va="center", fontweight="bold" if ok else "normal")
        ax.text(2.28, yy, a, fontsize=8, va="center")
        ax.text(3.22, yy, "correct" if ok else "wrong", fontsize=8, va="center", ha="right", color=GREEN if ok else ORANGE)
    save(fig, "teaser")


def fig_pipeline():
    r, img = E.visr_page()
    m3, mh = E.attention_maps()
    rows = {b: jl(f"results/{p}/dev_sweep_s0.45_visr_bench_vi.jsonl")[E.PAGE] for b, p in (("C3", "C3_vicrop"), ("C4", "C4_havc_en"), ("C5", "C5_havc_vi"))}
    maps = {"C3": m3[E.PAGE], "C4": mh[E.PAGE + "__C4"], "C5": mh[E.PAGE + "__C5"]}
    W, H, w = FULL, 2.42, 1.13
    fig, ax = canvas(W, H)
    h = w * img.height / img.width
    y0 = .46
    xs = [.02, 1.62, 2.87, 4.12, 5.72]
    ext = lambda x: (x, x + w, y0, y0 + h)
    ax.imshow(img, extent=ext(xs[0]), aspect="auto", zorder=1), frame(ax, ext(xs[0]))
    for b, x in zip(("C3", "C4", "C5"), xs[1:4]):
        E.draw_map(ax, img, maps[b], rows[b]["bbox"], ext(x), 1.5), frame(ax, ext(x))
        for ev in r["evidence_bbox"]:
            box_on(ax, ext(x), img.size, ev, ec=GREEN, ls="--", lw=1.1)
    top = y0 + h + .1
    for x, t in zip(xs, ("Page + question", "ViCrop", "HAVC-En", "HAVC-Vi", "Page + enlarged crop")):
        ax.text(x + w / 2, top, t, ha="center", va="center", fontsize=9, fontweight="bold")
    for x, t in zip(xs, ("First pass: read the\nattention to the image", "Mean of all heads in\none layer, relative to a\ngeneric question", "8 of 35 heads selected\non English text", "8 of 44 heads selected\non Vietnamese text", "Second pass: generate\nthe answer")):
        ax.text(x + w / 2, y0 - .06, t, ha="center", va="top", fontsize=8, linespacing=1.1)
    s = .5
    x = xs[4]
    e1 = (x, x + s, y0 + h - s * img.height / img.width, y0 + h)
    ax.imshow(img, extent=e1, aspect="auto", zorder=1), frame(ax, e1)
    e2 = (x + w - .98, x + w, y0, y0 + .98)
    ax.imshow(img.crop(rows["C5"]["bbox"]), extent=e2, aspect="auto", zorder=2), frame(ax, e2, ec=BLUE, lw=1.2)
    ym = y0 + h / 2
    for a, b in ((xs[0] + w + .06, xs[1] - .06), (xs[3] + w + .06, xs[4] - .06)):
        ax.annotate("", xy=(b, ym), xytext=(a, ym), arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.35", color="black", lw=.9, shrinkA=0, shrinkB=0, mutation_scale=10))
    save(fig, "pipeline")


def fig_heads():
    from src.diagnosis.analyze_heads import hits, load
    fig, ax = plt.subplots(figsize=(COL, 1.62), layout="constrained")
    for n, p, c, ls, mk in (("English text", "results/C4_havc_en/diagnosis_en.npz", BLUE, "-", "o"), ("Vietnamese text", "results/C5_havc_vi/diagnosis_vi.npz", ORANGE, "--", "s")):
        d = load(p)
        y = hits(d)[d["correct"].astype(bool)].mean(0).max(1)
        NUM[f"head tot nhat {n}"] = [int(y.argmax()), round(float(y.max()), 3)]
        ax.plot(range(len(y)), y, color=c, ls=ls, marker=mk, ms=2.6, lw=1, label=n)
    ax.axhline(.01, color=DARK, lw=.6, ls=":"), ax.text(22, .04, "chance", fontsize=8, ha="center")
    ax.set_xlabel("Layer"), ax.set_ylabel("Hit rate of best head"), ax.set_ylim(0, 1.2), ax.set_yticks([0, .25, .5, .75, 1]), ax.set_xlim(-.5, 35.5)
    ax.legend(frameon=False, loc="upper center", ncol=2, handlelength=2.4, columnspacing=1.6, borderaxespad=0)
    save(fig, "heads")


STATS = ["visr_short", "visr_all", "vitextvqa", "textvqa", "docvqa"]


def stat(f):
    return json.load(open(f"results/stats/test_{f}.json", encoding="utf-8"))


def comp(d, b, a):
    return next(x for x in [d["primary"]] + d["secondary"] if x["B"] == b and x["A"] == a)["metrics"]["judge"]


def fig_forest():
    lab = ["VisR-Vi, short\n(primary metric)", "VisR-Vi, all", "ViTextVQA", "TextVQA", "DocVQA"]
    comps = [("C5", "C4", "HAVC-Vi − HAVC-En\n(primary comparison)"), ("C5", "B0", "HAVC-Vi − Base\n"), ("C5", "B1a", "HAVC-Vi − 2× pixels\n"), ("C7v2", "B0", "LoRA-36 − Base\n")]
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.95), layout="constrained", sharey=True)
    for ax, (b, a, t) in zip(axes, comps):
        for i, f in enumerate(STATS):
            r = comp(stat(f), b, a)
            m, (lo, hi) = r["bootstrap"]["diff"] * 100, [100 * v for v in r["bootstrap"]["ci95"]]
            sig = r.get("p_holm", r["mcnemar"]["p"]) < .05
            ax.plot([lo, hi], [i, i], color="black", lw=1), ax.plot(m, i, "o", ms=4.5, mec="black", mfc="black" if sig else "white", mew=.8, zorder=3)
            ax.text(17.6, i, E.sgn(m), ha="right", va="center", fontsize=8)
        ax.axvline(0, color=MID, lw=.7, zorder=0), ax.set_title(t, fontsize=8.5), ax.set_xlim(-8, 18), ax.set_xticks((-5, 0, 5, 10))
        ax.set_yticks(range(5), lab)
    axes[0].set_ylim(4.5, -.5), fig.supxlabel("Difference in accuracy (percentage points)", fontsize=8)
    save(fig, "forest")


def fig_coverage():
    c5 = jl("results/C5_havc_vi/dev_sweep_s0.45_visr_bench_vi.jsonl")
    G = {b: judged(b, "dev", "visr_bench_vi") for b in ("B0", "B1a", "R", "C5", "O")}
    grp = lambda q: 0 if (c := c5[q]["evidence_coverage"]) >= .999 else (2 if c <= .001 else 1)
    names = ["All evidence\ninside", "Part of it\ninside", "None\ninside"]
    sty = {"B0": ("white", None), "B1a": (LIGHT, None), "R": ("white", "//////"), "C5": (BLUE, None), "O": (DARK, None)}
    fig, ax = plt.subplots(figsize=(COL, 1.98), layout="constrained")
    for k in range(3):
        S = [q for q in G["B0"] if grp(q) == k]
        NUM[f"phu {k}"] = {"n": len(S)} | {b: round(pct([G[b][q] for q in S]), 1) for b in G} | {f"{b}_dung": sum(G[b][q] for q in S) for b in G}
        for j, b in enumerate(G):
            x, (c, hat) = pct([G[b][q] for q in S]), sty[b]
            ax.bar(k + (j - 2) * .175, x, width=.16, color=c, ec="black", lw=.5, hatch=hat, label=PLAIN[b] if k == 0 else None)
            ax.text(k + (j - 2) * .175, x + 1.3, f"{x:.0f}", ha="center", fontsize=7.5)
        names[k] += f" (n = {len(S)})"
    ax.set_xticks(range(3), names), ax.set_ylim(0, 88), ax.set_ylabel("Accuracy (%)"), ax.tick_params(axis="x", length=0)
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="outside upper center", frameon=False, columnspacing=1.2, handletextpad=.4, handlelength=1.4, borderaxespad=0)
    save(fig, "coverage")


def fig_lengths():
    data, src = V.answer_lengths()
    NUM["nguon"] = {n: dict(c) for n, c in src.items()}
    bins, names = [(1, 3), (4, 12), (13, 39), (40, 10**6)], ["1–3", "4–12", "13–39", "≥ 40 words"]
    cols = ["#f2f2f2", "#c4c4c4", "#858585", "#333333"]
    lab = {"Train v1": "Train, Short set", "Train v2": "Train, Mixed set", "VisR-Bench dev": "VisR-Vi dev", "VisR-Bench test": "VisR-Vi test"}
    fig, ax = plt.subplots(figsize=(COL, 1.42), layout="constrained")
    for i, n in enumerate(lab):
        L = data[n]
        sh, left = [100 * sum(a <= x <= b for x in L) / len(L) for a, b in bins], 0
        NUM[f"do_dai {n}"] = {"n": len(L), "trung_vi": st.median(L), "ti_le": [round(x, 1) for x in sh], "tu_13": round(sum(sh[2:]), 1)}
        for k, x in enumerate(sh):
            ax.barh(i, x, left=left, color=cols[k], ec="black", lw=.5, height=.68, label=names[k] if i == 0 else None)
            if x >= 5:
                ax.text(left + x / 2, i, f"{x:.0f}", ha="center", va="center", color="white" if k > 1 else "black")
            left += x
    ax.set_yticks(range(len(lab)), list(lab.values())), ax.invert_yaxis(), ax.set_xlim(0, 100), ax.set_xlabel("Share of gold answers by length (%)")
    fig.legend(*ax.get_legend_handles_labels(), ncol=4, loc="outside upper center", frameon=False, columnspacing=1, handletextpad=.4, handlelength=1.2, borderaxespad=0)
    save(fig, "lengths")


# ---- bảng ----
def f1(x):
    return f"{x:.1f}"


def signed(x):
    return ("$+$" if x > .04 else "$-$" if x < -.04 else "") + f"{abs(x):.1f}"


def best(vals, fmt=f1, skip=()):
    """In đậm giá trị lớn nhất (kể cả bằng nhau sau làm tròn), trừ các dòng trong skip."""
    m = max(round(v, 1) for i, v in enumerate(vals) if i not in skip)
    return [f"\\textbf{{{fmt(v)}}}" if round(v, 1) == m and i not in skip else fmt(v) for i, v in enumerate(vals)]


def tab_test():
    S = {f: stat(f)["means"] for f in STATS}
    bs = ["B0", "B1a", "C4", "C5", "C7v2", "VIN"]
    cols = [("visr_short", "judge"), ("visr_short", "em"), ("visr_short", "f1"), ("visr_all", "judge"), ("vitextvqa", "judge"), ("textvqa", "judge"), ("docvqa", "judge")]
    M = [best([100 * S[f][b][m] for b in bs], skip=(5,)) for f, m in cols]
    sec = {"B0": "3.5", "B1a": "5.2", "C4": "8.5", "C5": "8.5", "C7v2": "3.2", "VIN": "--"}
    tr = {"C7v2": r"\checkmark", "VIN": r"\checkmark"}
    L = []
    for i, b in enumerate(bs):
        if b == "VIN":
            L.append(r"\midrule")
        L.append(" & ".join([NAME[b] + (r" \cite{doan2024vintern} (ref.)" if b == "VIN" else ""), tr.get(b, "")] + [c[i] for c in M] + [sec[b]]) + r" \\")
    table("test_body", L)
    NUM["test"] = {b: {f"{f}/{m}": round(100 * S[f][b][m], 1) for f, m in cols} for b in bs}


def tab_secondary():
    q, c = stat("visr_short"), stat("visr_short_cluster")
    L = []
    for b, a in (("C5", "C4"), ("C4", "B0"), ("C5", "B0"), ("C7v2", "B0"), ("C4", "B1a"), ("C5", "B1a"), ("C7v2", "B1a"), ("C7v2", "C5")):
        r, k = comp(q, b, a), comp(c, b, a)
        ci = lambda z: "[" + ", ".join(signed(100 * v) for v in z["bootstrap"]["ci95"]) + "]"
        p = r.get("p_holm", r["mcnemar"]["p"])
        ps = "1.00" if p > .995 else f"{p:.2f}" if p >= .05 else f"\\textbf{{{p:.3f}}}"
        m = r["mcnemar"]
        L.append(f"{NAME[b]} $-$ {NAME[a]} & {signed(100 * r['bootstrap']['diff'])} & {ci(r)} & {ci(k)} & {m['only_B_correct']}\\,/\\,{m['only_A_correct']} & {ps}" + r" \\")
        if (b, a) == ("C5", "C4"):
            L.append(r"\midrule")
        NUM[f"cum {b}-{a}"] = {"p_bootstrap_cum": round(k["bootstrap"]["p"], 3)}
    ps = sorted((k["metrics"]["judge"]["bootstrap"]["p"], f"{k['B']}-{k['A']}") for k in c["secondary"])
    run, out = 0, {}
    for i, (p, n) in enumerate(ps):  # Holm trên p bootstrap theo tài liệu, để nói rõ mức ý nghĩa khi lấy mẫu theo tài liệu
        run = max(run, min(1, (len(ps) - i) * p))
        out[n] = round(run, 3)
    NUM["holm_theo_tai_lieu"] = out
    table("secondary_body", L)


def tab_dev():
    bs = ["B0", "B1a", "R", "C3", "C4", "C5", "O", "C6 v1", "C7 v1", "C6 v2", "C7 v2"]
    G = {b: {d: judged(b, "dev", d) for d in SETS} for b in bs}
    cov = {}
    for b, p in (("R", "R_random_crop/dev_"), ("C3", "C3_vicrop/dev_sweep_s0.45_"), ("C4", "C4_havc_en/dev_sweep_s0.45_"), ("C5", "C5_havc_vi/dev_sweep_s0.45_")):
        cov[b] = 100 * st.mean(r["evidence_coverage"] for r in jl(f"results/{p}visr_bench_vi.jsonl").values())
    NUM["phu_trung_binh"] = {b: round(x, 1) for b, x in cov.items()}
    sub = {"C6 v1": "Short", "C7 v1": "Short", "C6 v2": "Mixed", "C7 v2": "Mixed"}
    val = {b: {d: pct(list(G[b][d].values())) for d in SETS if G[b][d]} for b in bs}
    real = [b for b in bs if b != "O"]
    top = {d: max(round(val[b][d], 1) for b in real) for d in SETS}
    L = []
    for b in bs:
        cells = []
        for d in SETS:
            x = val[b].get(d)
            cells.append("--" if x is None else f"\\textbf{{{x:.1f}}}" if b != "O" and round(x, 1) == top[d] else f1(x))
        if all(G[b][d] for d in SETS):
            a = [(G["B0"][d][q], G[b][d][q]) for d in SETS for q in G["B0"][d]]
            allv, fx = pct([y for _, y in a]), (sum(x < y for x, y in a), sum(x > y for x, y in a))
            NUM[f"dev {b}"] = {"tat_ca": round(allv, 1), "sua_hong": fx}
            tail = [f"\\textbf{{{allv:.1f}}}" if b == "C5" else f1(allv), "--" if b == "B0" else f"{fx[0]}\\,/\\,{fx[1]}"]
        else:
            tail = ["--", "--"]
        NUM.setdefault(f"dev {b}", {})["visr_dung"] = sum(G[b]["visr_bench_vi"].values())
        c = f"{cov[b]:.0f}" if b in cov else "100" if b == "O" else "--"
        L.append(" & ".join([NAME[b] + (f" ({sub[b]})" if b in sub else "")] + cells + tail + [c]) + r" \\")
        if b in ("B1a", "O"):
            L.append(r"\midrule")
    assert max(NUM[f"dev {b}"].get("tat_ca", 0) for b in real) == NUM["dev C5"]["tat_ca"]
    table("dev_body", L)


def tab_forms():
    """LoRA-36 và HAVC-Vi theo dạng đáp án trên test; số từ trung vị của câu trả lời."""
    v = jl("data/qa/visr_bench_vi_v2.jsonl")
    P = {"B0": "results/B0_base/test_visr_bench_vi.jsonl", "B1a": "results/B1_preproc/test_b1a_visr_bench_vi.jsonl", "C5": "results/C5_havc_vi/test_sweep_s0.45_visr_bench_vi.jsonl", "C7 v2": "results/C7_lora_full/test_v2_D_step333_visr_bench_vi.jsonl"}
    L = []
    for k, n in (("short", "Short"), ("list", "List"), ("long", "Long")):
        S = [q for q in v if v[q]["split"] == "test" and v[q]["answer_form"] == k]
        acc = {b: pct([judged(b, "test", "visr_bench_vi")[q] for q in S]) for b in P}
        words = {b: st.median(len(jl(P[b])[q]["pred"].split()) for q in S) for b in ("B0", "C7 v2")}
        gold = st.median(len(v[q]["answer"].split()) for q in S)
        NUM[f"test_dang {k}"] = {"n": len(S), **{b: round(x, 1) for b, x in acc.items()}, "tu": words, "tu_dap_an": gold}
        L.append(" & ".join([n, str(len(S))] + [f1(acc[b]) for b in P] + [f"{gold:.0f}", f"{words['B0']:.0f}", f"{words['C7 v2']:.0f}"]) + r" \\")
    table("forms_body", L)


def tab_overlap():
    n = same = ans = jd = vn = vs = 0
    for d in SETS:
        a, b = jl(f"results/C4_havc_en/test_sweep_s0.45_{d}.jsonl"), jl(f"results/C5_havc_vi/test_sweep_s0.45_{d}.jsonl")
        ja, jb = judged("C4", "test", d), judged("C5", "test", d)
        for q in a:
            n, same, ans, jd = n + 1, same + (a[q]["bbox"] == b[q]["bbox"]), ans + (a[q]["pred"] == b[q]["pred"]), jd + (ja[q] == jb[q])
            if d == "visr_bench_vi":
                vn, vs = vn + 1, vs + (a[q]["bbox"] == b[q]["bbox"])
    NUM["trung_test"] = {"n": n, "hop": same, "tra_loi": ans, "dung_sai": jd, "visr": [vn, vs]}
    f = lambda x: f"{x:,} of {n:,} & {100 * x / n:.1f}\\%" + r" \\"
    table("overlap_body", [r"En-selected heads also in the Vi set & 33 of 35 & 94.3\% \\", "Identical crop box & " + f(same), "Identical answer string & " + f(ans), "Same verdict & " + f(jd)])


def tab_other():
    """Các so sánh phụ có ý nghĩa ở ngoài chỉ số chính (phụ lục)."""
    L = []
    for f, n in (("visr_all", "VisR-Vi, all"), ("vitextvqa", "ViTextVQA"), ("textvqa", "TextVQA"), ("docvqa", "DocVQA")):
        d = stat(f)
        for x in d["secondary"]:
            r = x["metrics"]["judge"]
            if r["p_holm"] < .05:
                p = "$<$0.001" if r["p_holm"] < .001 else f"{r['p_holm']:.3f}"
                L.append(f"{n} & {NAME[x['B']]} $-$ {NAME[x['A']]} & {signed(100 * r['bootstrap']['diff'])} & [" + ", ".join(signed(100 * v) for v in r["bootstrap"]["ci95"]) + f"] & {p}" + r" \\")
    table("other_body", L)


def tab_reference():
    """Mọi model tham chiếu trên dev (chỉ Vintern-3B có test). Câu judge không có kết luận (1 câu, EraX-2B ở TextVQA) tính là sai."""
    SET = ("visr_bench_vi", "vitextvqa", "textvqa", "docvqa")
    form = {r["qid"]: r["answer_form"] for r in jl("data/qa/visr_bench_vi_v2.jsonl").values()}
    ref = lambda k, mode="author": {d: {q: bool(r["judge"]) for q, r in jl(f"results/REF_models/dev_{k}_{mode}_{d}_judge.jsonl").items()} for d in SET}
    ours = lambda b: {d: judged(b, "dev", d) for d in SET}
    score = lambda V: [pct(list(V[d].values())) for d in SET]
    byform = lambda V: [pct([v for q, v in V["visr_bench_vi"].items() if form[q] == f]) for f in ("short", "list")]
    G = [[(r"InternVL2.5-1B \cite{chen2024internvl25}", ref("internvl-1b"), "internvl-1b"), (r"Vintern-1B \cite{doan2024vintern}", ref("vintern-1b"), "vintern-1b")],
         [(r"Qwen2-VL-2B \cite{wang2024qwen2vl}", ref("qwen2vl-2b"), "qwen2vl-2b"), (r"EraX-2B \cite{erax2024}", ref("erax-2b"), "erax-2b")],
         [(r"Qwen2-VL-7B \cite{wang2024qwen2vl}", ref("qwen2vl-7b"), "qwen2vl-7b"), (r"EraX-7B \cite{erax2024}", ref("erax-7b"), "erax-7b")],
         [(r"Vintern-3B \cite{doan2024vintern}", ref("vintern-3b"), "vintern-3b")],
         [("Base (Qwen2.5-VL-3B)", ours("B0"), None)] + [(NAME[b], ours(b), None) for b in ("B1a", "C5", "C7 v2")]]
    best = [max(c) for c in zip(*(score(V) for g in G for _, V, _ in g))]
    L = []
    B = lambda x, m: rf"\textbf{{{x:.1f}}}" if abs(x - m) < 1e-9 else f"{x:.1f}"
    fb = [max(c) for c in zip(*(byform(V) for g in G for _, V, _ in g))]
    total = lambda V: pct([v for d in SET for v in V[d].values()])
    tb = max(total(V) for g in G for _, V, _ in g)
    for g in G:
        base = score(g[0][1])
        for i, (n, V, k) in enumerate(g):
            s = score(V)
            c = [B(x, m) + " & " + (signed(x - y) if i else "") for x, y, m in zip(s, base, best)]
            c = [f"{score(ref(k, 'same'))[0]:.1f}" if k else B(s[0], best[0]), c[0]] + [B(x, m) for x, m in zip(byform(V), fb)] + c[1:] + [B(total(V), tb)]
            L.append((r"\hspace{.6em}$\rightarrow$ " if i else "") + n + " & " + " & ".join(c) + r" \\" + ("\n" + r"\midrule" if i == len(g) - 1 and g is not G[-1] else ""))
    table("reference_body", L)


ALL = (fig_teaser, fig_pipeline, fig_heads, fig_forest, fig_coverage, fig_lengths, tab_test, tab_secondary, tab_dev, tab_forms, tab_overlap, tab_other, tab_reference)


def main():
    if len(sys.argv) > 1:
        for n in sys.argv[1:]:
            globals()[n]()
        print(json.dumps(NUM, ensure_ascii=False))
        return
    for f in ALL:
        f()
    (ROOT / "numbers.json").write_text(json.dumps(NUM, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(NUM, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

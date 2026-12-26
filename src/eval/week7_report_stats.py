"""Bảng số và hình của báo cáo tuần 7 (docs/Bao_cao_Tuan_7_Do_an_2.md). Chỉ dùng dev, chỉ mô tả.

    python -X utf8 -m src.eval.week7_report_stats            # in bảng, ghi docs/img/bao_cao_tuan_7_hinh*.png

Câu vừa sửa nhãn (data/qa/visr_bench_vi_v2_gold_fixes.json) chưa được chấm judge lại thì dùng phán quyết trên nhãn cũ và
in cảnh báo; mỗi nhánh lệch nhiều nhất 1 câu.
"""

import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.crop.run_dev import DATASETS, read_jsonl
from src.eval.judge import item_key
from src.eval.stats import JUDGE_SELECTION, load_judge_labels, mcnemar_exact

F = {
    "B0": "B0_base/dev_{d}.jsonl", "B1a": "B1_preproc/dev_b1a_{d}.jsonl", "R": "R_random_crop/dev_{d}.jsonl",
    "C3": "C3_vicrop/dev_sweep_s0.45_{d}.jsonl", "C4": "C4_havc_en/dev_sweep_s0.45_{d}.jsonl",
    "C5": "C5_havc_vi/dev_sweep_s0.45_{d}.jsonl",
    "C6v1": "C6_lora_heads/dev_step829_{d}.jsonl", "C7v1": "C7_lora_full/dev_step829_{d}.jsonl",
    "C6v2": "C6_lora_heads/dev_v2_D_step333_{d}.jsonl", "C7v2": "C7_lora_full/dev_v2_D_step333_{d}.jsonl",
    "H": "H_hybrid/dev_{d}.jsonl", "C7v1+C5": "C7_lora_full/dev_step829_c5crop_{d}.jsonl", "C7v1+B1a": "C7_lora_full/dev_step829_b1a_{d}.jsonl",
}
PAIRS = [("C6v1", "B0"), ("C7v1", "B0"), ("C6v2", "B0"), ("C7v2", "B0"), ("C6v2", "C6v1"), ("C7v2", "C7v1"),
         ("C7v2", "C6v2"), ("C7v2", "B1a"), ("C7v2", "C5"), ("C3", "B0"), ("C3", "B1a"), ("C3", "R"), ("C5", "C3"), ("C5", "B0"), ("H", "C5"), ("H", "C7v2")]
IMG = Path("docs/img")
SCOPES = ("textvqa", "docvqa", "vitextvqa", "visr_bench_vi", "visr_short", "all")


def load():
    jm = json.loads(JUDGE_SELECTION.read_text(encoding="utf-8"))["main_judge"]
    labels = load_judge_labels(jm)
    fixes = {f["qid"]: f for f in json.loads(Path("data/qa/visr_bench_vi_v2_gold_fixes.json").read_text(encoding="utf-8"))["fixes"]}
    V, rows, old = {}, {}, set()
    for b, p in F.items():
        V[b], rows[b] = {}, {}
        for d in DATASETS:
            f = Path("results") / p.format(d=d)
            if not f.exists():
                continue
            for r in read_jsonl(f):
                ans = r.get("answers") or [r["gold"]]
                v = labels.get(item_key(jm, r["question"], ans, r["pred"]))
                if v is None and r["qid"] in fixes:
                    x = fixes[r["qid"]]
                    v = labels.get(item_key(jm, r["question"], [a.replace(x["new"], x["old"]) for a in ans], r["pred"]))
                    old.add(r["qid"])
                assert v is not None, (b, r["qid"])
                V[b][r["qid"]] = int(v)
                rows[b][r["qid"]] = r
    if old:
        print(f"CẢNH BÁO: {len(old)} câu dùng phán quyết trên nhãn cũ (chưa chấm lại): {sorted(old)}")
    return V, rows, labels, jm


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    V, rows, labels, jm = load()
    ref = rows["B0"]

    def q(scope, b="B0"):
        return [k for k, r in ref.items() if k in V[b] and (scope == "all" or r["dataset"] == scope or
                (scope == "visr_short" and r["dataset"] == "visr_bench_vi" and r["answer_form"] == "short"))]

    print("\n== Tỉ lệ đúng theo judge (%)")
    for b in F:
        full = len(V[b]) == len(ref)
        print(f"{b:9s}", *[f"{100 * np.mean([V[b][k] for k in q(s, b)]):6.1f}" if q(s, b) and (s != "all" or full) else "     –" for s in SCOPES])
    print("\n== Ghép cặp a vs b: a đúng b sai / a sai b đúng (p McNemar chính xác)")
    for a, b in PAIRS:
        out = []
        for s in SCOPES:
            ks = q(s)
            x, y = np.array([V[a][k] for k in ks]), np.array([V[b][k] for k in ks])
            m = mcnemar_exact(x, y)
            out.append(f"{int(((x == 1) & (y == 0)).sum())}/{int(((x == 0) & (y == 1)).sum())} ({m['p']:.3f})")
        print(f"{a} vs {b}:".ljust(16), " | ".join(out))
    print("\n== VisR theo dạng đáp án: % đúng; trung vị số từ của câu trả lời")
    vis = [k for k in ref if ref[k]["dataset"] == "visr_bench_vi"]
    for form in ("short", "list", "long"):
        ks = [k for k in vis if ref[k]["answer_form"] == form]
        print(form, len(ks), "gold", np.median([len(ref[k]["gold"].split()) for k in ks]),
              {b: (round(100 * np.mean([V[b][k] for k in ks]), 1), float(np.median([len(rows[b][k]["pred"].split()) for k in ks]))) for b in F if len(V[b]) >= 551})
    print("\n== Bù trừ C5 và C7v2: cả hai đúng / chỉ C5 / chỉ C7v2 / cả hai sai; hợp; C7v1+C5")
    for s in SCOPES:
        x = np.array([(V["C5"][k], V["C7v2"][k]) for k in q(s)])
        c = lambda i, j: int(((x[:, 0] == i) & (x[:, 1] == j)).sum())
        print(f"{s:14s} n={len(x)} {c(1, 1)}/{c(1, 0)}/{c(0, 1)}/{c(0, 0)} C5={x[:, 0].sum()} C7v2={x[:, 1].sum()} hợp={x.max(1).sum()} "
              f"C7v1+C5={sum(V['C7v1+C5'][k] for k in q(s))}")

    print("\n== Judge không nhất quán khi chỉ khác hoa/thường, đánh số, dấu câu (mọi đáp án dev đã chấm)")
    def norm(t):
        t = unicodedata.normalize("NFC", t).casefold()
        t = re.sub(r"(^|\n|;)\s*([0-9]+[.)]|[a-z][.)]|[-•*])\s*", r"\1", t)
        return re.sub(r"[\s;,.:]+", " ", t).strip()
    g = defaultdict(dict)
    for f in Path("results").glob("*/dev*.jsonl"):
        if f.name.endswith("_judge.jsonl") or f.parent.name == "REF_models":  # báo cáo tuần 7 chưa có mốc tham chiếu
            continue
        for r in read_jsonl(f):
            if "pred" in r and "question" in r:
                v = labels.get(item_key(jm, r["question"], r.get("answers") or [r["gold"]], r["pred"]))
                if v is not None:
                    g[(r["dataset"], r["qid"], norm(r["pred"]))][r["pred"]] = v
    multi = {k: x for k, x in g.items() if len(x) > 1}
    bad = [k for k, x in multi.items() if len(set(x.values())) > 1]
    print(f"nhóm có ≥ 2 cách viết: {len(multi)}; chấm khác nhau: {len(bad)}", {d: sum(k[0] == d for k in bad) for d in DATASETS})

    print("\n== Sai dấu, không qua judge: trong các câu chứa đáp án khi bỏ dấu, số câu không chứa khi giữ dấu (chỉ đáp án có dấu)")
    clean = lambda x: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", x).lower())).strip()
    strip = lambda x: "".join(c for c in unicodedata.normalize("NFD", x) if not unicodedata.combining(c)).replace("đ", "d")
    for d in ("vitextvqa", "visr_bench_vi"):
        for b in ("B0", "C5", "C6v1", "C7v1", "C6v2", "C7v2"):
            n = bad = 0
            for r in (r for r in rows[b].values() if r["dataset"] == d):
                gold = [a for a in map(clean, r.get("answers") or [r["gold"]]) if strip(a) != a]
                p = clean(r["pred"])
                if any(f" {strip(a)} " in f" {strip(p)} " for a in gold):
                    n += 1
                    bad += not any(f" {a} " in f" {p} " for a in gold)
            print(d, b, f"{bad}/{n} = {100 * bad / n:.1f}%")

    print("\n== C3 so với HAVC: phủ bằng chứng trung bình (VisR, s = 0,45) và Spearman bản đồ với C5")
    for b in ("R", "C3", "C4", "C5"):
        print(b, round(np.mean([rows[b][k]["evidence_coverage"] for k in vis]), 3), "phủ trọn", sum(rows[b][k]["evidence_inside"] for k in vis))
    m3, mh = {}, {}
    for f in Path("results/_shards/c3sweep").glob("maps_shard*.npz"):
        m3.update(np.load(f))
    for f in Path("results/_shards/sweep").glob("maps_shard*.npz"):
        mh.update(np.load(f))
    from scipy.stats import spearmanr
    sp = {d: {k: spearmanr(m3[k].astype(float).ravel(), mh[k + "__C5"].astype(float).ravel()).correlation
              for k in ref if ref[k]["dataset"] == d} for d in DATASETS}
    print({d: round(float(np.median(list(x.values()))), 2) for d, x in sp.items()})
    figures(V, rows, vis, ref, m3, mh, sp)


def figures(V, rows, vis, ref, m3, mh, sp):
    from src.eval.sample_gallery import SENSITIVE  # sample_gallery import load() từ file này
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    from src.data_prep import eval_sets
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    ink, mute, grid = "#0b0b0b", "#52514e", "#e1e0d9"

    # Hình 1: VisR theo dạng đáp án + tỉ lệ dừng sớm
    tf = json.loads(Path("results/lora_probe/tf_summary.json").read_text(encoding="utf-8"))
    bs = [("B0", "B0", "#898781"), ("C7v1", "C7 v1", "#eda100"), ("C7v2", "C7 v2", "#2a78d6"), ("C5", "C5 (crop)", "#1baf7a")]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    forms = [("short", "Đáp án ngắn"), ("list", "Đáp án liệt kê")]
    for i, (b, name, c) in enumerate(bs):
        ys = [100 * np.mean([V[b][k] for k in vis if ref[k]["answer_form"] == f]) for f, _ in forms]
        xs = [j + (i - 1.5) * 0.2 for j in range(len(forms))]
        ax.bar(xs, ys, width=0.18, color=c, label=name)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1, f"{y:.1f}".replace(".", ","), ha="center", color=ink, fontsize=9)
    ax.set_xticks(range(len(forms)), [f"{t} (n = {sum(ref[k]['answer_form'] == f for k in vis)})" for f, t in forms])
    ax.set_ylabel("Đúng theo judge (%)", color=mute); ax.set_ylim(0, 85); ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=grid); ax.tick_params(colors=mute, length=0)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout(); IMG.mkdir(exist_ok=True); fig.savefig(IMG / "bao_cao_tuan_7_hinh1.png", dpi=170); plt.close(fig)

    # Hình 2, 3: bản đồ attention C3 và C5, mỗi bộ một câu (Hình 2: TextVQA, VisR; Hình 3: DocVQA, ViTextVQA).
    # Chọn câu bằng luật, không chọn tay: Spearman gần trung vị của bộ nhất. Hình 3 bỏ thêm câu trong bộ chấm mù
    # và câu có ảnh nhạy cảm (như phụ lục mẫu).
    audit = {e["qid"] for e in json.loads(Path("results/judge/blind_audit_key.json").read_text(encoding="utf-8"))["entries"]}
    titles = {"textvqa": "TextVQA", "docvqa": "DocVQA", "vitextvqa": "ViTextVQA", "visr_bench_vi": "VisR-Bench"}
    for no, sets, skip in ((2, ("textvqa", "visr_bench_vi"), set()), (3, ("docvqa", "vitextvqa"), audit | SENSITIVE)):
        items = {it["qid"]: it for d in sets for it in eval_sets.load(d, "dev")}
        picks = []
        for d in sets:
            med = np.median(list(sp[d].values()))
            picks.append(min((x for x in sp[d] if x not in skip), key=lambda x: (abs(sp[d][x] - med), x)))
        imgs = [Image.open(items[k]["image"]).convert("RGB") for k in picks]
        ratios = [im.height / im.width for im in imgs]
        fig, axs = plt.subplots(2, 2, figsize=(7.2, 3.5 * sum(ratios) + 0.6), gridspec_kw={"height_ratios": ratios})
        for i, (d, k, img) in enumerate(zip(sets, picks, imgs)):
            it = items[k]
            print(f"Hình {no}:", d, k, "Spearman", round(sp[d][k], 3), "|", it["question"], "| gold:", it["gold"][:80],
                  "| C3:", rows["C3"][k]["pred"][:80], V["C3"][k], "| C5:", rows["C5"][k]["pred"][:80], V["C5"][k],
                  "| phủ C3/C5:", rows["C3"][k].get("evidence_coverage"), rows["C5"][k].get("evidence_coverage"))
            for j, (b, m, name) in enumerate((("C3", m3[k], "C3 (ViCrop rel_att)"), ("C5", mh[k + "__C5"], "C5 (HAVC)"))):
                a = axs[i, j]
                m = m.astype(float)
                a.imshow(img.convert("L"), cmap="gray", vmin=0, vmax=255)
                a.imshow(np.clip(m / np.percentile(m, 99.5), 0, 1), cmap="Reds", alpha=0.5, extent=(0, img.width, img.height, 0), interpolation="nearest")
                x0, y0, x1, y1 = rows[b][k]["bbox"]
                a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#2a78d6", lw=2))
                for e in it.get("evidence_bbox") or []:
                    a.add_patch(Rectangle((e[0], e[1]), e[2] - e[0], e[3] - e[1], fill=False, ec="#008300", lw=2, ls="--"))
                a.set_title(f"{titles[d]}: {name}", fontsize=10, color=ink)
                a.set_xticks([]); a.set_yticks([])
                for s in a.spines.values():
                    s.set_visible(False)
        fig.tight_layout(); fig.savefig(IMG / f"bao_cao_tuan_7_hinh{no}.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    main()

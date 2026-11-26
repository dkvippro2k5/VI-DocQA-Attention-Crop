"""Phân tích mô tả lượt sweep dev (C4, C5, B1a) so với B0. Không chọn s* và không kiểm định: chỉ số ở đây là chỉ số phụ
(EM, chứa đáp án, F1); chỉ số chính là judge (src/eval/stats.py, src/crop/run_dev.py select).

Các bảng theo nhóm (phủ bằng chứng, loại câu hỏi...) được chia SAU khi đã thấy kết quả dev, nên chỉ dùng để nêu giả thuyết.

Chạy từ gốc repo:
    python -X utf8 -m src.crop.analyze_sweep
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.crop.run_dev import DATASETS, HEAD_FILES, SIZES, out_path
from src.data_prep import eval_sets
from src.eval.score import contains_gold, exact_match, f1, strip_diacritics
from src.vlm.qwen import DEFAULT_MAX_PIXELS, is_degenerate

VISR = "visr_bench_vi"
JUDGE_B0 = "results/B0_base/dev_{}_judge.jsonl"


def read(p) -> list:
    return [json.loads(line) for line in Path(p).read_text(encoding="utf-8").split("\n") if line.strip()]


def best(fn, r) -> float:
    return max(fn(r["pred"], g) for g in (r.get("answers") or [r["gold"]]))


def cont(r) -> float:
    return best(contains_gold, r)


def f1_nodiac(p, g) -> float:
    return f1(strip_diacritics(p), strip_diacritics(g))


def cont_nodiac(p, g) -> int:
    return contains_gold(strip_diacritics(p), strip_diacritics(g))


def pct(v) -> str:
    return f"{100 * np.mean(v):.1f}".replace(".", ",") if len(v) else "–"


def row(*cells) -> None:
    print("| " + " | ".join(str(c) for c in cells) + " |")


def head(title, *cols) -> None:
    print(f"\n### {title}\n")
    row(*cols)
    row(*["---"] * len(cols))


def main() -> None:
    data = {("B0", None, d): read(f"results/B0_base/dev_{d}.jsonl") for d in DATASETS}
    for d in DATASETS:
        data[("B1a", None, d)] = read(out_path("B1a", d, None))
        for b in ("C4", "C5"):
            for s in SIZES:
                data[(b, s, d)] = read(out_path(b, d, s))
    for (b, s, d), rows in data.items():
        assert [r["qid"] for r in rows] == [r["qid"] for r in data[("B0", None, d)]], (b, s, d)
    branches = [("B0", None), ("B1a", None)] + [(b, s) for b in ("C4", "C5") for s in SIZES]
    name = lambda b, s: b if s is None else f"{b}, s = {s:.2f}".replace(".", ",")
    short = {d: [r["answer_form"] == "short" for r in data[("B0", None, d)]] for d in DATASETS}

    for d in DATASETS:
        for sub in ("all", "short") if d == VISR else ("all",):
            keep = lambda rows: [r for r, k in zip(rows, short[d]) if k or sub == "all"]
            head(f"{d} ({sub})", "Nhánh", "n", "EM", "Chứa đáp án", "F1", "F1 bỏ dấu", "Số từ trả lời (trung vị)",
                 "Giống hệt B0")
            b0 = keep(data[("B0", None, d)])
            for b, s in branches:
                r = keep(data[(b, s, d)])
                row(name(b, s), len(r), pct([best(exact_match, x) for x in r]), pct([cont(x) for x in r]),
                    pct([best(f1, x) for x in r]), pct([best(f1_nodiac, x) for x in r]),
                    int(np.median([len(x["pred"].split()) for x in r])),
                    f"{sum(x['pred'] == y['pred'] for x, y in zip(r, b0))}/{len(r)}")

    head("Chứa đáp án, gộp 4 bộ (%)", "Nhánh", "n", "Chứa đáp án")
    for b, s in branches:
        v = [cont(r) for d in DATASETS for r in data[(b, s, d)]]
        row(name(b, s), len(v), pct(v))

    for ref in ("B0", "B1a"):
        head(f"Số câu chứa đáp án: nhánh có mà {ref} không / {ref} có mà nhánh không", "Nhánh", *DATASETS, "Gộp")
        for b, s in branches:
            if b == ref:
                continue
            wl = [(sum(cont(x) > cont(y) for x, y in zip(data[(b, s, d)], data[(ref, None, d)])),
                   sum(cont(x) < cont(y) for x, y in zip(data[(b, s, d)], data[(ref, None, d)]))) for d in DATASETS]
            row(name(b, s), *[f"{w} / {l}" for w, l in wl], f"{sum(w for w, _ in wl)} / {sum(l for _, l in wl)}")

    head("VisR short theo hộp crop và vùng bằng chứng (C5): chứa đáp án", "s", "Nhóm", "n", "B0", "B1a", "C5")
    groups = (("trọn", lambda r: r["evidence_inside"]),
              ("một phần", lambda r: not r["evidence_inside"] and r["evidence_coverage"] > 0),
              ("trượt", lambda r: r["evidence_coverage"] == 0))
    for s in SIZES:
        c5 = data[("C5", s, VISR)]
        for g, f in groups:
            idx = [i for i, r in enumerate(c5) if short[VISR][i] and r["evidence_coverage"] is not None and f(r)]
            row(s, g, len(idx), *[pct([cont(x[i]) for i in idx]) for x in (data[("B0", None, VISR)],
                                                                            data[("B1a", None, VISR)], c5)])

    # Vì sao không phủ trọn: hộp nhỏ hơn vùng bằng chứng (hợp các khung), hay đủ to nhưng đặt lệch
    ev = {it["qid"]: it["evidence_bbox"] for it in eval_sets.load(VISR, "dev") if it.get("evidence_bbox")}
    head("VisR short, câu không phủ trọn (C5): nguyên nhân hình học", "s", "Không phủ trọn", "Hộp nhỏ hơn bằng chứng",
         "Hộp đủ to nhưng đặt lệch", "Trong đó trượt hẳn")
    for s in SIZES:
        n = small = off = miss = 0
        for r, k in zip(data[("C5", s, VISR)], short[VISR]):
            if not k or r["evidence_coverage"] is None or r["evidence_inside"]:
                continue
            u = [min(b[0] for b in ev[r["qid"]]), min(b[1] for b in ev[r["qid"]]),
                 max(b[2] for b in ev[r["qid"]]), max(b[3] for b in ev[r["qid"]])]
            fits = u[2] - u[0] <= r["box_wh"][0] and u[3] - u[1] <= r["box_wh"][1]
            n, small, off, miss = n + 1, small + (not fits), off + fits, miss + (fits and r["evidence_coverage"] == 0)
        row(s, n, small, off, miss)

    b0 = data[("B0", None, VISR)]
    for key in ("question_type", "target_size", "eff_res", "has_diacritic"):
        head(f"VisR short theo {key}: chứa đáp án", "Nhóm", "n", *[name(b, s) for b, s in branches])
        for v in sorted({str(r.get(key)) for r, k in zip(b0, short[VISR]) if k}):
            idx = [i for i, r in enumerate(b0) if short[VISR][i] and str(r.get(key)) == v]
            row(v, len(idx), *[pct([cont(data[(b, s, VISR)][i]) for i in idx]) for b, s in branches])

    head("VisR short theo dấu: số từ đáp án (trung vị) và tỉ lệ hộp C5 phủ trọn bằng chứng (%)", "Nhóm", "n", "Số từ",
         *[f"s = {s}" for s in SIZES])
    for v in (True, False):
        idx = [i for i, r in enumerate(b0) if short[VISR][i] and r["has_diacritic"] == v]
        row("có dấu" if v else "không dấu", len(idx), np.median([len(b0[i]["gold"].split()) for i in idx]),
            *[pct([bool(data[("C5", s, VISR)][i]["evidence_inside"]) for i in idx]) for s in SIZES])

    # Chấm bỏ dấu: phép phân tích lỗi do dấu đã khai báo (CLAUDE.md), không thay chỉ số chính. "Chỉ sai dấu" = câu chứa
    # đáp án khi bỏ dấu ở cả hai phía nhưng không chứa khi giữ dấu.
    viet = [("vitextvqa", "ViTextVQA", None), (VISR, "VisR short", None)] + [
        (VISR, f"VisR short, {key} = {v}", (key, v)) for key, vals in
        (("has_diacritic", (True, False)), ("question_type", ("small_detail", "table", "text")), ("target_size", ("small", "medium", "large")))
        for v in vals]
    head("Chứa đáp án giữ dấu / bỏ dấu (%), và số câu chỉ sai dấu", "Nhóm", "n", *[name(b, s) for b, s in branches])
    for d, label, cond in viet:
        idx = [i for i, r in enumerate(data[("B0", None, d)])
               if (d != VISR or short[d][i]) and (cond is None or r.get(cond[0]) == cond[1])]
        if not idx:
            continue
        cells = []
        for b, s in branches:
            rs = [data[(b, s, d)][i] for i in idx]
            a, nd = [cont(x) for x in rs], [best(cont_nodiac, x) for x in rs]
            cells.append(f"{pct(a)} / {pct(nd)} ({sum(y > x for x, y in zip(a, nd))})")
        row(label, len(idx), *cells)
    head("Chênh so với B1a, giữ dấu → bỏ dấu (điểm %)", "Nhóm", "n", *[name(b, s) for b, s in branches[2:]])
    for d, label, cond in viet:
        idx = [i for i, r in enumerate(data[("B0", None, d)])
               if (d != VISR or short[d][i]) and (cond is None or r.get(cond[0]) == cond[1])]
        if not idx:
            continue
        sc = lambda b, s, fn: 100 * np.mean([fn(data[(b, s, d)][i]) for i in idx])
        nd = lambda x: best(cont_nodiac, x)
        row(label, len(idx), *[f"{sc(b, s, cont) - sc('B1a', None, cont):+.1f} → {sc(b, s, nd) - sc('B1a', None, nd):+.1f}".replace(".", ",")
                               for b, s in branches[2:]])

    for d in ("textvqa", "vitextvqa"):
        head(f"{d}: theo cỡ ảnh", "Nhóm", "n", *[name(b, s) for b, s in branches])
        for g, f in (("ảnh nhỏ (B1a ≤ 1.024 token, trùng ảnh vào B0)", lambda r: r["n_vis_tokens"] <= 1024),
                     ("ảnh lớn", lambda r: r["n_vis_tokens"] > 1024)):
            idx = [i for i, r in enumerate(data[("B1a", None, d)]) if f(r)]
            row(g, len(idx), *[pct([cont(data[(b, s, d)][i]) for i in idx]) for b, s in branches])

    head("Độ phóng của ảnh vào mô hình so với ảnh gốc (trung vị; 1,0 = đúng số điểm ảnh gốc)", "Bộ", "B0", "B1a",
         *[f"crop C5 s = {s}" for s in SIZES])
    scale = lambda px, cap: min(1.0, (cap / px) ** 0.5)
    for d in DATASETS:
        wh = [r["image_size"] for r in data[("C5", SIZES[0], d)]]
        row(d, *[f"{np.median([scale(w * h, m * DEFAULT_MAX_PIXELS) for w, h in wh]):.2f}" for m in (1, 2)],
            *[f"{np.median([(DEFAULT_MAX_PIXELS / (r['box_wh'][0] * r['box_wh'][1])) ** 0.5 for r in data[('C5', s, d)]]):.2f}"
              for s in SIZES])

    head("Diện tích hộp crop / ảnh (trung vị, %)", "Bộ", *[f"C5 s = {s}" for s in SIZES])
    for d in DATASETS:
        row(d, *[f"{100 * np.median([r['box_wh'][0] * r['box_wh'][1] / (r['image_size'][0] * r['image_size'][1]) for r in data[('C5', s, d)]]):.0f}"
                 for s in SIZES])

    head("Phủ bằng chứng trên VisR (mọi dạng đáp án): trung bình / tỉ lệ phủ trọn (%)", "Nhánh", *[f"s = {s}" for s in SIZES])
    for b in ("C4", "C5"):
        row(b, *[" / ".join((pct([r["evidence_coverage"] for r in data[(b, s, VISR)] if r["evidence_coverage"] is not None]),
                             pct([bool(r["evidence_inside"]) for r in data[(b, s, VISR)] if r["evidence_coverage"] is not None])))
                 for s in SIZES])

    head("Thời gian trung bình (s), token ảnh trung vị, VRAM đỉnh (GB)", "Bộ", "B0", "B1a (token)", "HAVC", "Sinh C5 s = 0,30 (token)",
         "(HAVC + sinh) / B0", "VRAM HAVC", "VRAM cả câu")
    for d in DATASETS:
        c5, b1, b0d = data[("C5", SIZES[1], d)], data[("B1a", None, d)], data[("B0", None, d)]
        mean = lambda rows, k: float(np.mean([r[k] for r in rows]))
        row(d, f"{mean(b0d, 'sec'):.2f}", f"{mean(b1, 'sec'):.2f} ({np.median([r['n_vis_tokens'] for r in b1]):.0f})",
            f"{mean(c5, 'sec_havc'):.2f}", f"{mean(c5, 'sec_answer'):.2f} ({np.median([r['n_vis_tokens'] for r in c5]):.0f})",
            f"{(mean(c5, 'sec_havc') + mean(c5, 'sec_answer')) / mean(b0d, 'sec'):.2f}",
            f"{max(r['vram_gb_havc'] for r in c5):.2f}", f"{max(r['vram_gb_question'] for r in b1):.2f}")

    for ref in ("B0", "B1a"):
        diff = 0
        for s in SIZES:
            for d in DATASETS:
                wl = [(sum(cont(x) > cont(y) for x, y in zip(data[(b, s, d)], data[(ref, None, d)])),
                       sum(cont(x) < cont(y) for x, y in zip(data[(b, s, d)], data[(ref, None, d)]))) for b in ("C4", "C5")]
                diff = max(diff, abs(wl[0][0] - wl[1][0]), abs(wl[0][1] - wl[1][1]))
        print(f"\nChênh lớn nhất giữa C4 và C5 trong một ô thắng/thua so với {ref}: {diff} câu")

    head("C4 và C5", "s", "Cùng hộp", "Trả lời giống hệt", "Khác đáp án (gộp)", "Khác đáp án VisR short",
         "C5 chứa / C4 chứa (gộp)", "C5 chứa / C4 chứa (VisR short)", "cùng top-1 head", "cùng tập top-8 head")
    for s in SIZES:
        p = [(x, y) for d in DATASETS for x, y in zip(data[("C4", s, d)], data[("C5", s, d)])]
        v = [(x, y) for x, y, k in zip(data[("C4", s, VISR)], data[("C5", s, VISR)], short[VISR]) if k]
        row(s, pct([x["bbox"] == y["bbox"] for x, y in p]), pct([x["pred"] == y["pred"] for x, y in p]),
            sum(x["pred"] != y["pred"] for x, y in p), sum(x["pred"] != y["pred"] for x, y in v),
            f"{sum(cont(y) > cont(x) for x, y in p)} / {sum(cont(y) < cont(x) for x, y in p)}",
            f"{sum(cont(y) > cont(x) for x, y in v)} / {sum(cont(y) < cont(x) for x, y in v)}",
            pct([x["top_heads"][0] == y["top_heads"][0] for x, y in p]),
            pct([{tuple(h) for h in x["top_heads"]} == {tuple(h) for h in y["top_heads"]} for x, y in p]))

    head("HAVC", "Nhánh", "Head vào", "Head qua entropy (trung vị, min)", "Trọng số head đầu (trung vị)", "Phương án dự phòng")
    for b in ("C4", "C5"):
        r = [x for d in DATASETS for x in data[(b, SIZES[1], d)]]
        row(b, r[0]["n_experts"], f"{np.median([x['n_pass_entropy'] for x in r]):.0f}, {min(x['n_pass_entropy'] for x in r)}",
            f"{np.median([x['weights'][0] for x in r]):.2f}", sum(x["fallback"] for x in r))
    print("\nSố câu theo layer của head đầu (C5):",
          dict(Counter(x["top_heads"][0][0] for d in DATASETS for x in data[("C5", SIZES[1], d)]).most_common()))
    tops = [x["top_heads"][0][0] for d in DATASETS for x in data[("C5", SIZES[1], d)]]
    print(f"Head đầu thuộc layer 27–32 (C5): {pct([27 <= t <= 32 for t in tops])}%")
    experts = [set(map(tuple, json.loads(Path(f).read_text(encoding="utf-8"))["heads"])) for f in HEAD_FILES.values()]
    print("Head: C4", len(experts[0]), "C5", len(experts[1]), "chung", len(experts[0] & experts[1]))
    print("Đáp án suy biến:", sum(is_degenerate(r["pred"]) for rows in data.values() for r in rows))

    head("B0: judge và chứa đáp án", "Bộ", "Judge", "Chứa đáp án", "Judge đúng, không chứa", "Chứa, judge sai")
    for d in DATASETS:
        j = [r["judge"] for r in read(JUDGE_B0.format(d))]
        c = [cont(r) for r in data[("B0", None, d)]]
        row(d, pct(j), pct(c), sum(a == 1 and b == 0 for a, b in zip(j, c)), sum(a == 0 and b == 1 for a, b in zip(j, c)))


if __name__ == "__main__":
    main()

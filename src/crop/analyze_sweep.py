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

    judge_tables(data, branches, name, short)


def judge_tables(data, branches, name, short) -> None:
    """Bảng theo judge chính (chấm 28/11/2026, results/*/<file>_judge.jsonl). Vẫn là dev, mô tả; p McNemar chưa hiệu chỉnh."""
    from scipy.stats import binomtest
    jpath = lambda b, s, d: str(f"results/B0_base/dev_{d}.jsonl" if b == "B0" else out_path(b, d, s)).replace(".jsonl", "_judge.jsonl")
    J = {}
    for (b, s, d), rows in data.items():
        lab = {r["qid"]: r["judge"] for r in read(jpath(b, s, d))}
        assert all(lab.get(r["qid"]) in (0, 1) for r in rows), ("thiếu nhãn judge", b, s, d)
        J[(b, s, d)] = np.array([lab[r["qid"]] == 1 for r in rows])
    sh = np.array(short[VISR])
    get = lambda b, s, d: (J[(b, s, VISR)][sh] if d == "short" else
                           np.concatenate([J[(b, s, x)] for x in DATASETS]) if d == "gộp" else J[(b, s, d)])
    cols = list(DATASETS) + ["short", "gộp"]
    head("Judge đúng (%)", "Nhánh", *DATASETS, "VisR short", "Gộp 4 bộ")
    for b, s in branches:
        row(name(b, s), *[pct(get(b, s, d)) for d in cols])
    S = max(SIZES)
    sel = Path("results/crop_size_selection.json")
    if sel.exists():
        S = json.loads(sel.read_text(encoding="utf-8"))["s_star"]
    head(f"So từng câu ở s* = {S}: nhánh đúng, mốc sai / nhánh sai, mốc đúng (p McNemar chính xác, chưa hiệu chỉnh)",
         "So sánh", *DATASETS, "VisR short", "Gộp 4 bộ")
    pairs = [(("C4", S), ("B0", None)), (("C5", S), ("B0", None)), (("C4", S), ("B1a", None)), (("C5", S), ("B1a", None)),
             (("B1a", None), ("B0", None))] + [(("C5", s), ("C4", s)) for s in SIZES]
    for (b, s), (r, rs) in pairs:
        cells = []
        for d in cols:
            x, y = get(b, s, d), get(r, rs, d)
            w, l = int((x & ~y).sum()), int((~x & y).sum())
            p = binomtest(w, w + l).pvalue if w + l else 1.0
            cells.append(f"{w}/{l} ({p:.3f})".replace(".", ","))
        row(f"{name(b, s)} vs {name(r, rs)}", *cells)
    b0 = data[("B0", None, VISR)]
    head("VisR short theo nhóm, judge đúng (%)", "Nhóm", "n", *[name(b, s) for b, s in branches])
    for key, vals in (("question_type", ("small_detail", "table", "text")), ("has_diacritic", (True, False)),
                      ("target_size", ("small", "medium", "large")), ("eff_res", ("high", "mid", "low"))):
        for v in vals:
            idx = np.array([bool(sh[i]) and b0[i].get(key) == v for i in range(len(b0))])
            if idx.any():
                row(f"{key} = {v}", int(idx.sum()), *[pct(J[(b, s, VISR)][idx]) for b, s in branches])
    head(f"VisR short theo vùng hộp C5 phủ bằng chứng, judge đúng (%)", "s", "Nhóm", "n", "B0", "B1a", "C4", "C5")
    for s in SIZES:
        c5 = data[("C5", s, VISR)]
        for g, f in (("trọn", lambda r: r["evidence_inside"]),
                     ("một phần", lambda r: not r["evidence_inside"] and r["evidence_coverage"] > 0),
                     ("trượt", lambda r: r["evidence_coverage"] == 0)):
            idx = np.array([bool(sh[i]) and c5[i]["evidence_coverage"] is not None and bool(f(c5[i])) for i in range(len(c5))])
            row(s, g, int(idx.sum()), *[pct(J[(b, ss, VISR)][idx]) for b, ss in (("B0", None), ("B1a", None), ("C4", s), ("C5", s))])
    head("Judge và chứa đáp án", "Nhánh", "Bộ", "Judge", "Chứa đáp án", "Judge đúng, không chứa", "Chứa, judge sai")
    for b, s in (("B0", None), ("B1a", None), ("C5", S)):
        for d in DATASETS:
            j, c = J[(b, s, d)], np.array([cont(r) == 1 for r in data[(b, s, d)]])
            row(name(b, s), d, pct(j), pct(c), int((j & ~c).sum()), int((~j & c).sum()))

    # Mô phỏng hình dạng hộp (báo cáo tuần 6, mục 7): dùng khung bằng chứng để đo phủ, chỉ để nêu giả thuyết.
    from src.crop.dump_heads import coverage_fast
    ev = {it["qid"]: it["evidence_bbox"] for it in eval_sets.load(VISR, "dev") if it.get("evidence_bbox")}
    head("Mô phỏng hình dạng hộp trên hộp C5, VisR short: phủ trung bình / phủ trọn (%) (diện tích trung vị, % trang)", "s",
         "Hộp vuông (C5)", "Kéo hết chiều ngang, giữ chiều cao", "Dải ngang cùng diện tích, cùng tâm")
    for s in SIZES:
        out = {k: ([], []) for k in range(3)}
        for r, k in zip(data[("C5", s, VISR)], short[VISR]):
            if not k or r["qid"] not in ev:
                continue
            W, H = r["image_size"]
            x0, y0, x1, y1 = r["bbox"]
            h = (x1 - x0) * (y1 - y0) / W
            top = max(0, min(H - h, (y0 + y1) / 2 - h / 2))
            for i, b in enumerate(((x0, y0, x1, y1), (0, y0, W, y1), (0, top, W, top + h))):
                out[i][0].append(coverage_fast(b, ev[r["qid"]]))
                out[i][1].append((b[2] - b[0]) * (b[3] - b[1]) / (W * H))
        row(s, *[f"{pct([c[0] for c in v])} / {pct([c[1] for c in v])} ({100 * np.median(a):.0f}%)" for v, a in out.values()])

    final_tables(data, short, J, S)


def final_tables(data, short, J, S) -> None:
    """R (crop ngẫu nhiên cùng cỡ hộp C5) và O (crop theo evidence_bbox, chỉ VisR) ở s*, theo judge; quy tắc mở rộng
    scope 6.1. Bỏ qua nếu chưa có kết quả final."""
    from scipy.stats import binomtest
    dirs = {"R": "results/R_random_crop", "O": "results/O_oracle_crop"}
    if not Path(dirs["R"], f"dev_{VISR}_judge.jsonl").exists():
        return
    for b, folder in dirs.items():
        for d in DATASETS:
            p = Path(folder, f"dev_{d}.jsonl")
            if not p.exists():
                continue
            rows = read(p)
            assert [r["qid"] for r in rows] == [r["qid"] for r in data[("B0", None, d)]], (b, d)
            lab = {r["qid"]: r["judge"] for r in read(Path(folder, f"dev_{d}_judge.jsonl"))}
            assert all(lab.get(r["qid"]) in (0, 1) for r in rows), ("thiếu nhãn judge", b, d)
            data[(b, S, d)] = rows
            J[(b, S, d)] = np.array([lab[r["qid"]] == 1 for r in rows])
    sh = np.array(short[VISR])
    has = lambda b, s, d: (b, s, VISR if d in ("short",) else d) in J if d != "gộp" else all((b, s, x) in J for x in DATASETS)
    get = lambda b, s, d: (J[(b, s, VISR)][sh] if d == "short" else
                           np.concatenate([J[(b, s, x)] for x in DATASETS]) if d == "gộp" else J[(b, s, d)])
    cols = list(DATASETS) + ["short", "gộp"]
    rows_b = [("B0", None), ("B1a", None), ("C4", S), ("C5", S), ("R", S), ("O", S)]
    nm = lambda b, s: b if b in ("B0", "B1a", "R", "O") else f"{b}, s*"
    head(f"R, O ở s* = {S}: judge đúng (%)", "Nhánh", *DATASETS, "VisR short", "Gộp 4 bộ")
    for b, s in rows_b:
        row(nm(b, s), *[pct(get(b, s, d)) if has(b, s, d) else "–" for d in cols])
    head("R, O: nhánh đúng, mốc sai / nhánh sai, mốc đúng (p McNemar chính xác, chưa hiệu chỉnh)", "So sánh", *cols)
    for (b, s), (r, rs) in [(("C5", S), ("R", S)), (("C4", S), ("R", S)), (("R", S), ("B0", None)),
                            (("R", S), ("B1a", None)), (("O", S), ("C5", S)), (("O", S), ("B1a", None)),
                            (("O", S), ("R", S))]:
        cells = []
        for d in cols:
            if not (has(b, s, d) and has(r, rs, d)):
                cells.append("–")
                continue
            x, y = get(b, s, d), get(r, rs, d)
            w, l = int((x & ~y).sum()), int((~x & y).sum())
            cells.append(f"{w}/{l} ({binomtest(w, w + l).pvalue if w + l else 1.0:.3f})".replace(".", ","))
        row(f"{nm(b, s)} vs {nm(r, rs)}", *cells)
    c5, o = data[("C5", S, VISR)], data[("O", S, VISR)]
    head("VisR short theo vùng hộp C5 phủ bằng chứng, judge đúng (%), và O đúng mà C5 sai / O sai mà C5 đúng",
         "Hộp C5 phủ", "n", "B0", "B1a", "R", "C5", "O", "O vs C5")
    for g, f in (("trọn", lambda r: r["evidence_inside"]),
                 ("một phần", lambda r: not r["evidence_inside"] and r["evidence_coverage"] > 0),
                 ("trượt", lambda r: r["evidence_coverage"] == 0)):
        idx = np.array([bool(sh[i]) and bool(f(c5[i])) for i in range(len(c5))])
        x, y = J[("O", S, VISR)][idx], J[("C5", S, VISR)][idx]
        row(g, int(idx.sum()), *[pct(J[k][idx]) for k in (("B0", None, VISR), ("B1a", None, VISR), ("R", S, VISR),
                                                           ("C5", S, VISR), ("O", S, VISR))],
            f"{int((x & ~y).sum())}/{int((~x & y).sum())}")
    big = np.array([a["box_wh"][0] * a["box_wh"][1] > 1.05 * c["box_wh"][0] * c["box_wh"][1] for a, c in zip(o, c5)])
    for lab, m in (("hộp O lớn hơn hộp C5", big), ("hộp O cùng cỡ C5", ~big)):
        idx = sh & m
        x, y = J[("O", S, VISR)][idx], J[("C5", S, VISR)][idx]
        print(f"VisR short, {lab}: n = {int(idx.sum())}, O {pct(x)}, C5 {pct(y)}, {int((x & ~y).sum())}/{int((~x & y).sum())}")
    r_all = [x for d in DATASETS for x in data[("R", S, d)]]
    print("R phủ trọn bằng chứng (VisR):", sum(bool(x["evidence_inside"]) for x in data[("R", S, VISR)]), "/",
          len(data[("R", S, VISR)]), "| O phủ trọn:", sum(bool(x["evidence_inside"]) for x in o), "/", len(o))
    print(f"Chi phí: R {np.mean([x['sec'] for x in r_all]):.2f} s/câu, O {np.mean([x['sec'] for x in o]):.2f} s/câu, "
          f"VRAM đỉnh {max(x['vram_gb_question'] for x in r_all + o):.2f} GB")
    n = int(sh.sum())
    k = {b: int(J[(b, s, VISR)][sh].sum()) for b, s in (("B1a", None), ("C4", S), ("C5", S), ("O", S))}
    print(f"Quy tắc mở rộng (scope 6.1): Δ_O = ({k['O']} − {k['B1a']})/{n} = {100 * (k['O'] - k['B1a']) / n:.2f}; "
          f"Δ_best (C4, C5; chưa có C3) = {100 * (max(k['C4'], k['C5']) - k['B1a']) / n:.2f}")


if __name__ == "__main__":
    main()

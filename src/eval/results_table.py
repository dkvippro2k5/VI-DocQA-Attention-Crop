"""Bảng kết quả dev tách theo loại thay đổi, ghi thẳng mỗi thí nghiệm đổi gì về kỹ thuật (góp ý của GVHD 25/12/2026).

    python -X utf8 -m src.eval.results_table     # ghi docs/Bang_ket_qua_dev.md

Đọc nhãn judge trong cache; model tham chiếu (scope 6.4) tự hiện khi đã có kết quả và đã chấm.
"""

import json
import sys
from pathlib import Path

import numpy as np

from src.crop.run_dev import DATASETS, read_jsonl
from src.eval.judge import item_key
from src.eval.stats import mcnemar_exact
from src.eval.week7_report_stats import load
from src.vlm.run_reference import JOBS, MODELS, out_path

DOC = Path("docs/Bang_ket_qua_dev.md")
SECOND = Path("results/judge/second_judge_ref.json")
NAMES = {"textvqa": "TextVQA", "docvqa": "DocVQA", "vitextvqa": "ViTextVQA", "visr_bench_vi": "VisR-Bench"}
GROUPS = [
    ("Nhóm 1. Không train, chỉ đổi ảnh đưa vào model",
     "Trọng số của model giữ nguyên. Các nhánh crop đều đưa ảnh gốc kèm một vùng cắt phóng to; chúng khác nhau ở cách chọn vùng cắt.",
     [("B0", "Mốc: model gốc Qwen2.5-VL-3B, một ảnh nguyên"),
      ("B1a", "Tăng gấp đôi số điểm ảnh tối đa, không cắt"),
      ("R", "Vùng cắt ngẫu nhiên, cùng kích thước với C5 (đối chứng)"),
      ("C3", "Vùng cắt theo attention của cả layer 22 (ViCrop)"),
      ("C4", "Vùng cắt theo attention của các head chọn bằng chữ tiếng Anh (HAVC)"),
      ("C5", "Như C4, chỉ đổi ảnh chọn head sang chữ tiếng Việt có dấu")]),
    ("Nhóm 2. Train LoRA, bộ dữ liệu v1",
     "Một ảnh nguyên như B0. Dữ liệu v1: 19.913 câu, phần lớn đáp án ngắn. Hai nhánh cùng dữ liệu, chỉ khác chỗ gắn LoRA.",
     [("C6v1", "LoRA ở 12 layer chứa head đã chẩn đoán"), ("C7v1", "LoRA ở cả 36 layer")]),
    ("Nhóm 3. Train LoRA, bộ dữ liệu v2",
     "**Kỹ thuật LoRA giống hệt nhóm 2** (chỗ gắn, rank 16, learning rate, hàm loss). Chỉ đổi dữ liệu và lịch train: 8.000 câu, "
     "khoảng 1/3 là đáp án dài hoặc nhiều ý; lịch 1.000 bước, dùng bước 333 (v1: lịch 2.489 bước, dùng bước 829).",
     [("C6v2", "Như C6 v1, đổi dữ liệu và lịch train"), ("C7v2", "Như C7 v1, đổi dữ liệu và lịch train")]),
    ("Nhóm 4. Kết hợp hai cách",
     "Dùng lại các thành phần ở trên, không train thêm.",
     [("C7v1+C5", "C7 v1 đọc ảnh nguyên kèm vùng cắt của C5"),
      ("C7v1+B1a", "C7 v1 đọc ảnh có gấp đôi điểm ảnh (chỉ chạy hai bộ tiếng Việt)"),
      ("H", "Chọn giữa câu trả lời của C5 và C7 v2 theo độ tin cậy của model gốc")]),
]
PAIRS = [("C5", "C4", "Ngôn ngữ của ảnh dùng để chọn head"), ("C4", "C3", "Cách lấy bản đồ attention và hàm lấy hộp"),
         ("C5", "R", "Vị trí vùng cắt"), ("C5", "B1a", "Thêm điểm ảnh vào một vùng (C5) hay cả ảnh (B1a)"),
         ("C7v1", "C6v1", "Số layer gắn LoRA (36 so với 12), dữ liệu v1"),
         ("C7v2", "C6v2", "Số layer gắn LoRA (36 so với 12), dữ liệu v2"),
         ("C6v2", "C6v1", "Dữ liệu và lịch train; kỹ thuật giữ nguyên"),
         ("C7v2", "C7v1", "Dữ liệu và lịch train; kỹ thuật giữ nguyên"),
         ("C5", "C7v2", "Crop không train so với train LoRA")]


def label(b: str) -> str:
    return b.replace("v1", " v1").replace("v2", " v2").replace("+", " + ")


def vi(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    V, rows, labels, jm = load()
    ref = rows["B0"]
    ids = {d: [k for k, r in ref.items() if r["dataset"] == d] for d in DATASETS}
    allq = list(ref)

    def score(v, d):
        return 100 * np.mean([v[k] for k in ids[d]]) if all(k in v for k in ids[d]) else None

    def flips(a, b, ks):
        x, y = np.array([a[k] for k in ks]), np.array([b[k] for k in ks])
        return int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum()), mcnemar_exact(x, y)["p"]

    def cells(v):
        s = [score(v, d) for d in DATASETS]
        return [vi(x) if x is not None else "–" for x in s] + \
            [vi(100 * np.mean([v[k] for k in allq])) if None not in s else "–"]

    L = ["# Bảng kết quả trên dev, tách theo loại thay đổi", "",
         "File sinh bằng `python -X utf8 -m src.eval.results_table`, không sửa tay.", "",
         f"Tập dev: {len(allq)} câu ({', '.join(f'{NAMES[d]} {len(ids[d])}' for d in DATASETS)}). Số trong bảng là tỉ lệ đúng (%) do "
         "LLM-judge chấm với cùng câu hỏi và cùng prompt. TextVQA và DocVQA là tiếng Anh; ViTextVQA và VisR-Bench là tiếng Việt. "
         "Đây là số trên dev, đã dùng để chọn cấu hình, chưa phải kết quả cuối.", "",
         "*Sửa / hỏng*: số câu B0 sai mà nhánh này đúng / số câu B0 đúng mà nhánh này sai.", ""]
    head = "| Nhánh | Thay đổi về kỹ thuật | " + " | ".join(NAMES[d] for d in DATASETS) + " | Gộp | Sửa / hỏng |"
    for title, note, bs in GROUPS:
        L += [f"## {title}", "", note, "", head, "|---" * 8 + "|"]
        for b, tech in bs:
            fl = "–" if b == "B0" or len(V[b]) < len(allq) else "{} / {}".format(*flips(V[b], V["B0"], allq)[:2])
            L.append(f"| **{label(b)}** | {tech} | " + " | ".join(cells(V[b])) + f" | {fl} |")
        L.append("")

    L += ["## So từng cặp: hai nhánh khác nhau ở điểm nào", "",
          "Mỗi ô: số câu nhánh trước đúng mà nhánh sau sai / ngược lại (p McNemar chính xác, chưa hiệu chỉnh cho nhiều phép so sánh).", "",
          "| Cặp | Điểm khác nhau | Tiếng Anh (600 câu) | Tiếng Việt (551 câu) |", "|---|---|---|---|"]
    en, vn = ids["textvqa"] + ids["docvqa"], ids["vitextvqa"] + ids["visr_bench_vi"]
    assert (len(en), len(vn)) == (600, 551)
    for a, b, what in PAIRS:
        c = []
        for ks in (en, vn):
            x, y, p = flips(V[a], V[b], ks)
            c.append(f"{x} / {y} ({'< 0,001' if p < 0.001 else vi(p, 3)})")
        L.append(f"| {label(a)} và {label(b)} | {what} | {c[0]} | {c[1]} |")

    L += ["", "## Nhóm 5. Mốc tham chiếu: model công khai", "",
          "Không phải phương pháp của đồ án. Cùng câu hỏi và judge. *same*: cùng số điểm ảnh tối đa với B0, cùng prompt, giải mã greedy; "
          "*author*: theo model card của tác giả và chỉ đưa câu hỏi, không kèm câu chỉ dẫn. Các model này có thể đã thấy ảnh ViTextVQA khi train, nên nhìn vào cột "
          "VisR-Bench (scope mục 6.4).", ""]
    R, waiting = {}, []
    for key, mode in JOBS:
        rs = [r for d in DATASETS for r in read_jsonl(out_path(key, mode, d))]
        v = {r["qid"]: labels.get(item_key(jm, r["question"], r.get("answers") or [r["gold"]], r["pred"])) for r in rs}
        v = {q: x for q, x in v.items() if x is not None}
        have = [d for d in DATASETS if score(v, d) is not None]     # bộ nào đủ câu và đã chấm thì hiện bộ đó
        if have:
            R[key, mode] = v
        if len(have) < len(DATASETS):
            waiting.append(f"{key}/{mode}" + (f" (đã có {', '.join(NAMES[d] for d in have)})" if have else ""))
    if R:
        L += ["| Model | Chế độ | Vai trò | " + " | ".join(NAMES[d] for d in DATASETS) + " | Gộp | Số từ (trung vị) |",
              "|---" * 9 + "|"]
        L += [f"| {k} | {m} | {MODELS[k]['role']} | " + " | ".join(cells(v)) +
              f" | {vi(np.median([len(r['pred'].split()) for d in DATASETS for r in read_jsonl(out_path(k, m, d))]), 0)} |"
              for (k, m), v in R.items()]
        gain = [(k, m, MODELS[k]["base"]) for k, m in R if (MODELS[k].get("base"), m) in R]
        if gain:
            L += ["", "Mức tăng so với chính bản gốc (điểm %), đặt cạnh các nhánh của đồ án:", "",
                  "| So sánh | " + " | ".join(NAMES[d] for d in DATASETS) + " |", "|---" * 5 + "|"]
            for name, a, b in [(f"{k} − {b} ({m})", R[k, m], R[b, m]) for k, m, b in gain] + \
                    [(f"{label(x)} − B0", V[x], V["B0"]) for x in ("C5", "C7v2")]:
                L.append(f"| {name} | " + " | ".join(
                    "–" if None in (score(a, d), score(b, d)) else f"{score(a, d) - score(b, d):+.1f}".replace(".", ",")
                    for d in DATASETS) + " |")
    if R and SECOND.exists():
        sj = json.loads(SECOND.read_text(encoding="utf-8"))
        L += ["", "Kiểm judge trên cách trả lời của các model này: Gemma 4 12B chấm lại cùng 50 câu VisR-Bench đáp án ngắn. "
              "Số câu hai judge đồng ý: " + "; ".join(f"{k} {v['agree']}/{v['n']}" for k, v in sj["results"].items()) + "."]
    if waiting:
        L += ["", "Chưa chấm đủ bốn bộ: " + ", ".join(waiting) + "."]
    DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(DOC, "| tham chiếu đã có:", len(R), "| còn chờ:", len(waiting))


if __name__ == "__main__":
    main()

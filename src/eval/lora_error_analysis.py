"""Phân tích lỗi LoRA (C6, C7) so với B0 và C5 trên dev (12/12/2026). Chỉ đọc kết quả đã chấm judge; chỉ dev.

In ra:
1. Theo bộ tiếng Việt (vitextvqa, visr_bench_vi): judge, tỉ lệ "chứa gold" có dấu và bỏ dấu, và phân loại câu sai
   (chỉ sai dấu / thiếu chữ: đáp án là tập con thật sự của gold / chứa gold mà judge chấm sai / khác).
2. Câu B0 đúng mà LoRA sai, phân loại như trên; trong các câu LoRA chỉ sai dấu, bao nhiêu câu B0 đã đọc đúng
   (vision và projector đóng băng, không crop: thông tin dấu đã có trong đặc trưng ảnh, lỗi phát sinh ở LLM).
3. Lỗi chỉ sai dấu của B0: crop C5 sửa được bao nhiêu (phần lỗi do độ phân giải đầu vào).
4. VisR theo dạng đáp án (short / list / long): judge, item_cover của câu list, độ dài trung vị.

    python -m src.eval.lora_error_analysis [--step 829]
"""

import argparse
import collections
import json
import re
import statistics as st
import sys
import unicodedata as u
from pathlib import Path


def load(p):
    return {(r := json.loads(l))["qid"]: r for l in open(p, encoding="utf-8") if l.strip()}


def strip_diacritics(s):
    return "".join(c for c in u.normalize("NFD", s) if u.category(c) != "Mn").replace("đ", "d")


def toks(s):
    return re.sub(r"[^\w]+", " ", u.normalize("NFC", s.lower())).split()


def contains(p, g):
    return f" {' '.join(g)} " in f" {' '.join(p)} "


def kind(pred, answers, judge):
    pr, golds = toks(pred), [toks(a) for a in answers]
    if judge:
        return "dung"
    if any(contains(pr, g) for g in golds):
        return "chua_gold_judge_sai"
    if any(contains([strip_diacritics(w) for w in pr], [strip_diacritics(w) for w in g]) for g in golds):
        return "chi_sai_dau"
    if any(set(pr) and set(pr) < set(g) for g in golds):
        return "thieu_chu"
    return "khac"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=829)
    a = ap.parse_args()
    br = {"B0": ("B0_base", ""), "C5": ("C5_havc_vi", "sweep_s0.45_"),
          "C6": ("C6_lora_heads", f"step{a.step}_"), "C7": ("C7_lora_full", f"step{a.step}_")}
    for d in ("vitextvqa", "visr_bench_vi"):
        P = {k: load(f"results/{b}/dev_{t}{d}.jsonl") for k, (b, t) in br.items()}
        J = {k: load(f"results/{b}/dev_{t}{d}_judge.jsonl") for k, (b, t) in br.items()}
        qs, n = list(P["B0"]), len(P["B0"])
        K = {k: {q: kind(P[k][q]["pred"], P["B0"][q]["answers"], J[k][q]["judge"]) for q in qs} for k in br}
        print(f"===== {d} (n={n})")
        for k in br:
            c = collections.Counter(K[k].values())
            acc = sum(J[k][q]["judge"] for q in qs) / n
            print(f"{k}: judge {acc:.3f} | {dict(c)}")
        for k in ("C6", "C7"):
            t = collections.Counter(K[k][q] for q in qs if J["B0"][q]["judge"] and not J[k][q]["judge"])
            dia = [q for q in qs if K[k][q] == "chi_sai_dau"]
            b0_ok = sum(K["B0"][q] in ("dung", "chua_gold_judge_sai") for q in dia)
            print(f"  B0 đúng → {k} sai: {dict(t)} | {k} chỉ sai dấu {len(dia)} câu, B0 đọc đúng {b0_ok}")
        dia = [q for q in qs if K["B0"][q] == "chi_sai_dau"]
        print(f"  B0 chỉ sai dấu {len(dia)} câu → crop C5 chấm đúng {sum(J['C5'][q]['judge'] for q in dia)}")
        if d == "visr_bench_vi":
            from src.eval.score import item_cover
            for f in ("short", "list", "long"):
                fq = [q for q in qs if P["B0"][q]["answer_form"] == f]
                row = [f"{f} ({len(fq)}): gold {st.median(len(P['B0'][q]['gold'].split()) for q in fq)} từ"]
                for k in br:
                    s = f"{k} {sum(J[k][q]['judge'] for q in fq) / len(fq):.3f}/{st.median(len(P[k][q]['pred'].split()) for q in fq)}từ"
                    if f == "list":
                        s += f"/cover {sum(item_cover(P[k][q]['pred'], P['B0'][q]['gold']) for q in fq) / len(fq):.3f}"
                    row.append(s)
                print("  " + " | ".join(row))


if __name__ == "__main__":
    main()

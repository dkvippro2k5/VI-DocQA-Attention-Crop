"""Thống kê kho dữ liệu train tiếng Việt cho vòng LoRA v2 (12–13/12/2026; xem docs/LoRA_v2_ghi_chu.md).

So phân bố đáp án của từng nguồn (toàn kho dùng được, và phần đã vào train v1) với đáp án chuẩn của dev tiếng Việt
(ViTextVQA, VisR-Bench-VI theo dạng short/list/long). Chỉ đọc nhãn, không mở ảnh. Kho ứng viên lấy bằng đúng các hàm
của src/lora/build_train.py (đã loại ảnh dev/test và ảnh trùng tập đánh giá), riêng:
- ViInfographicVQA: thống kê cả 4 loại answer_source của single_train (v1 chỉ lấy image-span, multi-span) và multi_train
  (nhiều ảnh, v1 không dùng);
- ViTextVQA train: toàn bộ (v1 lấy 2.000).

Chỉ số mỗi nhóm: số câu; số từ của đáp án (trung vị, p90); tỉ lệ ≥ 6 từ, ≥ 13 từ (vượt trần 12 từ của nhãn Computer
Science); tỉ lệ dạng liệt kê (có ';', xuống dòng, hoặc ≥ 2 dấu phẩy); tỉ lệ có chữ hoa; tỉ lệ có dấu tiếng Việt.

    python -m src.data_prep.v2_pool_stats
"""

import json
import re
import statistics as st
import sys
import unicodedata as u
from collections import Counter
from pathlib import Path

from src.lora import build_train as bt

DIA = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")


def is_list(a: str) -> bool:
    return ";" in a or "\n" in a or a.count(",") >= 2


def has_dia(a: str) -> bool:
    return any(c in DIA for c in u.normalize("NFC", a.lower()))


def stats(answers: list) -> dict:
    if not answers:
        return {"n": 0}
    w = [len(a.split()) for a in answers]
    n = len(w)
    q = sorted(w)
    return {"n": n, "words_med": st.median(w), "words_p90": q[int(0.9 * (n - 1))],
            "ge6": round(sum(x >= 6 for x in w) / n, 3), "ge13": round(sum(x >= 13 for x in w) / n, 3),
            "list": round(sum(map(is_list, answers)) / n, 3),
            "upper": round(sum(any(c.isupper() for c in a) for a in answers) / n, 3),
            "dia": round(sum(map(has_dia, answers)) / n, 3)}


def row(name, s):
    if not s["n"]:
        return f"{name:42s} n=0"
    return (f"{name:42s} n={s['n']:6d} | từ trung vị {s['words_med']:4} p90 {s['words_p90']:3} | ≥6 {s['ge6']:.2f} "
            f"≥13 {s['ge13']:.2f} | liệt kê {s['list']:.2f} | chữ hoa {s['upper']:.2f} | có dấu {s['dia']:.2f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = {}
    # --- dev (đích)
    for d in ("vitextvqa", "visr_bench_vi"):
        rows = [json.loads(l) for l in open(f"results/B0_base/dev_{d}.jsonl", encoding="utf-8")]
        out[f"DEV {d}"] = stats([r["gold"] for r in rows])
        if d == "visr_bench_vi":
            for f in ("short", "list", "long"):
                out[f"DEV visr {f}"] = stats([r["gold"] for r in rows if r["answer_form"] == f])
    # --- train v1 thực tế
    tr = [json.loads(l) for l in open("data/processed/lora_train/train.jsonl", encoding="utf-8")]
    for s in sorted({r["source"] for r in tr}):
        out[f"V1 {s}"] = stats([r["answer_raw"] for r in tr if r["source"] == s])
    out["V1 tất cả"] = stats([r["answer_raw"] for r in tr])
    # --- kho
    c, _ = bt.cands_vitextvqa()
    out["KHO vitextvqa (train, đã loại ảnh dev/test)"] = stats([q["answer_raw"] for x in c for q in x["qs"]])
    c, _ = bt.cands_mtvqa()
    out["KHO mtvqa_vi"] = stats([q["answer_raw"] for x in c for q in x["qs"]])
    d = bt.RAW / "viinfographicvqa" / "data"
    single = json.loads((d / "single_train.json").read_text(encoding="utf-8"))
    for src in sorted({r["answer_source"] for r in single}):
        out[f"KHO viinfo single/{src}"] = stats([str(r["answer"]) for r in single if r["answer_source"] == src])
    multi = json.loads((d / "multi_train.json").read_text(encoding="utf-8"))
    for src in sorted({r["answer_source"] for r in multi}):
        out[f"KHO viinfo multi/{src}"] = stats([str(r["answer"]) for r in multi if r["answer_source"] == src])
    try:
        cs, _ = bt.cs_items()
        out["KHO viet_cs_vqa"] = stats([q["answer_raw"] for q in cs])
    except SystemExit as e:
        print("cs_items:", e)
    sea, _ = bt.sea_items()
    out["KHO seavision"] = stats([q["answer_raw"] for q in sea])
    for k, v in out.items():
        print(row(k, v))
    Path("data/processed/v2_pool_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Kiểm judge chính trên câu trả lời của model tham chiếu bằng judge đối chứng Gemma 4 12B (scope mục 6.4).

κ = 0,92 của judge chính chỉ đo trên câu trả lời của B0. Model tham chiếu trả lời theo kiểu khác, nên mỗi file VisR-Bench dev
của model tinh chỉnh tiếng Việt (cả hai chế độ) được Gemma chấm thêm cùng 50 câu `short` (seed 0). B0 chấm trên đúng 50 câu đó
để làm mốc. Chỉ báo cáo tỉ lệ đồng ý; không đổi judge chính và không đổi điểm.

    (Kaggle, notebooks/judge_local.ipynb)  gọi judge_files() khi server Gemma đang chạy
    python -X utf8 -m src.eval.second_judge     # so hai cache, ghi results/judge/second_judge_ref.json
"""

import json
import random
import sys
from datetime import date
from pathlib import Path

from src.crop.run_dev import read_jsonl
from src.eval.judge import CACHE_DIR, cohen_kappa, item_key, judge_rows
from src.vlm.run_reference import JOBS, MODELS, out_path

SECOND = "gemma-4-12b-it-qat-q4_0"
N, SEED, D = 50, 0, "visr_bench_vi"
OUT = CACHE_DIR / "second_judge_ref.json"
B0 = Path("results/B0_base") / f"dev_{D}.jsonl"


def files() -> dict:
    """Các file cần kiểm: B0 (mốc) và model tham chiếu đã tinh chỉnh tiếng Việt (bản gốc không vào so sánh cuối)."""
    tuned = {f"{k}/{m}": out_path(k, m, D) for k, m in JOBS if MODELS[k]["role"].startswith("tinh chỉnh")}
    return {"B0": B0} | tuned


def sample_qids() -> list:
    ids = sorted(r["qid"] for r in read_jsonl(B0) if r.get("answer_form") == "short")
    return sorted(random.Random(SEED).sample(ids, N))


def sample_rows(path: Path, qids: list) -> list | None:
    """Các dòng của mẫu; None nếu file chưa đủ câu (model chưa chạy xong)."""
    by = {r["qid"]: r for r in read_jsonl(path)}
    if any(q not in by for q in qids):
        return None
    return [dict(by[q], answers=by[q].get("answers") or [by[q]["gold"]]) for q in qids]


def judge_files(workers: int = 8) -> None:
    qids = sample_qids()
    for name, p in files().items():
        rows = sample_rows(p, qids)
        print(name, end=": ")
        if rows is None:
            print("chưa đủ câu, bỏ qua")
        else:
            judge_rows(rows, "llamacpp", SECOND, workers)


def verdicts(model: str) -> dict:
    return {c["key"]: c["verdict"] for c in read_jsonl(CACHE_DIR / f"cache_{model}.jsonl") if c["verdict"] is not None}


def compare() -> dict:
    main = json.loads((CACHE_DIR / "judge_selection.json").read_text(encoding="utf-8"))["main_judge"]
    vm, vs, qids, res = verdicts(main), verdicts(SECOND), sample_qids(), {}
    for name, p in files().items():
        rows = sample_rows(p, qids)
        if rows is None:
            continue
        a, b = ([v.get(item_key(j, r["question"], r["answers"], r["pred"])) for r in rows] for j, v in ((main, vm), (SECOND, vs)))
        if None in a or None in b:
            print(f"{name}: thiếu phán quyết (judge chính {a.count(None)}, Gemma {b.count(None)})")
            continue
        res[name] = {"n": N, "agree": sum(x == y for x, y in zip(a, b)), "kappa": round(cohen_kappa(a, b), 4),
                     "main_correct": sum(a), "second_correct": sum(b),
                     "disagreements": [{"qid": r["qid"], "gold": r["answers"], "pred": r["pred"], "main": x, "second": y}
                                       for r, x, y in zip(rows, a, b) if x != y]}
        print(f"{name}: đồng ý {res[name]['agree']}/{N}, κ {res[name]['kappa']:.2f}, đúng: judge chính {sum(a)}, Gemma {sum(b)}")
    if res:
        OUT.write_text(json.dumps({"date": date.today().isoformat(), "main": main, "second": SECOND, "seed": SEED, "qids": qids,
                                   "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("->", OUT.name)
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    compare()

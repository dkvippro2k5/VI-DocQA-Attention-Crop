"""Nhánh ghép H: chọn giữa câu trả lời của C5 (crop HAVC chẩn đoán tiếng Việt) và C7 v2 (LoRA mọi layer attention,
công thức D, bước 333) bằng độ tin cậy của model gốc. Khai báo trước ở scope mục 6.3 (22/12/2026).

Quy tắc chọn (cố định, không dò):
  - Mỗi câu có sẵn hai câu trả lời đã sinh (không sinh mới). Hai câu trả lời giống hệt từng ký tự thì lấy luôn.
  - Model gốc (không adapter), ảnh gốc ở max_pixels mặc định, cùng prompt p2 theo ngôn ngữ của bộ như lúc sinh đáp án;
    nối câu trả lời ứng viên rồi <|im_end|>, một lượt forward, lấy log xác suất từng token của ứng viên (kể cả
    <|im_end|>).
  - Điểm = trung bình log xác suất mỗi token. Chọn ứng viên điểm cao hơn; bằng nhau lấy C5.
  - Tổng log xác suất và số token được ghi để báo cáo, KHÔNG dùng để đổi quy tắc sau khi thấy kết quả dev.

Chạy (gốc repo, mỗi tiến trình một GPU; notebooks/hybrid_dev.ipynb gọi các lệnh này):
    CUDA_VISIBLE_DEVICES=0 python -m src.hybrid.run_hybrid score --split dev --shard 0 --nshard 2
    python -m src.hybrid.run_hybrid merge --split dev
    python -m src.hybrid.run_hybrid decide          # ở máy local, sau khi có nhãn judge (thường đã có sẵn)
"""

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

from src.crop.run_dev import DATASETS, KEEP, read_jsonl

SOURCES = {"C5": "results/C5_havc_vi/{split}_sweep_s0.45_{d}.jsonl",
           "C7v2": "results/C7_lora_full/{split}_v2_D_step333_{d}.jsonl"}
TEST_SOURCES = {"C5": "results/C5_havc_vi/test_{d}.jsonl",            # tên file test sẽ chốt khi đóng gói test
                "C7v2": "results/C7_lora_full/test_v2_D_step333_{d}.jsonl"}
OUT_DIR = Path("results/H_hybrid")
SHARDS = Path("results/_shards/hybrid")
VI = ("vitextvqa", "visr_bench_vi")
MARGIN = 2.0  # điểm %, tiêu chí đưa H vào test (scope 6.3)


def src_path(b: str, split: str, d: str) -> Path:
    return Path((SOURCES if split == "dev" else TEST_SOURCES)[b].format(split=split, d=d))


def candidates(split: str, d: str) -> list[dict]:
    rows = {b: {r["qid"]: r for r in read_jsonl(src_path(b, split, d))} for b in SOURCES}
    assert rows["C5"] and set(rows["C5"]) == set(rows["C7v2"]), f"{d}: thiếu file hoặc lệch câu giữa C5 và C7v2"
    out = []
    for q, r5 in rows["C5"].items():
        r7 = rows["C7v2"][q]
        assert r5["question"] == r7["question"] and r5["gold"] == r7["gold"], q
        out.append({"qid": q, "dataset": d, "base": r5, "C5": r5["pred"], "C7v2": r7["pred"]})
    return out


def shard_path(split, d, shard):
    return SHARDS / f"{split}_{d}_shard{shard}.jsonl"


def cmd_score(a):
    import torch
    from PIL import Image
    from src.data_prep import eval_sets
    from src.lora.common import ASSISTANT_MARK, END
    from src.vlm.prompts import answer_suffix
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL, load_qwen
    model, processor = load_qwen(DEFAULT_MODEL, DEFAULT_MAX_PIXELS, "eager", vision_fp32=True)
    tok = processor.tokenizer
    mark = tok(ASSISTANT_MARK, add_special_tokens=False)["input_ids"]
    image_of = {}
    for d in DATASETS:
        image_of.update({it["qid"]: it["image"] for it in eval_sets.load(d, a.split)})

    @torch.no_grad()
    def score(img, question, suffix, cand):
        content = [{"type": "image"}, {"type": "text", "text": question + suffix}]
        prompt = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                               add_generation_prompt=True)
        enc = processor(text=[prompt + cand + END], images=[img], return_tensors="pt").to(model.device)
        ids = enc["input_ids"][0]
        L = len(mark)
        start = [i for i in range(len(ids) - L + 1) if ids[i:i + L].tolist() == mark][-1] + L
        pos = torch.arange(start, len(ids), device=ids.device)
        logits = model(**enc).logits[0, pos - 1].float()
        lp = torch.log_softmax(logits, -1).gather(1, ids[pos][:, None])[:, 0]
        assert tok.decode(ids[pos]) == cand + END, (tok.decode(ids[pos]), cand)
        return float(lp.mean()), float(lp.sum()), int(len(pos))

    for d in DATASETS:
        items = [c for k, c in enumerate(candidates(a.split, d)) if k % a.nshard == a.shard]
        if a.limit:
            items = items[:a.limit]
        out = shard_path(a.split, d, a.shard)
        done = {r["qid"] for r in read_jsonl(out)} if out.exists() else set()
        t0 = time.time()
        for n, c in enumerate(items, 1):
            if c["qid"] in done:
                continue
            row = {"qid": c["qid"], "dataset": d}
            if c["C5"] == c["C7v2"]:
                row |= {"same": True}
            else:
                img = Image.open(image_of[c["qid"]]).convert("RGB")
                q = unicodedata.normalize("NFC", c["base"]["question"])
                torch.cuda.reset_peak_memory_stats()
                t1 = time.time()
                for b in SOURCES:
                    m, s, n_tok = score(img, q, answer_suffix(d), c[b])
                    row |= {f"mean_{b}": round(m, 5), f"sum_{b}": round(s, 4), f"ntok_{b}": n_tok}
                row |= {"same": False, "sec": round(time.time() - t1, 2),
                        "vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 50 == 0 or n <= 2:
                print(f"[{a.shard}] {d} {n}/{len(items)} | {(time.time() - t0) / 60:.1f} phút", flush=True)
        print(f"[{a.shard}] xong {d}", flush=True)


def choose(s: dict) -> str:
    if s["same"]:
        return "same"
    return "C7v2" if s["mean_C7v2"] > s["mean_C5"] else "C5"   # bằng nhau lấy C5


def cmd_merge(a):
    summary = {}
    for d in DATASETS:
        sc = {}
        for p in sorted(SHARDS.glob(f"{a.split}_{d}_shard*.jsonl")):
            sc.update({r["qid"]: r for r in read_jsonl(p)})
        cands = candidates(a.split, d)
        missing = [c["qid"] for c in cands if c["qid"] not in sc]
        out = OUT_DIR / f"{a.split}_{d}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for c in cands:
                if c["qid"] not in sc:
                    continue
                s = sc[c["qid"]]
                pick = choose(s)
                row = {k: c["base"][k] for k in KEEP if c["base"].get(k) is not None}
                row |= {"branch": "H", "pred": c["C5"] if pick in ("same", "C5") else c["C7v2"], "picked": pick,
                        "pred_C5": c["C5"], "pred_C7v2": c["C7v2"]} | {k: v for k, v in s.items() if k not in ("qid", "dataset")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[out.as_posix()] = {"n": len(cands) - len(missing), "missing": len(missing)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def cmd_decide(a):
    """Tiêu chí scope 6.3: trung bình 2 bộ tiếng Việt của J(H) − J(C5) ≥ MARGIN điểm % thì đưa H vào test."""
    from src.eval.judge import item_key
    from src.eval.stats import JUDGE_SELECTION, load_judge_labels
    jm = json.loads(JUDGE_SELECTION.read_text(encoding="utf-8"))["main_judge"]
    labels = load_judge_labels(jm)

    def lab(r, pred):
        v = labels.get(item_key(jm, r["question"], r.get("answers") or [r["gold"]], pred))
        if v is None:
            sys.exit(f"thiếu nhãn judge: {r['qid']} (chấm judge trước)")
        return int(v)
    table = {}
    for d in DATASETS:
        rows = read_jsonl(OUT_DIR / f"dev_{d}.jsonl")
        assert rows, f"chưa merge {d}"
        c5 = [lab(r, r["pred_C5"]) for r in rows]
        c7 = [lab(r, r["pred_C7v2"]) for r in rows]
        h = [lab(r, r["pred"]) for r in rows]
        n = len(rows)
        diff = [r for r in rows if r["picked"] != "same"]
        table[d] = {"n": n, "J_C5": round(100 * sum(c5) / n, 2), "J_C7v2": round(100 * sum(c7) / n, 2),
                    "J_H": round(100 * sum(h) / n, 2), "J_oracle": round(100 * sum(max(x, y) for x, y in zip(c5, c7)) / n, 2),
                    "n_diff_answers": len(diff), "picked_C7v2": sum(r["picked"] == "C7v2" for r in rows),
                    "right_pick_when_one_correct": sum(1 for r, x, y, z in zip(rows, c5, c7, h) if x != y and z == 1),
                    "n_one_correct": sum(1 for x, y in zip(c5, c7) if x != y)}
    gain = sum(table[d]["J_H"] - table[d]["J_C5"] for d in VI) / len(VI)
    res = {"rule": f"mean_VI(J_H − J_C5) ≥ {MARGIN} điểm % thì đưa H vào test (scope 6.3, 22/12/2026)",
           "judge_model": jm, "table": table, "mean_vi_gain_over_C5": round(gain, 2), "include_in_test": gain >= MARGIN,
           "date": time.strftime("%Y-%m-%d")}
    (OUT_DIR / "dev_decision.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p = sub.add_parser("merge")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    sub.add_parser("decide")
    a = ap.parse_args()
    {"score": cmd_score, "merge": cmd_merge, "decide": cmd_decide}[a.cmd](a)


if __name__ == "__main__":
    main()

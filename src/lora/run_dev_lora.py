"""Đánh giá các adapter LoRA của C6, C7 trên dev 4 bộ của thiết kế 2 × 2 (scope mục 8, khai báo 05/12/2026).

Mỗi nhánh có 3 adapter: 1/3, 2/3 và cuối epoch (src/lora/train.py --keep_at auto; mỗi thư mục adapter có
keep_meta.json ghi lượt train, bước, sha256 danh sách train). Với mỗi adapter: sinh đáp án cho mọi câu dev, đúng đường
suy luận của B0 (src/vlm/qwen.load_qwen + answer: LLM fp16, vision fp32, eager, max_pixels mặc định, prompt p2 theo
ngôn ngữ của bộ, greedy, max_new_tokens 384). Adapter không gộp vào trọng số (giữ nguyên trọng số gốc fp16). Mỗi adapter
một lần nạp model riêng (không nạp nhiều adapter vào cùng PeftModel rồi chuyển qua lại), cùng cách eval_adapter.py đã kiểm.

Kiểm: model gốc chưa gắn adapter (cùng lần nạp với adapter đầu tiên) phải trả lời trùng B0 đã lưu trên n câu đầu mỗi bộ
của shard (không phụ thuộc --limit), tức đường nạp model giống B0.
Không trùng hết vẫn chạy, nhưng ghi lại để báo cáo (B0 chạy 1 tiến trình trên 2 GPU, ở đây mỗi tiến trình 1 GPU).

Chọn số bước (lệnh `select`, sau khi chấm judge mọi file): số bước có trung bình độ chính xác judge của C6 và C7 trên
dev gộp 4 bộ cao nhất; hòa thì lấy số bước nhỏ hơn. Ghi results/lora_step_selection.json. Chỉ dev, không bao giờ test.

Chạy (từ gốc repo, mỗi tiến trình một GPU; notebooks/lora_dev_eval.ipynb gọi các lệnh này):
    CUDA_VISIBLE_DEVICES=0 python -m src.lora.run_dev_lora gen --adapters /kaggle/input/.../lora_adapters --shard 0 --nshard 2
    python -m src.lora.run_dev_lora merge --adapters /kaggle/input/.../lora_adapters
    python -m src.lora.run_dev_lora select        # máy local, sau khi chấm judge
Chạy lại thì bỏ qua câu đã có trong file shard (tiếp tục khi phiên Kaggle bị ngắt).
"""

import argparse
import json
import sys
import time
from pathlib import Path

from src.crop.run_dev import DATASETS, SPLIT, base_row, done_qids, items_for, read_jsonl, write

BRANCH_DIR = {"C6": "C6_lora_heads", "C7": "C7_lora_full"}
SHARDS = Path("results/_shards/lora")
SEED = 0


def discover(root: str, branches=None) -> list:
    """Mọi adapter dưới root (có keep_meta.json + adapter_config.json). Nhánh suy từ tên lượt (c6_…, c7_…).
    Kiểm: mọi adapter cùng danh sách train (sha256) và cùng tổng số bước; mỗi nhánh đủ cùng một tập bước."""
    out = []
    for m in sorted(Path(root).rglob("keep_meta.json")):
        if not (m.parent / "adapter_config.json").exists():
            continue
        k = json.loads(m.read_text(encoding="utf-8"))
        b = k["run"][:2].upper()
        assert b in BRANCH_DIR, f"không suy được nhánh từ tên lượt {k['run']}"
        if branches and b not in branches:
            continue
        out.append({"branch": b, "run": k["run"], "step": k["step"], "steps_total": k["steps_total"],
                    "data_sha": k["data_sha"], "path": str(m.parent), "tag": f"step{k['step']}"})
    assert out, f"không thấy adapter nào (keep_meta.json) dưới {root}"
    assert len({a["data_sha"] for a in out}) == 1, "các adapter train trên danh sách khác nhau"
    assert len({a["steps_total"] for a in out}) == 1, "các adapter có tổng số bước khác nhau"
    seen = {}
    for a in out:
        key = (a["branch"], a["step"])
        assert key not in seen, f"hai adapter cùng nhánh, cùng bước: {seen.get(key)} và {a['path']}"
        seen[key] = a["path"]
    steps = {b: sorted(a["step"] for a in out if a["branch"] == b) for b in {a["branch"] for a in out}}
    assert len({tuple(v) for v in steps.values()}) == 1, f"C6 và C7 khác tập bước: {steps}"
    return sorted(out, key=lambda a: (a["branch"], a["step"]))


def shard_path(a: dict, dataset: str, shard: int) -> Path:
    return SHARDS / f"{a['branch']}_{a['tag']}_{dataset}_shard{shard}.jsonl"


def out_path(branch: str, tag: str, dataset: str) -> Path:
    """Tên bắt đầu bằng dev_ để judge.py pack đọc được."""
    return Path("results") / BRANCH_DIR[branch] / f"dev_{tag}_{dataset}.jsonl"


def cmd_gen(a):
    import random
    import numpy as np
    import torch
    import unicodedata
    from peft import PeftModel
    from PIL import Image
    from src.vlm.prompts import answer_suffix, MAX_NEW_TOKENS
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL, answer, is_degenerate, load_qwen

    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    adapters = discover(a.adapters, a.branches)
    items = items_for(a.shard, a.nshard, a.limit)
    todo = [ad for ad in adapters
            if any(it["qid"] not in done_qids(shard_path(ad, it["dataset"], a.shard)) for it in items)]
    print(f"[{a.shard}] {len(items)} câu | adapter: {[(x['branch'], x['step']) for x in adapters]} | còn {len(todo)}",
          flush=True)
    if not todo:
        return
    gen = lambda m, it, img: answer(m, processor, img, unicodedata.normalize("NFC", it["question"]),
                                    answer_suffix(it["dataset"]), MAX_NEW_TOKENS)
    zp = SHARDS / f"zero_check_shard{a.shard}.json"
    zero_items = items_for(a.shard, a.nshard, None)   # không theo --limit: lượt chạy thử không làm phép kiểm nhỏ đi
    model = None
    for ad in todo:
        if model is not None:   # giải phóng lần nạp trước (PeftModel bọc chính base nên phải xóa cả hai)
            del model, base
            torch.cuda.empty_cache()
        t0 = time.time()
        base, processor = load_qwen(DEFAULT_MODEL, DEFAULT_MAX_PIXELS, "eager", vision_fp32=True)   # đúng đường nạp của B0
        if not zp.exists():   # kiểm model gốc so với B0, một lần mỗi tiến trình, trước khi gắn adapter
            res = []
            for d in DATASETS:
                ref = {r["qid"]: r["pred"] for r in read_jsonl(Path(f"results/B0_base/dev_{d}.jsonl"))}
                for it in [x for x in zero_items if x["dataset"] == d][:a.n_zero]:
                    p = gen(base, it, Image.open(it["image"]).convert("RGB"))
                    res.append({"qid": it["qid"], "dataset": d, "same": p == ref.get(it["qid"]), "pred": p,
                                "b0_pred": ref.get(it["qid"])})
            zp.parent.mkdir(parents=True, exist_ok=True)
            zp.write_text(json.dumps({"same": sum(r["same"] for r in res), "n": len(res), "torch": torch.__version__,
                                      "gpu": torch.cuda.get_device_name(0), "rows": res}, ensure_ascii=False, indent=1),
                          encoding="utf-8")
            print(f"[{a.shard}] model gốc: {sum(r['same'] for r in res)}/{len(res)} câu trùng B0", flush=True)
        model = PeftModel.from_pretrained(base, ad["path"]).eval()
        sec_load = round(time.time() - t0, 1)
        done = {d: done_qids(shard_path(ad, d, a.shard)) for d in DATASETS}
        t_ad = time.time()
        for n, it in enumerate(items, 1):
            d = it["dataset"]
            if it["qid"] in done[d]:
                continue
            img = Image.open(it["image"]).convert("RGB")
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            p = gen(model, it, img)
            write(shard_path(ad, d, a.shard),
                  base_row(it, img) | dict(branch=ad["branch"], run=ad["run"], step=ad["step"], pred=p,
                                           degenerate=is_degenerate(p), sec=round(time.time() - t, 2),
                                           vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
            if n % 50 == 0 or n <= 2:
                print(f"[{a.shard}] {ad['branch']} bước {ad['step']} | {n}/{len(items)} {d} | "
                      f"{(time.time() - t_ad) / 60:.1f} phút | {p[:50]!r}", flush=True)
        print(f"[{a.shard}] xong {ad['branch']} bước {ad['step']} ({(time.time() - t_ad) / 60:.1f} phút, nạp model {sec_load}s)",
              flush=True)


def cmd_merge(a):
    """Gộp shard theo đúng thứ tự câu của eval_sets, ghi cấu hình cạnh kết quả; báo câu thiếu."""
    import hashlib
    from src.data_prep import eval_sets
    from src.vlm.prompts import PROMPT_VERSION, MAX_NEW_TOKENS
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL
    adapters = discover(a.adapters, a.branches)
    summary = {}
    for ad in adapters:
        for d in DATASETS:
            rows = {}
            for p in sorted(SHARDS.glob(f"{ad['branch']}_{ad['tag']}_{d}_shard*.jsonl")):
                for r in read_jsonl(p):
                    rows[r["qid"]] = r
            order = [it["qid"] for it in eval_sets.load(d, SPLIT)]
            missing = [q for q in order if q not in rows]
            out = out_path(ad["branch"], ad["tag"], d)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                for q in order:
                    if q in rows:
                        f.write(json.dumps(rows[q], ensure_ascii=False) + "\n")
            summary[out.as_posix()] = {"n": len(order) - len(missing), "missing": len(missing),
                                       "degenerate": sum(r.get("degenerate", False) for r in rows.values())}
    zero = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SHARDS.glob("zero_check_shard*.json"))]
    for b in sorted({ad["branch"] for ad in adapters}):
        cfg = {"branch": b, "split": SPLIT, "datasets": DATASETS, "model": DEFAULT_MODEL, "dtype": "float16",
               "vision_dtype": "float32", "attn": "eager", "max_pixels": DEFAULT_MAX_PIXELS, "prompt_version": PROMPT_VERSION,
               "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "seed": SEED, "adapter_merged": False,
               "adapters": [{k: ad[k] for k in ("run", "step", "steps_total", "data_sha", "tag")} |
                            {"adapter_sha256": hashlib.sha256(
                                (Path(ad["path"]) / "adapter_model.safetensors").read_bytes()).hexdigest()
                             if (Path(ad["path"]) / "adapter_model.safetensors").exists() else None}
                            for ad in adapters if ad["branch"] == b],
               "zero_adapter_check": [{k: z[k] for k in ("same", "n", "torch", "gpu")} for z in zero],
               "files": {k: v for k, v in summary.items() if f"/{BRANCH_DIR[b]}/" in k},
               "versions": _versions(), "date": time.strftime("%Y-%m-%d")}
        p = Path("results") / BRANCH_DIR[b] / "dev_steps_config.json"
        p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for z in zero:
        print(f"model gốc: {z['same']}/{z['n']} câu trùng B0 ({z['gpu']}, torch {z['torch']})")
    if any(v["missing"] for v in summary.values()):
        print("CẢNH BÁO: còn câu thiếu; chạy lại lệnh gen (tự bỏ qua câu đã xong) rồi merge lại")


def _versions() -> dict:
    try:
        from src.lora.common import versions
        return versions()
    except Exception as e:   # merge có thể chạy ở máy không có GPU
        return {"error": repr(e)}


def cmd_select(a):
    """Quy tắc khai báo trước (scope mục 8): argmax_bước mean(J_C6(bước), J_C7(bước)) trên dev gộp 4 bộ; hòa thì lấy
    số bước nhỏ hơn. Chạy sau khi đã chấm judge mọi file dev_step*_*."""
    from src.eval.judge import item_key
    from src.eval.stats import JUDGE_SELECTION, load_judge_labels
    jmodel = json.loads(JUDGE_SELECTION.read_text(encoding="utf-8"))["main_judge"]
    labels = load_judge_labels(jmodel)
    steps = {}
    for b, bd in BRANCH_DIR.items():
        steps[b] = sorted({int(p.name.split("_")[1][4:]) for p in (Path("results") / bd).glob("dev_step*_*.jsonl")
                           if not p.stem.endswith("_judge")})
    assert steps["C6"] and steps["C6"] == steps["C7"], f"C6 và C7 phải có cùng tập bước: {steps}"
    table, missing = {}, 0
    for s in steps["C6"]:
        for b in BRANCH_DIR:
            per = {}
            for d in DATASETS:
                rows = read_jsonl(out_path(b, f"step{s}", d))
                v = [labels.get(item_key(jmodel, r["question"], r.get("answers") or [r["gold"]], r["pred"])) for r in rows]
                missing += sum(x is None for x in v)
                per[d] = {"n": len(v), "correct": sum(x == 1 for x in v)}
            n, c = sum(p["n"] for p in per.values()), sum(p["correct"] for p in per.values())
            table[f"{b}_step{s}"] = {"pooled_acc": round(c / max(n, 1), 4), "n": n, "per_dataset": per}
    if missing:
        sys.exit(f"{missing} câu chưa có nhãn judge: chấm judge các file dev_step* trước")
    ns = {v["n"] for v in table.values()}
    assert len(ns) == 1, f"số câu khác nhau giữa các file: {ns}"
    score = {s: (table[f"C6_step{s}"]["pooled_acc"] + table[f"C7_step{s}"]["pooled_acc"]) / 2 for s in steps["C6"]}
    best = max(score.values())
    s_star = min(s for s in score if score[s] == best)
    out = {"rule": "argmax_bước mean(J_C6, J_C7) trên dev gộp 4 bộ; hòa lấy số bước nhỏ hơn (scope mục 8, 05/12/2026)",
           "judge_model": jmodel, "steps": steps["C6"], "mean_C6_C7": {f"step{s}": round(v, 4) for s, v in score.items()},
           "step_star": s_star, "table": table, "date": time.strftime("%Y-%m-%d")}
    Path("results/lora_step_selection.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("mean_C6_C7", "step_star")}, ensure_ascii=False, indent=1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--adapters", required=True, help="thư mục chứa các thư mục adapter (có keep_meta.json)")
        p.add_argument("--branches", nargs="*", default=None, choices=list(BRANCH_DIR))
        if name == "gen":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--nshard", type=int, default=1)
            p.add_argument("--limit", type=int, default=None, help="chỉ chạy thử: số câu đầu mỗi bộ")
            p.add_argument("--n_zero", type=int, default=5, help="số câu đầu mỗi bộ cho phép kiểm model gốc so với B0")
    sub.add_parser("select")
    a = ap.parse_args()
    {"gen": cmd_gen, "merge": cmd_merge, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()

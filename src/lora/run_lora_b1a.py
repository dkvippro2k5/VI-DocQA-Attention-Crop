"""Kiểm tra trước v2 (docs/LoRA_v2_ghi_chu.md mục 7, 13/12/2026): C7 với ngân sách pixel của B1a.

Câu hỏi: lợi ích của B1a ở VisR (51,0 → 62,2) có cộng được với LoRA không, hay LoRA (train ở max_pixels mặc định) không
dùng được ảnh nhiều token hơn. Chỉ đổi inference, không train lại.

Đường suy luận giống hệt B1a (src/crop/run_dev.py, Runner.processor_b1a): một ảnh nguyên, processor max_pixels =
2 × DEFAULT_MAX_PIXELS, không phóng ảnh, cùng prompt p2, greedy, 384 token. Vision attention chia theo head khi ảnh lớn
(src/vlm/qwen.chunk_large_vision_attention, như lượt B1a). Adapter mặc định: C7 ở bước đã chọn
(results/lora_step_selection.json), không gộp vào trọng số.

Kiểm: model gốc chưa gắn adapter, cùng processor B1a, phải trả lời trùng B1a đã lưu
(results/B1_preproc/dev_b1a_<bộ>.jsonl) trên n câu đầu mỗi bộ của shard.

Mặc định chạy hai bộ tiếng Việt (VisR là câu hỏi chính; ViTextVQA có 97/300 ảnh vượt max_pixels mặc định).
Đây là phân tích chẩn đoán trên dev, không phải nhánh mới của thiết kế 2 × 2.

Chạy (gốc repo, mỗi tiến trình một GPU; notebooks/lora_probe_dev.ipynb gọi các lệnh này):
    CUDA_VISIBLE_DEVICES=0 python -m src.lora.run_lora_b1a gen --adapters <thư mục adapter> --shard 0 --nshard 2
    python -m src.lora.run_lora_b1a merge --adapters <thư mục adapter>
"""

import argparse
import json
import sys
import time
from pathlib import Path

from src.crop.run_dev import SPLIT, base_row, done_qids, read_jsonl, write
from src.lora.run_dev_lora import BRANCH_DIR, SEED, _versions, discover
from src.lora.run_lora_crop import step_star

SHARDS = Path("results/_shards/lora_b1a")
VI_DATASETS = ["visr_bench_vi", "vitextvqa"]
B1A_FACTOR = 2   # như Runner(max_pixels_b1a_factor=2) của src/crop/run_dev.py


def pick_adapters(a) -> list:
    step = a.step or step_star()
    ads = [ad for ad in discover(a.adapters, a.branches) if ad["step"] == step]
    assert ads, f"không thấy adapter bước {step} của {a.branches}"
    for ad in ads:
        ad["tag"] = f"step{step}_b1a"
    return ads


def shard_path(ad: dict, dataset: str, shard: int) -> Path:
    return SHARDS / f"{ad['branch']}_{ad['tag']}_{dataset}_shard{shard}.jsonl"


def out_path(branch: str, tg: str, dataset: str) -> Path:
    return Path("results") / BRANCH_DIR[branch] / f"dev_{tg}_{dataset}.jsonl"


def items_for(datasets, shard: int, nshard: int, limit):
    from src.data_prep import eval_sets
    out = []
    for d in datasets:
        its = eval_sets.load(d, SPLIT)
        assert all(it["split"] == SPLIT for it in its), "chỉ chạy dev"
        its = its[:limit] if limit else its
        out += [it for k, it in enumerate(its) if k % nshard == shard]
    return out


def cmd_gen(a):
    import random
    import unicodedata
    import numpy as np
    import torch
    from peft import PeftModel
    from PIL import Image
    from src.vlm.prompts import answer_suffix, MAX_NEW_TOKENS
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL, answer, is_degenerate, load_qwen

    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    max_pixels = DEFAULT_MAX_PIXELS * B1A_FACTOR
    b1a = {d: {r["qid"]: r for r in read_jsonl(Path(f"results/B1_preproc/dev_b1a_{d}.jsonl"))} for d in a.datasets}
    ads = pick_adapters(a)
    items = items_for(a.datasets, a.shard, a.nshard, a.limit)
    print(f"[{a.shard}] {len(items)} câu | max_pixels={max_pixels} | adapter: {[(x['branch'], x['step']) for x in ads]}",
          flush=True)

    def gen(m, proc, it, img):
        return answer(m, proc, [img], unicodedata.normalize("NFC", it["question"]), answer_suffix(it["dataset"]),
                      MAX_NEW_TOKENS)

    zp = SHARDS / f"zero_check_shard{a.shard}.json"
    zero_items = items_for(a.datasets, a.shard, a.nshard, None)
    model = None
    for ad in ads:
        if all(it["qid"] in done_qids(shard_path(ad, it["dataset"], a.shard)) for it in items):
            continue
        if model is not None:
            del model, base
            torch.cuda.empty_cache()
        base, processor = load_qwen(DEFAULT_MODEL, max_pixels, "eager", vision_fp32=True)
        if not zp.exists():   # model gốc + processor B1a phải tái lập B1a
            res = []
            for d in a.datasets:
                for it in [x for x in zero_items if x["dataset"] == d][:a.n_zero]:
                    p = gen(base, processor, it, Image.open(it["image"]).convert("RGB"))
                    ref = b1a[d][it["qid"]]["pred"]
                    res.append({"qid": it["qid"], "dataset": d, "same": p == ref, "pred": p, "b1a_pred": ref})
            zp.parent.mkdir(parents=True, exist_ok=True)
            zp.write_text(json.dumps({"same": sum(r["same"] for r in res), "n": len(res), "torch": torch.__version__,
                                      "gpu": torch.cuda.get_device_name(0), "rows": res}, ensure_ascii=False, indent=1),
                          encoding="utf-8")
            print(f"[{a.shard}] model gốc + B1a: {sum(r['same'] for r in res)}/{len(res)} câu trùng B1a", flush=True)
        model = PeftModel.from_pretrained(base, ad["path"]).eval()
        done = {d: done_qids(shard_path(ad, d, a.shard)) for d in a.datasets}
        t_ad = time.time()
        for n, it in enumerate(items, 1):
            d = it["dataset"]
            if it["qid"] in done[d]:
                continue
            img = Image.open(it["image"]).convert("RGB")
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            inp_tok = processor.image_processor(images=[img], return_tensors="pt")["image_grid_thw"]
            p = gen(model, processor, it, img)
            write(shard_path(ad, d, a.shard),
                  base_row(it, img) | dict(branch=ad["branch"], run=ad["run"], step=ad["step"], input="b1a",
                                           max_pixels=max_pixels, n_vis_tokens=int(inp_tok.prod(-1).sum().item() // 4),
                                           pred=p, degenerate=is_degenerate(p), sec=round(time.time() - t, 2),
                                           vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
            if n % 50 == 0 or n <= 2:
                print(f"[{a.shard}] {ad['branch']} bước {ad['step']} + B1a | {n}/{len(items)} {d} | "
                      f"{(time.time() - t_ad) / 60:.1f} phút | {p[:50]!r}", flush=True)
        print(f"[{a.shard}] xong {ad['branch']} bước {ad['step']} + B1a ({(time.time() - t_ad) / 60:.1f} phút)", flush=True)


def cmd_merge(a):
    import hashlib
    from src.data_prep import eval_sets
    from src.vlm.prompts import PROMPT_VERSION, MAX_NEW_TOKENS
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL
    summary = {}
    for ad in pick_adapters(a):
        for d in a.datasets:
            rows = {}
            for p in sorted(SHARDS.glob(f"{ad['branch']}_{ad['tag']}_{d}_shard*.jsonl")):
                rows |= {r["qid"]: r for r in read_jsonl(p)}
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
        apath = Path(ad["path"]) / "adapter_model.safetensors"
        cfg = {"analysis": "kiểm tra trước v2 (docs/LoRA_v2_ghi_chu.md mục 7): LoRA + ngân sách pixel B1a",
               "branch": ad["branch"], "run": ad["run"], "step": ad["step"], "data_sha": ad["data_sha"],
               "adapter_sha256": hashlib.sha256(apath.read_bytes()).hexdigest() if apath.exists() else None,
               "input": "b1a: một ảnh nguyên, max_pixels gấp đôi, không phóng ảnh", "split": SPLIT,
               "datasets": a.datasets, "model": DEFAULT_MODEL, "dtype": "float16", "vision_dtype": "float32",
               "attn": "eager", "max_pixels": DEFAULT_MAX_PIXELS * B1A_FACTOR, "prompt_version": PROMPT_VERSION,
               "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "seed": SEED, "adapter_merged": False,
               "zero_adapter_check": [{k: z[k] for k in ("same", "n", "torch", "gpu")} for z in
                                      (json.loads(p.read_text(encoding="utf-8"))
                                       for p in sorted(SHARDS.glob("zero_check_shard*.json")))],
               "files": {k: v for k, v in summary.items() if f"/{BRANCH_DIR[ad['branch']]}/" in k},
               "versions": _versions(), "date": time.strftime("%Y-%m-%d")}
        (Path("results") / BRANCH_DIR[ad["branch"]] / f"dev_{ad['tag']}_config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if any(v["missing"] for v in summary.values()):
        print("CẢNH BÁO: còn câu thiếu; chạy lại gen rồi merge lại")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--adapters", required=True)
        p.add_argument("--branches", nargs="*", default=["C7"], choices=list(BRANCH_DIR))
        p.add_argument("--step", type=int, default=None, help="mặc định: step_star trong results/lora_step_selection.json")
        p.add_argument("--datasets", nargs="*", default=VI_DATASETS)
        if name == "gen":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--nshard", type=int, default=1)
            p.add_argument("--limit", type=int, default=None)
            p.add_argument("--n_zero", type=int, default=3)
    a = ap.parse_args()
    {"gen": cmd_gen, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()

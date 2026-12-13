"""Phân tích bổ sung 2 của scope (chốt 19/11/2026): fine-tune và crop có bổ sung cho nhau không.

Model LoRA (mặc định C7 ở bước đã chọn trong results/lora_step_selection.json) đọc ảnh nguyên kèm **đúng cửa sổ crop
của C5** ở s* (results/crop_size_selection.json), lấy từ results/C5_havc_vi/dev_sweep_s<s*>_<bộ>.jsonl. Cửa sổ do model
gốc sinh ra và dùng chung, nên không phải chẩn đoán lại head trên model đã LoRA. Cách ghép ảnh giống hệt C5
(src/crop/run_dev.py: [ảnh nguyên, upscale_crop(ảnh.crop(bbox), max_pixels)], cùng prompt p2, greedy, 384 token).

Bốn ô của phép so:
    B0 (ảnh nguyên)            results/B0_base/dev_<bộ>.jsonl
    B0 + crop C5  (= C5)       results/C5_havc_vi/dev_sweep_s0.45_<bộ>.jsonl
    C7 (ảnh nguyên)            results/C7_lora_full/dev_step<k>_<bộ>.jsonl
    C7 + crop C5               results/C7_lora_full/dev_step<k>_c5crop_<bộ>.jsonl   (script này)
Đại lượng báo cáo: (C7+crop − C7) − (C5 − B0), paired bootstrap theo câu. Scope ghi nhóm chính là VisR `short`; ở đây
chạy cả 4 bộ dev, các bộ khác chỉ báo cáo mô tả.

Kiểm: model gốc chưa gắn adapter, cùng ảnh ghép, phải trả lời trùng C5 đã lưu trên n câu đầu mỗi bộ của shard
(đường ghép ảnh giống C5).

Chạy (gốc repo, mỗi tiến trình một GPU; notebooks/lora_crop_dev.ipynb gọi các lệnh này):
    CUDA_VISIBLE_DEVICES=0 python -m src.lora.run_lora_crop gen --adapters <thư mục adapter> --shard 0 --nshard 2
    python -m src.lora.run_lora_crop merge --adapters <thư mục adapter>
Chỉ dev. Chạy lại thì bỏ qua câu đã có trong shard.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from src.crop.run_dev import DATASETS, SPLIT, base_row, done_qids, items_for, read_jsonl, tag, upscale_crop, write
from src.lora.run_dev_lora import BRANCH_DIR, SEED, _versions, discover

SHARDS = Path("results/_shards/lora_crop")


def s_star() -> float:
    return json.loads(Path("results/crop_size_selection.json").read_text(encoding="utf-8"))["s_star"]


def step_star() -> int:
    return json.loads(Path("results/lora_step_selection.json").read_text(encoding="utf-8"))["step_star"]


def c5_rows(dataset: str, s: float) -> dict:
    p = Path(f"results/C5_havc_vi/dev_sweep_{tag(s)}_{dataset}.jsonl")
    rows = {r["qid"]: r for r in read_jsonl(p)}
    assert rows, f"không có {p}"
    return rows


def pick_adapters(a) -> list:
    step = a.step or step_star()
    ads = [ad for ad in discover(a.adapters, a.branches) if ad["step"] == step]
    assert ads, f"không thấy adapter bước {step} của {a.branches}"
    for ad in ads:
        ad["tag"] = f"step{step}_c5crop"
    return ads


def shard_path(ad: dict, dataset: str, shard: int) -> Path:
    return SHARDS / f"{ad['branch']}_{ad['tag']}_{dataset}_shard{shard}.jsonl"


def out_path(branch: str, tg: str, dataset: str) -> Path:
    return Path("results") / BRANCH_DIR[branch] / f"dev_{tg}_{dataset}.jsonl"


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
    s = s_star()
    c5 = {d: c5_rows(d, s) for d in DATASETS}
    ads = pick_adapters(a)
    items = items_for(a.shard, a.nshard, a.limit)
    print(f"[{a.shard}] {len(items)} câu | s*={s} | adapter: {[(x['branch'], x['step']) for x in ads]}", flush=True)

    def images(it):
        img = Image.open(it["image"]).convert("RGB")
        box = tuple(c5[it["dataset"]][it["qid"]]["bbox"])
        return img, [img, upscale_crop(img.crop(box), DEFAULT_MAX_PIXELS)], box

    gen = lambda m, it, ims: answer(m, processor, ims, unicodedata.normalize("NFC", it["question"]),
                                    answer_suffix(it["dataset"]), MAX_NEW_TOKENS)
    zp = SHARDS / f"zero_check_shard{a.shard}.json"
    zero_items = items_for(a.shard, a.nshard, None)
    model = None
    for ad in ads:
        if all(it["qid"] in done_qids(shard_path(ad, it["dataset"], a.shard)) for it in items):
            continue
        if model is not None:
            del model, base
            torch.cuda.empty_cache()
        base, processor = load_qwen(DEFAULT_MODEL, DEFAULT_MAX_PIXELS, "eager", vision_fp32=True)
        if not zp.exists():   # model gốc + crop C5 phải tái lập C5
            res = []
            for d in DATASETS:
                for it in [x for x in zero_items if x["dataset"] == d][:a.n_zero]:
                    _, ims, _ = images(it)
                    p = gen(base, it, ims)
                    ref = c5[d][it["qid"]]["pred"]
                    res.append({"qid": it["qid"], "dataset": d, "same": p == ref, "pred": p, "c5_pred": ref})
            zp.parent.mkdir(parents=True, exist_ok=True)
            zp.write_text(json.dumps({"same": sum(r["same"] for r in res), "n": len(res), "torch": torch.__version__,
                                      "gpu": torch.cuda.get_device_name(0), "rows": res}, ensure_ascii=False, indent=1),
                          encoding="utf-8")
            print(f"[{a.shard}] model gốc + crop C5: {sum(r['same'] for r in res)}/{len(res)} câu trùng C5", flush=True)
        model = PeftModel.from_pretrained(base, ad["path"]).eval()
        done = {d: done_qids(shard_path(ad, d, a.shard)) for d in DATASETS}
        t_ad = time.time()
        for n, it in enumerate(items, 1):
            d = it["dataset"]
            if it["qid"] in done[d]:
                continue
            img, ims, box = images(it)
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            p = gen(model, it, ims)
            write(shard_path(ad, d, a.shard),
                  base_row(it, img) | dict(branch=ad["branch"], run=ad["run"], step=ad["step"], crop_from="C5", size=s,
                                           bbox=list(box), pred=p, degenerate=is_degenerate(p),
                                           sec=round(time.time() - t, 2),
                                           vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
            if n % 50 == 0 or n <= 2:
                print(f"[{a.shard}] {ad['branch']} bước {ad['step']} + crop | {n}/{len(items)} {d} | "
                      f"{(time.time() - t_ad) / 60:.1f} phút | {p[:50]!r}", flush=True)
        print(f"[{a.shard}] xong {ad['branch']} bước {ad['step']} + crop ({(time.time() - t_ad) / 60:.1f} phút)", flush=True)


def cmd_merge(a):
    import hashlib
    from src.data_prep import eval_sets
    from src.vlm.prompts import PROMPT_VERSION, MAX_NEW_TOKENS
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL
    ads = pick_adapters(a)
    summary = {}
    for ad in ads:
        for d in DATASETS:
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
        cfg = {"analysis": "scope, phân tích bổ sung 2 (19/11/2026): LoRA + cửa sổ crop C5", "branch": ad["branch"],
               "run": ad["run"], "step": ad["step"], "data_sha": ad["data_sha"],
               "adapter_sha256": hashlib.sha256(apath.read_bytes()).hexdigest() if apath.exists() else None,
               "crop_from": "C5_havc_vi", "s_star": s_star(), "split": SPLIT, "datasets": DATASETS,
               "model": DEFAULT_MODEL, "dtype": "float16", "vision_dtype": "float32", "attn": "eager",
               "max_pixels": DEFAULT_MAX_PIXELS, "prompt_version": PROMPT_VERSION, "max_new_tokens": MAX_NEW_TOKENS,
               "decoding": "greedy", "seed": SEED, "adapter_merged": False,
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
        if name == "gen":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--nshard", type=int, default=1)
            p.add_argument("--limit", type=int, default=None)
            p.add_argument("--n_zero", type=int, default=5)
    a = ap.parse_args()
    {"gen": cmd_gen, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()

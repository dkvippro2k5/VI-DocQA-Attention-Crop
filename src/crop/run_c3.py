"""Nhánh C3 (ViCrop `rel_att`, theo code gốc mllms_know) trên dev 4 bộ của thiết kế 2 × 2.

Cấu hình khai báo trước ở scope mục 6.2, phần "C3" (21/12/2026, trước khi chạy). Tóm tắt:
  - Bản đồ: `rel_att` ở layer 22 (mặc định của bản gốc, không dò layer), prompt câu hỏi = câu hỏi + câu chỉ dẫn p2,
    prompt chung = "Write a general description of the image." + cùng câu chỉ dẫn (bản gốc nối cùng câu chỉ dẫn vào
    cả hai prompt). Ảnh vào lượt lấy attention: ảnh gốc ở max_pixels mặc định, như B0 và HAVC.
  - Hộp: hàm gốc `bbox_from_att_image_adaptive` (chép nguyên văn). Cạnh cơ sở theo cùng lưới tương đối với C4, C5:
    s · sqrt(W·H), s ∈ {0,20; 0,30; 0,45} (bản gốc dùng 224 px với max_pixels 256·28·28, không dùng được chung cho
    4 bộ có diện tích ảnh chênh nhau khoảng 8 lần; xem run_dev).
  - Trả lời: ảnh gốc + ảnh crop phóng (bicubic) tới max_pixels, prompt p2, giải mã tham lam, 384 token; giống hệt
    C4, C5. Bản gốc dùng max_new_tokens 20 và câu chỉ dẫn tiếng Anh "single word or phrase"; C3 dùng prompt chung
    của mọi nhánh (CLAUDE.md).
  - Chọn s*_C3 = argmax J(C3, s) trên dev gộp 4 bộ (judge chính), bằng nhau lấy s nhỏ hơn. Lệnh `select`.

Chạy (từ gốc repo, mỗi tiến trình một GPU; notebooks/c3_dev.ipynb gọi các lệnh này):
    CUDA_VISIBLE_DEVICES=0 python -m src.crop.run_c3 sweep --shard 0 --nshard 2
    python -m src.crop.run_c3 merge
    python -m src.crop.run_c3 select          # sau khi đã chấm judge mọi file results/C3_vicrop/dev_sweep_*
Chạy lại thì bỏ qua câu đã có trong file shard.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.crop.run_dev import (DATASETS, SEED, SHARDS, SIZES, SPLIT, base_row, coverage, done_qids, items_for, read_jsonl,
                              side_px, tag, upscale_crop, write)

BRANCH = "C3"
OUT_DIR = Path("results/C3_vicrop")
STAGE = "c3sweep"


def out_path(dataset: str, size: float) -> Path:
    return OUT_DIR / f"dev_sweep_{tag(size)}_{dataset}.jsonl"


def shard_path(dataset: str, size: float, shard: int) -> Path:
    return SHARDS / STAGE / f"C3_{tag(size)}_{dataset}_shard{shard}.jsonl"


def done_path(dataset: str, shard: int) -> Path:
    """Một dòng mỗi câu, ghi SAU khi đã ghi đủ 3 kích thước: dùng để biết câu nào đã xong."""
    return SHARDS / STAGE / f"C3_done_{dataset}_shard{shard}.jsonl"


def ratio_skips(att_map: np.ndarray, image_size, bbox_size: float) -> int:
    """Số tỉ lệ > 1 bị hàm gốc bỏ qua vì cửa sổ phủ cả bản đồ (khi đó chỉ số tỉ lệ trong hàm gốc bị lệch)."""
    gh, gw = att_map.shape
    bw, bh = image_size[0] / gw, image_size[1] / gh
    n = 0
    for r in (1.2, 1.4, 1.6, 1.8, 2):
        nx, ny = min(int(bbox_size * r / bw), gw), min(int(bbox_size * r / bh), gh)
        n += (gw - nx < 1 and gh - ny < 1)
    return n


def cmd_sweep(a):
    import unicodedata
    from PIL import Image
    from src.crop.run_dev import Runner
    from src.crop.vicrop_relatt import (ATT_LAYER, GENERAL_PROMPT, bbox_from_att_image_adaptive, bbox_from_att_map,
                                       rel_att_maps)
    from src.vlm.prompts import MAX_NEW_TOKENS, answer_suffix
    run = Runner()
    items = items_for(a.shard, a.nshard, a.limit)
    done = set().union(*(done_qids(done_path(d, a.shard)) for d in DATASETS))
    maps_path = SHARDS / STAGE / f"maps_shard{a.shard}.npz"
    saved = dict(np.load(maps_path)) if maps_path.exists() else {}
    print(f"shard {a.shard}/{a.nshard}: {len(items)} câu, đã xong {len(done)}", flush=True)
    t_start = time.time()
    for n, it in enumerate(items, 1):
        if it["qid"] in done:
            continue
        d, suffix = it["dataset"], answer_suffix(it["dataset"])
        img = Image.open(it["image"]).convert("RGB")
        q = unicodedata.normalize("NFC", it["question"])
        ev = it.get("evidence_bbox")
        run.reset_peak()
        t0 = time.time()
        m = rel_att_maps(run.model, run.processor, img, q + suffix, (ATT_LAYER,), GENERAL_PROMPT + suffix)[ATT_LAYER]
        sec_att, vram_att = round(time.time() - t0, 2), run.peak_gb()
        run.torch.cuda.empty_cache()
        saved[it["qid"]] = m.astype(np.float16)
        cache = {}
        for s in SIZES:
            bs = side_px(s, img.size)
            box = tuple(int(round(v)) for v in bbox_from_att_image_adaptive(m, img.size, bs))
            if box not in cache:
                crop = upscale_crop(img.crop(box), run.max_pixels)
                cache[box] = run.generate([img, crop], q, suffix, MAX_NEW_TOKENS)
            pred, n_tok, sec = cache[box]
            cov, full = coverage(box, ev)
            write(shard_path(d, s, a.shard), base_row(it, img) | dict(
                branch=BRANCH, size=s, side_px=round(bs, 1), bbox=list(box), box_wh=[box[2] - box[0], box[3] - box[1]],
                bbox_selfimpl=list(bbox_from_att_map(m, img.size, bs)),  # hộp nếu dùng hàm tự cài của C4/C5 (chỉ ghi, không trả lời)
                pred=pred, n_vis_tokens=n_tok, sec_answer=sec, sec_att=sec_att, vram_gb_att=vram_att,
                vram_gb_question=run.peak_gb(), att_layer=ATT_LAYER, att_grid=list(m.shape),
                n_ratio_skip=ratio_skips(m, img.size, bs), full_image_box=box == (0, 0, img.size[0], img.size[1]),
                evidence_coverage=cov, evidence_inside=full))
        write(done_path(d, a.shard), {"qid": it["qid"], "n_answer_calls": len(cache)})
        if n % 10 == 0 or n <= 3:
            np.savez_compressed(maps_path, **saved)
            print(f"[{a.shard}] {n}/{len(items)} {d} | rel_att {sec_att}s {vram_att}GB | {len(cache)} hộp khác nhau | "
                  f"đỉnh {run.peak_gb()}GB | {(time.time() - t_start) / 60:.1f} phút", flush=True)
    np.savez_compressed(maps_path, **saved)
    print(f"[{a.shard}] xong C3 sweep", flush=True)


def cmd_merge(a):
    from src.data_prep import eval_sets
    summary = {}
    for d in DATASETS:
        order = [it["qid"] for it in eval_sets.load(d, SPLIT)]
        for s in SIZES:
            rows = {}
            for p in sorted((SHARDS / STAGE).glob(f"C3_{tag(s)}_{d}_shard*.jsonl")):
                for r in read_jsonl(p):
                    rows[r["qid"]] = r
            missing = [q for q in order if q not in rows]
            out = out_path(d, s)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                for q in order:
                    if q in rows:
                        f.write(json.dumps(rows[q], ensure_ascii=False) + "\n")
            summary[out.as_posix()] = {"n": len(order) - len(missing), "missing": len(missing)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if any(v["missing"] for v in summary.values()):
        print("CẢNH BÁO: còn câu thiếu; chạy lại lệnh sweep (tự bỏ qua câu đã xong) rồi merge lại")


def cmd_select(a):
    """s*_C3 = argmax_s J(C3, s) trên dev gộp 4 bộ; bằng nhau lấy s nhỏ hơn (scope 6.2, phần C3).
    Ghi results/C3_vicrop/size_selection.json."""
    from src.eval.judge import item_key
    from src.eval.stats import JUDGE_SELECTION, load_judge_labels
    jmodel = json.loads(JUDGE_SELECTION.read_text(encoding="utf-8"))["main_judge"]
    labels = load_judge_labels(jmodel)
    table, missing = {}, 0
    for s in SIZES:
        per = {}
        for d in DATASETS:
            rows = read_jsonl(out_path(d, s))
            v = [labels.get(item_key(jmodel, r["question"], r.get("answers") or [r["gold"]], r["pred"])) for r in rows]
            missing += sum(x is None for x in v)
            per[d] = {"n": len(v), "correct": sum(x == 1 for x in v)}
        n, c = sum(p["n"] for p in per.values()), sum(p["correct"] for p in per.values())
        table[tag(s)] = {"pooled_acc": round(c / max(n, 1), 4), "n": n, "per_dataset": per}
    if missing:
        sys.exit(f"{missing} câu chưa có nhãn judge: chấm judge các file results/C3_vicrop/dev_sweep_* trước")
    if len({t["n"] for t in table.values()}) != 1 or next(iter(table.values()))["n"] != 1151:
        sys.exit(f"số câu không đủ 1.151 ở mọi kích thước: {[t['n'] for t in table.values()]}")
    best = max(t["pooled_acc"] for t in table.values())
    s_star = min(s for s in SIZES if table[tag(s)]["pooled_acc"] == best)
    out = {"rule": "argmax_s J(C3, s) trên dev gộp 4 bộ; bằng nhau lấy s nhỏ hơn (scope 6.2, phần C3, 21/12/2026)",
           "judge_model": jmodel, "sizes": list(SIZES), "s_star": s_star, "table": table, "seed": SEED,
           "date": time.strftime("%Y-%m-%d")}
    (OUT_DIR / "size_selection.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"s_star": s_star, "acc": {k: v["pooled_acc"] for k, v in table.items()}}, ensure_ascii=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sweep")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="chỉ chạy thử: số câu đầu mỗi bộ")
    sub.add_parser("merge")
    sub.add_parser("select")
    a = ap.parse_args()
    {"sweep": cmd_sweep, "merge": cmd_merge, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()

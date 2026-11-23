"""Chạy các nhánh crop trên dev 4 bộ của thiết kế 2 × 2: C4, C5 (HAVC), B1a, rồi R, O (scope mục 6, 6.1).

Hai giai đoạn (chốt 20/11/2026, ghi ở scope mục 6.2 trước khi chạy):
  sweep   Mỗi câu: một lần forward + backward trên hợp expert head của C4 và C5 (cùng ảnh, cùng prompt), gộp bản đồ
          theo HAVC cho từng nhánh, lấy hộp như ViCrop ở mọi kích thước trong SIZES, trả lời với ảnh gốc + ảnh crop.
          Cùng lượt chạy B1a (không phụ thuộc kích thước crop).
  final   Sau khi chọn s* trên dev gộp: R (crop ngẫu nhiên cùng kích thước hộp C5 ở s*) và O (crop theo
          evidence_bbox, chỉ VisR-Bench), dùng hộp C5 đã ghi ở giai đoạn sweep, không chạy lại HAVC.

Các lựa chọn của dự án (khác hoặc không có trong paper, phải nêu trong báo cáo):
  - Kích thước hộp tương đối: cạnh cơ sở = s · sqrt(W·H) của ảnh gốc, vì phải chọn MỘT cấu hình chung cho 4 bộ có
    diện tích ảnh chênh nhau khoảng 8 lần (ViTextVQA trung vị 0,48 MP, VisR 3,9 MP). ViCrop dùng cạnh theo pixel.
    Hàm bbox_from_att_map giữ nguyên: thử các tỉ lệ 1–2 lần cạnh cơ sở, chọn theo độ nhọn.
  - Cách đưa ảnh cố định là ảnh gốc + ảnh crop (scope mục 6.1, như paper HAVC); không quét chế độ chỉ ảnh crop.
  - Ảnh crop được phóng (bicubic) tới diện tích max_pixels trước khi đưa vào processor, nên luôn khoảng 1024 token
    ảnh như ảnh gốc ở VisR/DocVQA. Không phóng thì crop của ảnh nhỏ (ảnh cảnh) không thêm điểm ảnh nào so với ảnh gốc.
  - B1a: cùng ngân sách token ảnh với nhánh crop (ảnh gốc + crop ≈ 2 × 1024 token), tức max_pixels gấp đôi, không
    phóng ảnh. Ảnh nhỏ hơn max_pixels mới (ảnh cảnh) thì B1a = B0; phóng to thuộc B1b. Số token ảnh được ghi từng câu.
  - R và O lấy đúng chiều rộng, chiều cao hộp C5 của từng câu ở s*. O: hợp các evidence_bbox, nới ra (giữ tâm) tới ít
    nhất kích thước hộp C5, dời vào trong trang; hợp lớn hơn thì giữ nguyên hợp.

Chạy (từ gốc repo, mỗi tiến trình một GPU; notebooks/crop_dev.ipynb gọi các lệnh này):
    CUDA_VISIBLE_DEVICES=0 python -m src.crop.run_dev sweep --shard 0 --nshard 2
    python -m src.crop.run_dev merge --stage sweep
    CUDA_VISIBLE_DEVICES=0 python -m src.crop.run_dev final --size 0.30 --shard 0 --nshard 2
    python -m src.crop.run_dev merge --stage final --size 0.30
Chạy lại thì bỏ qua câu đã có trong file shard (tiếp tục khi phiên Kaggle bị ngắt).
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

SIZES = (0.20, 0.30, 0.45)  # cạnh cơ sở / sqrt(W·H); diện tích cơ sở 4 %, 9 %, 20 % ảnh
DATASETS = ("textvqa", "docvqa", "vitextvqa", "visr_bench_vi")
SPLIT = "dev"
SEED = 0
BRANCH_DIR = {"C4": "C4_havc_en", "C5": "C5_havc_vi", "B1a": "B1_preproc", "R": "R_random_crop", "O": "O_oracle_crop"}
HEAD_FILES = {"C4": "results/C4_havc_en/expert_heads_config.json", "C5": "results/C5_havc_vi/expert_heads_config.json"}
SHARDS = Path("results/_shards")
KEEP = ("qid", "dataset", "document_id", "question", "gold", "answers", "answer_form", "split", "dev_batch",
        "question_type", "has_diacritic", "target_size", "eff_res", "evidence_type")


def tag(s: float) -> str:
    return f"s{s:.2f}"


def out_path(branch: str, dataset: str, size: float | None = None) -> Path:
    """File kết quả đã gộp: tên bắt đầu bằng dev_ để judge.py pack và stats.py đọc được."""
    d = Path("results") / BRANCH_DIR[branch]
    if branch in ("C4", "C5"):
        return d / f"dev_sweep_{tag(size)}_{dataset}.jsonl"
    if branch == "B1a":
        return d / f"dev_b1a_{dataset}.jsonl"
    return d / f"dev_{dataset}.jsonl"


def shard_path(stage: str, branch: str, dataset: str, size, shard: int) -> Path:
    name = f"{branch}_{tag(size) if size is not None else 'na'}_{dataset}_shard{shard}.jsonl"
    return SHARDS / stage / name


def side_px(size: float, image_size) -> float:
    W, H = image_size
    return size * (W * H) ** 0.5


def upscale_crop(crop, max_pixels: int):
    """Phóng/thu ảnh crop về diện tích max_pixels, giữ tỉ lệ (xem docstring module)."""
    from PIL import Image
    w, h = crop.size
    r = (max_pixels / (w * h)) ** 0.5
    return crop.resize((max(28, round(w * r)), max(28, round(h * r))), Image.BICUBIC)


def coverage(box, ev_boxes):
    """Tỉ lệ diện tích bằng chứng nằm trong hộp, và mọi khung bằng chứng có nằm trọn trong hộp không."""
    if not ev_boxes:
        return None, None
    x0, y0, x1, y1 = box
    tot = inside = 0.0
    full = True
    for a0, b0, a1, b1 in ev_boxes:
        area = max(0, a1 - a0) * max(0, b1 - b0)
        iw, ih = max(0, min(x1, a1) - max(x0, a0)), max(0, min(y1, b1) - max(y0, b0))
        tot += area
        inside += iw * ih
        full &= iw * ih >= area - 1e-6
    return round(inside / tot, 4) if tot else None, bool(full)


def qrng(qid: str, salt: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha1(f"{SEED}:{salt}:{qid}".encode()).hexdigest()[:16], 16))


def random_box(qid: str, w: int, h: int, image_size):
    W, H = image_size
    rng = qrng(qid, "R")
    x0 = int(rng.integers(0, max(W - w, 0) + 1))
    y0 = int(rng.integers(0, max(H - h, 0) + 1))
    return (x0, y0, x0 + w, y0 + h)


def oracle_box(ev_boxes, w: int, h: int, image_size):
    W, H = image_size
    u = [min(b[0] for b in ev_boxes), min(b[1] for b in ev_boxes), max(b[2] for b in ev_boxes), max(b[3] for b in ev_boxes)]
    bw, bh = min(max(u[2] - u[0], w), W), min(max(u[3] - u[1], h), H)
    cx, cy = (u[0] + u[2]) / 2, (u[1] + u[3]) / 2
    x0 = int(round(min(max(cx - bw / 2, 0), W - bw)))
    y0 = int(round(min(max(cy - bh / 2, 0), H - bh)))
    return (x0, y0, x0 + int(bw), y0 + int(bh))


class Runner:
    def __init__(self, max_pixels_b1a_factor: int = 2):
        import torch
        from transformers import AutoProcessor
        from src.vlm.qwen import load_qwen, DEFAULT_MODEL, DEFAULT_MAX_PIXELS
        self.torch = torch
        self.model, self.processor = load_qwen(DEFAULT_MODEL, DEFAULT_MAX_PIXELS, "eager", vision_fp32=True)
        for p in self.model.parameters():
            p.requires_grad_(False)  # HAVC chỉ cần gradient theo attention
        self.max_pixels = DEFAULT_MAX_PIXELS
        self.processor_b1a = AutoProcessor.from_pretrained(DEFAULT_MODEL,
                                                           max_pixels=DEFAULT_MAX_PIXELS * max_pixels_b1a_factor)
        self.model_id = DEFAULT_MODEL

    def generate(self, images, question: str, suffix: str, max_new_tokens: int, processor=None):
        """Như src.vlm.qwen.answer, thêm số token ảnh. Trả về (đáp án NFC, số token ảnh, giây)."""
        import unicodedata
        torch, proc = self.torch, processor or self.processor
        t0 = time.time()
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": question + suffix}]
        text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                        add_generation_prompt=True)
        inp = proc(text=[text], images=list(images), return_tensors="pt").to(self.model.device)
        n_tok = int(inp["image_grid_thw"].prod(-1).sum().item() // 4)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        res = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return unicodedata.normalize("NFC", res.strip()), n_tok, round(time.time() - t0, 2)

    def reset_peak(self):
        self.torch.cuda.reset_peak_memory_stats()

    def peak_gb(self):
        return round(self.torch.cuda.max_memory_allocated() / 2 ** 30, 2)


def load_heads():
    return {b: [tuple(h) for h in json.loads(Path(p).read_text(encoding="utf-8"))["heads"]] for b, p in HEAD_FILES.items()}


def items_for(shard: int, nshard: int, limit: int | None):
    from src.data_prep import eval_sets
    out = []
    for d in DATASETS:
        its = eval_sets.load(d, SPLIT)
        assert all(it["split"] == SPLIT for it in its), "chỉ chạy dev"
        if limit:
            its = its[:limit]
        out += [it for k, it in enumerate(its) if k % nshard == shard]
    return out


def done_qids(path: Path) -> set:
    if not path.exists():
        return set()
    return {json.loads(l)["qid"] for l in path.read_text(encoding="utf-8").split("\n") if l.strip()}


def base_row(it, img):
    row = {k: it[k] for k in KEEP if it.get(k) is not None}
    row["image_size"] = list(img.size)
    return row


def write(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def cmd_sweep(a):
    from PIL import Image
    from src.crop import havc
    from src.crop.vicrop_relatt import bbox_from_att_map
    from src.vlm.prompts import answer_suffix, MAX_NEW_TOKENS
    import unicodedata
    run, heads = Runner(), load_heads()
    union = sorted(set().union(*heads.values()))
    items = items_for(a.shard, a.nshard, a.limit)
    # Câu đã xong khi đã có dòng B1a (ghi cuối cùng cho mỗi câu)
    done = set().union(*(done_qids(shard_path("sweep", "B1a", d, None, a.shard)) for d in DATASETS))
    maps_path = SHARDS / "sweep" / f"maps_shard{a.shard}.npz"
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
        maps, grads, y = havc.head_maps_and_grads(run.model, run.processor, img, q + suffix, union)
        sec_havc, vram_havc = round(time.time() - t0, 2), run.peak_gb()
        run.torch.cuda.empty_cache()
        cache = {}
        for b in ("C4", "C5"):
            m, info = havc.guidance_map(maps, grads, heads[b])
            saved[f"{it['qid']}__{b}"] = m.astype(np.float16)
            for s in SIZES:
                box = bbox_from_att_map(m, img.size, side_px(s, img.size))
                if box not in cache:
                    crop = upscale_crop(img.crop(box), run.max_pixels)
                    cache[box] = run.generate([img, crop], q, suffix, MAX_NEW_TOKENS)
                pred, n_tok, sec = cache[box]
                cov, full = coverage(box, ev)
                row = base_row(it, img) | dict(
                    branch=b, size=s, side_px=round(side_px(s, img.size), 1), bbox=list(box),
                    box_wh=[box[2] - box[0], box[3] - box[1]], pred=pred, n_vis_tokens=n_tok, sec_answer=sec,
                    sec_havc=sec_havc, vram_gb_havc=vram_havc, first_token=y, evidence_coverage=cov,
                    evidence_inside=full, top_heads=info["top_heads"], weights=info["weights"],
                    entropy_top=info["entropy_top"], n_pass_entropy=info["n_pass_entropy"],
                    n_experts=info["n_experts"], fallback=info["fallback"])
                write(shard_path("sweep", b, d, s, a.shard), row)
        pred, n_tok, sec = run.generate([img], q, suffix, MAX_NEW_TOKENS, processor=run.processor_b1a)
        write(shard_path("sweep", "B1a", d, None, a.shard),
              base_row(it, img) | dict(branch="B1a", pred=pred, n_vis_tokens=n_tok, sec=sec,
                                       vram_gb_question=run.peak_gb(), n_answer_calls_crop=len(cache)))
        if n % 10 == 0 or n <= 3:
            np.savez_compressed(maps_path, **saved)
            el = time.time() - t_start
            print(f"[{a.shard}] {n}/{len(items)} {d} | HAVC {sec_havc}s {vram_havc}GB | {len(cache)} hộp khác nhau | "
                  f"đỉnh {run.peak_gb()}GB | {el / 60:.1f} phút", flush=True)
    np.savez_compressed(maps_path, **saved)
    print(f"[{a.shard}] xong sweep", flush=True)


def read_jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").split("\n") if l.strip()] if p.exists() else []


def cmd_final(a):
    from PIL import Image
    from src.vlm.prompts import answer_suffix, MAX_NEW_TOKENS
    import unicodedata
    s = a.size
    c5 = {}
    for d in DATASETS:
        for r in read_jsonl(out_path("C5", d, s)):
            c5[r["qid"]] = r
    assert c5, f"chưa có kết quả C5 ở {tag(s)}: chạy sweep và merge trước"
    run = Runner()
    items = items_for(a.shard, a.nshard, a.limit)
    done = {b: set().union(*(done_qids(shard_path("final", b, d, s, a.shard)) for d in DATASETS)) for b in ("R", "O")}
    t_start = time.time()
    for n, it in enumerate(items, 1):
        d, qid = it["dataset"], it["qid"]
        ev = it.get("evidence_bbox")
        need = [b for b in ("R", "O") if qid not in done[b] and (b == "R" or ev)]
        if not need:
            continue
        ref = c5[qid]
        w, h = ref["box_wh"]
        img = Image.open(it["image"]).convert("RGB")
        q, suffix = unicodedata.normalize("NFC", it["question"]), answer_suffix(d)
        for b in need:
            box = random_box(qid, w, h, img.size) if b == "R" else oracle_box(ev, w, h, img.size)
            run.reset_peak()
            pred, n_tok, sec = run.generate([img, upscale_crop(img.crop(box), run.max_pixels)], q, suffix, MAX_NEW_TOKENS)
            cov, full = coverage(box, ev)
            write(shard_path("final", b, d, s, a.shard),
                  base_row(it, img) | dict(branch=b, size=s, bbox=list(box), box_wh=[box[2] - box[0], box[3] - box[1]],
                                           c5_bbox=ref["bbox"], pred=pred, n_vis_tokens=n_tok, sec=sec,
                                           vram_gb_question=run.peak_gb(), evidence_coverage=cov, evidence_inside=full))
        if n % 25 == 0:
            print(f"[{a.shard}] {n}/{len(items)} {d} | {(time.time() - t_start) / 60:.1f} phút", flush=True)
    print(f"[{a.shard}] xong final", flush=True)


def cmd_merge(a):
    """Gộp các shard theo đúng thứ tự câu của eval_sets; báo câu thiếu."""
    from src.data_prep import eval_sets
    jobs = []
    if a.stage == "sweep":
        jobs = [(b, d, s) for b in ("C4", "C5") for d in DATASETS for s in SIZES] + [("B1a", d, None) for d in DATASETS]
    else:
        jobs = [("R", d, a.size) for d in DATASETS] + [("O", "visr_bench_vi", a.size)]
    summary = {}
    for b, d, s in jobs:
        rows = {}
        for p in sorted((SHARDS / a.stage).glob(f"{b}_{tag(s) if s is not None else 'na'}_{d}_shard*.jsonl")):
            for r in read_jsonl(p):
                rows[r["qid"]] = r
        order = [it["qid"] for it in eval_sets.load(d, SPLIT)]
        if b == "O":
            order = [it["qid"] for it in eval_sets.load(d, SPLIT) if it.get("evidence_bbox")]
        missing = [q for q in order if q not in rows]
        out = out_path(b, d, s)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for q in order:
                if q in rows:
                    f.write(json.dumps(rows[q], ensure_ascii=False) + "\n")
        summary[out.as_posix()] = {"n": len(order) - len(missing), "missing": len(missing)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if any(v["missing"] for v in summary.values()):
        print("CẢNH BÁO: còn câu thiếu; chạy lại lệnh sweep/final (tự bỏ qua câu đã xong) rồi merge lại")


def cmd_repro(a):
    """Kiểm tái lập B0 trước khi chạy nhánh crop ở môi trường khác lượt B0 (ví dụ Colab, bản torch khác Kaggle):
    chạy B0 (ảnh gốc, max_pixels mặc định, prompt p2) trên a.n câu đầu mỗi bộ dev, so từng ký tự với
    results/B0_base/dev_<bộ>.jsonl. Không giống hết thì vẫn chạy được, nhưng phải ghi vào báo cáo và cân nhắc chạy lại
    B0 ở cùng môi trường với các nhánh khác."""
    from PIL import Image
    from src.vlm.prompts import answer_suffix, MAX_NEW_TOKENS
    import unicodedata
    import torch
    run = Runner()
    res, n_same, n_all = [], 0, 0
    for d in DATASETS:
        ref = {r["qid"]: r["pred"] for r in read_jsonl(Path(f"results/B0_base/dev_{d}.jsonl"))}
        if not ref:
            print(f"thiếu results/B0_base/dev_{d}.jsonl trong gói dữ liệu, bỏ qua {d}")
            continue
        for it in items_for(0, 1, a.n):
            if it["dataset"] != d or it["qid"] not in ref:
                continue
            img = Image.open(it["image"]).convert("RGB")
            pred, n_tok, sec = run.generate([img], unicodedata.normalize("NFC", it["question"]), answer_suffix(d),
                                            MAX_NEW_TOKENS)
            same = pred == ref[it["qid"]]
            n_same, n_all = n_same + same, n_all + 1
            res.append({"qid": it["qid"], "same": same, "pred": pred, "b0_pred": ref[it["qid"]], "sec": sec})
            print(f"{d:14s} {'GIỐNG' if same else 'KHÁC '} | {pred[:50]!r} | B0: {ref[it['qid']][:50]!r}", flush=True)
    out = {"same": n_same, "n": n_all, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "rows": res}
    SHARDS.mkdir(parents=True, exist_ok=True)
    (SHARDS / "repro_b0.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"tái lập B0: {n_same}/{n_all} câu giống hệt từng ký tự")


def cmd_select(a):
    """Chọn s* theo quy tắc khai báo trước (scope mục 6.2): tỉ lệ đúng theo judge chính trên dev gộp 4 bộ, lấy trung
    bình của C4 và C5 (hai nhánh dùng chung một kích thước); bằng nhau thì lấy kích thước nhỏ hơn. Ghi
    results/crop_size_selection.json. Chạy sau khi đã chấm judge mọi file dev_sweep_*."""
    from src.eval.judge import item_key
    from src.eval.stats import JUDGE_SELECTION, load_judge_labels
    jmodel = json.loads(JUDGE_SELECTION.read_text(encoding="utf-8"))["main_judge"]
    labels = load_judge_labels(jmodel)
    table, missing = {}, 0
    for s in SIZES:
        for b in ("C4", "C5"):
            per = {}
            for d in DATASETS:
                rows = read_jsonl(out_path(b, d, s))
                v = [labels.get(item_key(jmodel, r["question"], r.get("answers") or [r["gold"]], r["pred"])) for r in rows]
                missing += sum(x is None for x in v)
                per[d] = {"n": len(v), "correct": sum(x == 1 for x in v)}
            n, c = sum(p["n"] for p in per.values()), sum(p["correct"] for p in per.values())
            table[f"{b}_{tag(s)}"] = {"pooled_acc": round(c / max(n, 1), 4), "n": n, "per_dataset": per}
    if missing:
        sys.exit(f"{missing} câu chưa có nhãn judge: chấm judge các file dev_sweep_* trước")
    score = {s: (table[f"C4_{tag(s)}"]["pooled_acc"] + table[f"C5_{tag(s)}"]["pooled_acc"]) / 2 for s in SIZES}
    best = max(score.values())
    s_star = min(s for s in SIZES if score[s] == best)
    out = {"rule": "argmax_s mean(J_C4(s), J_C5(s)) trên dev gộp 4 bộ; bằng nhau lấy s nhỏ hơn (scope 6.2)",
           "judge_model": jmodel, "sizes": list(SIZES), "mean_C4_C5": {tag(s): round(v, 4) for s, v in score.items()},
           "s_star": s_star, "table": table, "date": time.strftime("%Y-%m-%d")}
    Path("results/crop_size_selection.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("mean_C4_C5", "s_star")}, ensure_ascii=False, indent=1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sweep", "final"):
        p = sub.add_parser(name)
        p.add_argument("--shard", type=int, default=0)
        p.add_argument("--nshard", type=int, default=1)
        p.add_argument("--limit", type=int, default=None, help="chỉ chạy thử: số câu đầu mỗi bộ")
        if name == "final":
            p.add_argument("--size", type=float, required=True)
    p = sub.add_parser("merge")
    p.add_argument("--stage", choices=["sweep", "final"], required=True)
    p.add_argument("--size", type=float, default=None)
    sub.add_parser("select")
    p = sub.add_parser("repro")
    p.add_argument("--n", type=int, default=5, help="số câu đầu mỗi bộ")
    a = ap.parse_args()
    {"sweep": cmd_sweep, "final": cmd_final, "merge": cmd_merge, "select": cmd_select, "repro": cmd_repro}[a.cmd](a)


if __name__ == "__main__":
    main()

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

Vòng v2 (scope mục 8.1, khai báo 14/12/2026): lượt tên `c7_v2_D`, `c7_v2_DT`, `c6_v2_<công thức>`. Biến thể (variant)
suy từ tên lượt ("" là v1, "v2_D", "v2_DT"); file kết quả `dev_<variant>_step<k>_<bộ>.jsonl`, nên không ghi đè v1.
`--variants v2_D v2_DT` giới hạn gen/merge vào các biến thể đó.
    python -m src.lora.run_dev_lora select_v2            # tuần 1: chọn công thức + số bước C7 (hoặc "dừng v2")
    python -m src.lora.run_dev_lora select_v2 --final    # tuần 2: chọn v1 hay v2 cho test, theo trung bình C6 và C7
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from src.crop.run_dev import DATASETS, SPLIT, base_row, done_qids, items_for, read_jsonl, write

BRANCH_DIR = {"C6": "C6_lora_heads", "C7": "C7_lora_full"}
SHARDS = Path("results/_shards/lora")
SEED = 0


def variant_of(run: str) -> str:
    """'' cho lượt v1 (c7_lora16_hp1, c6_lora16_hp1); 'v2_D', 'v2_DT', ... cho lượt v2 (c7_v2_D, c6_v2_DT)."""
    m = re.match(r"c[67]_(v\d+_[A-Za-z]+)$", run)
    return m.group(1) if m else ""


def discover(root: str, branches=None, variants=None) -> list:
    """Mọi adapter dưới root (có keep_meta.json + adapter_config.json). Nhánh suy từ tên lượt (c6_…, c7_…), biến thể
    từ variant_of. variants=None: mọi biến thể. Kiểm theo từng biến thể: cùng danh sách train (sha256), cùng tổng số
    bước; riêng v1: C6 và C7 đủ cùng một tập bước (như khai báo 05/12/2026)."""
    out = []
    for m in sorted(Path(root).rglob("keep_meta.json")):
        if not (m.parent / "adapter_config.json").exists():
            continue
        k = json.loads(m.read_text(encoding="utf-8"))
        b = k["run"][:2].upper()
        assert b in BRANCH_DIR, f"không suy được nhánh từ tên lượt {k['run']}"
        if branches and b not in branches:
            continue
        v = variant_of(k["run"])
        if variants is not None and v not in variants:
            continue
        out.append({"branch": b, "run": k["run"], "variant": v, "step": k["step"], "steps_total": k["steps_total"],
                    "data_sha": k["data_sha"], "loss_mode": k.get("loss_mode", "sample"), "path": str(m.parent),
                    "tag": f"{v}_step{k['step']}" if v else f"step{k['step']}"})
    assert out, f"không thấy adapter nào (keep_meta.json) dưới {root} (variants={variants})"
    seen = {}
    for a in out:
        key = (a["branch"], a["variant"], a["step"])
        assert key not in seen, f"hai adapter cùng nhánh, biến thể, bước: {seen.get(key)} và {a['path']}"
        seen[key] = a["path"]
    for v in {a["variant"] for a in out}:
        grp = [a for a in out if a["variant"] == v]
        assert len({a["data_sha"] for a in grp}) == 1, f"biến thể {v!r}: các adapter train trên danh sách khác nhau"
        assert len({a["steps_total"] for a in grp}) == 1, f"biến thể {v!r}: các adapter có tổng số bước khác nhau"
        if v == "":
            steps = {b: sorted(a["step"] for a in grp if a["branch"] == b) for b in {a["branch"] for a in grp}}
            assert len({tuple(x) for x in steps.values()}) == 1, f"C6 và C7 khác tập bước: {steps}"
    if len({a["data_sha"] for a in out if a["variant"].startswith("v2")}) > 1:
        raise AssertionError("các biến thể v2 phải cùng một danh sách train v2")
    return sorted(out, key=lambda a: (a["branch"], a["variant"], a["step"]))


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
    adapters = discover(a.adapters, a.branches, a.variants)
    items = items_for(a.shard, a.nshard, a.limit)
    todo = [ad for ad in adapters
            if any(it["qid"] not in done_qids(shard_path(ad, it["dataset"], a.shard)) for it in items)]
    print(f"[{a.shard}] {len(items)} câu | adapter: {[(x['branch'], x['tag']) for x in adapters]} | còn {len(todo)}",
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
                  base_row(it, img) | dict(branch=ad["branch"], run=ad["run"], variant=ad["variant"], step=ad["step"], pred=p,
                                           degenerate=is_degenerate(p), sec=round(time.time() - t, 2),
                                           vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
            if n % 50 == 0 or n <= 2:
                print(f"[{a.shard}] {ad['branch']} {ad['tag']} | {n}/{len(items)} {d} | "
                      f"{(time.time() - t_ad) / 60:.1f} phút | {p[:50]!r}", flush=True)
        print(f"[{a.shard}] xong {ad['branch']} {ad['tag']} ({(time.time() - t_ad) / 60:.1f} phút, nạp model {sec_load}s)",
              flush=True)


def cmd_merge(a):
    """Gộp shard theo đúng thứ tự câu của eval_sets, ghi cấu hình cạnh kết quả; báo câu thiếu."""
    import hashlib
    from src.data_prep import eval_sets
    from src.vlm.prompts import PROMPT_VERSION, MAX_NEW_TOKENS
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL
    adapters = discover(a.adapters, a.branches, a.variants)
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
    for b, v in sorted({(ad["branch"], ad["variant"]) for ad in adapters}):
        cfg = {"branch": b, "variant": v or "v1", "split": SPLIT, "datasets": DATASETS, "model": DEFAULT_MODEL, "dtype": "float16",
               "vision_dtype": "float32", "attn": "eager", "max_pixels": DEFAULT_MAX_PIXELS, "prompt_version": PROMPT_VERSION,
               "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "seed": SEED, "adapter_merged": False,
               "adapters": [{k: ad[k] for k in ("run", "step", "steps_total", "data_sha", "tag")} |
                            {"loss_mode": ad["loss_mode"], "adapter_sha256": hashlib.sha256(
                                (Path(ad["path"]) / "adapter_model.safetensors").read_bytes()).hexdigest()
                             if (Path(ad["path"]) / "adapter_model.safetensors").exists() else None}
                            for ad in adapters if ad["branch"] == b and ad["variant"] == v],
               "zero_adapter_check": [{k: z[k] for k in ("same", "n", "torch", "gpu")} for z in zero],
               "files": {k: v for k, v in summary.items() if f"/{BRANCH_DIR[b]}/" in k},
               "versions": _versions(), "date": time.strftime("%Y-%m-%d")}
        p = Path("results") / BRANCH_DIR[b] / (f"dev_{v}_steps_config.json" if v else "dev_steps_config.json")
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
        steps[b] = sorted({int(m.group(1)) for p in (Path("results") / bd).glob("dev_step*_*.jsonl")
                           if not p.stem.endswith("_judge") and (m := re.match(r"dev_step(\d+)_(?:textvqa|docvqa|vitextvqa|visr_bench_vi)$", p.stem))})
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


VI, EN = ("vitextvqa", "visr_bench_vi"), ("textvqa", "docvqa")
EN_MARGIN = 0.02
V1_TAG = "step829"   # bước v1 đã chọn (results/lora_step_selection.json)
V2_SEL = Path("results/lora_v2_selection.json")


def _judge_acc():
    """Hàm acc(nhánh, tag, bộ) theo nhãn judge chính; câu chưa có nhãn thì dừng."""
    from src.eval.judge import item_key
    from src.eval.stats import JUDGE_SELECTION, load_judge_labels
    jmodel = json.loads(JUDGE_SELECTION.read_text(encoding="utf-8"))["main_judge"]
    labels = load_judge_labels(jmodel)

    def acc(b, tag, d):
        rows = read_jsonl(out_path(b, tag, d))
        assert rows, f"không có {out_path(b, tag, d)}"
        v = [labels.get(item_key(jmodel, r["question"], r.get("answers") or [r["gold"]], r["pred"])) for r in rows]
        if any(x is None for x in v):
            sys.exit(f"{sum(x is None for x in v)} câu của {out_path(b, tag, d)} chưa có nhãn judge")
        return sum(x == 1 for x in v) / len(v)
    return acc, jmodel


def cmd_select_v2(a):
    """Quy tắc scope 8.1 (khai báo 14/12/2026).
    Tuần 1: trong 6 adapter C7 v2 (D, DT × bước 333/667/1000), tiêu chí chính = trung bình judge 2 bộ tiếng Việt; chỉ
    xét adapter có trung bình 2 bộ tiếng Anh ≥ (của C7 v1 bước 829) − 0,02. Hòa: ưu tiên D, rồi số bước nhỏ hơn. Nếu
    không adapter nào có tiêu chí chính > C7 v1 bước 829 thì 'dừng v2'.
    --final (tuần 2): so trung bình C6, C7 theo tiêu chí chính giữa v1 (bước 829) và v2 (công thức, số bước đã chọn);
    cao hơn thì dùng, hòa giữ v1."""
    acc, jmodel = _judge_acc()
    vi = lambda b, t: sum(acc(b, t, d) for d in VI) / 2
    en = lambda b, t: sum(acc(b, t, d) for d in EN) / 2
    if not a.final:
        ref_vi, ref_en = vi("C7", V1_TAG), en("C7", V1_TAG)
        cands = []
        for r_i, r in enumerate(("v2_D", "v2_DT")):
            for p in sorted((Path("results") / BRANCH_DIR["C7"]).glob(f"dev_{r}_step*_visr_bench_vi.jsonl")):
                k = int(re.match(rf"dev_{r}_step(\d+)_", p.name).group(1))
                t = f"{r}_step{k}"
                cands.append({"recipe": r[3:], "step": k, "tag": t, "vi": round(vi("C7", t), 4), "en": round(en("C7", t), 4),
                              "en_ok": en("C7", t) >= ref_en - EN_MARGIN - 1e-12, "_order": (r_i, k)})
        assert len(cands) == 6, f"cần đủ 6 adapter C7 v2 đã chấm judge, có {[c['tag'] for c in cands]}"
        ok = [c for c in cands if c["en_ok"]]
        best = max(ok, key=lambda c: (c["vi"], -c["_order"][0], -c["_order"][1])) if ok else None
        stop = best is None or not best["vi"] > ref_vi
        out = {"rule": "scope 8.1 (14/12/2026), tuần 1", "judge_model": jmodel,
               "reference_C7_v1_step829": {"vi": round(ref_vi, 4), "en": round(ref_en, 4)}, "en_margin": EN_MARGIN,
               "candidates": [{k: v for k, v in c.items() if k != "_order"} for c in cands],
               "chosen": None if stop else {"recipe": best["recipe"], "step": best["step"], "tag": best["tag"]},
               "decision": "dừng v2: giữ v1, không train C6 v2" if stop else f"train C6 với công thức {best['recipe']}, "
                           f"đánh giá ở bước {best['step']}", "date": time.strftime("%Y-%m-%d")}
        V2_SEL.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        out = json.loads(V2_SEL.read_text(encoding="utf-8"))
        assert out.get("chosen"), "tuần 1 đã ra 'dừng v2'"
        t = out["chosen"]["tag"]
        t6 = f"v2_{out['chosen']['recipe']}_step{out['chosen']['step']}"
        v1 = (vi("C6", V1_TAG) + vi("C7", V1_TAG)) / 2
        v2 = (vi("C6", t6) + vi("C7", t)) / 2
        out["final"] = {"rule": "scope 8.1 (14/12/2026), tuần 2: trung bình C6, C7 theo tiêu chí chính; hòa giữ v1",
                        "v1": {"C6": round(vi("C6", V1_TAG), 4), "C7": round(vi("C7", V1_TAG), 4), "mean": round(v1, 4)},
                        "v2": {"C6": round(vi("C6", t6), 4), "C7": round(vi("C7", t), 4), "mean": round(v2, 4)},
                        "use_for_test": "v2" if v2 > v1 else "v1", "date": time.strftime("%Y-%m-%d")}
        V2_SEL.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--adapters", required=True, help="thư mục chứa các thư mục adapter (có keep_meta.json)")
        p.add_argument("--branches", nargs="*", default=None, choices=list(BRANCH_DIR))
        p.add_argument("--variants", nargs="*", default=None, help="'' = v1; ví dụ v2_D v2_DT. Bỏ trống: mọi biến thể")
        if name == "gen":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--nshard", type=int, default=1)
            p.add_argument("--limit", type=int, default=None, help="chỉ chạy thử: số câu đầu mỗi bộ")
            p.add_argument("--n_zero", type=int, default=5, help="số câu đầu mỗi bộ cho phép kiểm model gốc so với B0")
    sub.add_parser("select")
    p = sub.add_parser("select_v2")
    p.add_argument("--final", action="store_true")
    a = ap.parse_args()
    {"gen": cmd_gen, "merge": cmd_merge, "select": cmd_select, "select_v2": cmd_select_v2}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Lượt chạy test MỘT LẦN cho B0, B1a, C4, C5, C7 v2 (danh sách chốt ở scope mục 6.5) và phần diễn tập trên dev.

Dùng lại nguyên các hàm đã chạy trên dev (src/crop/run_dev.py, src/crop/havc.py, src/vlm/qwen.py), chỉ viết mới phần chia
câu, tên file, khóa cấu hình. Hai chế độ:
  rehearsal  40 câu dev chọn tất định (rehearsal_items). Đáp án, và hộp crop của C4/C5, phải trùng từng ký tự với
             kết quả dev đã lưu. Không đọc câu test nào.
  test       Chỉ chạy khi có đủ: (1) file khóa results/test_run_lock.json khớp code, dữ liệu, cấu hình hiện tại;
             (2) diễn tập vừa chạy trong cùng phiên trùng 100%; (3) phiên bản thư viện như lượt dev;
             (4) chưa có kết quả test đã gộp. Nhật ký không in đáp án hay điểm.

Mỗi GPU một tiến trình, lần lượt hai bước (mỗi bước một lần nạp model):
  crop   B0, C4, C5 (s* = 0,45, chung một lượt HAVC trên hợp head như dev), B1a
  lora   C7 v2 (adapter c7_v2_D bước 333)
Chạy lại thì bỏ qua câu đã có trong mọi file shard (tiếp tục được cả khi số GPU đổi). File shard mang chữ ký cấu hình;
chữ ký khác nhau thì dừng, không trộn.

    python -m src.eval.run_test pack --rehearsal-only          # máy local: gói chỉ có ảnh dev, chưa thể chạy test
    python -m src.eval.run_test gen --mode rehearsal --stage crop --shard 0 --nshard 2   # notebooks/test_run.ipynb gọi
    python -m src.eval.run_test gate
    python -m src.eval.run_test lock --reference vintern-1b:same --confirmed-by-user     # sau khi chốt lần cuối
    python -m src.eval.run_test pack                           # gói có ảnh test, chỉ tạo được sau khi khóa
    python -m src.eval.run_test merge                          # sau khi chạy test đủ câu
"""

import argparse
import hashlib
import json
import sys
import time
import unicodedata
import zipfile
from pathlib import Path

from src.crop.run_dev import (BRANCH_DIR as CROP_DIR, DATASETS, HEAD_FILES, SEED, base_row, coverage, load_heads,
                              side_px, upscale_crop, write)

S_STAR = 0.45
B1A_FACTOR = 2
ADAPTER = dict(run="c7_v2_D", step=333, steps_total=1000,
               data_sha="ae018d698d9bdbaeb38e0d1f9925f63be1a1a10fd5e10a985d46f18b437b3956",
               sha256="7ed7c77a01cc19eb9859cdf096a52631174dfdd775e20b94d748802c9a28b246")
ADAPTER_DIR = Path("data/processed/lora_adapters/c7_v2_D_step333")
VERSIONS = {"torch": "2.11.0", "transformers": "5.20.2", "peft": "0.21.2", "accelerate": "1.15.0"}  # lượt dev
STAGES = {"crop": ("B0", "C4", "C5", "B1a"), "lora": ("C7",)}
BRANCHES = ("B0", "B1a", "C4", "C5", "C7")
BRANCH_DIR = {"B0": "B0_base", "C7": "C7_lora_full", **{b: CROP_DIR[b] for b in ("B1a", "C4", "C5")}}
STEM = {"B0": "{split}_{d}", "B1a": "{split}_b1a_{d}", "C4": "{split}_sweep_s0.45_{d}", "C5": "{split}_sweep_s0.45_{d}",
        "C7": "{split}_v2_D_step333_{d}"}
SHARDS = Path("results/_shards")
LOCK = Path("results/test_run_lock.json")
CODE = ("src/eval/run_test.py", "src/crop/run_dev.py", "src/crop/havc.py", "src/crop/vicrop_relatt.py",
        "src/vlm/qwen.py", "src/vlm/prompts.py", "src/vlm/run_reference.py", "src/data_prep/eval_sets.py",
        "src/eval/score.py")
DATA = tuple(f"data/qa/public/{d}.jsonl" for d in DATASETS[:3]) + ("data/qa/visr_bench_vi_v2.jsonl",)
# Mỗi bộ trong lượt diễn tập: câu có hộp C4 khác C5, câu B1a nhiều token ảnh nhất (đi qua nhánh tính attention từng
# head), và các câu đầu của phần còn lại.
N_DIFF, N_LARGE, N_FIRST = 4, 3, 3


# ---- đường dẫn, đọc ghi ----
def out_path(branch: str, dataset: str, split: str = "test") -> Path:
    return Path("results") / BRANCH_DIR[branch] / (STEM[branch].format(split=split, d=dataset) + ".jsonl")


def shard_dir(mode: str) -> Path:
    return SHARDS / f"testrun_{mode}"


def read_rows(p: Path) -> list:
    """Đọc jsonl; dòng cuối bị cắt dở (phiên chết giữa lúc ghi) thì bỏ, dòng hỏng ở giữa thì báo lỗi."""
    if not p.exists():
        return []
    lines = [l for l in p.read_text(encoding="utf-8", errors="replace").split("\n") if l.strip()]
    out = []
    for i, l in enumerate(lines):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            assert i == len(lines) - 1, f"{p}: dòng {i + 1} hỏng"
    return out


def repair(p: Path) -> None:
    """Bỏ dòng cuối bị cắt dở để lần ghi tiếp không nối vào nó."""
    if p.exists():
        good = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in read_rows(p))
        if good != p.read_text(encoding="utf-8", errors="replace"):
            p.write_text(good, encoding="utf-8")


def collect(mode: str, branch: str, sig: str) -> dict:
    """{qid: dòng} của một nhánh trên mọi shard; dừng nếu có dòng thuộc cấu hình khác."""
    rows = {}
    for p in sorted(shard_dir(mode).glob(f"{branch}_shard*.jsonl")):
        for r in read_rows(p):
            assert r["run_sig"] == sig, f"{p}: có kết quả của cấu hình khác ({r['run_sig']} so với {sig}); không trộn"
            rows[r["qid"]] = r
    return rows


# ---- chữ ký cấu hình, khóa ----
def sha_text(p) -> str:
    """sha256 không phụ thuộc kiểu xuống dòng (Windows/Linux)."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def signature() -> dict:
    from src.crop import havc
    from src.vlm.prompts import MAX_NEW_TOKENS, PROMPT_VERSION
    return {"branches": list(BRANCHES), "datasets": list(DATASETS), "model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "dtype": "float16", "vision_dtype": "float32", "attn": "eager", "max_pixels": 1024 * 28 * 28,
            "b1a_max_pixels": 1024 * 28 * 28 * B1A_FACTOR, "s_star": S_STAR, "input_mode": "orig_crop",
            "crop_upscale": "bicubic tới diện tích max_pixels", "K": havc.K, "alpha": havc.ALPHA, "tau": havc.TAU,
            "entropy_thresh": havc.ENTROPY_THRESH, "lambda_c": havc.LAMBDA_C, "lambda_d": havc.LAMBDA_D,
            "grad_scale": havc.GRAD_SCALE, "prompt_version": PROMPT_VERSION, "max_new_tokens": MAX_NEW_TOKENS,
            "decoding": "greedy", "seed": SEED, "adapter": ADAPTER, "adapter_merged": False, "versions": VERSIONS,
            "head_files": {b: sha_text(p) for b, p in HEAD_FILES.items()},
            "code": {p: sha_text(p) for p in CODE}, "data": {p: sha_text(p) for p in DATA}}


def sig_id(sig: dict) -> str:
    return hashlib.sha256(json.dumps(sig, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def require_lock(reference: str | None = None) -> dict:
    """Trả về nội dung khóa; dừng nếu chưa khóa hoặc có gì đã đổi sau khi khóa. run_reference.py cũng gọi hàm này."""
    if not LOCK.exists():
        sys.exit(f"CHƯA KHÓA CẤU HÌNH: không có {LOCK}. Không chạy test. (Diễn tập thì dùng --mode rehearsal.)")
    lock, now = json.loads(LOCK.read_text(encoding="utf-8")), signature()
    diff = [k for k in now if now[k] != lock["signature"].get(k)]
    if diff:
        sys.exit(f"Cấu hình đã đổi sau khi khóa, ở mục {diff}: dừng, không chạy test")
    if reference is not None and lock["reference"] != reference:
        sys.exit(f"Model tham chiếu đã khóa là {lock['reference']}, không phải {reference}")
    return lock


def check_versions(strict: bool) -> dict:
    from importlib.metadata import version
    got = {k: version(k) for k in VERSIONS}
    bad = {k: (v, VERSIONS[k]) for k, v in got.items() if v.split("+")[0] != VERSIONS[k]}
    if bad:
        msg = f"phiên bản khác lượt dev (đang có, cần): {bad}"
        if strict:
            sys.exit(msg + ": dừng, không chạy test")
        print("CẢNH BÁO:", msg, flush=True)
    return got


def check_adapter(d: Path) -> Path:
    k = json.loads((d / "keep_meta.json").read_text(encoding="utf-8"))
    for f in ("run", "step", "steps_total", "data_sha"):
        assert k[f] == ADAPTER[f], f"adapter {d}: {f} = {k[f]}, cần {ADAPTER[f]}"
    got = hashlib.sha256((d / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert got == ADAPTER["sha256"], f"adapter {d}: sha256 {got} không phải adapter đã chọn trên dev"
    return d


# ---- câu cần chạy ----
def rehearsal_items() -> list:
    """40 câu dev, chọn chỉ từ kết quả dev đã lưu nên tất định."""
    from src.data_prep import eval_sets
    out = []
    for d in DATASETS:
        items = eval_sets.load(d, "dev")
        ref = {b: {r["qid"]: r for r in read_rows(out_path(b, d, "dev"))} for b in ("C4", "C5", "B1a")}
        qids = [it["qid"] for it in items]
        for b, r in ref.items():
            assert set(r) == set(qids), f"thiếu kết quả dev {out_path(b, d, 'dev')} để đối chiếu"
        pick = [q for q in qids if ref["C4"][q]["bbox"] != ref["C5"][q]["bbox"]][:N_DIFF]
        pick += sorted((q for q in qids if q not in pick), key=lambda q: -ref["B1a"][q]["n_vis_tokens"])[:N_LARGE]
        pick += [q for q in qids if q not in pick][:N_DIFF + N_LARGE + N_FIRST - len(pick)]
        out += [it for it in items if it["qid"] in pick]
    return out


def items_of(mode: str) -> list:
    if mode == "rehearsal":
        return rehearsal_items()
    from src.data_prep import eval_sets
    out = [it for d in DATASETS for it in eval_sets.load(d, "test")]
    assert out and all(it["split"] == "test" for it in out)
    return out


def refuse_if_merged() -> None:
    old = [p.as_posix() for b in BRANCHES for d in DATASETS if (p := out_path(b, d)).exists()]
    if old:
        sys.exit(f"Đã có kết quả test {old[:3]}...: tập test chỉ chạy một lần, dừng")


# ---- sinh đáp án ----
def cmd_gen(a) -> None:
    if a.mode == "test":
        require_lock()
        refuse_if_merged()
        gate = shard_dir("rehearsal") / "gate.json"
        g = json.loads(gate.read_text(encoding="utf-8")) if gate.exists() else {}
        if not (g.get("ok") and g.get("run_sig") == sig_id(signature())):
            sys.exit("Chưa có diễn tập trùng 100% với đúng cấu hình này: không chạy test")
    check_versions(strict=a.mode == "test")
    sig = sig_id(signature())
    adapter = check_adapter(Path(a.adapter)) if a.stage == "lora" else None
    items = [it for k, it in enumerate(items_of(a.mode)) if k % a.nshard == a.shard]
    paths = {b: shard_dir(a.mode) / f"{b}_shard{a.shard}.jsonl" for b in STAGES[a.stage]}
    for p in paths.values():
        repair(p)
    done = {b: set(collect(a.mode, b, sig)) for b in paths}
    todo = [it for it in items if any(it["qid"] not in done[b] for b in paths)]
    print(f"[{a.shard}] {a.mode}/{a.stage}: {len(items)} câu, còn {len(todo)}", flush=True)
    if not todo:
        return
    extra = dict(split=a.mode if a.mode == "test" else "dev", run_sig=sig)
    step = (setup_crop if a.stage == "crop" else setup_lora)(adapter)
    t0 = time.time()
    for n, it in enumerate(todo, 1):
        if a.stop_at and time.time() > a.stop_at:
            print(f"[{a.shard}] dừng vì hết giờ của phiên, còn {len(todo) - n + 1} câu", flush=True)
            return
        step(it, {b for b in paths if it["qid"] not in done[b]}, lambda b, row: write(paths[b], row | extra | {"branch": b}))
        if n <= 2 or n % 25 == 0:
            print(f"[{a.shard}] {a.stage} {n}/{len(todo)} {it['dataset']} | {(time.time() - t0) / 60:.1f} phút, "
                  f"{(time.time() - t0) / n:.1f} s/câu", flush=True)
    print(f"[{a.shard}] xong {a.stage}", flush=True)


def setup_crop(_adapter):
    """Đúng đường chạy của run_dev.cmd_sweep (một kích thước s*) và run_dev.cmd_repro (B0)."""
    import random
    import numpy as np
    import torch
    from PIL import Image
    from src.crop import havc
    from src.crop.run_dev import Runner
    from src.crop.vicrop_relatt import bbox_from_att_map
    from src.vlm.prompts import MAX_NEW_TOKENS, answer_suffix
    from src.vlm.qwen import is_degenerate
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    run, heads = Runner(max_pixels_b1a_factor=B1A_FACTOR), load_heads()
    union = sorted(set().union(*heads.values()))

    def step(it, need, save):
        img = Image.open(it["image"]).convert("RGB")
        q, suffix = unicodedata.normalize("NFC", it["question"]), answer_suffix(it["dataset"])
        n_new = lambda p: len(run.processor.tokenizer(p)["input_ids"])
        for b, proc in (("B0", None), ("B1a", run.processor_b1a)):
            if b in need:
                run.reset_peak()
                pred, n_tok, sec = run.generate([img], q, suffix, MAX_NEW_TOKENS, processor=proc)
                save(b, base_row(it, img) | dict(pred=pred, n_vis_tokens=n_tok, sec=sec, vram_gb=run.peak_gb(),
                                                 n_pred_tokens=n_new(pred), degenerate=is_degenerate(pred)))
        if not need & {"C4", "C5"}:
            return
        run.reset_peak()
        t0 = time.time()
        maps, grads, y = havc.head_maps_and_grads(run.model, run.processor, img, q + suffix, union)
        sec_havc, vram_havc = round(time.time() - t0, 2), run.peak_gb()
        run.torch.cuda.empty_cache()
        cache = {}
        for b in ("C4", "C5"):
            m, info = havc.guidance_map(maps, grads, heads[b])
            box = bbox_from_att_map(m, img.size, side_px(S_STAR, img.size))
            if box not in cache:   # hai nhánh chọn cùng hộp thì đầu vào giống hệt nhau: sinh một lần
                run.reset_peak()
                cache[box] = run.generate([img, upscale_crop(img.crop(box), run.max_pixels)], q, suffix,
                                          MAX_NEW_TOKENS) + (run.peak_gb(),)
            pred, n_tok, sec, vram = cache[box]
            cov, full = coverage(box, it.get("evidence_bbox"))
            if b in need:
                save(b, base_row(it, img) | dict(
                    size=S_STAR, side_px=round(side_px(S_STAR, img.size), 1), bbox=[int(v) for v in box],
                    box_wh=[int(box[2] - box[0]), int(box[3] - box[1])], pred=pred, n_vis_tokens=n_tok, sec_answer=sec,
                    sec_havc=sec_havc, vram_gb_havc=vram_havc, vram_gb_answer=vram, n_pred_tokens=n_new(pred),
                    degenerate=is_degenerate(pred), first_token=y, evidence_coverage=cov, evidence_inside=full,
                    top_heads=info["top_heads"], weights=info["weights"], entropy_top=info["entropy_top"],
                    n_pass_entropy=info["n_pass_entropy"], n_experts=info["n_experts"], fallback=info["fallback"]))
    return step


def setup_lora(adapter):
    """Đúng đường chạy của run_dev_lora.cmd_gen: nạp model như B0, gắn adapter không gộp, sinh bằng qwen.answer."""
    import random
    import numpy as np
    import torch
    from peft import PeftModel
    from PIL import Image
    from src.vlm.prompts import MAX_NEW_TOKENS, answer_suffix
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL, answer, is_degenerate, load_qwen
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    base, processor = load_qwen(DEFAULT_MODEL, DEFAULT_MAX_PIXELS, "eager", vision_fp32=True)
    model = PeftModel.from_pretrained(base, str(adapter)).eval()

    def step(it, need, save):
        img = Image.open(it["image"]).convert("RGB")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        pred = answer(model, processor, img, unicodedata.normalize("NFC", it["question"]), answer_suffix(it["dataset"]),
                      MAX_NEW_TOKENS)
        save("C7", base_row(it, img) | dict(
            run=ADAPTER["run"], step=ADAPTER["step"], pred=pred, sec=round(time.time() - t0, 2),
            vram_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), degenerate=is_degenerate(pred),
            n_pred_tokens=len(processor.tokenizer(pred)["input_ids"])))
    return step


# ---- kiểm, gộp ----
def cmd_gate(a) -> None:
    """So lượt diễn tập với kết quả dev đã lưu, từng ký tự (và hộp crop của C4, C5). Ghi gate.json."""
    sig, items = sig_id(signature()), rehearsal_items()
    res, ok = {}, True
    for b in BRANCHES:
        rows = collect("rehearsal", b, sig)
        bad, n_same = [], 0
        for it in items:
            ref = {r["qid"]: r for r in read_rows(out_path(b, it["dataset"], "dev"))}[it["qid"]] if it["qid"] in rows else None
            r = rows.get(it["qid"])
            same = r is not None and r["pred"] == ref["pred"] and (b not in ("C4", "C5") or r["bbox"] == ref["bbox"])
            n_same += same
            if not same:
                bad.append({"qid": it["qid"], "dataset": it["dataset"], "now": r and r["pred"], "dev": ref and ref["pred"],
                            "bbox_now": r and r.get("bbox"), "bbox_dev": ref and ref.get("bbox")})
        res[b] = {"same": n_same, "n": len(items), "diff": bad}
        ok &= not bad
        print(f"{b:4s} trùng dev {n_same}/{len(items)}")
        for x in bad[:5]:
            print("   ", "THIẾU" if x["now"] is None else "KHÁC", x["qid"], "|", repr((x["now"] or "")[:70]), "| dev:",
                  repr((x["dev"] or "")[:70]), "|", x["bbox_now"], x["bbox_dev"])
    out = {"ok": ok, "run_sig": sig, "versions": check_versions(strict=False), "branches": res,
           "date": time.strftime("%Y-%m-%d")}
    shard_dir("rehearsal").mkdir(parents=True, exist_ok=True)
    (shard_dir("rehearsal") / "gate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DIỄN TẬP ĐẠT: trùng 100% với dev" if ok else "DIỄN TẬP KHÔNG ĐẠT: chưa được chạy test, xem các câu khác ở trên")
    sys.exit(0 if ok else 1)


def cmd_status(a) -> int:
    sig, items, left = sig_id(signature()), items_of(a.mode), 0
    for b in BRANCHES:
        rows = collect(a.mode, b, sig)
        miss = sum(it["qid"] not in rows for it in items)
        left += miss
        v = list(rows.values())
        sec = sum(r.get("sec", r.get("sec_answer", 0)) + r.get("sec_havc", 0) for r in v) / max(len(v), 1)
        vram = max((max(r.get(k, 0) for k in ("vram_gb", "vram_gb_havc", "vram_gb_answer")) for r in v), default=0)
        print(f"{b:4s} {len(v):5d} câu, thiếu {miss:4d} | {sec:5.1f} s/câu | VRAM đỉnh {vram} GB | suy biến "
              f"{sum(r['degenerate'] for r in v)} | chạm giới hạn 384 token {sum(r['n_pred_tokens'] >= 380 for r in v)}")
    print("ĐỦ" if not left else f"CÒN THIẾU {left} lượt trả lời")
    return left


def cmd_merge(a) -> None:
    """Gộp shard test thành results/<nhánh>/test_*.jsonl. Chỉ gộp khi đủ mọi câu của mọi nhánh, không ghi đè."""
    lock = require_lock()
    refuse_if_merged()
    a.mode = "test"
    if cmd_status(a):
        sys.exit("chưa gộp: chạy lại notebook với output lần này gắn làm Input")
    from src.data_prep import eval_sets
    sig = sig_id(signature())
    gate = json.loads((shard_dir("rehearsal") / "gate.json").read_text(encoding="utf-8"))
    for b in BRANCHES:
        rows = collect("test", b, sig)
        for d in DATASETS:
            p = out_path(b, d)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps(rows[it["qid"]], ensure_ascii=False) + "\n" for it in eval_sets.load(d, "test")),
                         encoding="utf-8")
        cfg = {"branch": b, "split": "test", "run_sig": sig, "locked": lock["date"], "signature": lock["signature"],
               "rehearsal": {k: f"{v['same']}/{v['n']}" for k, v in gate["branches"].items()}, "versions": gate["versions"],
               "date": time.strftime("%Y-%m-%d")}
        (Path("results") / BRANCH_DIR[b] / f"test_{b}_config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print("đã gộp:", ", ".join(out_path(b, d).as_posix() for b in BRANCHES for d in DATASETS))


# ---- máy local: khóa, đóng gói ----
def cmd_lock(a) -> None:
    from src.vlm.run_reference import MODELS
    key, _, mode = a.reference.partition(":")
    assert key in MODELS and mode in MODELS[key]["modes"], f"--reference dạng model:chế_độ, có {list(MODELS)}"
    assert MODELS[key]["role"].startswith("tinh chỉnh") and "7b" not in key, "scope 6.5: model tham chiếu ≤ 3B đã tinh chỉnh tiếng Việt"
    assert a.confirmed_by_user, "chỉ khóa sau khi người dùng đã xác nhận cấu hình cuối (--confirmed-by-user)"
    assert not LOCK.exists(), f"{LOCK} đã có; đổi cấu hình sau khi khóa phải ghi lý do vào scope trước"
    refuse_if_merged()
    check_adapter(ADAPTER_DIR)
    LOCK.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "reference": a.reference, "signature": signature()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"đã khóa cấu hình {sig_id(signature())}, model tham chiếu {a.reference} -> {LOCK}")


def cmd_pack(a) -> None:
    from src.data_prep import eval_sets
    splits = ["dev"] if a.rehearsal_only else ["dev", "test"]
    files = {p for p in Path("src").rglob("*.py") if "__pycache__" not in p.parts}
    files |= {Path(p) for p in DATA} | {Path(p) for p in HEAD_FILES.values()}
    if not a.rehearsal_only:
        require_lock()
        files.add(LOCK)
    check_adapter(ADAPTER_DIR)
    files |= {p for p in ADAPTER_DIR.iterdir() if p.name != "README.md"}
    files |= {out_path(b, d, "dev") for b in BRANCHES for d in DATASETS}
    files |= {Path(it["image"]) for s in splits for d in DATASETS for it in eval_sets.load(d, s)}
    out = Path("data/processed/kaggle") / ("da2-test-rehearsal.zip" if a.rehearsal_only else "da2-test.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(files):
            z.write(f, f.as_posix())
    print(f"{out}: {len(files)} file, {out.stat().st_size / 1e6:.0f} MB, ảnh của {splits}, chữ ký {sig_id(signature())}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gen")
    p.add_argument("--mode", choices=["rehearsal", "test"], required=True)
    p.add_argument("--stage", choices=list(STAGES), required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--adapter", default=str(ADAPTER_DIR))
    p.add_argument("--stop-at", type=float, default=None, help="thời điểm (epoch) phải dừng")
    sub.add_parser("gate")
    p = sub.add_parser("status")
    p.add_argument("--mode", choices=["rehearsal", "test"], default="test")
    sub.add_parser("merge")
    p = sub.add_parser("lock")
    p.add_argument("--reference", required=True)
    p.add_argument("--confirmed-by-user", action="store_true")
    p = sub.add_parser("pack")
    p.add_argument("--rehearsal-only", action="store_true")
    a = ap.parse_args()
    {"gen": cmd_gen, "gate": cmd_gate, "status": cmd_status, "merge": cmd_merge, "lock": cmd_lock, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    main()

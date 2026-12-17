"""Train LoRA cho C6 (12 layer chọn theo chẩn đoán) hoặc C7 (mọi layer attention của LLM), có checkpoint để chạy tiếp
qua nhiều phiên Kaggle.

- Batch 1 mẫu, tích lũy gradient `--accum` mẫu mỗi bước tối ưu. Thứ tự mẫu là hoán vị theo seed từng epoch; vị trí
  trong dữ liệu suy ra từ số bước nên chạy tiếp không lặp hay bỏ mẫu.
- Learning rate tính thẳng từ số bước (khởi động tuyến tính `--warmup` bước rồi giảm tuyến tính về 0), không cần lưu
  scheduler.
- Checkpoint (adapter, optimizer, GradScaler, bước, RNG, thời gian đã train) ghi mỗi `--save_every` bước vào
  `--ckpt_dir`; lệnh giống hệt chạy lại sẽ nạp và chạy tiếp. `--stop_at` dừng sau khi lưu checkpoint ở bước đó
  (dùng để kiểm chạy tiếp).
- `--keep_at`: các bước lưu thêm một bản adapter riêng (`<adapter_dir>_step<k>`, không bị ghi đè), để chọn số bước
  trên dev (scope mục 8, khai báo 05/12/2026: lưu ở 1/3, 2/3 và cuối epoch). `--epochs 1` thay cho `--steps`: số bước
  = số mẫu // accum, khởi động `--warmup_frac` số bước, và `--keep_at auto` = 1/3, 2/3 số bước (làm tròn xuống).
- Hết `--steps`: lưu adapter vào `--adapter_dir`, tính loss eval trên vài mẫu train và sinh đáp án vài câu (để so sau
  khi nạp lại adapter ở src/lora/eval_adapter.py), ghi cấu hình + chi phí vào `--out`/train_config.json.

Ví dụ (từ gốc repo, một GPU):
    python -m src.lora.train --run c7_qlora --layers all --quant 4bit --items data/processed/lora_trial/train_trial.jsonl \
        --steps 50 --out results/C7_lora_full/trial/c7_qlora
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# Giảm phân mảnh bộ nhớ khi ảnh có kích thước khác nhau (scope mục 8, sửa đổi 30/11/2026: LoRA fp16 sát trần VRAM của
# T4). Phải đặt trước lần cấp phát CUDA đầu tiên.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

from src.lora import common as L
from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL, answer, is_degenerate
from src.vlm.prompts import ANSWER_SUFFIX, MAX_NEW_TOKENS, PROMPT_VERSION


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    return base * max(0.0, (total - step) / max(1, total - warmup))


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def item_at(g: int, n: int, seed: int) -> int:
    """Chỉ số mẫu cho bước vi mô thứ g (0, 1, ...): hoán vị theo seed + epoch."""
    epoch, pos = divmod(g, n)
    return int(np.random.RandomState(seed + epoch).permutation(n)[pos])


def save_ckpt(model, opt, scaler, step: int, train_sec: float, ckpt_dir: Path, extra: dict) -> None:
    from peft import get_peft_model_state_dict
    tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    state = {"adapter": get_peft_model_state_dict(model), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
             "step": step, "train_sec": train_sec, "rng_cpu": torch.get_rng_state(),
             "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             "rng_np": np.random.get_state(), "rng_py": random.getstate(), **extra}
    torch.save(state, tmp / "state.pt")
    if ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir)
    tmp.rename(ckpt_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--layers", choices=["all", "diag"], required=True, help="all = C7 (36 layer), diag = C6 (12 layer)")
    ap.add_argument("--quant", choices=["none", "4bit"], default="none")
    ap.add_argument("--items", required=True, help="jsonl: id, image, question, answer (đã chuẩn hóa)")
    ap.add_argument("--steps", type=int, default=None, help="số bước tối ưu; bỏ trống thì dùng --epochs")
    ap.add_argument("--epochs", type=int, default=None, help="số epoch; số bước = epochs * số mẫu // accum")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--loss", choices=["sample", "token"], default="sample",
                    help="sample (v1): loss trung bình theo token của từng mẫu, chia accum; token (v2 công thức DT, scope "
                         "8.1): tổng loss mọi token đáp án của nhóm accum mẫu chia tổng số token đáp án của nhóm")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--warmup_frac", type=float, default=None, help="khởi động = round(frac * số bước), tối thiểu 1; "
                    "đặt thì bỏ qua --warmup (scope mục 8: 0.02)")
    ap.add_argument("--keep_at", default=None, help="danh sách bước, ví dụ 700,1400; 'auto' = 1/3 và 2/3 số bước")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_pixels", type=int, default=DEFAULT_MAX_PIXELS)
    ap.add_argument("--max_len", type=int, default=1500, help="mẫu dài hơn bị bỏ (scope 7.2, chốt 30/11/2026)")
    ap.add_argument("--attn", default="eager", help="eager: cùng cài đặt attention với lúc sinh đáp án")
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--stop_at", type=int, default=None)
    ap.add_argument("--time_budget_min", type=float, default=None,
                    help="dừng sạch (sau một checkpoint) khi phiên này đã train quá số phút này; phiên sau chạy tiếp")
    ap.add_argument("--out", required=True, help="thư mục ghi cấu hình, log (results/...)")
    ap.add_argument("--ckpt_dir", default=None, help="mặc định /kaggle/working/lora_ckpt/<run> hoặc runs/lora_ckpt/<run>")
    ap.add_argument("--adapter_dir", default=None, help="mặc định /kaggle/working/lora_adapters/<run>")
    ap.add_argument("--gen_items", default=None, help="jsonl câu dev (qid, image, question) để sinh đáp án sau train")
    ap.add_argument("--n_check", type=int, default=3, help="số mẫu train tính loss eval và số câu sinh đáp án sau train")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_layers_override", type=int, default=None, help=argparse.SUPPRESS)  # chỉ cho kiểm trên CPU
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    root = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("runs")
    ckpt_dir = Path(a.ckpt_dir or root / "lora_ckpt" / a.run)
    adapter_dir = Path(a.adapter_dir or root / "lora_adapters" / a.run)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"
    items = L.read_jsonl(a.items)
    assert (a.steps is None) != (a.epochs is None), "đặt đúng một trong --steps, --epochs"
    if a.steps is None:
        a.steps = a.epochs * len(items) // a.accum
    if a.warmup_frac is not None:
        a.warmup = max(1, round(a.warmup_frac * a.steps))
    if a.keep_at == "auto":
        keep_at = sorted({a.steps // 3, 2 * a.steps // 3} - {0, a.steps})
    else:
        keep_at = sorted(int(x) for x in a.keep_at.split(",")) if a.keep_at else []
    assert all(0 < k < a.steps for k in keep_at), f"--keep_at phải nằm trong (0, {a.steps}): {keep_at}"
    keep_dirs = {k: adapter_dir.with_name(f"{adapter_dir.name}_step{k}") for k in keep_at}
    print(f"[{a.run}] {len(items)} mẫu | {a.steps} bước | khởi động {a.warmup} bước | lưu thêm adapter ở bước {keep_at}",
          flush=True)
    data_sha = hashlib.sha256(Path(a.items).read_bytes()).hexdigest()
    set_seed(a.seed)

    t_load = time.time()
    if a.device == "cpu":   # kiểm logic trên CPU với model nhỏ khởi tạo ngẫu nhiên (tests), không dùng để train thật
        model, processor = _tiny_cpu_model(a)
    else:
        model, processor = L.load_base(a.quant, a.attn, a.model, a.max_pixels)
    dtypes = L.check_dtypes(model, a.quant)
    layers = None if a.layers == "all" else L.diag_layers()
    names = L.target_modules(model, layers)
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=names, bias="none")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert "lora_" in n and ".visual." not in f".{n}", n
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    n_total = sum(p.numel() * (2 if p.dtype == torch.uint8 else 1) for p in model.parameters())  # uint8 4-bit: 2 tham số/byte
    sec_load = time.time() - t_load
    print(f"[{a.run}] module gắn LoRA: {len(names)} | tham số train: {n_train:,} | nạp model {sec_load:.0f}s", flush=True)

    dev = torch.device(a.device)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=a.device != "cpu")
    step, train_sec, resumed_from = 0, 0.0, None
    if (ckpt_dir / "state.pt").exists():
        st = torch.load(ckpt_dir / "state.pt", map_location="cpu", weights_only=False)
        assert st["data_sha"] == data_sha and st["run"] == a.run, "checkpoint của lượt khác"
        assert st.get("loss_mode", "sample") == a.loss, f"checkpoint train với --loss {st.get('loss_mode', 'sample')}"
        set_peft_model_state_dict(model, st["adapter"])
        for p in params:   # set_peft_model_state_dict có thể đổi dtype theo checkpoint; giữ fp32
            p.data = p.data.float()
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step, train_sec, resumed_from = st["step"], st["train_sec"], st["step"]
        # Phiên bị ngắt giữa hai checkpoint (Colab/Kaggle) thì log có các bước sau checkpoint; các bước đó sẽ chạy lại
        # nên bỏ khỏi log để mỗi bước chỉ có một dòng. Giữ bản log cũ để đối chiếu.
        if log_path.exists():
            old = L.read_jsonl(log_path)
            if any(r["step"] > step for r in old):
                log_path.with_name(f"train_log_before_resume_{step}.jsonl").write_text(
                    log_path.read_text(encoding="utf-8"), encoding="utf-8")
                log_path.write_text("".join(json.dumps(r) + "\n" for r in old if r["step"] <= step), encoding="utf-8")
                print(f"[{a.run}] bỏ {sum(r['step'] > step for r in old)} dòng log sau checkpoint bước {step}", flush=True)
        torch.set_rng_state(st["rng_cpu"])
        if st["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["rng_cuda"])
        np.random.set_state(st["rng_np"])
        random.setstate(st["rng_py"])
        print(f"[{a.run}] chạy tiếp từ bước {step} (đã train {train_sec / 60:.1f} phút)", flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train()
    n_long = n_skip = n_nan = 0
    t_sess = time.time()
    while step < a.steps:
        lr = lr_at(step, a.lr, a.warmup, a.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        t0, losses, idx, ntok, nans = time.time(), [], [], [], []
        # Dựng đủ nhóm trước khi forward để biết tổng số token đáp án của nhóm (cần cho --loss token). build_example
        # không có ngẫu nhiên nên với --loss sample kết quả giống hệt v1.
        group = []
        for j in range(a.accum):
            k = item_at(step * a.accum + j, len(items), a.seed)
            enc = L.build_example(processor, items[k], a.max_len)
            if enc is None:
                n_long += 1
                continue
            group.append((k, enc))
        # Loss của HF là trung bình trên các token có nhãn sau khi dịch 1 vị trí; vị trí 0 luôn là -100 (prompt) nên
        # số token tính loss = (labels != -100).sum().
        n_ans = [int((enc["labels"] != -100).sum()) for _, enc in group]
        n_ans_total = max(1, sum(n_ans))
        for (k, enc), na in zip(group, n_ans):
            loss = model(**L.to_device(enc, dev)).loss
            if not torch.isfinite(loss):
                n_nan += 1
            if a.loss == "sample":
                scaler.scale(loss / a.accum).backward()
            else:
                scaler.scale(loss * (na / n_ans_total)).backward()
            losses.append(loss.item())
            idx.append(k)
            ntok.append(int(enc["input_ids"].shape[1]))
            nans.append(na)
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm))
        scale0 = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped = a.device != "cpu" and scaler.get_scale() < scale0
        n_skip += int(skipped)
        opt.zero_grad(set_to_none=True)
        step += 1
        dt = time.time() - t0
        train_sec += dt
        rec = {"step": step, "lr": lr, "loss": float(np.mean(losses)) if losses else None,
               "loss_tok": float(np.dot(losses, nans) / max(1, sum(nans))) if losses else None, "ans_tokens": nans,
               "grad_norm": gn,
               "skipped": bool(skipped), "scale": scaler.get_scale(), "sec": round(dt, 2), "items": idx,
               "tokens": ntok, "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
               "vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if torch.cuda.is_available() else None,
               "resumed_from": resumed_from}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if step % 5 == 0 or step <= 2:
            print(f"[{a.run}] bước {step}/{a.steps} loss {rec['loss']:.4f} lr {lr:.2e} gn {gn:.2f} "
                  f"{dt:.1f}s VRAM {rec['vram_gb']}GB", flush=True)
        if step in keep_dirs:
            # Bản adapter giữ lại để đánh giá trên dev (không ghi đè như checkpoint chạy tiếp). Phiên bị ngắt sau bước
            # này rồi chạy tiếp từ checkpoint trước nó thì bước này chạy lại cho cùng trọng số và ghi lại cùng thư mục.
            kd = keep_dirs[step]
            model.save_pretrained(kd)
            (kd / "keep_meta.json").write_text(json.dumps({"run": a.run, "step": step, "steps_total": a.steps,
                                                           "data_sha": data_sha, "samples_seen": step * a.accum,
                                                           "loss_mode": a.loss,
                                                           "lr_next": lr_at(step, a.lr, a.warmup, a.steps)}), encoding="utf-8")
            print(f"[{a.run}] lưu adapter bước {step} -> {kd}", flush=True)
        if step % a.save_every == 0 or step == a.steps or step == a.stop_at:
            save_ckpt(model, opt, scaler, step, train_sec, ckpt_dir, {"data_sha": data_sha, "run": a.run, "loss_mode": a.loss})
        if (a.time_budget_min is not None and step < a.steps and step % a.save_every == 0
                and time.time() - t_sess > a.time_budget_min * 60):
            print(f"[{a.run}] hết ngân sách {a.time_budget_min:.0f} phút của phiên ở bước {step} (checkpoint đã lưu); "
                  f"chạy lại đúng lệnh này ở phiên sau để chạy tiếp", flush=True)
            sys.exit(3)   # mã 3: dừng có chủ đích, chưa xong
        if a.stop_at is not None and step == a.stop_at and step < a.steps:
            print(f"[{a.run}] dừng ở bước {step} theo --stop_at (checkpoint đã lưu)", flush=True)
            return

    vram_train = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    (adapter_dir / "keep_meta.json").write_text(json.dumps({"run": a.run, "step": a.steps, "steps_total": a.steps,
                                                            "data_sha": data_sha, "samples_seen": a.steps * a.accum,
                                                            "lr_next": 0.0, "loss_mode": a.loss}), encoding="utf-8")
    # Kiểm sau train: loss eval trên vài mẫu train và đáp án vài câu dev; eval_adapter.py nạp lại adapter và so.
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    chk_items = items[:a.n_check]
    check = {"loss_items": [it["id"] for it in chk_items], "loss": L.loss_on(model, processor, chk_items, a.max_len)}
    if a.gen_items:
        from PIL import Image
        gi = L.read_jsonl(a.gen_items)[:a.n_check]
        check["gen"] = [{"qid": it["qid"], "pred": answer(model, processor, Image.open(it["image"]).convert("RGB"),
                                                          it["question"], ANSWER_SUFFIX, MAX_NEW_TOKENS)} for it in gi]
        check["gen_degenerate"] = sum(is_degenerate(x["pred"]) for x in check["gen"])
    (out / "check_inmemory.json").write_text(json.dumps(check, ensure_ascii=False, indent=1), encoding="utf-8")
    log = L.read_jsonl(log_path)
    conf = {"run": a.run, "branch": "C7" if a.layers == "all" else "C6", "stage": "trial" if "trial" in str(out) else "train",
            "model": a.model, "quant": a.quant, "llm_compute_dtype": "float16", "vision_dtype": "float32",
            "attn": a.attn, "max_pixels": a.max_pixels, "max_len": a.max_len, "prompt_version": PROMPT_VERSION,
            "lora": {"r": a.rank, "alpha": a.alpha, "dropout": a.dropout, "target": "q,k,v,o_proj của LLM",
                     "layers": sorted({int(L._ATTN_RE.search(n).group(1)) for n in names}), "n_modules": len(names),
                     "target_modules": names, "lora_param_dtype": "float32",
                     "heads": _heads_info() if a.layers == "diag" else None},
            "optim": {"name": "AdamW", "lr": a.lr, "weight_decay": 0.0, "warmup": a.warmup, "schedule": "tuyến tính về 0",
                      "accum": a.accum, "batch": 1, "max_grad_norm": a.max_grad_norm, "grad_scaler": True,
                      "autocast": False, "gradient_checkpointing": True},
            "epochs": a.epochs, "warmup_frac": a.warmup_frac,
            "loss_reduction": {"sample": "trung bình theo token từng mẫu, chia accum (v1)",
                               "token": "tổng loss token đáp án của nhóm accum mẫu / tổng token đáp án (v2 DT)"}[a.loss],
            "keep_at": keep_at, "keep_dirs": {str(k): str(v) for k, v in keep_dirs.items()},
            "steps": a.steps, "samples_seen": a.steps * a.accum, "seed": a.seed,
            "data": {"file": a.items, "sha256": data_sha, "n_items": len(items),
                     "sources": _count(items, "source"), "ids": [it["id"] for it in items]},
            "params": {"trainable": n_train, "total_approx": n_total, "dtypes_before_lora": dtypes},
            "cost": {"train_min": round(train_sec / 60, 2), "sec_per_sample": round(train_sec / max(1, a.steps * a.accum), 3),
                     "vram_peak_gb_train_last_session": round(vram_train, 2) if vram_train else None,
                     "vram_peak_gb_any_step": max((r["vram_gb"] or 0) for r in log),
                     "vram_reserved_peak_gb_any_step": max((r.get("vram_reserved_gb") or 0) for r in log),
                     "load_sec": round(sec_load, 1),
                     "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
                     if torch.cuda.is_available() else None,
                     "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
            "health": {"skipped_steps": sum(r["skipped"] for r in log), "nan_losses_last_session": n_nan,
                       "too_long_last_session": n_long, "resumed_from": sorted({r["resumed_from"] for r in log
                                                                              if r["resumed_from"] is not None})},
            "loss_first5": [r["loss"] for r in log[:5]], "loss_last5": [r["loss"] for r in log[-5:]],
            "adapter_dir": str(adapter_dir), "versions": L.versions(),
            "notes": "Trọng số gốc giữ nguyên; chỉ train adapter LoRA. Không dùng autocast để vision tower giữ fp32."}
    (out / "train_config.json").write_text(json.dumps(conf, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{a.run}] xong: {a.steps} bước, {train_sec / 60:.1f} phút train, VRAM đỉnh {conf['cost']['vram_peak_gb_any_step']} GB, "
          f"bước bị bỏ {conf['health']['skipped_steps']}", flush=True)


def _heads_info() -> dict:
    """C6: danh sách head đã chẩn đoán (nguồn của 12 layer gắn LoRA), kèm sha256 file nguồn (CLAUDE.md)."""
    out = {}
    for b, p in (("C5", L.EXPERT_HEADS), ("C4", Path("results/C4_havc_en/expert_heads_config.json"))):
        if p.exists():
            heads = json.loads(p.read_text(encoding="utf-8"))["heads"]
            out[b] = {"file": p.as_posix(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_heads": len(heads),
                      "heads": heads, "layers": sorted({int(x[0]) for x in heads})}
    out["layers_source"] = "C5 (tiếng Việt); C4 phủ cùng 12 layer (scope mục 6)"
    return out


def _count(items, key) -> dict:
    out = {}
    for it in items:
        out[it.get(key)] = out.get(it.get(key), 0) + 1
    return out


def _tiny_cpu_model(a):
    """Model Qwen2.5-VL nhỏ khởi tạo ngẫu nhiên từ config thật (ít layer), fp32 trên CPU: chỉ để kiểm logic train,
    checkpoint, chạy tiếp. Processor là bản thật."""
    from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(a.model)
    n = a.n_layers_override or 2
    tc = cfg.text_config
    tc.num_hidden_layers, tc.hidden_size, tc.intermediate_size = n, 256, 256   # head_dim giữ 128 cho mrope
    tc.num_attention_heads, tc.num_key_value_heads = 2, 1
    if hasattr(tc, "layer_types") and tc.layer_types:
        tc.layer_types = tc.layer_types[:n]
    vc = cfg.vision_config
    vc.depth, vc.hidden_size, vc.intermediate_size, vc.num_heads, vc.out_hidden_size = 2, 64, 128, 2, 256
    vc.fullatt_block_indexes = [1]
    cfg._attn_implementation = "eager"
    model = Qwen2_5_VLForConditionalGeneration(cfg).float()
    processor = AutoProcessor.from_pretrained(a.model, max_pixels=64 * 28 * 28)
    import src.lora.common as C
    C.check_dtypes = lambda m, q: {"cpu_test": True}
    global L
    L = C
    return model, processor


if __name__ == "__main__":
    main()

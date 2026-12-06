"""Nạp adapter LoRA lên model gốc và sinh đáp án trên các câu cho trước, kèm ba phép kiểm pipeline.

- base = fp16: nạp đúng như B0 (src/vlm/qwen.load_qwen: LLM fp16, vision fp32, eager, max_pixels mặc định). Đây là
  thiết lập suy luận chính thức của C6, C7 (scope mục 6: cùng thiết lập suy luận với B0).
- base = 4bit: LLM NF4 (như lúc train QLoRA), để đo đáp án đổi bao nhiêu khi đem adapter QLoRA sang nền fp16.

Kiểm:
1. Tắt adapter (chỉ với base fp16): đáp án phải trùng từng ký tự với B0 đã lưu, tức đường nạp model giống B0.
2. Nạp lại adapter: loss eval trên các mẫu train và đáp án các câu đã sinh ngay sau train (check_inmemory.json) phải
   khớp, khi base cùng loại với lúc train.
3. Đếm đáp án suy biến.

Ví dụ:
    python -m src.lora.eval_adapter --adapter /kaggle/working/lora_adapters/c7_lora --base fp16 \
        --eval_items data/processed/lora_trial/eval_visr_dev.jsonl --train_dir results/C7_lora_all/trial/c7_lora \
        --out results/C7_lora_all/trial/c7_lora/eval_fp16.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from src.lora import common as L
from src.vlm.prompts import ANSWER_SUFFIX, MAX_NEW_TOKENS
from src.vlm.qwen import answer, is_degenerate, load_qwen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", choices=["fp16", "4bit"], default="fp16")
    ap.add_argument("--eval_items", required=True, help="jsonl: qid, image, question, (b0_pred)")
    ap.add_argument("--train_dir", required=True, help="thư mục có train_config.json, check_inmemory.json")
    ap.add_argument("--n_zero", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from peft import PeftModel
    from PIL import Image

    tconf = json.loads(Path(a.train_dir, "train_config.json").read_text(encoding="utf-8"))
    t0 = time.time()
    if a.base == "fp16":
        model, processor = load_qwen(tconf["model"], tconf["max_pixels"])          # đúng đường nạp của B0
    else:
        model, processor = L.load_base("4bit", "eager", tconf["model"], tconf["max_pixels"])
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    sec_load = time.time() - t0
    items = L.read_jsonl(a.eval_items)
    img = lambda it: Image.open(it["image"]).convert("RGB")
    gen = lambda it: answer(model, processor, img(it), it["question"], ANSWER_SUFFIX, MAX_NEW_TOKENS)
    res = {"adapter": a.adapter, "base": a.base, "train_quant": tconf["quant"], "branch": tconf["branch"],
           "load_sec": round(sec_load, 1), "versions": L.versions()}

    if a.base == "fp16":
        with model.disable_adapter():
            zero = [(it["qid"], gen(it), it.get("b0_pred")) for it in items[:a.n_zero]]
        res["zero_adapter_same_as_b0"] = sum(p == b for _, p, b in zero)
        res["zero_adapter_n"] = len(zero)
        res["zero_adapter_diff"] = [{"qid": q, "pred": p, "b0": b} for q, p, b in zero if p != b]
        print(f"Tắt adapter: {res['zero_adapter_same_as_b0']}/{len(zero)} câu trùng B0", flush=True)

    chk = json.loads(Path(a.train_dir, "check_inmemory.json").read_text(encoding="utf-8"))
    same_base = (a.base == "fp16") == (tconf["quant"] == "none")
    if same_base:
        tr = {it["id"]: it for it in L.read_jsonl(tconf["data"]["file"])}
        loss = L.loss_on(model, processor, [tr[i] for i in chk["loss_items"]], tconf["max_len"])
        res["roundtrip_loss"] = {"after_train": chk["loss"], "reloaded": loss,
                                 "max_abs_diff": max(abs(x - y) for x, y in zip(chk["loss"], loss))}
        if "gen" in chk:
            by = {it["qid"]: it for it in items}
            again = [gen(by[g["qid"]]) for g in chk["gen"]]
            res["roundtrip_gen_same"] = sum(x == g["pred"] for x, g in zip(again, chk["gen"]))
            res["roundtrip_gen_n"] = len(again)
        print("Nạp lại adapter:", res["roundtrip_loss"]["max_abs_diff"], res.get("roundtrip_gen_same"), flush=True)

    torch.cuda.reset_peak_memory_stats()
    rows, t1 = [], time.time()
    for it in items:
        t = time.time()
        p = gen(it)
        rows.append({"qid": it["qid"], "dataset": it.get("dataset"), "branch": tconf["branch"], "stage": tconf["stage"],
                     "base": a.base, "pred": p, "b0_pred": it.get("b0_pred"), "sec": round(time.time() - t, 2)})
    res["n"] = len(rows)
    res["sec_per_question"] = round((time.time() - t1) / max(1, len(rows)), 2)
    res["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["degenerate"] = sum(is_degenerate(r["pred"]) for r in rows)
    res["same_as_b0"] = sum(r["pred"] == r["b0_pred"] for r in rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "versions"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

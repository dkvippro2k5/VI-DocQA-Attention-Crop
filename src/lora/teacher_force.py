"""Kiểm tra trước v2 (docs/LoRA_v2_ghi_chu.md mục 7, 13/12/2026): LoRA có học "dừng sớm" không.

Giả thuyết: C7 trả lời câu liệt kê quá ngắn (trung vị 20 từ so với gold 45 từ ở VisR list) vì adapter học xác suất kết
thúc cao sau ý đầu tiên. Lý do: đáp án train v1 ngắn, và loss trung bình theo mẫu khiến token <|im_end|> chiếm tỉ trọng
lớn ở đáp án ngắn.

Cách đo (teacher forcing): đưa model đúng prompt lúc sinh đáp án (p2, ảnh nguyên ở max_pixels mặc định, như B0 và C7),
nối sau đó **đáp án gold** rồi <|im_end|>, một lượt forward. Với mỗi token gold t_j (tính cả <|im_end|> cuối) ghi:
  - logp: log xác suất của t_j tại vị trí trước nó;
  - p_end: xác suất của <|im_end|> tại cùng vị trí, tức xác suất model dừng ngay thay vì viết t_j;
  - top1_end: <|im_end|> có là token xác suất cao nhất ở vị trí đó không (giải mã tham lam sẽ dừng ở đó nếu đã viết
    đúng phần gold phía trước).
Ranh giới giữa các ý là vị trí trước token bắt đầu bằng ";". Ranh giới giữa các từ là vị trí trước token bắt đầu bằng
khoảng trắng.

Hạn chế: gold ViTextVQA viết thường, model gốc hay viết hoa, nên logp của B0 trên gold thấp hơn vì kiểu chữ; so sánh
p_end ở ranh giới ít bị ảnh hưởng hơn logp. Một forward, không sinh, không chấm judge.

Chạy (gốc repo, mỗi tiến trình một GPU; notebooks/lora_probe_dev.ipynb gọi các lệnh này):
    CUDA_VISIBLE_DEVICES=0 python -m src.lora.teacher_force run --adapters <thư mục adapter> --shard 0 --nshard 2
    python -m src.lora.teacher_force summary            # gộp shard, in và ghi results/lora_probe/tf_summary.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

from src.crop.run_dev import read_jsonl
from src.lora.run_lora_b1a import VI_DATASETS, items_for
from src.lora.run_dev_lora import discover
from src.lora.run_lora_crop import step_star

SHARDS = Path("results/_shards/lora_probe")
OUT = Path("results/lora_probe")
SEED = 0


def shard_path(branch: str, dataset: str, shard: int) -> Path:
    return SHARDS / f"tf_{branch}_{dataset}_shard{shard}.jsonl"


def cmd_run(a):
    import random
    import numpy as np
    import torch
    from peft import PeftModel
    from src.lora import common as L
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL, load_qwen

    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    variants = [("" if v == "v1" else v) for v in a.variants]
    ads = discover(a.adapters, a.branches, variants)
    if not a.all_steps:   # mặc định: bước đã chọn của v1 (results/lora_step_selection.json)
        step = a.step or step_star()
        ads = [ad for ad in ads if ad["step"] == step]
    else:
        step = "mọi bước"
    assert ads, f"không có adapter nào: {a.branches} {variants} bước {step}"
    items = items_for(a.datasets, a.shard, a.nshard, a.limit)
    model, processor = load_qwen(DEFAULT_MODEL, DEFAULT_MAX_PIXELS, "eager", vision_fp32=True)
    tok = processor.tokenizer
    end_id = tok.convert_tokens_to_ids(L.END)
    print(f"[{a.shard}] {len(items)} câu | bước {step} | <|im_end|> = {end_id}", flush=True)

    @torch.no_grad()
    def probe(m, name):
        t0 = time.time()
        done = {d: {r["qid"] for r in read_jsonl(shard_path(name, d, a.shard))}
                if shard_path(name, d, a.shard).exists() else set() for d in a.datasets}
        for n, it in enumerate(items, 1):
            out_p = shard_path(name, it["dataset"], a.shard)
            if it["qid"] in done[it["dataset"]]:
                continue
            gold = L.nfc(it["gold"])
            enc = L.build_example(processor, {"image": it["image"], "question": it["question"], "answer": gold},
                                  max_len=10 ** 6, check=True)
            labels = enc["labels"][0]
            pos = (labels != -100).nonzero().flatten()          # vị trí các token gold (gồm <|im_end|>)
            inp = L.to_device({k: v for k, v in enc.items() if k != "labels"}, m.device)
            logits = m(**inp).logits[0, pos - 1].float()          # vị trí trước mỗi token gold
            lp = torch.log_softmax(logits, -1)
            ids = labels[pos].to(lp.device)
            row = {"qid": it["qid"], "dataset": it["dataset"], "answer_form": it.get("answer_form"), "branch": name,
                   "gold": gold, "tokens": [tok.decode([i]) for i in ids.tolist()],
                   "logp": [round(x, 4) for x in lp.gather(1, ids[:, None])[:, 0].tolist()],
                   "p_end": [round(x, 5) for x in lp[:, end_id].exp().tolist()],
                   "top1_end": (lp.argmax(-1) == end_id).tolist()}
            assert row["tokens"][-1] == L.END
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 100 == 0 or n <= 2:
                print(f"[{a.shard}] {name} {n}/{len(items)} | {(time.time() - t0) / 60:.1f} phút", flush=True)
        print(f"[{a.shard}] xong {name} ({(time.time() - t0) / 60:.1f} phút)", flush=True)

    if not a.skip_b0:   # B0 đã đo ở lượt 13/12 (results/lora_probe/tf_B0_*); v2 bỏ qua để khỏi ghi đè shard cũ
        probe(model.eval(), "B0")
    for ad in ads:   # mỗi adapter nạp lên model gốc rồi gỡ ra, để model gốc không bị đổi giữa các adapter
        pm = PeftModel.from_pretrained(model, ad["path"]).eval()
        probe(pm, f"{ad['branch']}_{ad['tag']}")   # v1: C7_step829 (như lượt 13/12); v2: C7_v2_D_step333
        model = pm.unload()
        torch.cuda.empty_cache()
    print(f"[{a.shard}] VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


def boundaries(r: dict, kind: str) -> list[int]:
    """Chỉ số token gold mà TRƯỚC nó là ranh giới bên trong đáp án (không tính <|im_end|> cuối)."""
    toks = r["tokens"][:-1]
    if kind == "item":
        return [j for j, t in enumerate(toks) if j > 0 and t.lstrip().startswith(";")]
    return [j for j, t in enumerate(toks) if j > 0 and t.startswith(" ")]


def summarize(rows: list) -> dict:
    """Theo từng nhóm (bộ × dạng đáp án): xác suất dừng ở cuối thật, ở ranh giới ý / ranh giới từ bên trong,
    tỉ lệ câu mà giải mã tham lam (nếu đã viết đúng phần trước) sẽ dừng sớm ở một ranh giới."""
    import statistics as st
    out = {}
    groups = {}
    for r in rows:
        groups.setdefault((r["branch"], r["dataset"], r["answer_form"] or "?"), []).append(r)
    for (b, d, f), rs in sorted(groups.items()):
        g = {"n": len(rs), "p_end_true_end_median": round(st.median(r["p_end"][-1] for r in rs), 4),
             "nll_per_token_mean": round(-st.mean(st.mean(r["logp"]) for r in rs), 4)}
        for kind in ("item", "word"):
            has = [r for r in rs if boundaries(r, kind)]
            if not has:
                continue
            first = [r["p_end"][boundaries(r, kind)[0]] for r in has]
            mx = [max(r["p_end"][j] for j in boundaries(r, kind)) for r in has]
            g[kind] = {"n_with_boundary": len(has),
                       "p_end_first_boundary_median": round(st.median(first), 4),
                       "p_end_max_boundary_median": round(st.median(mx), 4),
                       "frac_greedy_stops_early": round(sum(any(r["top1_end"][j] for j in boundaries(r, kind))
                                                           for r in has) / len(has), 3)}
        out[f"{b}|{d}|{f}"] = g
    return out


def cmd_summary(a):
    rows = []
    for p in sorted(SHARDS.glob("tf_*_shard*.jsonl")):
        rows += read_jsonl(p)
    seen = {}
    for r in rows:
        seen[(r["branch"], r["qid"])] = r
    rows = list(seen.values())
    OUT.mkdir(parents=True, exist_ok=True)
    for b in sorted({r["branch"] for r in rows}):
        for d in sorted({r["dataset"] for r in rows}):
            rs = [r for r in rows if r["branch"] == b and r["dataset"] == d]
            if rs:
                with open(OUT / f"tf_{b}_{d}.jsonl", "w", encoding="utf-8") as f:
                    for r in sorted(rs, key=lambda r: r["qid"]):
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = summarize(rows)
    (OUT / "tf_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in s.items():
        print(k, json.dumps(v, ensure_ascii=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--adapters", required=True)
    p.add_argument("--branches", nargs="*", default=["C7", "C6"])
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--variants", nargs="*", default=["v1"], help="v1 (mặc định), v2_D, v2_DT, ...")
    p.add_argument("--all_steps", action="store_true", help="mọi bước đã lưu của các biến thể (dùng cho v2)")
    p.add_argument("--skip_b0", action="store_true", help="không đo lại B0 (đã có từ lượt 13/12)")
    p.add_argument("--datasets", nargs="*", default=VI_DATASETS)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    sub.add_parser("summary")
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()

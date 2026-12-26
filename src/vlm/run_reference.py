"""Mốc tham chiếu: chạy các VLM công khai (tinh chỉnh tiếng Việt và bản gốc của chúng) trên dev 4 bộ (scope mục 6.4).
Một model đã chọn chạy thêm test bằng --split test, chỉ khi đã khóa cấu hình (src/eval/run_test.py, scope 6.5).

Mục đích: cho biết điểm judge của các nhánh dựa trên Qwen2.5-VL-3B là cao hay thấp so với model công khai. Đây không
phải phương pháp của đồ án và không nằm trong nhóm kiểm định giả thuyết.

Hai chế độ (khai báo ở scope 6.4 trước khi chạy):
  same    Cùng điều kiện với B0: prompt p2, greedy, 384 token, cùng ngân sách ảnh 802.816 điểm ảnh. Họ InternVL chia
          ảnh thành ô 448 x 448 nên dùng tối đa 4 ô (4 x 448^2 = 802.816), cộng một ảnh thu nhỏ như code gốc.
  author  Theo cách dùng trong model card của tác giả: số ô ảnh, beam, repetition penalty, và chỉ đưa câu hỏi, không nối
          câu chỉ dẫn p2 (chạy thử 25/12/2026: Vintern-1B chép lại câu chỉ dẫn thay vì trả lời). Vẫn 384 token.

Họ InternVL (Vintern) dùng code đi kèm model, viết cho transformers 4.x: notebook chạy các model này với
transformers 4.49.0 cài ở thư mục riêng. Họ Qwen2-VL (EraX) chạy cùng phiên bản với B0.

    python -m src.vlm.run_reference run --model vintern-1b --mode same [--limit 2] [--stop-at <epoch>]
    python -m src.vlm.run_reference status
"""

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

from src.crop.run_dev import DATASETS, base_row, done_qids, read_jsonl, write

OUT = Path("results/REF_models")
MAX_PIXELS = 1024 * 28 * 28
TILE = 448

# fp32: model nhỏ, đủ VRAM nên tránh hẳn tràn số. fp16: phần ngôn ngữ fp16, phần ảnh fp32 như B0.
MODELS = {
    "internvl-1b": dict(repo="OpenGVLab/InternVL2_5-1B", rev="9d423ea1ae9f893897ee3f7493141073f5afcf22", family="internvl", dtype="fp32",
                        role="bản gốc của vintern-1b", modes=("same", "author")),
    "vintern-1b": dict(repo="5CD-AI/Vintern-1B-v3_5", rev="8ae6ae97fdf5aa3477a13aaa5e4c4bd1396c3189", family="internvl",
                       dtype="fp32", role="tinh chỉnh tiếng Việt", base="internvl-1b",
                       code_rev="8ae6ae97fdf5aa3477a13aaa5e4c4bd1396c3189",
                       author=dict(max_num=6, num_beams=3, repetition_penalty=2.5), modes=("same", "author")),
    "vintern-3b": dict(repo="5CD-AI/Vintern-3B-beta", rev="2ea170c5ce3f1b8992fd7a0df72a71d80c37dc54", family="internvl",
                       # config của repo này lấy code từ 5CD-AI/Vintern-1B-v2, bản chưa có tham số use_flash_attn
                       code_rev="f0aeaca0471df262e4a3f54e783dea44825ea3e1", flash_arg=False,
                       dtype="fp16", role="tinh chỉnh tiếng Việt (ghép Qwen2.5-3B với InternViT, không có bản gốc)",
                       author=dict(max_num=6, num_beams=3, repetition_penalty=3.5), modes=("same", "author")),
    "qwen2vl-2b": dict(repo="Qwen/Qwen2-VL-2B-Instruct", rev="1860c46f12b7449d0f5b426a7474ab715342bc65", family="qwen2vl", dtype="fp32",
                       role="bản gốc của erax-2b", modes=("same", "author")),
    "erax-2b": dict(repo="erax-ai/EraX-VL-2B-V1.5", rev="e4d4b5cd046ba526d258a18c08291fbd4e5848a2", family="qwen2vl",
                    dtype="fp32", role="tinh chỉnh tiếng Việt", base="qwen2vl-2b",
                    author=dict(min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28, repetition_penalty=1.06),
                    modes=("same", "author")),
    "qwen2vl-7b": dict(repo="Qwen/Qwen2-VL-7B-Instruct", rev="eed13092ef92e448dd6875b2a00151bd3f7db0ac",
                       family="qwen2vl", dtype="fp16", role="bản gốc của erax-7b", modes=("same", "author"), gpus=2),
    "erax-7b": dict(repo="erax-ai/EraX-VL-7B-V1.5", rev="665b1fd8f8f87b293599d867d9ad60aa3e40efe3", family="qwen2vl",
                    dtype="fp16", role="tinh chỉnh tiếng Việt, lớn hơn model của đồ án", base="qwen2vl-7b",
                    author=dict(min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28, repetition_penalty=1.06),
                    modes=("same", "author"), gpus=2),
}
# Bản gốc ở chế độ author dùng đúng cấu hình của bản tinh chỉnh, để mức tăng chỉ do trọng số khác nhau.
for _m in list(MODELS.values()):
    if _m.get("base"):
        MODELS[_m["base"]]["author"] = _m["author"]
# Thứ tự chạy: model cùng cỡ và cặp gốc/tinh chỉnh ở cấu hình same trước, để phiên bị cắt vẫn có phần chính.
JOBS = [("vintern-1b", "same"), ("vintern-3b", "same"), ("internvl-1b", "same"), ("erax-2b", "same"),
        ("qwen2vl-2b", "same"), ("vintern-1b", "author"), ("vintern-3b", "author"), ("erax-2b", "author"),
        ("internvl-1b", "author"), ("qwen2vl-2b", "author"),
        ("erax-7b", "same"), ("qwen2vl-7b", "same"), ("erax-7b", "author"), ("qwen2vl-7b", "author")]


ECHO = ("as short as possible", "separated by semicolons", "ngắn nhất mà vẫn đủ ý", "ngăn cách bằng dấu chấm phẩy")


def echoes_prompt(pred: str) -> bool:
    """Câu trả lời chép lại câu chỉ dẫn p2 thay vì trả lời: lỗi do model không quen prompt, không phải do đọc."""
    return any(s in pred.casefold() for s in ECHO)


def out_path(key: str, mode: str, dataset: str, split: str = "dev") -> Path:
    return OUT / f"{split}_{key}_{mode}_{dataset}.jsonl"


# ---- Họ InternVL: tiền xử lý chép từ model card Vintern-1B-v3_5 / InternVL2_5-1B (MIT) ----
def tile_grid(width: int, height: int, max_num: int) -> tuple[int, int]:
    """Lưới (cột, hàng) có tỉ lệ gần ảnh nhất trong các lưới tối đa max_num ô."""
    ratios = sorted({(i, j) for i in range(1, max_num + 1) for j in range(1, max_num + 1) if i * j <= max_num},
                    key=lambda x: x[0] * x[1])
    best, best_diff = (1, 1), float("inf")
    for r in ratios:
        diff = abs(width / height - r[0] / r[1])
        if diff < best_diff:
            best, best_diff = r, diff
        elif diff == best_diff and width * height > 0.5 * TILE * TILE * r[0] * r[1]:
            best = r
    return best


def tiles(img, max_num: int):
    import torch
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    cols, rows = tile_grid(*img.size, max_num)
    big = img.resize((TILE * cols, TILE * rows))
    parts = [big.crop((c * TILE, r * TILE, (c + 1) * TILE, (r + 1) * TILE)) for r in range(rows) for c in range(cols)]
    if len(parts) > 1:
        parts.append(img.resize((TILE, TILE)))
    tf = T.Compose([T.Resize((TILE, TILE), interpolation=InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    return torch.stack([tf(p) for p in parts])


class InternVL:
    def __init__(self, m: dict, mode: str):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.cuda = torch.cuda.is_available()
        extra = m["author"] if mode == "author" else {}
        self.max_num = extra.get("max_num", MAX_PIXELS // TILE ** 2)
        self.gen = dict(do_sample=False, num_beams=extra.get("num_beams", 1),
                        repetition_penalty=extra.get("repetition_penalty", 1.0))
        dtype = torch.float32 if m["dtype"] == "fp32" else torch.float16
        self.tok = AutoTokenizer.from_pretrained(m["repo"], revision=m["rev"], trust_remote_code=True, use_fast=False)
        kw = {} if m.get("flash_arg") is False else {"use_flash_attn": False}
        if m.get("code_rev"):
            kw["code_revision"] = m["code_rev"]
        self.model = AutoModel.from_pretrained(m["repo"], revision=m["rev"], torch_dtype=dtype, low_cpu_mem_usage=True,
                                               trust_remote_code=True, **kw).eval()
        if self.cuda:
            self.model = self.model.cuda()
        # Phần ảnh luôn fp32; đầu ra ép về dtype của phần ngôn ngữ (như upcast_vision của Qwen2.5-VL)
        self.model.vision_model.float()
        self.model.mlp1.float()
        extract = self.model.extract_feature
        self.model.extract_feature = lambda pv: extract(pv.float()).to(dtype)
        # Code của Vintern-1B-v2 (Vintern-3B dùng) truyền return_dict vào generate; transformers 4.49 báo trùng tham số
        generate = self.model.language_model.generate
        self.model.language_model.generate = lambda **k: generate(**{x: v for x, v in k.items() if x != "return_dict"})

    def answer(self, img, question: str, max_new_tokens: int):
        pv = tiles(img, self.max_num)
        pv = pv.cuda() if self.cuda else pv
        with self.torch.no_grad():
            r = self.model.chat(self.tok, pv, "<image>\n" + question, dict(self.gen, max_new_tokens=max_new_tokens))
        return r, int(pv.shape[0]) * 256, len(self.tok(r)["input_ids"])

    def effective(self) -> dict:
        return dict(self.gen, max_num=self.max_num, template=self.model.template,
                    system_message=getattr(self.model, "system_message", None))


class Qwen2VL:
    def __init__(self, m: dict, mode: str):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        from src.vlm.qwen import upcast_vision
        self.torch = torch
        extra = m["author"] if mode == "author" else {}
        self.max_pixels = extra.get("max_pixels", MAX_PIXELS)
        kw = {"min_pixels": extra["min_pixels"]} if "min_pixels" in extra else {}
        self.proc = AutoProcessor.from_pretrained(m["repo"], revision=m["rev"], max_pixels=self.max_pixels, **kw)
        dtype = torch.float32 if m["dtype"] == "fp32" else torch.float16
        place = {"device_map": "auto"} if torch.cuda.is_available() else {}
        if m.get("gpus") == 2:
            # GPU 0 giữ thêm phần ảnh fp32 và attention của nó, nên nhận ít layer hơn
            place["max_memory"] = {0: "8GiB", 1: "13GiB"}
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            m["repo"], revision=m["rev"], torch_dtype=dtype, attn_implementation="sdpa", **place).eval()
        if dtype != torch.float32:
            upcast_vision(self.model)
        g = self.model.generation_config
        if "repetition_penalty" in extra:
            g.repetition_penalty = extra["repetition_penalty"]
        # do_sample=False khi gọi generate; bỏ các tham số lấy mẫu của repo để không có cảnh báo
        g.do_sample, g.temperature, g.top_p, g.top_k = False, None, None, None

    def answer(self, img, question: str, max_new_tokens: int):
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to(self.model.device)
        n_vis = int(inp["image_grid_thw"].prod(-1).sum().item() // 4)
        assert n_vis <= self.max_pixels // 784, f"{n_vis} token ảnh: processor không nhận max_pixels"
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inp["input_ids"].shape[1]:]
        return self.proc.batch_decode(new, skip_special_tokens=True)[0], n_vis, int(new.shape[1])

    def effective(self) -> dict:
        return {k: v for k, v in self.model.generation_config.to_dict().items() if v is not None and k != "_from_model_config"} \
            | {"max_pixels": self.max_pixels}


def cmd_run(a) -> None:
    import torch
    import transformers
    from PIL import Image
    from src.data_prep import eval_sets
    from src.vlm.prompts import MAX_NEW_TOKENS, PROMPT_VERSION, answer_suffix
    from src.vlm.qwen import is_degenerate
    m = MODELS[a.model]
    assert a.mode in m["modes"], f"{a.model} không khai báo chế độ {a.mode}"
    if a.split == "test":   # chỉ model và chế độ đã khóa (scope 6.5), đủ câu, không chạy thử trên test
        from src.eval.run_test import require_lock
        require_lock(reference=f"{a.model}:{a.mode}")
        assert a.limit is None, "không chạy thử trên test"
    todo = []
    for d in DATASETS:
        its = eval_sets.load(d, a.split)[:a.limit]
        done = done_qids(out_path(a.model, a.mode, d, a.split))
        todo += [it for it in its if it["qid"] not in done]
    name = f"{a.model}/{a.mode}"
    if not todo:
        print(f"[{name}] đã đủ câu", flush=True)
        return
    t0 = time.time()
    run = (InternVL if m["family"] == "internvl" else Qwen2VL)(m, a.mode)
    cfg = dict(model=a.model, repo=m["repo"], revision=m["rev"], role=m["role"], base=m.get("base"), mode=a.mode,
               dtype=m["dtype"], vision_dtype="fp32", split=a.split, prompt=PROMPT_VERSION if a.mode == "same" else "chỉ câu hỏi",
               max_new_tokens=MAX_NEW_TOKENS, generation=run.effective(), torch=torch.__version__,
               transformers=transformers.__version__, date=time.strftime("%Y-%m-%d"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.split}_{a.model}_{a.mode}_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[{name}] nạp xong {time.time() - t0:.0f}s, còn {len(todo)} câu | {cfg['generation']}", flush=True)
    t0 = time.time()
    for n, it in enumerate(todo, 1):
        if a.stop_at and time.time() > a.stop_at:
            print(f"[{name}] dừng vì hết giờ của phiên, còn {len(todo) - n + 1} câu; chạy lại để tiếp tục", flush=True)
            return
        d = it["dataset"]
        img = Image.open(it["image"]).convert("RGB")
        t1 = time.time()
        q = unicodedata.normalize("NFC", it["question"]) + (answer_suffix(d) if a.mode == "same" else "")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        pred, n_vis, n_new = run.answer(img, q, MAX_NEW_TOKENS)
        pred = unicodedata.normalize("NFC", pred.strip())
        vram = [round(torch.cuda.max_memory_allocated(i) / 2 ** 30, 2) for i in range(torch.cuda.device_count())]
        write(out_path(a.model, a.mode, d, a.split), base_row(it, img) | dict(
            branch=f"REF_{a.model}_{a.mode}", pred=pred, degenerate=is_degenerate(pred), n_vis_tokens=n_vis,
            n_new_tokens=n_new, hit_limit=n_new >= MAX_NEW_TOKENS - 1, sec=round(time.time() - t1, 2), vram_gb=vram))
        if n <= 2 or n % 50 == 0:
            print(f"[{name}] {n}/{len(todo)} {d} | {(time.time() - t0) / n:.1f} s/câu | đỉnh {vram} GB" + (f" | {pred[:70]!r}" if a.split == "dev" else ""),
                  flush=True)
    print(f"[{name}] xong", flush=True)


def cmd_status(a) -> None:
    from src.data_prep import eval_sets
    need = {d: {it["qid"] for it in eval_sets.load(d, "dev")} for d in DATASETS}
    left = 0
    for key, mode in JOBS:
        rows = {d: read_jsonl(out_path(key, mode, d)) for d in DATASETS}
        flat = [r for v in rows.values() for r in v]
        miss = sum(len(need[d] - {r["qid"] for r in rows[d]}) for d in DATASETS)
        left += miss
        sec = sum(r["sec"] for r in flat) / max(len(flat), 1)
        print(f"{key:12s} {mode:7s} {len(flat):5d} câu, thiếu {miss:4d} | {sec:5.1f} s/câu | suy biến "
              f"{sum(r['degenerate'] for r in flat)} | chép câu chỉ dẫn {sum(echoes_prompt(r['pred']) for r in flat)} | "
              f"chạm giới hạn 384 token {sum(r['hit_limit'] for r in flat)}")
    print("ĐỦ" if not left else f"CÒN THIẾU {left} câu: chạy lại notebook với output lần này gắn làm Input")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--mode", choices=["same", "author"], required=True)
    p.add_argument("--split", choices=["dev", "test"], default="dev", help="test: cần results/test_run_lock.json")
    p.add_argument("--limit", type=int, default=None, help="chạy thử: số câu đầu mỗi bộ")
    p.add_argument("--stop-at", type=float, default=None, help="thời điểm (epoch) phải dừng")
    p.set_defaults(func=cmd_run)
    sub.add_parser("status").set_defaults(func=cmd_status)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()

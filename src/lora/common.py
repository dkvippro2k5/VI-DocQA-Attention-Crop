"""Phần dùng chung cho LoRA C6, C7: nạp model để train, chọn module gắn LoRA, dựng mẫu train có che nhãn.

Quy ước (scope mục 6, 7.2, 8, 9; CLAUDE.md):
- Chỉ gắn LoRA vào q_proj, k_proj, v_proj, o_proj của phần LLM. C7: cả 36 layer. C6: 12 layer chứa head đã chẩn đoán,
  đọc từ results/C5_havc_vi/expert_heads_config.json (không gõ tay).
- Vision tower giữ fp32 như mọi nhánh (src/vlm/qwen.py). Không dùng torch.autocast: autocast ép mọi phép nhân ma trận
  về fp16 bất kể dtype trọng số, sẽ làm vision tower tràn số trở lại. Thay vào đó LLM gốc fp16 (hoặc 4-bit, tính bằng
  fp16), tham số LoRA fp32, GradScaler nhân loss.
- Mẫu train dùng cùng chat template và cùng câu chỉ dẫn p2 nối sau câu hỏi như lúc sinh đáp án (scope mục 9).
  Loss chỉ tính trên token đáp án và <|im_end|>.
- Chuẩn hóa đáp án train (scope 7.2): NFC, bỏ khoảng trắng thừa, bỏ dấu chấm cuối; giữ dấu, đơn vị, cách viết số.
"""

import json
import re
import unicodedata
from pathlib import Path

import torch

from src.vlm.prompts import ANSWER_SUFFIX
from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL, chunk_large_vision_attention, upcast_vision

EXPERT_HEADS = Path("results/C5_havc_vi/expert_heads_config.json")
ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")
N_LLM_LAYERS = 36
ASSISTANT_MARK = "<|im_start|>assistant\n"
END = "<|im_end|>"
_ATTN_RE = re.compile(r"(?:^|\.)(?:language_model\.)?layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$")


def nfc(s) -> str:
    return unicodedata.normalize("NFC", str(s or "")).strip()


_DIGIT_PUNCT = re.compile(r"(?<=\d) ([.,:/]) (?=\d)")      # "27 / 03" -> "27/03", "64 . 000" -> "64.000"
_SPACE_BEFORE = re.compile(r" +([,.:;?!)])")                 # "a , b" -> "a, b"; "( x )" -> "( x)"
_SPACE_AFTER_OPEN = re.compile(r"\( +")                      # "( x)" -> "(x)"


def norm_answer(a) -> str:
    """NFC, gộp khoảng trắng, gỡ khoảng trắng trước dấu câu và giữa chữ số với dấu câu, bỏ dấu chấm cuối.
    Không bỏ dấu thanh, không đổi hoa/thường. Gỡ khoảng trắng (sửa đổi 30/11/2026, scope 7.2): đáp án ViTextVQA được tách
    token sẵn ("p . 1 , phu nhuan"), adapter chạy thử học theo kiểu viết này. " - " giữa các từ giữ nguyên.
    Xuống dòng giữa các ý đổi thành "; " (sửa đổi 30/11/2026): MTVQA ghi đáp án liệt kê mỗi ý một dòng; prompt p2 và
    đáp án chuẩn VisR-Bench ngăn các ý bằng dấu chấm phẩy. Dấu , hoặc ; ở cuối một dòng bỏ đi để không thành ",;"."""
    lines = [ln.strip() for ln in re.split(r"[\r\n]+", nfc(a))]
    lines = [re.sub(r"\s*[,;]$", "", ln) for ln in lines if ln]
    s = re.sub(r"\s+", " ", "; ".join(lines)).strip()
    s = _DIGIT_PUNCT.sub(r"\1", s)
    s = _SPACE_BEFORE.sub(r"\1", s)
    s = _SPACE_AFTER_OPEN.sub("(", s)
    while s.endswith(".") and not s.endswith(".."):
        s = s[:-1].rstrip()
    return s


def diag_layers() -> list[int]:
    """Layer chứa head đã chẩn đoán (C5, tiếng Việt). Bộ head C4 phủ đúng cùng 12 layer (scope mục 6)."""
    heads = json.loads(EXPERT_HEADS.read_text(encoding="utf-8"))["heads"]
    return sorted({int(layer) for layer, _ in heads})


def target_modules(model, layers=None) -> list[str]:
    """Tên đầy đủ các phép chiếu attention của LLM ở các layer cho trước (None = mọi layer). Không lấy module vision."""
    names = []
    for n, _ in model.named_modules():
        m = _ATTN_RE.search(n)
        if m and "visual" not in n and (layers is None or int(m.group(1)) in layers):
            names.append(n)
    want = set(range(n_llm_layers(model))) if layers is None else set(layers)
    got = {int(_ATTN_RE.search(n).group(1)) for n in names}
    assert len(names) == 4 * len(want) and got == want, (len(names), sorted(want), names[:4])
    return names


def n_llm_layers(model) -> int:
    """Số layer LLM theo config (Qwen2.5-VL-3B: 36)."""
    c = getattr(model.config, "text_config", None) or model.config
    return int(c.num_hidden_layers)


def load_base(quant: str = "none", attn: str = "eager", model_id: str = DEFAULT_MODEL,
              max_pixels: int = DEFAULT_MAX_PIXELS, device_map=None):
    """quant = 'none': LLM fp16 (như B0); '4bit': LLM NF4, tính bằng fp16; vision và lm_head không lượng tử hóa.
    Cả hai: vision tower fp32 (upcast_vision)."""
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    chunk_large_vision_attention()
    processor = AutoProcessor.from_pretrained(model_id, max_pixels=max_pixels)
    kw = dict(torch_dtype=torch.float16, attn_implementation=attn, device_map=device_map or {"": 0})
    if quant == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            # transformers so khớp bằng re.match (neo ở đầu tên) hoặc đuôi tên: "visual" KHÔNG khớp "model.visual.…",
            # nên phải ghi đủ tiền tố (lượt 30/11/2026 lượng tử hóa nhầm vision tower vì ghi "visual").
            llm_int8_skip_modules=["model.visual", "visual", "lm_head"])
    elif quant != "none":
        raise ValueError(quant)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kw)
    upcast_vision(model, out_dtype=torch.float16)
    check_dtypes(model, quant)
    return model, processor


def check_dtypes(model, quant: str) -> dict:
    """Vision fp32 hết; LLM fp16 (hoặc uint8 với 4-bit). Trả về số tham số theo dtype để ghi cấu hình."""
    vis, llm = {}, {}
    for n, p in model.named_parameters():
        d = vis if ".visual." in f".{n}" else llm
        d[str(p.dtype)] = d.get(str(p.dtype), 0) + p.numel()
    assert set(vis) == {"torch.float32"}, ("vision phải fp32", vis)
    allowed = {"torch.float16"} | ({"torch.uint8"} if quant == "4bit" else set())
    assert set(llm) <= allowed, ("dtype LLM lạ", llm)
    return {"vision": vis, "llm": llm}


def prompt_text(processor, question: str, n_images: int = 1) -> str:
    content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": nfc(question) + ANSWER_SUFFIX}]
    return processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True)


def build_example(processor, item: dict, max_len: int = 2048, check: bool = False):
    """item: image (đường dẫn), question, answer (đã chuẩn hóa). Trả về dict tensor (batch 1) có labels,
    hoặc None nếu dài quá max_len. Loss chỉ tính trên đáp án + <|im_end|> (bỏ '\\n' sau <|im_end|>)."""
    from PIL import Image
    img = Image.open(item["image"]).convert("RGB")
    full = prompt_text(processor, item["question"]) + item["answer"] + END + "\n"
    enc = processor(text=[full], images=[img], return_tensors="pt")
    ids = enc["input_ids"][0]
    if len(ids) > max_len:
        return None
    mark = processor.tokenizer(ASSISTANT_MARK, add_special_tokens=False)["input_ids"]
    L = len(mark)
    starts = [i for i in range(len(ids) - L + 1) if ids[i:i + L].tolist() == mark]
    assert starts, "không thấy <|im_start|>assistant trong chuỗi"
    start = starts[-1] + L
    labels = ids.clone()
    labels[:start] = -100
    nl = processor.tokenizer("\n", add_special_tokens=False)["input_ids"]
    if ids[-len(nl):].tolist() == nl:
        labels[len(ids) - len(nl):] = -100
    if check:
        got = processor.tokenizer.decode(ids[labels != -100])
        assert got == item["answer"] + END, (got, item["answer"])
    enc["labels"] = labels.unsqueeze(0)
    return enc


def to_device(enc, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}


@torch.no_grad()
def loss_on(model, processor, items: list, max_len: int = 2048) -> list[float]:
    """Loss từng mẫu ở chế độ eval (không dropout), để so trước/sau khi lưu và nạp adapter."""
    out = []
    dev = next(p for p in model.parameters() if p.device.type != "meta").device
    for it in items:
        enc = build_example(processor, it, max_len)
        out.append(None if enc is None else float(model(**to_device(enc, dev)).loss))
    return out


def read_jsonl(p) -> list:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").split("\n") if l.strip()]


def versions() -> dict:
    import importlib
    out = {}
    for m in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception as e:  # noqa: BLE001
            out[m] = f"không có ({type(e).__name__})"
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
    return out

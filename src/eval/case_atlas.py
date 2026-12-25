"""Bảng chẩn đoán từng câu dev cho mọi nhánh + dữ liệu cho trang xem case (results/analysis/case_atlas/).

Chỉ đọc kết quả đã có (dev), không chạy model, không chọn cấu hình nào. Mục đích: trả lời bằng số và bằng ví dụ ba câu hỏi
(người dùng hỏi 19/12/2026, GVHD cần trực quan):

  H1. LoRA chưa giúp tiếng Việt có phải chủ yếu do dữ liệu fine-tune không phù hợp không?
  H2. Vì sao fine-tune trên tài liệu tiếng Việt mà TextVQA (tiếng Anh) lại tăng?
  H3. Ảnh/câu như thế nào khiến model sai; phần nào sửa được bằng thêm pixel hoặc crop?

Tiêu chí kết luận (ghi trước khi chạy script lần đầu, nhưng SAU khi đã biết vài số tổng từ phân tích trước: ViTextVQA
D333 = B0, 49/153 lỗi chung được B1a hoặc C5 sửa. Vì vậy đây là phân tích mô tả, không phải kiểm định khai báo trước):

  H1 được ủng hộ (dữ liệu không phù hợp là nguyên nhân chính) khi cả ba điều kiện đúng:
    (a) có ít nhất một đặc trưng mà tỉ lệ ở dev VisR gấp ≥ 3 lần tỉ lệ ở train v2 (đáp án liệt kê, đáp án ≥ 13 từ, ...);
    (b) trên ViTextVQA, bộ có cùng nguồn với dữ liệu train (ViTextVQA train), D333 − B0 ≥ +3 điểm judge
        (dữ liệu "đúng miền" thì phải giúp);
    (c) trên VisR, tỉ lệ sai của D333 ở nhóm train ít phủ (list, ≥ 13 từ, bảng) gấp ≥ 1,5 lần nhóm train phủ tốt
        (short, văn bản).
    Nếu (b) không đạt: dữ liệu lệch miền không giải thích được việc LoRA không tăng ở chính miền đã train.
  H2 được ủng hộ (LoRA dạy cách trả lời, không dạy đọc) khi ≥ 50% câu TextVQA mà B0 sai và C7 v1 đúng có câu trả lời
     của B0 đã chứa đáp án chuẩn hoặc dài hơn 3 lần đáp án chuẩn (tính theo từ).
  H3: trong các câu D333 sai mà B0 cũng sai, nếu ≥ 30% được B1a, C5 hoặc O trả lời đúng thì phần lớn lỗi chung là lỗi
     tiếp cận chi tiết ảnh (độ phân giải / vùng bằng chứng), sửa được ở phía đầu vào; phần không nhánh nào đúng được báo
     riêng.

Lưu ý khi đọc: VisR chỉ có 8 tài liệu, một tài liệu chứa 34/40 câu bảng; khoảng tin cậy ở đây là bootstrap theo câu
(chưa tính cụm tài liệu), nên chỉ dùng để mô tả. Phép kiểm theo tài liệu nằm ở src/lora/v2_cluster_stats.py.

Chạy (từ gốc repo):
    python -X utf8 -m src.eval.case_atlas            # ghi results/analysis/case_atlas/{data.js, summary.json, img/}
    python -X utf8 -m src.eval.case_atlas --no-img   # bỏ bước tạo ảnh thu nhỏ
"""
import argparse
import json
import math
import random
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from src.data_prep import eval_sets
from src.eval.judge import item_key, nfc
from src.eval.score import contains_gold, exact_match, f1, item_cover, normalize, strip_diacritics
from src.eval.stats import JUDGE_SELECTION, load_judge_labels

OUT = Path("results/analysis/case_atlas")
MAX_PIXELS = 1024 * 28 * 28          # max_pixels của mọi nhánh trừ B1a (file 01)
DATASETS = ["textvqa", "docvqa", "vitextvqa", "visr_bench_vi"]
VI = ["vitextvqa", "visr_bench_vi"]

# (khóa, nhãn hiển thị, mẫu đường dẫn, các bộ có file). Thứ tự là thứ tự cột trong trang xem.
BRANCHES = [
    ("B0", "B0 gốc", "results/B0_base/dev_{d}.jsonl", DATASETS),
    ("B1a", "B1a pixel ×2", "results/B1_preproc/dev_b1a_{d}.jsonl", DATASETS),
    ("C4", "C4 crop (head EN)", "results/C4_havc_en/dev_sweep_s0.45_{d}.jsonl", DATASETS),
    ("C5", "C5 crop (head VI)", "results/C5_havc_vi/dev_sweep_s0.45_{d}.jsonl", DATASETS),
    ("R", "R crop ngẫu nhiên", "results/R_random_crop/dev_{d}.jsonl", DATASETS),
    ("O", "O crop bằng chứng", "results/O_oracle_crop/dev_{d}.jsonl", ["visr_bench_vi"]),
    ("C7v1", "C7 v1 b829", "results/C7_lora_full/dev_step829_{d}.jsonl", DATASETS),
    ("C6v1", "C6 v1 b829", "results/C6_lora_heads/dev_step829_{d}.jsonl", DATASETS),
    ("D333", "C7 v2 D b333", "results/C7_lora_full/dev_v2_D_step333_{d}.jsonl", DATASETS),
    ("DT1000", "C7 v2 DT b1000", "results/C7_lora_full/dev_v2_DT_step1000_{d}.jsonl", DATASETS),
    ("C6v2", "C6 v2 D b333", "results/C6_lora_heads/dev_v2_D_step333_{d}.jsonl", DATASETS),
    ("C7crop", "C7 v1 + crop C5", "results/C7_lora_full/dev_step829_c5crop_{d}.jsonl", DATASETS),
    ("C7b1a", "C7 v1 + pixel ×2", "results/C7_lora_full/dev_step829_b1a_{d}.jsonl", VI),
]
TRAIN = {"v1": "data/processed/lora_train/train.jsonl", "v2": "data/processed/lora_train_v2/train.jsonl"}
DOMAIN = {"vitextvqa": "ảnh cảnh", "mtvqa_vi": "ảnh cảnh + tài liệu (MTVQA)", "viinfographicvqa": "infographic",
          "viet_cs_vqa": "trang sách/tài liệu", "seavision": "trang tài liệu", "charttablevivqa": "biểu đồ/bảng",
          "textvqa": "ảnh cảnh", "docvqa": "trang tài liệu", "visr_bench_vi": "trang tài liệu"}
TF_TAGS = {"B0": "B0", "C7v1": "C7_step829", "D333": "C7_v2_D_step333"}


def smart_resize(w: int, h: int, max_pixels: int = MAX_PIXELS, factor: int = 28):
    """Kích thước ảnh sau tiền xử lý của Qwen2.5-VL (cùng công thức với qwen_vl_utils.smart_resize, bỏ min_pixels)."""
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = math.floor(h / beta / factor) * factor, math.floor(w / beta / factor) * factor
    return max(wb, factor), max(hb, factor)


def words(s: str) -> int:
    return len(normalize(s or "").split())


def has_digit(s: str) -> bool:
    return bool(re.search(r"\d", s or ""))


def has_diacritic(s: str) -> bool:
    return strip_diacritics(nfc(s or "")) != nfc(s or "")


def is_long_or_list(ans: str) -> bool:
    """Cùng định nghĩa nhóm dài/liệt kê của danh sách train v2 (scope 8.1): có ';' hoặc ≥ 13 từ."""
    return ";" in (ans or "") or words(ans) >= 13


def is_truncated(pred: str, answers: list) -> bool:
    """Câu trả lời nằm trọn trong đáp án chuẩn nhưng ít từ hơn: model chép thiếu (ví dụ 'phô mai' / 'phô mai trứng muối')."""
    p = normalize(pred or "")
    return bool(p) and any(p in normalize(g) and len(p.split()) < len(normalize(g).split()) for g in answers)


def is_lower(s: str) -> bool:
    letters = [c for c in s or "" if c.isalpha()]
    return bool(letters) and all(c == c.lower() for c in letters)


def upper_share(s: str) -> float:
    letters = [c for c in s or "" if c.isalpha()]
    return sum(c != c.lower() for c in letters) / len(letters) if letters else 0.0


def read_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def error_type(row: dict, pred: str, verdict) -> str | None:
    """Phân loại lỗi bằng luật (chỉ cho câu judge chấm sai). Thứ tự luật cố định, ghi trong trang xem."""
    if verdict != 0:
        return None
    if not (pred or "").strip():
        return "rỗng"
    ans = row["answers"]
    if any(contains_gold(pred, g) for g in ans):
        return "chứa đáp án nhưng bị chấm sai"
    if any(contains_gold(strip_diacritics(pred), strip_diacritics(g)) for g in ans):
        return "chỉ đúng khi bỏ dấu"
    if row["answer_form"] == "list" and 0 < max(item_cover(pred, g) for g in ans) < 1:
        return "liệt kê thiếu ý"
    if is_truncated(pred, ans):
        return "trả lời cụt (một phần đáp án)"
    if max(f1(pred, g) for g in ans) >= 0.5:
        return "gần đúng (F1 ≥ 0,5)"
    return "sai hẳn"


def tf_early(tag: str) -> dict:
    """{qid: True/False} — teacher forcing: giải mã tham lam có dừng ở một ranh giới ';' bên trong đáp án gold không."""
    from src.lora.teacher_force import boundaries
    out = {}
    for r in read_jsonl(f"results/lora_probe/tf_{tag}_visr_bench_vi.jsonl"):
        b = boundaries(r, "item")
        if b:
            out[r["qid"]] = any(r["top1_end"][j] for j in b)
    return out


def boot_ci(xs: list, reps: int = 2000, seed: int = 0):
    if not xs:
        return None
    rng = random.Random(seed)
    n = len(xs)
    ms = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [round(ms[int(0.025 * reps)], 4), round(ms[int(0.975 * reps) - 1], 4)]


def build_rows():
    jm = json.load(open(JUDGE_SELECTION, encoding="utf-8"))["main_judge"]
    labels = load_judge_labels(jm)
    reasons = {}
    for l in open(f"results/judge/cache_{jm}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r.get("verdict") is not None:
            reasons[r["key"]] = r.get("reason", "")
    tf = {b: tf_early(t) for b, t in TF_TAGS.items()}
    present = []
    rows = []
    for d in DATASETS:
        items = eval_sets.load(d, "dev")
        by_branch = {}
        for key, _, pat, dss in BRANCHES:
            if d in dss:
                rs = {r["qid"]: r for r in read_jsonl(pat.format(d=d))}
                if rs:
                    by_branch[key] = rs
                    if key not in present:
                        present.append(key)
        for it in items:
            q = it["qid"]
            b0 = by_branch["B0"][q]
            w, h = b0.get("image_size") or Image.open(it["image"]).size
            rw, rh = smart_resize(w, h)
            row = {k: it.get(k) for k in ("qid", "dataset", "document_id", "question", "gold", "answers", "answer_form",
                                          "question_type", "has_diacritic", "target_size", "eff_res", "evidence_type",
                                          "evidence_bbox", "image")}
            ev = it.get("evidence_bbox") or []
            area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in ev) / (w * h) if ev else None
            row.update(lang="VI" if d in VI else "EN", domain=DOMAIN[d], w=w, h=h, vis_tokens=(rw // 28) * (rh // 28),
                       scale=round(rw / w, 3), gold_words=words(it["gold"]), gold_digit=has_digit(it["gold"]),
                       gold_diacritic=has_diacritic(it["gold"]), long_or_list=is_long_or_list(it["gold"]),
                       ev_area=round(area, 4) if area is not None else None, out={})
            for key, rs in by_branch.items():
                r = rs.get(q)
                if r is None:
                    continue
                pred = nfc(r.get("pred", ""))
                k = item_key(jm, r["question"], r["answers"], r["pred"])
                v = labels.get(k)
                o = {"pred": pred, "j": v, "why": (reasons.get(k) or "")[:300], "words": words(pred),
                     "cont": int(any(contains_gold(pred, g) for g in it["answers"])),
                     "em": int(any(exact_match(pred, g) for g in it["answers"])),
                     "err": error_type(row, pred, v)}
                if it["answer_form"] == "list":
                    o["cover"] = round(max(item_cover(pred, g) for g in it["answers"]), 3)
                if r.get("bbox"):
                    o["bbox"] = r["bbox"]
                if key in tf and q in tf[key]:
                    o["tf_early"] = tf[key][q]
                row["out"][key] = o
            rows.append(row)
    return rows, present, jm


def cross_category(row: dict) -> str | None:
    """Nhóm chéo nhánh, nhìn từ D333 (adapter LoRA đang được chọn)."""
    o = row["out"]
    if "D333" not in o or o["D333"]["j"] is None:
        return None
    if o["D333"]["j"] == 1:
        return "D333 đúng"
    if o.get("B0", {}).get("j") == 1:
        return "D333 sai, B0 đúng (LoRA làm hỏng)"
    if any(o.get(b, {}).get("j") == 1 for b in ("B1a", "C5", "O", "C4")):
        return "D333 sai, nhánh nhiều pixel/crop đúng"
    if any(o.get(b, {}).get("j") == 1 for b in o):
        return "D333 sai, chỉ nhánh LoRA khác đúng"
    return "không nhánh nào đúng"


def train_profile():
    """Đặc trưng của danh sách train v1, v2 (đáp án, ảnh) để đặt cạnh dev."""
    prof = {}
    size_cache = {}
    for ver, path in TRAIN.items():
        rs = read_jsonl(path)
        stats = defaultdict(list)
        for r in rs:
            a = r["answer"]
            p = r["image"]
            if p not in size_cache:
                try:
                    size_cache[p] = Image.open(p).size
                except Exception:
                    size_cache[p] = None
            sz = size_cache[p]
            stats["words"].append(words(a))
            stats["long_or_list"].append(is_long_or_list(a))
            stats["semicolon"].append(";" in a)
            stats["ge13"].append(words(a) >= 13)
            stats["digit"].append(has_digit(a))
            stats["diacritic"].append(has_diacritic(a))
            stats["domain"].append(DOMAIN.get(r["source"], r["source"]))
            stats["table_like"].append(r.get("evidence_type") == "table" or r["source"] == "charttablevivqa")
            if sz:
                rw, rh = smart_resize(*sz)
                stats["vis_tokens"].append((rw // 28) * (rh // 28))
                stats["downscaled"].append(rw * rh < sz[0] * sz[1] * 0.98)
        prof[ver] = summarize_profile(stats, len(rs))
    return prof


def summarize_profile(s: dict, n: int) -> dict:
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None
    return {"n": n, "words_median": st.median(s["words"]), "long_or_list_pct": pct(s["long_or_list"]),
            "semicolon_pct": pct(s["semicolon"]), "ge13_pct": pct(s["ge13"]), "digit_pct": pct(s["digit"]),
            "diacritic_pct": pct(s["diacritic"]), "table_pct": pct(s["table_like"]),
            "vis_tokens_median": st.median(s["vis_tokens"]) if s["vis_tokens"] else None,
            "downscaled_pct": pct(s["downscaled"]),
            "domain_pct": {k: round(100 * v / n, 1) for k, v in Counter(s["domain"]).most_common()}}


def dev_profile(rows):
    prof = {}
    for d in DATASETS:
        rs = [r for r in rows if r["dataset"] == d]
        s = defaultdict(list)
        for r in rs:
            g = r["gold"]
            s["words"].append(r["gold_words"]); s["long_or_list"].append(r["long_or_list"])
            s["semicolon"].append(";" in g); s["ge13"].append(r["gold_words"] >= 13)
            s["digit"].append(r["gold_digit"]); s["diacritic"].append(r["gold_diacritic"])
            s["domain"].append(r["domain"]); s["table_like"].append(r.get("evidence_type") == "table")
            s["vis_tokens"].append(r["vis_tokens"]); s["downscaled"].append(r["scale"] < 0.99)
        prof[d] = summarize_profile(s, len(rs))
    return prof


BINS = {
    "answer_form": lambda r: r["answer_form"],
    "gold_words": lambda r: "1 từ" if r["gold_words"] <= 1 else "2–3 từ" if r["gold_words"] <= 3
    else "4–12 từ" if r["gold_words"] <= 12 else "≥ 13 từ",
    "gold_digit": lambda r: "có chữ số" if r["gold_digit"] else "không chữ số",
    "gold_diacritic": lambda r: "có dấu" if r["gold_diacritic"] else "không dấu",
    "scale": lambda r: "không thu nhỏ" if r["scale"] >= 0.99 else "thu nhỏ 0,6–0,99" if r["scale"] >= 0.6
    else "thu nhỏ < 0,6",
    "evidence_type": lambda r: r.get("evidence_type"),
    "target_size": lambda r: r.get("target_size"),
    "ev_area": lambda r: None if r.get("ev_area") is None else "vùng bằng chứng < 2%" if r["ev_area"] < 0.02
    else "2–8%" if r["ev_area"] < 0.08 else "≥ 8%",
}
FOCUS = ["B0", "B1a", "C5", "C7v1", "D333"]


def accuracy_by_bin(rows, present):
    out = {}
    for d in DATASETS:
        rs = [r for r in rows if r["dataset"] == d]
        out[d] = {}
        for name, fn in BINS.items():
            groups = defaultdict(list)
            for r in rs:
                g = fn(r)
                if g is not None:
                    groups[g].append(r)
            if len(groups) < 2:
                continue
            out[d][name] = {}
            for g, grs in sorted(groups.items(), key=lambda kv: str(kv[0])):
                cell = {"n": len(grs)}
                for b in [b for b in FOCUS + ["C6v2", "O"] if b in present]:
                    xs = [r["out"][b]["j"] for r in grs if b in r["out"] and r["out"][b]["j"] is not None]
                    if xs:
                        cell[b] = {"acc": round(sum(xs) / len(xs), 4), "ci": boot_ci(xs), "n": len(xs)}
                out[d][name][str(g)] = cell
    return out


def flip_analysis(rows):
    """B0 sai → nhánh X đúng (và ngược lại): câu trả lời của bên sai có chứa đáp án / dài quá 3 lần không."""
    out = {}
    for d in DATASETS:
        out[d] = {}
        for x in ("C7v1", "D333"):
            rs = [r for r in rows if r["dataset"] == d and x in r["out"]]
            gain = [r for r in rs if r["out"]["B0"]["j"] == 0 and r["out"][x]["j"] == 1]
            loss = [r for r in rs if r["out"]["B0"]["j"] == 1 and r["out"][x]["j"] == 0]

            def kind(r, side):
                o = r["out"][side]
                if o["cont"]:
                    return "bên sai đã chứa đáp án (lỗi cách trả lời)"
                if o["words"] > 3 * max(r["gold_words"], 1):
                    return "bên sai dài > 3× đáp án"
                return "bên sai không chứa đáp án (lỗi đọc/hiểu)"
            out[d][x] = {
                "gain": len(gain), "loss": len(loss),
                "gain_kinds": dict(Counter(kind(r, "B0") for r in gain)),
                "loss_kinds": dict(Counter(kind(r, x) for r in loss)),
                "words_median": {"B0": st.median(r["out"]["B0"]["words"] for r in rs),
                                 x: st.median(r["out"][x]["words"] for r in rs), "gold": st.median(r["gold_words"] for r in rs)},
                "em": {"B0": round(sum(r["out"]["B0"]["em"] for r in rs) / len(rs), 4),
                       x: round(sum(r["out"][x]["em"] for r in rs) / len(rs), 4)},
                "contains": {"B0": round(sum(r["out"]["B0"]["cont"] for r in rs) / len(rs), 4),
                             x: round(sum(r["out"][x]["cont"] for r in rs) / len(rs), 4)},
            }
    return out


def error_types(rows, present):
    out = {}
    for d in DATASETS:
        out[d] = {}
        for b in [b for b in FOCUS + ["C6v2"] if b in present]:
            out[d][b] = dict(Counter(r["out"][b]["err"] for r in rows if r["dataset"] == d and b in r["out"]
                                     and r["out"][b]["err"]))
    return out


def evaluate_criteria(rows, train, dev, acc, cross):
    res = {}
    v2, visr = train["v2"], dev["visr_bench_vi"]
    ratios = {k: (round(visr[k] / v2[k], 2) if v2[k] else None) for k in ("long_or_list_pct", "semicolon_pct", "ge13_pct", "table_pct")}
    a = any(r is not None and r >= 3 for r in ratios.values())
    vt = [r for r in rows if r["dataset"] == "vitextvqa" and "D333" in r["out"]]
    delta_vt = (sum(r["out"]["D333"]["j"] for r in vt) - sum(r["out"]["B0"]["j"] for r in vt)) / len(vt)
    b = delta_vt >= 0.03
    vr = [r for r in rows if r["dataset"] == "visr_bench_vi" and "D333" in r["out"]]
    under = [r for r in vr if r["answer_form"] == "list" or r["gold_words"] >= 13 or r.get("evidence_type") == "table"]
    well = [r for r in vr if r not in under]
    err = lambda rs: 1 - sum(r["out"]["D333"]["j"] for r in rs) / len(rs)
    c_ratio = err(under) / err(well) if err(well) else None
    c = c_ratio is not None and c_ratio >= 1.5
    res["H1"] = {"a_ratio_dev_visr_over_train_v2": ratios, "a": a,
                 "b_delta_vitextvqa_D333_minus_B0": round(delta_vt, 4), "b": b,
                 "c_err_under": round(err(under), 4), "c_err_well": round(err(well), 4),
                 "c_ratio": round(c_ratio, 2) if c_ratio else None, "c_n": [len(under), len(well)], "c": c,
                 "supported": a and b and c}
    fa = flip_analysis(rows)["textvqa"]["C7v1"]
    g = fa["gain"]
    fmt = fa["gain_kinds"].get("bên sai đã chứa đáp án (lỗi cách trả lời)", 0) + fa["gain_kinds"].get("bên sai dài > 3× đáp án", 0)
    res["H2"] = {"gain": g, "format_like": fmt, "share": round(fmt / g, 3) if g else None,
                 "supported": bool(g) and fmt / g >= 0.5}
    common = [r for r in rows if r["dataset"] in VI and "D333" in r["out"] and r["out"]["D333"]["j"] == 0
              and r["out"]["B0"]["j"] == 0]
    fixed = [r for r in common if any(r["out"].get(x, {}).get("j") == 1 for x in ("B1a", "C5", "O"))]
    res["H3"] = {"common_errors": len(common), "fixed_by_pixels_or_crop": len(fixed),
                 "share": round(len(fixed) / len(common), 3) if common else None,
                 "supported": bool(common) and len(fixed) / len(common) >= 0.3,
                 "cross_category": cross}
    return res


def style_analysis(rows, present):
    """Phân tích thêm (KHÔNG thuộc tiêu chí ghi trước; làm sau khi xem các case ViTextVQA bị LoRA làm hỏng, 19/12/2026):
    LoRA có chép kiểu nhãn train (viết thường, trả lời ngắn) không, và judge có chấm lệch giữa hai câu trả lời giống nhau
    sau chuẩn hóa không."""
    bs = [b for b in ["B0", "B1a", "C5", "C7v1", "D333", "DT1000", "C6v2"] if b in present]
    out = {"lowercase_pred_pct": {}, "truncated": {}, "train_lowercase_pct": {}, "judge_inconsistent": {}}
    for d in DATASETS:
        rs = [r for r in rows if r["dataset"] == d]
        out["lowercase_pred_pct"][d] = {b: round(100 * sum(is_lower(r["out"][b]["pred"]) for r in rs if b in r["out"]) / len(rs), 1) for b in bs}
        out["truncated"][d] = {b: sum(1 for r in rs if b in r["out"] and r["out"][b]["j"] == 0
                                      and is_truncated(r["out"][b]["pred"], r["answers"])) for b in bs}
        groups = incons = 0
        for r in rs:
            seen = defaultdict(set)
            for b, o in r["out"].items():
                if o["j"] is not None:
                    seen[normalize(o["pred"])].add((b, o["j"]))
            for v in seen.values():
                if len(v) > 1:
                    groups += 1
                    incons += len({j for _, j in v}) > 1
        out["judge_inconsistent"][d] = {"groups_same_text": groups, "different_verdict": incons}
    for ver, path in TRAIN.items():
        c = defaultdict(list)
        for r in read_jsonl(path):
            c[r["source"]].append(is_lower(r["answer"]))
        out["train_lowercase_pct"][ver] = {k: [len(v), round(100 * sum(v) / len(v), 1)] for k, v in c.items()}
    vt = [r for r in rows if r["dataset"] == "vitextvqa"]
    up = [r for r in vt if upper_share(r["out"]["B0"]["pred"]) >= 0.7]
    lo = [r for r in vt if r not in up]
    out["vitextvqa_uppercase_image_text"] = {
        name: {"n": len(g), **{b: round(sum(r["out"][b]["j"] for r in g) / len(g), 3) for b in bs if b in g[0]["out"]}}
        for name, g in (("B0 trả lời ≥ 70% chữ hoa (chữ trên ảnh in hoa)", up), ("còn lại", lo))}
    reg = [r for r in vt if r["out"]["B0"]["j"] == 1 and r["out"]["D333"]["j"] == 0]
    out["vitextvqa_regressions_D333"] = {
        "n": len(reg), "kinds": dict(Counter(r["out"]["D333"]["err"] for r in reg)),
        "only_diacritics_differ_from_B0": sum(
            1 for r in reg if strip_diacritics(normalize(r["out"]["D333"]["pred"])) in strip_diacritics(normalize(r["out"]["B0"]["pred"]))
            and normalize(r["out"]["D333"]["pred"]) not in normalize(r["out"]["B0"]["pred"]))}
    return out


def sensitivity(rows):
    """Phân tích độ nhạy (thêm 19/12/2026 sau khi xem case, không thuộc tiêu chí ghi trước).

    1. Judge lệch: câu B0 và D333 được chấm khác nhau nhưng hai câu trả lời giống nhau sau chuẩn hóa, hoặc câu này nằm trong
       câu kia và cùng chứa / cùng không chứa đáp án. Báo số câu và D333 − B0 khi bỏ các câu đó.
    2. Lỗi dấu không qua judge: trên mọi câu, câu trả lời chứa đáp án khi bỏ dấu nhưng không chứa khi giữ dấu.
    3. Tiêu chí (c) đặt cạnh B0, C5: nhóm khó có khó với mọi nhánh không.
    4. Đổi dữ liệu v1 → v2 trên cùng model (C7): theo dạng đáp án.
    5. H3 theo từng nhánh, kèm R (crop ngẫu nhiên cùng cỡ) làm đối chứng."""
    out = {"judge_artifact": {}, "diacritic_mismatch": {}, "criterion_c_by_branch": {}, "v1_to_v2_by_form": {}, "h3_by_branch": {}}
    for d in DATASETS:
        rs = [r for r in rows if r["dataset"] == d and "D333" in r["out"]]
        dis = [r for r in rs if r["out"]["B0"]["j"] != r["out"]["D333"]["j"]]
        delta = lambda g: (sum(r["out"]["D333"]["j"] for r in g) - sum(r["out"]["B0"]["j"] for r in g)) / len(g)
        strict, loose = [], []
        for r in dis:
            a, b = normalize(r["out"]["B0"]["pred"]), normalize(r["out"]["D333"]["pred"])
            if a == b:   # nghiêm: chỉ khác hoa/thường, dấu câu, khoảng trắng → judge lệch chắc chắn
                strict.append(r)
            elif (a in b or b in a) and ";" not in a + b and r["out"]["B0"]["cont"] == r["out"]["D333"]["cont"]:
                loose.append(r)   # nới: một câu nằm trong câu kia, không phải dạng nhiều ứng viên ";" → cần người xem
        res = {"disagree": len(dis), "delta_all": round(delta(rs), 4)}
        for name, art in (("strict", strict), ("loose", strict + loose)):
            keep = [r for r in rs if r not in art]
            res[name] = {"n": len(art), "favor_B0": sum(r["out"]["B0"]["j"] == 1 for r in art),
                         "favor_D333": sum(r["out"]["D333"]["j"] == 1 for r in art),
                         "delta_without": round(delta(keep), 4), "qids": [r["qid"] for r in art]}
        out["judge_artifact"][d] = res
        for r in strict:
            r["judge_artifact"] = "nghiêm"
        for r in loose:
            r["judge_artifact"] = "nới"
        dm = {}
        for bkey in ("B0", "B1a", "C5", "C7v1", "D333"):
            n = 0
            for r in rows:
                if r["dataset"] != d or bkey not in r["out"]:
                    continue
                pr = r["out"][bkey]["pred"]
                if not any(contains_gold(pr, g) for g in r["answers"]) and any(
                        contains_gold(strip_diacritics(pr), strip_diacritics(g)) for g in r["answers"]):
                    n += 1
            dm[bkey] = n
        same_letters = [r["qid"] for r in rs if strip_diacritics(normalize(r["out"]["D333"]["pred"])) == strip_diacritics(normalize(r["out"]["B0"]["pred"]))
                        and normalize(r["out"]["D333"]["pred"]) != normalize(r["out"]["B0"]["pred"])]
        out["diacritic_mismatch"][d] = {"pred_matches_gold_only_without_diacritics": dm,
                                        "D333_vs_B0_same_letters_diff_diacritics": same_letters}
    vr = [r for r in rows if r["dataset"] == "visr_bench_vi"]
    under = [r for r in vr if r["answer_form"] == "list" or r["gold_words"] >= 13 or r.get("evidence_type") == "table"]
    well = [r for r in vr if r not in under]
    for bkey in ("B0", "B1a", "C5", "C7v1", "D333"):
        e = lambda g: 1 - sum(r["out"][bkey]["j"] for r in g) / len(g)
        out["criterion_c_by_branch"][bkey] = {"err_under": round(e(under), 4), "err_well": round(e(well), 4),
                                               "ratio": round(e(under) / e(well), 2)}
    for d in VI:
        g = defaultdict(list)
        for r in rows:
            if r["dataset"] == d:
                g[r["answer_form"]].append(r)
        out["v1_to_v2_by_form"][d] = {f: {"n": len(x), **{bkey: sum(r["out"][bkey]["j"] for r in x) for bkey in ("B0", "C7v1", "D333", "C5")}}
                                      for f, x in sorted(g.items())}
    # 6. Câu trả lời mất hết dấu dù đáp án có dấu, tách theo câu hỏi có dấu hay không; và ước lượng nhãn train viết không dấu
    out["no_diacritic_pred"] = {}
    for d in VI:
        g = [r for r in rows if r["dataset"] == d and has_diacritic(r["gold"])]
        out["no_diacritic_pred"][d] = {
            name: {"n": len(x), **{bkey: sum(1 for r in x if bkey in r["out"] and not has_diacritic(r["out"][bkey]["pred"]))
                                   for bkey in ("B0", "B1a", "C5", "C7v1", "D333", "DT1000")}}
            for name, x in (("câu hỏi có dấu", [r for r in g if has_diacritic(r["question"])]),
                            ("câu hỏi không dấu", [r for r in g if not has_diacritic(r["question"])]))}
    est = {}
    for ver, path in TRAIN.items():
        tr = read_jsonl(path)
        vocab = Counter(strip_diacritics(w) for r in tr for w in normalize(r["answer"]).split() if has_diacritic(w))
        by = defaultdict(lambda: [0, 0])
        for r in tr:
            ws = [w for w in normalize(r["answer"]).split() if w.isalpha()]
            by[r["source"]][1] += 1
            if not has_diacritic(r["answer"]) and len(ws) >= 2 and sum(vocab[w] >= 20 for w in ws) / len(ws) >= 0.6:
                by[r["source"]][0] += 1
        est[ver] = {k: [v[0], v[1]] for k, v in by.items()}
    out["train_unaccented_vi_estimate"] = est
    common = [r for r in rows if r["dataset"] in VI and r["out"]["D333"]["j"] == 0 and r["out"]["B0"]["j"] == 0]
    out["h3_by_branch"] = {"common": len(common), **{bkey: sum(1 for r in common if r["out"].get(bkey, {}).get("j") == 1)
                                                      for bkey in ("B1a", "C4", "C5", "O", "R", "C7v1", "DT1000")}}
    return out


def make_thumbs(rows):
    img_dir = OUT / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    done = {}
    for r in rows:
        src = r["image"]
        if src not in done:
            name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(src).stem)[:80] + ".jpg"
            dst = img_dir / name
            if not dst.exists():
                im = Image.open(src).convert("RGB")
                side = 1600 if r["dataset"] in ("visr_bench_vi", "docvqa") else 1000
                im.thumbnail((side, side))
                im.save(dst, quality=82)
            done[src] = f"img/{name}"
        r["thumb"] = done[src]
        r["orig"] = "../../../" + src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-img", action="store_true")
    a = ap.parse_args()
    rows, present, jm = build_rows()
    for r in rows:
        r["cross"] = cross_category(r)
    train = train_profile()
    dev = dev_profile(rows)
    acc = accuracy_by_bin(rows, present)
    cross = {d: dict(Counter(r["cross"] for r in rows if r["dataset"] == d and r["cross"])) for d in DATASETS}
    summary = {"judge": jm, "branches": [[k, lab] for k, lab, _, _ in BRANCHES if k in present],
               "train_profile": train, "dev_profile": dev, "accuracy_by_bin": acc, "flips": flip_analysis(rows),
               "error_types": error_types(rows, present), "cross": cross,
               "criteria": evaluate_criteria(rows, train, dev, acc, cross), "style": style_analysis(rows, present),
               "sensitivity": sensitivity(rows)}
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.no_img:
        make_thumbs(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(OUT / "data.js", "w", encoding="utf-8") as f:
        f.write("window.ATLAS_SUMMARY = " + json.dumps(summary, ensure_ascii=False) + ";\n")
        f.write("window.ATLAS_ROWS = " + json.dumps(rows, ensure_ascii=False) + ";\n")
    print(json.dumps(summary["criteria"], ensure_ascii=False, indent=1))
    print("nhánh có dữ liệu:", present, "| số câu:", len(rows))


if __name__ == "__main__":
    main()

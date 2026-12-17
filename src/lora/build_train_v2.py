"""Dựng danh sách train **v2** chung của C6 và C7 (scope mục 8.1, khai báo 14/12/2026).

Khác v1 (src/lora/build_train.py) ở thành phần, không ở cổng:
- Tổng N_TOTAL = 8.000 mẫu (1.000 bước × batch 8; mỗi mẫu học đúng một lần).
- Nhóm dài/liệt kê (`is_long`: đáp án đã chuẩn hóa có ";" hoặc ≥ 13 từ): lấy **toàn bộ** của ViInfographicVQA
  (single-image, image-span + multi-span như v1), MTVQA-VI, ViTextVQA train, trong hạn 3 câu/ảnh. Bốc trước nhóm ngắn.
- Nhóm ngắn: hạn mức theo nguồn ở SHORT_QUOTA; ViTextVQA nhận phần còn lại để tổng đúng N_TOTAL (gồm cả bù khi nhóm
  dài thiếu so với khoảng 2.700 và bù mẫu bị bỏ vì dài quá MAX_LEN).
- Computer Science, SEA-Vision, ChartTableViVQA: bốc ngẫu nhiên theo hạn mức, không phân nhóm (gần như không có câu dài).

Giữ nguyên của v1: kiểm dHash ≤ 20 bit với mọi ảnh dev/test của 4 bộ đánh giá, tối đa 3 câu mỗi ảnh với bộ công khai
(tính chung cho hai nhóm), `norm_answer`, câu Computer Science đã qua cổng (bỏ câu có cờ nhạy cảm), SEA `pilot_train`,
ChartTable tập tra ô đã kiểm 100 mẫu, mẫu > 1.500 token bị bỏ (đếm bằng processor).

    python -X utf8 -m src.lora.build_train_v2 build        # luôn đếm token; ghi data/processed/lora_train_v2/
    python -X utf8 -m src.lora.build_train_v2 pack         # data/processed/kaggle/da2-lora-train-v2.zip
"""

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

from src.data_prep import codex_page_qa as cpq
from src.data_prep import eval_sets
from src.lora import build_train as v1
from src.lora.common import norm_answer

OUT = Path("data/processed/lora_train_v2")
SEED = 20261214
N_TOTAL = 8000
LONG_WORDS = 13
LONG_SOURCES = ("viinfographicvqa", "mtvqa_vi", "vitextvqa")
SHORT_QUOTA = {"viet_cs_vqa": 1350, "viinfographicvqa": 650, "mtvqa_vi": 550, "charttablevivqa": 450,
               "seavision": 450}          # ViTextVQA nhận phần còn lại (dự kiến khoảng 1.850)
VITEXT_RESERVE = 100                       # câu ngắn ViTextVQA dự phòng, chỉ dùng để bù mẫu bị bỏ vì quá MAX_LEN


def is_long(answer: str) -> bool:
    return ";" in answer or len(answer.split()) >= LONG_WORDS


class PublicPool:
    """Ứng viên một bộ công khai theo ảnh; nhớ số câu đã lấy mỗi ảnh và kết quả kiểm dHash (mỗi ảnh một lần)."""

    def __init__(self, name, cands, ev, img_dir):
        self.name, self.ev, self.img_dir = name, ev, img_dir
        self.cands = sorted(cands, key=lambda c: c["img_id"])
        random.Random(f"{SEED}:{name}:order").shuffle(self.cands)
        self.used = Counter()       # img_id -> số câu đã lấy
        self.taken = set()          # id câu đã lấy
        self.ok = {}                # img_id -> đường dẫn ảnh đã chép, hoặc None nếu giống ảnh đánh giá
        self.drop = Counter()

    def _place(self, c):
        if c["img_id"] not in self.ok:
            data = c["read"]()
            dist, _ = self.ev.nearest(data)
            if dist <= v1.EVAL_BITS:
                self.ok[c["img_id"]] = None
                self.drop["eval_like_image"] += 1
            else:
                dst = self.img_dir / f"{self.name}__{re.sub(r'[^A-Za-z0-9._-]', '_', c['name'])}"
                v1.write_image(dst, data, f"{self.name}:{c['img_id']}")
                self.ok[c["img_id"]] = dst.as_posix()
        return self.ok[c["img_id"]]

    def take(self, want_long: bool, quota, group: str) -> list:
        """Duyệt ảnh theo thứ tự đã xáo; lấy câu đúng nhóm, còn chỗ trong hạn 3 câu/ảnh, tới đủ quota (None = hết)."""
        out = []
        for c in self.cands:
            if quota is not None and len(out) >= quota:
                break
            room = v1.MAX_Q_PER_IMAGE - self.used[c["img_id"]]
            if room <= 0:
                continue
            qs = [dict(q, answer=norm_answer(q["answer_raw"])) for q in c["qs"] if q["id"] not in self.taken]
            qs = [q for q in qs if q["answer"] and q["question"] and is_long(q["answer"]) == want_long]
            if not qs:
                continue
            path = self._place(c)
            if path is None:
                continue
            random.Random(f"{SEED}:{self.name}:{c['img_id']}:{group}").shuffle(qs)
            k = room if quota is None else min(room, quota - len(out))
            for q in qs[:k]:
                self.used[c["img_id"]] += 1
                self.taken.add(q["id"])
                out.append({"id": q["id"], "source": self.name, "annotator": v1.ANNOTATOR[self.name], "image": path,
                            "question": q["question"], "answer": q["answer"], "answer_raw": q["answer_raw"],
                            "document_id": f"{self.name}:{c['img_id']}", "form_group": group,
                            **({"answer_source": q["answer_source"]} if "answer_source" in q else {})})
        return out


def fixed_sample(items, quota, name, ev, img_dir):
    """CS, SEA: bốc ngẫu nhiên theo seed, kiểm dHash theo ảnh (place_fixed của v1), tới đủ quota."""
    items = list(items)
    random.Random(f"{SEED}:{name}").shuffle(items)
    out, drop = [], Counter()
    for i in range(0, len(items), 200):            # kiểm theo lô để không chép ảnh thừa
        got, d = v1.place_fixed(items[i:i + 200], ev, img_dir)
        drop.update(d)
        out += got
        if len(out) >= quota:
            break
    out = out[:quota]
    for x in out:
        x["form_group"] = "long" if is_long(x["answer"]) else "short"
    return out, dict(drop)


def token_counts(items):
    from transformers import AutoProcessor
    from src.lora.common import build_example
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL, max_pixels=DEFAULT_MAX_PIXELS)
    for i, it in enumerate(items):
        it["n_tokens"] = int(build_example(proc, it, max_len=10 ** 6, check=True)["input_ids"].shape[1])
        if i % 1000 == 0:
            print(f"  đếm token {i}/{len(items)}", flush=True)


def form_stats(items) -> dict:
    w = sorted(len(x["answer"].split()) for x in items)
    n = max(len(w), 1)
    return {"n": len(items), "long_group": sum(x["form_group"] == "long" for x in items),
            "has_semicolon": sum(";" in x["answer"] for x in items),
            "ge13_words": sum(x >= LONG_WORDS for x in w), "words_median": w[len(w) // 2] if w else None,
            "words_p90": w[int(0.9 * (n - 1))] if w else None}


def cmd_build(a) -> None:
    if v1.charttable_status() != "pass":
        sys.exit("ChartTableViVQA chưa qua kiểm 100 mẫu")
    if OUT.exists():
        shutil.rmtree(OUT)
    img_dir = OUT / "images"
    img_dir.mkdir(parents=True)
    print("dHash ảnh đánh giá ...", flush=True)
    ev = v1.EvalIndex()
    meta = {"version": "v2", "scope": "mục 8.1, khai báo 14/12/2026", "seed": SEED, "n_total": N_TOTAL,
            "long_rule": f"';' trong đáp án đã chuẩn hóa hoặc ≥ {LONG_WORDS} từ", "long_sources": LONG_SOURCES,
            "short_quota": SHORT_QUOTA, "eval_bits": v1.EVAL_BITS, "max_q_per_image": v1.MAX_Q_PER_IMAGE,
            "max_len": v1.MAX_LEN, "eval_images_hashed": len(ev.paths), "sources": {}}

    pools = {}
    for name, fn in (("viinfographicvqa", v1.cands_viinfographicvqa), ("mtvqa_vi", v1.cands_mtvqa),
                     ("vitextvqa", v1.cands_vitextvqa), ("charttablevivqa", v1.cands_charttable)):
        print(f"{name} ...", flush=True)
        cands, info = fn()
        pools[name] = PublicPool(name, cands, ev, img_dir)
        meta["sources"][name] = {**info, "images_available": len(cands)}

    # 1) nhóm dài/liệt kê: lấy hết, trong hạn 3 câu/ảnh
    long_items = []
    for name in LONG_SOURCES:
        got = pools[name].take(True, None, "long")
        meta["sources"][name]["long"] = len(got)
        long_items += got
    print(f"nhóm dài: {len(long_items)} câu {dict(Counter(x['source'] for x in long_items))}", flush=True)

    # 2) nhóm ngắn theo hạn mức; ViTextVQA nhận phần còn lại
    short = []
    for name in ("viinfographicvqa", "mtvqa_vi", "charttablevivqa"):
        got = pools[name].take(False, SHORT_QUOTA[name], "short")
        meta["sources"][name]["short"] = len(got)
        short += got
    cs, cs_stats = v1.cs_items()
    got, d = fixed_sample(cs, SHORT_QUOTA["viet_cs_vqa"], "viet_cs_vqa", ev, img_dir)
    meta["sources"]["viet_cs_vqa"] = {"parts": cs_stats, "taken": len(got), "dropped": d}
    short += got
    sea, sea_stats = v1.sea_items()
    got, d = fixed_sample(sea, SHORT_QUOTA["seavision"], "seavision", ev, img_dir)
    meta["sources"]["seavision"] = {**sea_stats, "taken": len(got), "dropped": d}
    short += got
    n_vit = N_TOTAL - len(long_items) - len(short)
    assert n_vit > 0, (len(long_items), len(short))
    vit = pools["vitextvqa"].take(False, n_vit + VITEXT_RESERVE, "short")
    reserve, vit = vit[n_vit:], vit[:n_vit]
    meta["sources"]["vitextvqa"]["short"] = len(vit)
    items = long_items + short + vit
    for name in ("viinfographicvqa", "mtvqa_vi", "vitextvqa", "charttablevivqa"):
        meta["sources"][name]["dropped"] = dict(pools[name].drop)
        meta["sources"][name]["images_used"] = len(pools[name].used)

    # 3) đếm token, bỏ mẫu > MAX_LEN, bù bằng câu ngắn ViTextVQA dự phòng
    print("đếm token bằng processor ...", flush=True)
    token_counts(items)
    too_long = [x for x in items if x["n_tokens"] > v1.MAX_LEN]
    items = [x for x in items if x["n_tokens"] <= v1.MAX_LEN]
    if too_long:
        token_counts(reserve)
        fill = [x for x in reserve if x["n_tokens"] <= v1.MAX_LEN][:N_TOTAL - len(items)]
        items += fill
    meta["dropped_over_max_len"] = dict(Counter(x["source"] for x in too_long))
    assert len(items) == N_TOTAL, f"{len(items)} != {N_TOTAL}"
    assert len({x["id"] for x in items}) == N_TOTAL, "trùng id câu"
    per_img = Counter(x["image"] for x in items if x["source"] in pools)
    assert max(per_img.values()) <= v1.MAX_Q_PER_IMAGE, "vượt hạn 3 câu/ảnh"

    random.Random(SEED).shuffle(items)
    lines = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    (OUT / "train.jsonl").write_text(lines, encoding="utf-8")
    meta.update({"n_train": len(items), "by_source": dict(Counter(x["source"] for x in items)),
                 "by_source_group": {f"{s}|{g}": n for (s, g), n in
                                     sorted(Counter((x["source"], x["form_group"]) for x in items).items())},
                 "form": form_stats(items), "n_tokens_max": max(x["n_tokens"] for x in items),
                 "n_tokens_mean": round(sum(x["n_tokens"] for x in items) / len(items), 1),
                 "answer_has_diacritic": round(sum(cpq.has_dia(x["answer"]) for x in items) / len(items), 3),
                 "overlap_with_v1": sum(x["id"] in v1_ids() for x in items),
                 "train_jsonl_sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest(), "draft": False})
    eval_check(meta)
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "sources"}, ensure_ascii=False, indent=1, default=str))
    for k, v in meta["sources"].items():
        print(k, json.dumps(v, ensure_ascii=False, default=str)[:400])


_V1 = None


def v1_ids() -> set:
    global _V1
    if _V1 is None:
        p = v1.OUT / "train.jsonl"
        _V1 = {json.loads(l)["id"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()} if p.exists() else set()
    return _V1


def eval_check(meta):
    """Như v1: 16 câu VisR dev `short` kèm đáp án B0, để kiểm 'model gốc = B0' và sinh đáp án sau train."""
    src = v1.OUT / "eval_visr_dev.jsonl"
    if src.exists():   # dùng đúng 16 câu của v1 để so được giữa hai vòng
        shutil.copy(src, OUT / "eval_visr_dev.jsonl")
    else:
        old = v1.OUT
        v1.OUT = OUT
        try:
            v1.eval_check(meta)
        finally:
            v1.OUT = old
    meta["n_eval_check"] = sum(1 for l in (OUT / "eval_visr_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())


def cmd_pack(a) -> None:
    json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    files = {p for p in Path("src").rglob("*.py") if "__pycache__" not in p.parts}
    files |= {p for p in OUT.rglob("*") if p.is_file()}
    files |= {eval_sets.VISR_FILE, Path("results/C5_havc_vi/expert_heads_config.json"),
              Path("results/C4_havc_en/expert_heads_config.json")}
    files |= {Path(json.loads(l)["image"]) for l in (OUT / "eval_visr_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    out = Path("data/processed/kaggle/da2-lora-train-v2.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(files):
            z.write(f, f.as_posix())
    print(f"{out}: {len(files)} file, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("pack")
    a = ap.parse_args()
    {"build": cmd_build, "pack": cmd_pack}[a.cmd](a)

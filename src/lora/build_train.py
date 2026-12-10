"""Dựng danh sách train chung của C6 và C7 (scope mục 7.2, khai báo 05/12/2026).

Nguồn và hạn mức (câu): Computer Science (mọi câu hợp lệ đã qua cổng, Codex + Antigravity), SEA-Vision pilot_train
(mọi câu), ViInfographicVQA 5.000, ChartTableViVQA tra ô ≈ 1.900 (chỉ khi kiểm 100 mẫu qua), MTVQA tiếng Việt 2.300,
ViTextVQA train 2.000.

Quy tắc (khai báo trong scope trước khi dựng):
- Kiểm trùng ảnh: dHash 256 bit của mọi ảnh train so với mọi ảnh dev + test của 4 bộ đánh giá; ≤ EVAL_BITS thì loại.
- Bộ công khai: tối đa MAX_Q_PER_IMAGE câu mỗi ảnh; bốc theo ảnh với seed cố định tới đủ hạn mức.
- Đáp án qua `norm_answer`, câu hỏi NFC. Mẫu > 1.500 token bị bỏ (đếm bằng processor, `--count_tokens`).
- C6 và C7 dùng đúng một train.jsonl, cùng thứ tự (xáo một lần bằng SEED).

Bản nháp (`draft: true` trong meta) khi Computer Science chưa gán xong hoặc kiểm ChartTable chưa có kết quả; chỉ
bản không nháp mới được dùng cho lượt train đầu tiên (lượt đó khóa thành phần dữ liệu).

    python -X utf8 -m src.lora.build_train build [--count_tokens]
    python -X utf8 -m src.lora.build_train pack          # data/processed/kaggle/da2-lora-train.zip
"""

import argparse
import hashlib
import io
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from src.data_prep import codex_page_qa as cpq
from src.data_prep import eval_sets
from src.data_prep.charttable_check import strict_pool, WORK as CT_WORK
from src.lora.common import nfc, norm_answer

RAW = Path("data/raw")
OUT = Path("data/processed/lora_train")
SEED = 20261205
EVAL_BITS = cpq.EVAL_BITS          # 20 bit, cùng ngưỡng với Computer Science
MAX_Q_PER_IMAGE = 3
MAX_LEN = 1500
QUOTA = {"viinfographicvqa": 5000, "charttablevivqa": 1900, "mtvqa_vi": 2300, "vitextvqa": 2000}
ANNOTATOR = {"viinfographicvqa": "gemini+human_review", "charttablevivqa": "gpt4o+human_review",
             "mtvqa_vi": "human", "vitextvqa": "human", "seavision": "codex (cổng 100 câu)"}
N_EVAL_CHECK = 16
_WRITTEN = {}   # tên file ảnh đã chép -> định danh nguồn; trùng tên khác nguồn thì dừng (tránh ghi đè lặng lẽ)


def write_image(dst: Path, data: bytes, origin: str) -> None:
    if dst in _WRITTEN:
        if _WRITTEN[dst] != origin:
            sys.exit(f"Trùng tên ảnh {dst.name}: {_WRITTEN[dst]} và {origin}")
        return
    _WRITTEN[dst] = origin
    dst.write_bytes(data)


# ---------------------------------------------------------------- ảnh và kiểm trùng
def dhash_bytes(data: bytes):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        return cpq.dhash(im)


class EvalIndex:
    """dHash của mọi ảnh dev + test của 4 bộ đánh giá."""

    def __init__(self):
        import numpy as np
        paths = sorted({it["image"] for d in eval_sets.ALL for s in ("dev", "test") for it in eval_sets.load(d, s)})
        self.paths = paths
        self.h = np.array([dhash_bytes(Path(p).read_bytes()) for p in paths], dtype=np.uint8)

    def nearest(self, data: bytes):
        d = cpq.distances(dhash_bytes(data), self.h)
        i = int(d.argmin())
        return int(d[i]), self.paths[i]


def zip_reader(zp: Path):
    z = zipfile.ZipFile(zp)
    return lambda member: z.read(member)


# ---------------------------------------------------------------- ứng viên theo nguồn
# Mỗi ứng viên: {"img_id", "name" (tên file khi chép), "read" (hàm trả byte), "qs": [{id, question, answer, ...}]}
def cands_vitextvqa():
    d = RAW / "vitextvqa"
    j = json.loads((d / "ViTextVQA_train.json").read_text(encoding="utf-8"))
    fname = {i["id"]: i["filename"] for i in j["images"]}
    banned = {str(json.loads(l)["document_id"]) for l in Path("data/qa/public/vitextvqa.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    for s in ("dev", "test_gt"):
        banned |= {str(i["id"]) for i in json.loads((d / f"ViTextVQA_{s}.json").read_text(encoding="utf-8"))["images"]}
    rd = zip_reader(d / "ViTextVQA_images.zip")
    by = defaultdict(list)
    for a in j["annotations"]:
        if str(a["image_id"]) in banned:
            continue
        by[a["image_id"]].append({"id": f"vitextvqa_train_{a['id']}", "question": nfc(a["question"]),
                                  "answer_raw": a["answers"][0]})
    return [{"img_id": str(k), "name": fname[k], "read": (lambda m=f"st_images/{fname[k]}": rd(m)), "qs": v}
            for k, v in by.items()], {"banned_images": len(banned)}


def cands_viinfographicvqa():
    d = RAW / "viinfographicvqa"
    test = set()
    for f in ("single_test.json", "multi_test.json"):
        for r in json.loads((d / "data" / f).read_text(encoding="utf-8")):
            ps = r.get("image_path") or r.get("image_paths") or []
            test |= set(ps if isinstance(ps, list) else [ps])
    by = defaultdict(list)
    for r in json.loads((d / "data/single_train.json").read_text(encoding="utf-8")):
        if r["answer_source"] in ("image-span", "multi-span") and r["image_path"] not in test:
            by[r["image_path"]].append({"id": f"viinfo_train_{r['question_id']}", "question": nfc(r["question"]),
                                        "answer_raw": r["answer"], "answer_source": r["answer_source"]})
    return [{"img_id": k, "name": Path(k).name, "read": (lambda p=d / k: p.read_bytes()), "qs": v}
            for k, v in by.items()], {"test_images_excluded": len(test)}


def cands_mtvqa():
    by = defaultdict(list)
    path = {}
    for l in (RAW / "mtvqa/vi_train/qa.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            by[r["image_id"]].append({"id": r["qid"], "question": nfc(r["question"]), "answer_raw": r["answer"]})
            path[r["image_id"]] = Path(r["image"])
    return [{"img_id": k, "name": path[k].name, "read": (lambda p=path[k]: p.read_bytes()), "qs": v}
            for k, v in by.items()], {}


def cands_charttable():
    rd = zip_reader(RAW / "charttablevivqa/images.zip")
    by, name = defaultdict(list), {}
    for q in strict_pool():
        by[q["document_id"]].append({"id": f"charttable_{q['id']}", "question": q["question"], "answer_raw": q["answer"]})
        name[q["document_id"]] = q["image_name"]
    return [{"img_id": k, "name": f"{k.split('_')[0]}_{name[k]}", "read": (lambda m=f"images/{name[k]}": rd(m)), "qs": v}
            for k, v in by.items()], {}


def charttable_status() -> str:
    p = CT_WORK / "check_result.json"
    if not p.exists():
        return "pending"
    return "pass" if json.loads(p.read_text(encoding="utf-8"))["gate_pass"] else "fail"


def cs_items() -> tuple:
    """Câu Computer Science dùng được: mẫu cổng Codex (chỉ 'pass'), mẫu cổng Antigravity (chỉ 'pass'), cs_full (Codex)
    và cs_agy_full (Antigravity). Lượt Antigravity phải còn hiệu lực và mẫu phải qua cổng."""
    out, stats = [], {}
    full_work = cpq.SOURCES["cs_full"]["work"]
    led = cpq.agy_ledger()
    parts = [("cs", "codex", True), ("cs_full", "codex", False), ("cs_agy", "antigravity", True),
             ("cs_agy_full", "antigravity", False)]
    # Mở rộng 07/12/2026 (cs_ext, cs_agy_ext): chỉ khi đã lập kế hoạch
    if (cpq.SOURCES["cs_ext"]["work"] / "pages.jsonl").exists():
        parts += [("cs_ext", "codex", False)]
        if cpq.AGY_EXT_LEDGER.exists():
            parts += [("cs_agy_ext", "antigravity", False)]
    for name, who, is_sample in parts:
        src = cpq.SOURCES[name]
        work = src["work"]
        if "plan_of" in src:
            if not cpq.live_run(cpq.ext_ledger() if name == "cs_agy_ext" else led, work):
                sys.exit(f"{name}: lượt Antigravity không còn hiệu lực.")
            bad = cpq.agy_integrity(src)
            if bad:
                sys.exit(f"{name}: lỗi toàn vẹn: {bad}")
        gate_dir = work if is_sample else cpq.SOURCES[src.get("sample") or src.get("sample_of")]["work"]
        if not json.loads((gate_dir / "audit_result.json").read_text(encoding="utf-8"))["gate"]["pass"]:
            sys.exit(f"{name}: mẫu cổng chưa qua.")
        pages, rows, qs, errors = cpq.load_proposals(work)
        bad_pages = {e.split(":")[0] for e in errors}
        dec = {}
        if is_sample:
            f = {"cs": cpq.SOURCES["cs"]["work"] / "decisions_final.json",
                 "cs_agy": work / "codex_page_qa_cs_agy_decisions.json"}[name]
            dec = json.loads(f.read_text(encoding="utf-8"))["decisions"]
        drop = Counter()
        for q in qs:
            if q["sens"].get("flag"):
                drop["sensitive_flag"] += 1
                continue
            if q["overlap"] >= cpq.LEX_OVERLAP_WARN:
                drop["lexical_overlap"] += 1
                continue
            if is_sample:
                d = dec.get(q["key"], {})
                if d.get("sens") or d.get("v") != "pass":
                    drop[f"gate_{d.get('v') or ('sens' if d.get('sens') else 'unjudged')}"] += 1
                    continue
            pg = pages[q["page_key"]]
            img = (cpq.SOURCES[src["plan_of"]]["work"] if "plan_of" in src else work) / pg["image"]
            out.append({"id": f"cs_{q['key']}", "source": "viet_cs_vqa", "subset": name, "annotator": who,
                        "image_src": img, "question": q["question"], "answer_raw": q["answer"],
                        "document_id": pg["document_id"], "evidence_type": q["evidence_type"]})
        stats[name] = {"valid": len(qs), "format_errors": len(errors), "dropped": dict(drop),
                       "kept": sum(o["subset"] == name for o in out)}
        if errors:
            stats[name]["note"] = "câu lỗi định dạng không vào load_proposals; lô chưa gán xong vẫn bị tính thiếu"
    return out, stats


def cs_complete() -> tuple:
    """Computer Science gán xong khi: Codex có dòng cho mọi trang của lô 000 → (lô thấp nhất giao Antigravity − 1),
    Antigravity có dòng cho mọi trang của lượt chạy tiếp còn hiệu lực, và không lô nào có dòng ở cả hai thư mục."""
    full, agy = cpq.SOURCES["cs_full"]["work"], cpq.SOURCES["cs_agy_full"]["work"]
    led = cpq.agy_ledger()
    agy_batches = {b for r in led["runs"] if not (r.get("discarded") or r.get("returned")) for b in r["batches"]}
    low = min(agy_batches) if agy_batches else 10 ** 9
    fpages = cpq.jsonl(full / "pages.jsonl")
    codex_rows = cpq.load_proposals(full)[1]
    codex_need = [p["page_key"] for i, p in enumerate(fpages) if i // cpq.BATCH < low]
    clash = [k for i, p in enumerate(fpages) if i // cpq.BATCH >= low and (k := p["page_key"]) in codex_rows]
    if clash:
        sys.exit(f"{len(clash)} trang có dòng Codex ở lô đã giao Antigravity, ví dụ {clash[:3]}.")
    apages = cpq.jsonl(agy / "pages.jsonl")
    agy_rows = cpq.load_proposals(agy)[1]
    prog = {"codex_last_batch": low - 1, "codex_pages_done": sum(k in codex_rows for k in codex_need),
            "codex_pages_needed": len(codex_need), "antigravity_pages_done": sum(p["page_key"] in agy_rows for p in apages),
            "antigravity_pages_needed": len(apages)}
    done = prog["codex_pages_done"] == prog["codex_pages_needed"] and prog["antigravity_pages_done"] == prog["antigravity_pages_needed"]
    ext = cpq.SOURCES["cs_ext"]["work"]
    if (ext / "pages.jsonl").exists():   # mở rộng 07/12/2026: Codex mọi lô chưa giao Antigravity, Antigravity mọi lô đã nhận
        eagy = cpq.ext_agy_batches()
        epages = cpq.jsonl(ext / "pages.jsonl")
        ecodex = cpq.load_proposals(ext)[1]
        need = [p["page_key"] for i, p in enumerate(epages) if i // cpq.BATCH not in eagy]
        clash = [p["page_key"] for i, p in enumerate(epages) if i // cpq.BATCH in eagy and p["page_key"] in ecodex]
        if clash:
            sys.exit(f"{len(clash)} trang cs_ext có dòng Codex ở lô đã giao Antigravity, ví dụ {clash[:3]}.")
        awork = cpq.SOURCES["cs_agy_ext"]["work"]
        apages = cpq.jsonl(awork / "pages.jsonl") if (awork / "pages.jsonl").exists() else []
        arows = cpq.load_proposals(awork)[1] if apages else {}
        prog["ext"] = {"codex_pages_done": sum(k in ecodex for k in need), "codex_pages_needed": len(need),
                       "antigravity_batches": sorted(eagy), "antigravity_pages_done": sum(p["page_key"] in arows for p in apages),
                       "antigravity_pages_needed": len(apages)}
        e = prog["ext"]
        done = done and e["codex_pages_done"] == e["codex_pages_needed"] and e["antigravity_pages_done"] == e["antigravity_pages_needed"]
    return done, prog


def sea_items() -> tuple:
    rows = [json.loads(l) for l in Path("data/qa/seavision_c9_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out, missing = [], 0
    for r in rows:
        if r["split"] != "pilot_train":
            continue
        p = Path(r["image"])
        if not p.exists():
            missing += 1
            continue
        out.append({"id": r["qid"], "source": "seavision", "annotator": ANNOTATOR["seavision"], "image_src": p,
                    "question": nfc(r["question"]), "answer_raw": r["answer"], "document_id": r["document_id"],
                    "evidence_type": r.get("evidence_type"), "review_verdict": r["review_verdict"]})
    return out, {"pilot_train": sum(r["split"] == "pilot_train" for r in rows), "image_missing": missing}


# ---------------------------------------------------------------- dựng
def take_quota(name, cands, quota, rng, ev, img_dir):
    """Bốc theo ảnh tới đủ hạn mức; mỗi ảnh ≤ MAX_Q_PER_IMAGE câu; bỏ ảnh giống ảnh đánh giá."""
    cands = sorted(cands, key=lambda c: c["img_id"])
    rng.shuffle(cands)
    out, drop = [], Counter()
    for c in cands:
        if len(out) >= quota:
            break
        qs = [dict(q, answer=norm_answer(q["answer_raw"])) for q in c["qs"]]
        qs = [q for q in qs if q["answer"] and q["question"]]
        if not qs:
            drop["empty_answer_image"] += 1
            continue
        data = c["read"]()
        dist, near = ev.nearest(data)
        if dist <= EVAL_BITS:
            drop["eval_like_image"] += 1
            drop.setdefault("eval_like_examples", [])
            if len(drop["eval_like_examples"]) < 5:
                drop["eval_like_examples"].append([c["img_id"], near, dist])
            continue
        rng.shuffle(qs)
        qs = qs[:min(MAX_Q_PER_IMAGE, quota - len(out))]
        dst = img_dir / f"{name}__{re.sub(r'[^A-Za-z0-9._-]', '_', c['name'])}"
        write_image(dst, data, f"{name}:{c['img_id']}")
        for q in qs:
            out.append({"id": q["id"], "source": name, "annotator": ANNOTATOR[name], "image": dst.as_posix(),
                        "question": q["question"], "answer": q["answer"], "answer_raw": q["answer_raw"],
                        "document_id": f"{name}:{c['img_id']}", **({"answer_source": q["answer_source"]} if "answer_source" in q else {})})
    return out, {"quota": quota, "taken": len(out), "images_available": len(cands),
                 "images_used": len({o["image"] for o in out}), "dropped": dict(drop)}


def place_fixed(items, ev, img_dir):
    """Nguồn lấy hết (CS, SEA): chép ảnh, kiểm trùng ảnh đánh giá theo ảnh (một lần mỗi ảnh)."""
    out, drop, seen = [], Counter(), {}
    for it in items:
        src = Path(it.pop("image_src"))
        if src not in seen:
            data = src.read_bytes()
            dist, near = ev.nearest(data)
            if dist <= EVAL_BITS:
                seen[src] = None
            else:
                dst = img_dir / f"{it['source']}__{src.name}"
                write_image(dst, data, src.as_posix())
                seen[src] = dst.as_posix()
        if seen[src] is None:
            drop["eval_like_image"] += 1
            continue
        a = norm_answer(it["answer_raw"])
        if not a:
            drop["empty_answer"] += 1
            continue
        out.append({**it, "image": seen[src], "answer": a})
    return out, dict(drop)


def count_tokens(items):
    from transformers import AutoProcessor
    from src.lora.common import build_example
    from src.vlm.qwen import DEFAULT_MAX_PIXELS, DEFAULT_MODEL
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL, max_pixels=DEFAULT_MAX_PIXELS)
    keep, long = [], []
    for i, it in enumerate(items):
        enc = build_example(proc, it, max_len=10 ** 6)
        n = int(enc["input_ids"].shape[1])
        (keep if n <= MAX_LEN else long).append({**it, "n_tokens": n})
        if i % 2000 == 0:
            print(f"  đếm token {i}/{len(items)}", flush=True)
    return keep, long


def cmd_build(a) -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    img_dir = OUT / "images"
    img_dir.mkdir(parents=True)
    print("dHash ảnh đánh giá ...", flush=True)
    ev = EvalIndex()
    meta = {"seed": SEED, "eval_bits": EVAL_BITS, "max_q_per_image": MAX_Q_PER_IMAGE, "max_len": MAX_LEN,
            "eval_images_hashed": len(ev.paths), "sources": {}}
    items = []

    cs, cs_stats = cs_items()
    cs, d = place_fixed(cs, ev, img_dir)
    meta["sources"]["viet_cs_vqa"] = {"parts": cs_stats, "after_eval_check": len(cs), "dropped": d,
                                      "by_annotator": dict(Counter(x["annotator"] for x in cs))}
    items += cs
    sea, sea_stats = sea_items()
    sea, d = place_fixed(sea, ev, img_dir)
    meta["sources"]["seavision"] = {**sea_stats, "after_eval_check": len(sea), "dropped": d}
    items += sea

    ct = charttable_status()
    builders = {"viinfographicvqa": cands_viinfographicvqa, "charttablevivqa": cands_charttable,
                "mtvqa_vi": cands_mtvqa, "vitextvqa": cands_vitextvqa}
    for i, (name, fn) in enumerate(builders.items()):
        if name == "charttablevivqa" and ct == "fail":
            meta["sources"][name] = {"excluded": "kiểm 100 mẫu không qua (khai báo trước: bỏ, không bù)"}
            continue
        print(f"{name} ...", flush=True)
        cands, info = fn()
        got, st = take_quota(name, cands, QUOTA[name], random.Random(f"{SEED}:{name}"), ev, img_dir)
        meta["sources"][name] = {**info, **st}
        if name == "charttablevivqa":
            meta["sources"][name]["check_status"] = ct
        items += got

    if a.count_tokens:
        print("đếm token bằng processor ...", flush=True)
        items, long = count_tokens(items)
        meta["dropped_over_max_len"] = dict(Counter(x["source"] for x in long))
        meta["n_tokens_max"] = max(x["n_tokens"] for x in items)
    else:
        meta["dropped_over_max_len"] = "chưa đếm (cần --count_tokens trước khi dùng)"

    random.Random(SEED).shuffle(items)
    lines = "".join(json.dumps({k: v for k, v in it.items()}, ensure_ascii=False) + "\n" for it in items)
    (OUT / "train.jsonl").write_text(lines, encoding="utf-8")

    cs_done, cs_progress = cs_complete()
    meta["cs_progress"] = cs_progress
    meta.update({"n_train": len(items), "by_source": dict(Counter(x["source"] for x in items)),
                 "answer_has_diacritic": round(sum(cpq.has_dia(x["answer"]) for x in items) / max(len(items), 1), 3),
                 "train_jsonl_sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest(),
                 "charttable_check": ct, "cs_labeling_complete": cs_done, "tokens_counted": bool(a.count_tokens),
                 "draft": not (cs_done and ct != "pending" and a.count_tokens)})
    eval_check(meta)
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "sources"}, ensure_ascii=False, indent=1, default=str))
    for k, v in meta["sources"].items():
        print(k, json.dumps(v, ensure_ascii=False, default=str)[:400])


def eval_check(meta):
    """Câu VisR dev `short` kèm đáp án B0 đã lưu: chỉ để kiểm 'tắt adapter = B0' và sinh đáp án sau train."""
    b0 = {json.loads(l)["qid"]: json.loads(l)["pred"]
          for l in Path("results/B0_base/dev_visr_bench_vi.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    dev = [it for it in eval_sets.load("visr_bench_vi", "dev") if it["answer_form"] == "short"]
    ev = random.Random(SEED + 1).sample(dev, N_EVAL_CHECK)
    (OUT / "eval_visr_dev.jsonl").write_text("".join(json.dumps(
        {"qid": it["qid"], "dataset": it["dataset"], "image": it["image"], "question": it["question"],
         "b0_pred": b0[it["qid"]]}, ensure_ascii=False) + "\n" for it in ev), encoding="utf-8")
    meta["n_eval_check"] = len(ev)


def cmd_pack(a) -> None:
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    if meta["draft"] and not a.allow_draft:
        sys.exit("Danh sách đang là bản nháp; chỉ đóng gói bản không nháp (hoặc --allow_draft để thử).")
    files = {p for p in Path("src").rglob("*.py") if "__pycache__" not in p.parts}
    files |= {p for p in OUT.rglob("*") if p.is_file()}
    files |= {eval_sets.VISR_FILE, Path("results/C5_havc_vi/expert_heads_config.json"),
              Path("results/C4_havc_en/expert_heads_config.json")}
    files |= {Path(json.loads(l)["image"]) for l in (OUT / "eval_visr_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    out = Path("data/processed/kaggle/da2-lora-train.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(files):
            z.write(f, f.as_posix())
    print(f"{out}: {len(files)} file, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--count_tokens", action="store_true")
    p = sub.add_parser("pack")
    p.add_argument("--allow_draft", action="store_true")
    a = ap.parse_args()
    {"build": cmd_build, "pack": cmd_pack}[a.cmd](a)

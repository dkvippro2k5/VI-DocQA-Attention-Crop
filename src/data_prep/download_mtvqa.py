"""Tải MTVQA (ByteDance/MTVQA, CC BY-NC 4.0, dùng cho học thuật) và giữ phần tiếng Việt của tập TRAIN.

Dùng làm một nguồn dữ liệu train cho C6, C7 (scope 7.2: "MTVQA tiếng Việt, tập train (4.011 câu)"). Tập test của MTVQA
không tải (không thuộc thiết kế đánh giá).

- Ghim revision của dataset; ghi vào data/raw/mtvqa/DOWNLOAD_INFO.json.
- Đọc từng lô của 7 file parquet train (gồm mọi ngôn ngữ), chỉ giữ hàng lang = tiếng Việt; ảnh ghi ra
  data/raw/mtvqa/vi_train/images/, câu hỏi - đáp án ra data/raw/mtvqa/vi_train/qa.jsonl (một dòng một câu).
- Kiểm trùng ảnh (md5 từng byte) với ảnh của các tập đánh giá: ViTextVQA, TextVQA, DocVQA trong thiết kế 2 × 2 và mọi
  trang VisR-Bench tiếng Việt. Chỉ bắt trùng y hệt; ảnh đã nén lại hay cắt khác không bắt được.
- `--keep_parquet` giữ file parquet gốc (3,2 GB); mặc định xóa sau khi tách xong vì tải lại được theo revision.

    python -m src.data_prep.download_mtvqa
"""

import argparse
import hashlib
import io
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = "ByteDance/MTVQA"
REVISION = "7cdca63ec6cd71cdd0b52f79fc3176bb9ce36a9c"   # 30/11/2026
OUT = Path("data/raw/mtvqa")
N_TRAIN_SHARDS = 7


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def eval_image_md5() -> dict:
    """md5 -> tên tập, cho ảnh của mọi tập đánh giá (dev, test, pilot)."""
    from src.data_prep import eval_sets
    out = {}
    for d in eval_sets.ALL:
        for split in ("dev", "test", "pilot"):
            for it in eval_sets.load(d, split):
                p = Path(it["image"])
                if p.exists():
                    out[md5(p.read_bytes())] = f"{d}/{split}"
    return out


def parse_qa(s):
    """qa_pairs lưu dạng repr của list Python (nháy đơn), không phải JSON: thử JSON rồi ast.literal_eval (chỉ đọc
    hằng, không chạy code)."""
    import ast
    for f in (json.loads, ast.literal_eval):
        try:
            v = f(s)
            if isinstance(v, list):
                return v
        except Exception:  # noqa: BLE001
            pass
    return None


def split_qa(rows) -> list:
    qas = []
    for r in rows:
        for j, qa in enumerate(parse_qa(r["qa_pairs_raw"]) or []):
            if isinstance(qa, dict):
                qas.append({"qid": f"mtvqa_vi_{r['id']}_{j}", "image_id": r["id"], "image": r["image"],
                            "question": qa.get("question"), "answer": qa.get("answer")})
    return qas


def cmd_reparse() -> None:
    """Tách lại câu hỏi từ images_meta.jsonl đã lưu (không tải lại)."""
    rows = [json.loads(l) for l in (OUT / "vi_train" / "images_meta.jsonl").read_text(encoding="utf-8").splitlines() if l]
    qas = split_qa(rows)
    (OUT / "vi_train" / "qa.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qas),
                                               encoding="utf-8")
    info = json.loads((OUT / "DOWNLOAD_INFO.json").read_text(encoding="utf-8"))
    info |= {"vi_questions": len(qas), "qa_pairs_unparsed": sum(parse_qa(r["qa_pairs_raw"]) is None for r in rows),
             "qa_parse": "ast.literal_eval (repr Python), tách lại 30/11/2026 bằng --reparse"}
    (OUT / "DOWNLOAD_INFO.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ảnh", len(rows), "| câu", len(qas), "| không đọc được", info["qa_pairs_unparsed"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep_parquet", action="store_true")
    ap.add_argument("--reparse", action="store_true", help="chỉ tách lại câu hỏi từ images_meta.jsonl đã lưu")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.reparse:
        return cmd_reparse()
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    pq_dir = OUT / "parquet"
    img_dir = OUT / "vi_train" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    langs, rows, n_unparsed = Counter(), [], 0
    for k in range(N_TRAIN_SHARDS):
        name = f"data/train-{k:05d}-of-{N_TRAIN_SHARDS:05d}.parquet"
        p = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=pq_dir))
        f = pq.ParquetFile(p)
        for batch in f.iter_batches(batch_size=32):
            for r in batch.to_pylist():
                langs[r["lang"]] += 1
                if str(r["lang"]).lower() not in ("vi", "vietnamese"):
                    continue
                img = r["image"]
                b = img["bytes"] if isinstance(img, dict) else img
                ext = Path((img.get("path") if isinstance(img, dict) else "") or "x.jpg").suffix or ".jpg"
                fn = img_dir / f"{r['id']}{ext}"
                fn.write_bytes(b)
                n_unparsed += parse_qa(r["qa_pairs"]) is None
                rows.append({"id": r["id"], "image": fn.as_posix(), "image_md5": md5(b), "qa_pairs_raw": r["qa_pairs"],
                             "lang": r["lang"], "source_file": name})
        print(f"{name}: tới giờ {len(rows)} ảnh tiếng Việt", flush=True)

    qas = split_qa(rows)
    ev = eval_image_md5()
    dup = [{"id": r["id"], "eval": ev[r["image_md5"]]} for r in rows if r["image_md5"] in ev]
    (OUT / "vi_train").mkdir(parents=True, exist_ok=True)
    (OUT / "vi_train" / "images_meta.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8")
    (OUT / "vi_train" / "qa.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qas),
                                               encoding="utf-8")
    info = {"repo": REPO, "revision": REVISION, "license": "cc-by-nc-4.0", "split": "train", "langs_seen": dict(langs),
            "vi_images": len(rows), "vi_questions": len(qas), "qa_pairs_unparsed": n_unparsed,
            "exact_duplicate_with_eval_images": dup, "n_eval_images_checked": len(ev),
            "qa_pairs_example": rows[0]["qa_pairs_raw"][:500] if rows else None}
    (OUT / "DOWNLOAD_INFO.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "exact_duplicate_with_eval_images"}, ensure_ascii=False,
                     indent=1))
    print("trùng y hệt với ảnh đánh giá:", len(dup))
    if not a.keep_parquet:
        shutil.rmtree(pq_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

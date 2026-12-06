"""Dữ liệu cho lượt CHẠY THỬ C7 QLoRA (đo VRAM, thời gian, lưu/nạp adapter, chạy tiếp, sinh đáp án).

Không phải danh sách train của C6/C7: thành phần và tỉ lệ dữ liệu train chỉ khóa ở lượt train đầu tiên, không tính lượt
chạy thử (scope mục 7.2). Chỉ lấy hai nguồn đã qua cổng:
- ViTextVQA tập train (người gán), đáp án đầu tiên; ảnh không được nằm trong dev/test của thiết kế 2 × 2.
- ViInfographicVQA single_train, loại image-span và multi-span (Gemini sinh, người duyệt); ảnh không nằm trong
  single_test/multi_test. Infographic thường to, chạm trần max_pixels, nên đo được VRAM trường hợp xấu nhất.
Trang Computer Science (Codex) chưa dùng: thành phần dữ liệu còn chờ GVHD.

Câu dev để kiểm pipeline: một số câu `short` của VisR-Bench dev (seed cố định) kèm đáp án B0 đã lưu, chỉ để kiểm
"tắt adapter = B0" và sinh đáp án; không dùng để chọn siêu tham số.

    python -m src.lora.trial_data build      # data/processed/lora_trial/
    python -m src.lora.trial_data pack       # data/processed/kaggle/da2-lora.zip
"""

import argparse
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

from src.data_prep import eval_sets
from src.lora.common import nfc, norm_answer

RAW = Path("data/raw")
OUT = Path("data/processed/lora_trial")
SEED = 20261130
N_VITEXT, N_INFO, N_EVAL = 200, 200, 16


def eval_2x2_vitext_ids() -> set:
    p = Path("data/qa/public/vitextvqa.jsonl")
    return {str(json.loads(l)["document_id"]) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def one_per_image(rows, key, n, rng):
    rng.shuffle(rows)
    seen, out = set(), []
    for r in rows:
        if r[key] in seen:
            continue
        seen.add(r[key])
        out.append(r)
        if len(out) == n:
            break
    assert len(out) == n, (key, len(out))
    return out


def cmd_build() -> None:
    rng = random.Random(SEED)
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "images").mkdir(parents=True)
    items = []

    j = json.loads((RAW / "vitextvqa/ViTextVQA_train.json").read_text(encoding="utf-8"))
    fname = {i["id"]: i["filename"] for i in j["images"]}
    banned = eval_2x2_vitext_ids()
    for s in ("dev", "test_gt"):  # ảnh của split khác (không trùng theo thống kê 23/11; kiểm lại)
        banned |= {str(i["id"]) for i in json.loads((RAW / f"vitextvqa/ViTextVQA_{s}.json").read_text(encoding="utf-8"))["images"]}
    anns = [a for a in j["annotations"] if str(a["image_id"]) not in banned and norm_answer(a["answers"][0])]
    assert len(anns) > 30000, len(anns)
    z = zipfile.ZipFile(RAW / "vitextvqa/ViTextVQA_images.zip")
    for a in one_per_image(anns, "image_id", N_VITEXT, rng):
        assert str(a["image_id"]) not in banned
        dst = OUT / "images" / f"vitextvqa_{fname[a['image_id']]}"
        dst.write_bytes(z.read(f"st_images/{fname[a['image_id']]}"))
        items.append({"id": f"vitextvqa_train_{a['id']}", "source": "vitextvqa_train", "image": dst.as_posix(),
                      "question": nfc(a["question"]), "answer": norm_answer(a["answers"][0]), "answer_raw": a["answers"][0]})

    d = RAW / "viinfographicvqa"
    rows = json.loads((d / "data/single_train.json").read_text(encoding="utf-8"))
    test_imgs = set()
    for f in ("single_test.json", "multi_test.json"):
        for r in json.loads((d / "data" / f).read_text(encoding="utf-8")):
            ps = r.get("image_path") or r.get("image_paths") or []
            test_imgs |= set(ps if isinstance(ps, list) else [ps])
    keep = [r for r in rows if r["answer_source"] in ("image-span", "multi-span") and r["image_path"] not in test_imgs
            and norm_answer(r["answer"])]
    for r in one_per_image(keep, "image_path", N_INFO, rng):
        src = d / r["image_path"]
        dst = OUT / "images" / f"viinfo_{Path(r['image_path']).name}"
        shutil.copyfile(src, dst)
        items.append({"id": f"viinfo_train_{r['question_id']}", "source": "viinfographicvqa_single_train",
                      "answer_source": r["answer_source"], "image": dst.as_posix(), "question": nfc(r["question"]),
                      "answer": norm_answer(r["answer"]), "answer_raw": r["answer"]})
    rng.shuffle(items)
    (OUT / "train_trial.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")

    b0 = {json.loads(l)["qid"]: json.loads(l)["pred"]
          for l in Path("results/B0_base/dev_visr_bench_vi.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    dev = [it for it in eval_sets.load("visr_bench_vi", "dev") if it["answer_form"] == "short"]
    ev = random.Random(SEED + 1).sample(dev, N_EVAL)
    (OUT / "eval_visr_dev.jsonl").write_text("".join(json.dumps(
        {"qid": it["qid"], "dataset": it["dataset"], "image": it["image"], "question": it["question"],
         "b0_pred": b0[it["qid"]]}, ensure_ascii=False) + "\n" for it in ev), encoding="utf-8")
    meta = {"seed": SEED, "n_train": len(items), "sources": {s: sum(it["source"] == s for it in items) for s in
                                                              {it["source"] for it in items}},
            "n_eval_visr_dev_short": len(ev), "purpose": "chạy thử C7 (VRAM, thời gian, lưu/nạp, chạy tiếp); không khóa "
            "thành phần dữ liệu train (scope 7.2)", "excluded": "ảnh ViTextVQA thuộc dev/test 2 × 2 và split dev/test "
            "gốc; ảnh ViInfographicVQA thuộc single_test/multi_test; trang Computer Science chưa dùng"}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


def cmd_pack() -> None:
    files = {p for p in Path("src").rglob("*.py") if "__pycache__" not in p.parts}
    files |= {p for p in OUT.rglob("*") if p.is_file()}
    files |= {eval_sets.VISR_FILE, Path("results/C5_havc_vi/expert_heads_config.json"),
              Path("results/C4_havc_en/expert_heads_config.json")}
    files |= {Path(json.loads(l)["image"]) for l in (OUT / "eval_visr_dev.jsonl").read_text(encoding="utf-8").splitlines()
              if l.strip()}
    out = Path("data/processed/kaggle/da2-lora.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(files):
            z.write(f, f.as_posix())
    print(f"{out}: {len(files)} file, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "pack"])
    {"build": cmd_build, "pack": cmd_pack}[ap.parse_args().cmd]()

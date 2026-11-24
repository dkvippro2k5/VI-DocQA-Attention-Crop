"""Codex viết câu hỏi trên trang sách dày chữ (ảnh của 5CD-AI) cho C6/C7; người duyệt một mẫu (quyết định 23/11/2026).

Chỉ lấy ẢNH của Viet-ComputerScience-VQA (`cs`) và Viet-Doc-VQA-II (`vietdoc2`, chờ 5CD-AI duyệt quyền tải). Nhãn Gemini
bỏ hẳn và không đưa cho Codex. Lý do: đáp án Gemini của `cs` có trung vị khoảng 62 từ, chỉ 0,1% ≤ 5 từ, lệch dạng
đáp án ngắn của prompt p2 (đếm 23/11/2026).

Quy trình:
  1. prepare: đọc ảnh, gộp trang gần trùng, loại trang giống VisR-Bench-VI (dev/test) hoặc SEA-Vision (giữ pilot_holdout
     ngoài dữ liệu train), rồi lấy ngẫu nhiên N trang theo seed.
  2. Codex (prompts/codex_page_qa.md) xem từng trang, viết tối đa 2 câu hỏi có đáp án ngắn chép từ ảnh, hoặc bỏ trang.
  3. check: kiểm định dạng, độ dài, chép chữ. Chạy được trong khi Codex làm.
  4. review: người duyệt chấm TẤT CẢ câu Codex viết trong mẫu. Đáp án bị che cho tới khi người duyệt bấm hiện.
  5. summarize: tính cổng.

NGƯỠNG VÀ QUY TẮC ĐẶT TRƯỚC (ghi và người dùng xác nhận 23/11/2026, trước khi Codex chạy; không chỉnh theo kết
quả):
  - Đơn vị: một câu hỏi. Mọi câu Codex viết (status ok) đều tính, trừ câu người duyệt đánh dấu nhạy cảm.
  - Một câu ĐẠT khi đủ ba điều: (a) trả lời được chỉ từ trang này; (b) đáp án duy nhất trên trang; (c) đáp án đúng và
    khớp từng chữ, từng dấu với ảnh. Câu người duyệt phải sửa mới đúng thì tính KHÔNG ĐẠT.
  - Câu đúng nhưng dở (quá dễ, chép sát dòng bằng chứng) vẫn tính đạt; tỉ lệ này báo cáo riêng.
  - CỔNG: tỉ lệ đạt ≥ 95%, trên ít nhất 100 câu và phải chấm hết câu của mẫu. Chưa đủ 100 câu thì
    `prepare --extend`, cùng thứ tự trang theo seed, tới khi đủ. Không lấy thêm vì lý do khác.
  - Qua cổng thì Codex chạy trên các trang còn lại với ĐÚNG prompt và model của mẫu. Đổi prompt hoặc model thì phải duyệt
    lại một mẫu mới. Không qua thì không dùng bộ này cho C6/C7.
  - Trang Codex bỏ (skip) không tính vào cổng, nhưng tỉ lệ bỏ theo lý do phải báo cáo.
  - Báo cáo thêm (không là cổng): khoảng tin cậy Wilson, kết quả theo sách, tỉ lệ đáp án có dấu, lỗi theo loại,
    ước lượng số câu của cả bộ.

Kiểm trùng với tập đánh giá (23/11/2026, `cs`): dấu vân tay ảnh bắt 99,7% trang VisR thu về 700 px nhưng chỉ 21% khi cắt
thêm 2% lề, nên kiểm thêm ở mức tài liệu. So cụm 6 âm tiết giữa 31 sách (chữ Gemini chép/mô tả) với toàn văn 25 tài liệu
VisR và 1.325 tài liệu SEA: chỉ chung cụm thông dụng (nhiều nhất 64 cụm; chữ của sách do Gemini viết nên phép so này là gián tiếp). Đọc
danh sách cả 25 tài liệu VisR: không có sách tin học; gần chủ đề nhất là hướng dẫn bo mạch Gigabyte và một bài C++ của
vimentor, cả hai không nằm trong tập đánh giá. `vietdoc2` phải kiểm lại từ đầu.

KẾT QUẢ CỔNG `cs` (24/11/2026): ĐẠT, 145/145 câu trên 77 trang (23/100 trang Codex bỏ), trong đó 1 câu "đúng nhưng dở"
(cs_98_1); 73/145 đáp án có dấu. Codex: model sol, mức suy luận ultra (theo người dùng; Codex tự ghi "GPT-6 (Codex)").
  - Người duyệt chấm trên trang duyệt v1, không ghi ảnh đã hiện. Khi bộ đếm ở 21/145 người duyệt có báo ảnh đứng yên; sau
    đó xác nhận ảnh có đổi theo trang và đã chấm hết. Trang v2 (vẽ canvas, ghi ảnh đã hiện) làm sau.
  - Kiểm chéo: Claude đọc lại cả 145 câu trên đúng ảnh (đã thấy đáp án Codex), đáp án đều khớp ảnh; nghi ngờ 1 câu
    (cs_98_1, quy tắc a). Nếu tính câu này không đạt thì 144/145 = 99,3%, vẫn qua cổng.
  - Khi báo cáo: "người duyệt một mẫu, kèm kiểm chéo", không phải người duyệt toàn bộ. cs_98_1 không dùng để train.

CHẠY PHẦN CÒN LẠI (`cs_full`, quy tắc ghi 24/11/2026 trước khi chạy; người dùng xác nhận trần 250 trang mỗi sách):
  - Lấy tiếp theo đúng thứ tự trang theo seed, bỏ 100 trang mẫu, tối đa MAX_PAGES_PER_BOOK trang mỗi sách (tính cả trang
    mẫu), đủ FULL_PAGES trang. Đúng prompt (so mã băm) và model của mẫu. Không có cổng riêng.
  - Danh sách train lấy câu theo đúng thứ tự trang này cho tới khoảng 6.000 câu (gồm cả câu của mẫu), không chọn theo nội
    dung. Câu lỗi định dạng và trang Codex đánh dấu nhạy cảm không lấy.
  - Nhãn của phần này do LLM viết, không có người duyệt từng câu.

Giới hạn cần ghi khi báo cáo: `cs` chỉ có 31 cuốn sách; ảnh rộng 700 px nên vào model gần như không bị thu nhỏ, còn trang
VisR rộng 1.550–3.300 px (mẫu 30 ảnh) và bị thu nhỏ mạnh. `cs` giống VisR về mật độ chữ, không giống về cỡ chữ thực tế.

Lệnh (chạy từ gốc repo; `prepare` cần pyarrow nên dùng python của .venv):
    python -X utf8 -m src.data_prep.codex_page_qa prepare --source cs [--n 100 | --extend 25]
    python -X utf8 -m src.data_prep.codex_page_qa check --source cs
    python -X utf8 -m src.data_prep.codex_page_qa review --source cs
    python -X utf8 -m src.data_prep.codex_page_qa summarize --source cs --decisions <file tải từ trang duyệt>
    python -X utf8 -m src.data_prep.codex_page_qa plan-full --source cs_full   # sau khi mẫu qua cổng
    python -X utf8 -m src.data_prep.codex_page_qa check --source cs_full
"""

import argparse
import hashlib
import io
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.data_prep.count_train_sources import has_dia
from src.data_prep.eval_sets import VISR_FILE, VISR_IMAGE_ROOT
from src.data_prep.seavision_c9 import LEX_OVERLAP_WARN, lexical_overlap, max_copied_words, nfc, squash
from src.data_prep.seavision_c9 import WORK as SEA_WORK

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "cs": {"hf": "5CD-AI/Viet-ComputerScience-VQA@0d411478bf22f08039951b98977e6f87b15a2419",
           "raw": ROOT / "data/raw/viet_cs_vqa", "work": ROOT / "data/processed/codex_page_qa_cs"},
    "vietdoc2": {"hf": "5CD-AI/Viet-Doc-VQA-II@f4979e402c3f3c528404ecb2d9ef470c96a04238",
                 "raw": ROOT / "data/raw/viet_doc_vqa_ii", "work": ROOT / "data/processed/codex_page_qa_vietdoc2"},
    "cs_full": {"hf": "5CD-AI/Viet-ComputerScience-VQA@0d411478bf22f08039951b98977e6f87b15a2419", "sample": "cs",
                "raw": ROOT / "data/raw/viet_cs_vqa", "work": ROOT / "data/processed/codex_page_qa_cs_full"},
}
PROMPT = Path(__file__).parent / "prompts" / "codex_page_qa.md"
SEED = 20261123
BATCH = 25
NEAR_DUP_BITS = 10   # dhash 256 bit; trang cách một trang đứng trước ≤ ngưỡng này thì coi là trùng
EVAL_BITS = 20       # nới hơn khi so với VisR / SEA: thà loại nhầm còn hơn để lọt
MAX_Q_PER_PAGE, MAX_ANSWER_WORDS, MAX_COPIED = 2, 12, 8
GATE_PERCENT, MIN_Q = 95, 100
MAX_PAGES_PER_BOOK, FULL_PAGES = 250, 4050
SKIP_REASONS = {"unreadable_image", "mostly_code_or_foreign", "sensitive", "no_good_question", "other"}
ETYPES = {"text", "table", "figure"}


def words(s: str) -> int:
    return len(re.findall(r"\w+", nfc(s)))


def jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").split("\n") if l.strip()]


def dhash(im, n: int = 16):
    """Dấu vân tay 256 bit theo chênh lệch sáng ngang, gần như không phụ thuộc độ phân giải."""
    import numpy as np
    from PIL import Image
    a = np.asarray(im.convert("L").resize((n + 1, n), Image.LANCZOS), dtype=np.int16)
    return np.packbits((a[:, :-1] > a[:, 1:]).ravel())


def distances(h, pool):
    import numpy as np
    return np.unpackbits(pool ^ h, axis=1).sum(1)


def hash_files(paths: list):
    import numpy as np
    from PIL import Image
    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(dhash(im))
    return np.array(out, dtype=np.uint8)


def iter_images(raw: Path):
    import pyarrow.parquet as pq
    files = sorted((raw / "data").glob("*.parquet"))
    if not files:
        sys.exit(f"Chưa có parquet trong {raw / 'data'}")
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["id", "image"]):
            for r in b.to_pylist():
                yield r["id"], nfc(r["image"].get("path") or ""), r["image"]["bytes"]


def usable_pages(src: dict) -> tuple:
    """Trang dùng được (đã bỏ trang gần trùng và trang giống tập đánh giá) và số liệu lọc; lưu đệm ở page_filter.json."""
    import numpy as np
    from PIL import Image
    cache = src["work"] / "page_filter.json"
    if cache.exists():
        c = json.loads(cache.read_text(encoding="utf-8"))
        return c["pages"], c["stats"]
    rows = []
    for pid, path, data in iter_images(src["raw"]):
        with Image.open(io.BytesIO(data)) as im:
            rows.append((pid, path, dhash(im)))
    rows.sort(key=lambda r: r[0])
    visr = sorted({(VISR_IMAGE_ROOT / r["image"]).as_posix() for r in jsonl(ROOT / VISR_FILE)})
    sea = sorted((SEA_WORK / "images").glob("*.*"))
    hv, hs = hash_files([ROOT / p for p in visr]), hash_files(sea)
    hashes = np.array([r[2] for r in rows], dtype=np.uint8)
    kept, kept_idx, dup, ev = [], [], [], []
    for i, (pid, path, h) in enumerate(rows):
        dv, ds = distances(h, hv), distances(h, hs)
        if min(dv.min(), ds.min()) <= EVAL_BITS:
            ev.append({"id": pid, "path": path, "visr_dist": int(dv.min()), "visr": visr[int(dv.argmin())],
                       "sea_dist": int(ds.min()), "sea": sea[int(ds.argmin())].name})
            continue
        if kept_idx and int(distances(h, hashes[kept_idx]).min()) <= NEAR_DUP_BITS:
            dup.append(pid)
            continue
        kept_idx.append(i)
        m = re.match(r"(.+)\.pdfpage(\d+)\.\w+$", path)
        kept.append({"id": pid, "document_id": m.group(1) if m else None, "page": int(m.group(2)) if m else None,
                     "path": path})
    stats = {"pages_total": len(rows), "near_duplicate_dropped": len(dup), "eval_like_dropped": len(ev),
             "pages_usable": len(kept), "documents_usable": len({p["document_id"] for p in kept}),
             "near_dup_bits": NEAR_DUP_BITS, "eval_bits": EVAL_BITS, "visr_pages": len(visr), "sea_pages": len(sea)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"stats": stats, "eval_like": ev, "near_duplicates": dup, "pages": kept},
                                ensure_ascii=False), encoding="utf-8")
    return kept, stats


def cmd_prepare(a) -> None:
    src = SOURCES[a.source]
    if "sample" in src:
        sys.exit("Nguồn này dùng plan-full, không dùng prepare.")
    work, pages_path = src["work"], src["work"] / "pages.jsonl"
    old = jsonl(pages_path) if pages_path.exists() else []
    if old and not a.extend:
        sys.exit(f"{pages_path} đã có {len(old)} trang; lấy thêm thì dùng --extend K.")
    if a.extend and not old:
        sys.exit("--extend chỉ dùng sau khi đã prepare.")
    if (a.extend or a.n) % BATCH:
        sys.exit(f"Số trang phải chia hết cho {BATCH} để không phải ghi lại lô cũ.")
    pages, stats = usable_pages(src)
    order = sorted(p["id"] for p in pages)
    random.Random(SEED).shuffle(order)  # thứ tự cố định theo seed; --extend lấy tiếp theo đúng thứ tự này
    pick = order[len(old):len(old) + (a.extend or a.n)]
    new = export_pages(work, src["raw"], pick, {p["id"]: p for p in pages}, a.source)
    allp = old + new
    pages_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in allp), encoding="utf-8")
    for bi in range(len(old), len(allp), BATCH):
        (work / "batches" / f"batch_{bi // BATCH:03d}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in allp[bi:bi + BATCH]), encoding="utf-8")
    if not old:  # prompt đóng băng từ lúc lấy mẫu đầu tiên
        shutil.copy2(PROMPT, work / "PROMPT_codex_page_qa.md")
    s = {"source": src["hf"], "seed": SEED, **stats, "sampled_pages": len(allp), "batches": len(allp) // BATCH,
         "sampled_documents": Counter(x["document_id"] for x in allp).most_common(),
         "gate": {"pass_percent": GATE_PERCENT, "min_questions": MIN_Q}}
    (work / "prepare_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=1))


def export_pages(work: Path, raw: Path, pick: list, meta: dict, prefix: str) -> list:
    """Chép ảnh gốc của các trang trong `pick` vào WORK/images, trả về dòng mô tả trang theo đúng thứ tự `pick`."""
    from PIL import Image
    need, size, image = set(pick), {}, {}
    for d in ("images", "batches", "proposals", "scratch"):
        (work / d).mkdir(parents=True, exist_ok=True)
    for pid, _, data in iter_images(raw):
        if pid in need:
            with Image.open(io.BytesIO(data)) as im:
                size[pid], ext = im.size, {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[im.format]
            image[pid] = f"images/{prefix}_{pid}.{ext}"
            (work / image[pid]).write_bytes(data)  # giữ nguyên byte gốc, không nén lại
    return [{"page_key": f"{prefix}_{i}", "image": image[i], "image_size": list(size[i]),
             "document_id": meta[i]["document_id"], "page": meta[i]["page"]} for i in pick]


def cmd_plan_full(a) -> None:
    src = SOURCES[a.source]
    if "sample" not in src:
        sys.exit("plan-full chỉ dùng cho nguồn chạy phần còn lại, ví dụ cs_full.")
    base, work = SOURCES[src["sample"]]["work"], src["work"]
    if (work / "pages.jsonl").exists():
        sys.exit(f"{work / 'pages.jsonl'} đã có, không lập lại kế hoạch.")
    if not json.loads((base / "audit_result.json").read_text(encoding="utf-8"))["gate"]["pass"]:
        sys.exit("Mẫu chưa qua cổng.")
    frozen = (base / "PROMPT_codex_page_qa.md").read_bytes()
    run = json.loads((base / "codex_run.json").read_text(encoding="utf-8"))
    if hashlib.sha256(frozen).hexdigest() != run["prompt_sha256"]:
        sys.exit("Prompt của mẫu khác mã băm lúc chạy mẫu.")
    c = json.loads((base / "page_filter.json").read_text(encoding="utf-8"))
    meta = {p["id"]: p for p in c["pages"]}
    order = sorted(meta)
    random.Random(SEED).shuffle(order)  # cùng thứ tự với prepare: 100 trang đầu là mẫu
    sample = [int(p["page_key"].rsplit("_", 1)[1]) for p in jsonl(base / "pages.jsonl")]
    if order[:len(sample)] != sample:
        sys.exit("100 trang đầu của thứ tự seed không khớp trang mẫu.")
    used, pick = Counter(meta[i]["document_id"] for i in sample), []
    for i in order[len(sample):]:
        if len(pick) < FULL_PAGES and used[meta[i]["document_id"]] < MAX_PAGES_PER_BOOK:
            used[meta[i]["document_id"]] += 1
            pick.append(i)
    if len(pick) < FULL_PAGES:
        sys.exit(f"Chỉ có {len(pick)} trang, thiếu so với {FULL_PAGES}.")
    rows = export_pages(work, src["raw"], pick, meta, src["sample"])
    (work / "pages.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    for bi in range(0, len(rows), BATCH):
        (work / "batches" / f"batch_{bi // BATCH:03d}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows[bi:bi + BATCH]), encoding="utf-8")
    (work / "PROMPT_codex_page_qa.md").write_bytes(frozen)
    s = {"source": src["hf"], "seed": SEED, "sample_pages": len(sample), "pages": len(rows), "batches": -(-len(rows) // BATCH),
         "max_pages_per_book_including_sample": MAX_PAGES_PER_BOOK, "prompt_sha256": run["prompt_sha256"],
         "codex_required": run["reported_by_user"], "pages_per_book_including_sample": used.most_common()}
    (work / "plan_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=1))


def question_errors(q: dict, t: dict, seen: set) -> list:
    """Lỗi định dạng của một câu; t là question/answer/evidence_quote đã chuẩn hóa NFC."""
    if not all(t.values()):
        return ["thiếu question, answer hoặc evidence_quote"]
    out, ans = [], squash(t["answer"])
    if words(t["answer"]) > MAX_ANSWER_WORDS:
        out.append(f"đáp án {words(t['answer'])} từ > {MAX_ANSWER_WORDS}")
    # So cả chuỗi gốc: đáp án toàn ký hiệu ("++", "<>") thì squash ra rỗng
    if (ans and ans not in squash(t["evidence_quote"])) or (not ans and t["answer"] not in t["evidence_quote"]):
        out.append("evidence_quote không chứa đáp án")
    if ans and words(t["answer"]) > 1 and ans in squash(t["question"]):
        out.append("câu hỏi chứa sẵn đáp án")
    if q.get("evidence_type") not in ETYPES:
        out.append(f"evidence_type phải thuộc {sorted(ETYPES)}")
    if q.get("confidence") not in {"high", "medium", "low"}:
        out.append("confidence phải là high/medium/low")
    cp = max_copied_words(t["question"], t["evidence_quote"])
    if cp >= MAX_COPIED:
        out.append(f"chép {cp} từ liên tiếp của dòng bằng chứng (≥ {MAX_COPIED})")
    if t["answer"] in seen:
        out.append("hai câu cùng đáp án")
    return out


def load_proposals(work: Path) -> tuple:
    """(trang theo page_key, dòng Codex theo page_key, câu hỏi hợp lệ, lỗi). Câu có lỗi không vào danh sách câu hợp lệ."""
    pages = {p["page_key"]: p for p in jsonl(work / "pages.jsonl")}
    batch_of = {k: f"batch_{i // BATCH:03d}" for i, k in enumerate(pages)}
    rows, qs, errors = {}, [], []
    for f in sorted((work / "proposals").glob("batch_*.jsonl")):
        for ln, line in enumerate(f.read_text(encoding="utf-8").split("\n"), 1):
            if not line.strip():
                continue
            w = f"{f.name}:{ln}"
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"{w}: JSON lỗi ({e})")
                continue
            k = r.get("page_key") if isinstance(r, dict) else None
            if k not in pages or k in rows:
                errors.append(f"{w}: page_key {k!r} " + ("ghi hai lần" if k in rows else "không có trong mẫu"))
                continue
            if batch_of[k] != f.stem:
                errors.append(f"{w}: {k} thuộc {batch_of[k]}, ghi nhầm vào {f.stem}")
            rows[k] = r
            sens = r.get("sensitive")
            if not isinstance(sens, dict) or not isinstance(sens.get("flag"), bool):
                errors.append(f"{w}: thiếu sensitive {{flag, category, note}}")
                sens = {"flag": False}
            if r.get("status") == "skip":
                if r.get("skip_reason") not in SKIP_REASONS:
                    errors.append(f"{w}: skip_reason phải thuộc {sorted(SKIP_REASONS)}")
                continue
            items = r.get("questions")
            if r.get("status") != "ok" or not isinstance(items, list) or not 1 <= len(items) <= MAX_Q_PER_PAGE:
                errors.append(f"{w}: status phải là ok (kèm 1–{MAX_Q_PER_PAGE} câu trong questions) hoặc skip")
                continue
            seen = set()
            for j, q in enumerate(items):
                t = {x: nfc(q.get(x) or "").strip() for x in ("question", "answer", "evidence_quote")}
                bad = question_errors(q, t, seen)
                seen.add(t["answer"])
                errors += [f"{w} câu {j}: {m}" for m in bad]
                if not bad:
                    qs.append({"key": f"{k}_{j}", "page_key": k, **t, "evidence_type": q["evidence_type"],
                               "confidence": q["confidence"], "note": nfc(q.get("note") or ""),
                               "copied": max_copied_words(t["question"], t["evidence_quote"]),
                               "overlap": lexical_overlap(t["question"], t["evidence_quote"]),
                               "has_diacritic": has_dia(t["answer"]), "sens": sens})
    return pages, rows, qs, errors


def coverage(pages, rows, qs) -> dict:
    sk = [r for r in rows.values() if r.get("status") == "skip"]
    return {"pages": len(pages), "codex_done": len(rows), "missing_pages": len(pages) - len(rows),
            "pages_skipped": len(sk), "skip_reasons": dict(Counter(r.get("skip_reason") for r in sk)),
            "questions": len(qs), "questions_has_diacritic": sum(q["has_diacritic"] for q in qs),
            "evidence_type": dict(Counter(q["evidence_type"] for q in qs)),
            "lexical_overlap_ge_warn": sum(q["overlap"] >= LEX_OVERLAP_WARN for q in qs),
            "codex_sensitive_flag_pages": sum(bool((r.get("sensitive") or {}).get("flag")) for r in rows.values())}


def cmd_check(a) -> None:
    pages, rows, qs, errors = load_proposals(SOURCES[a.source]["work"])
    for e in errors[:50]:
        print("LỖI", e)
    print(json.dumps({**coverage(pages, rows, qs), "format_errors": len(errors),
                      "rewrite_overlap": [q["key"] for q in qs if q["overlap"] >= LEX_OVERLAP_WARN]},
                     ensure_ascii=False, indent=1))


def cmd_review(a) -> None:
    work = SOURCES[a.source]["work"]
    pages, rows, qs, errors = load_proposals(work)
    if errors:
        sys.exit(f"{len(errors)} lỗi định dạng; Codex phải sửa hết trước khi duyệt (chạy check).")
    if len(rows) < len(pages):
        print(f"CẢNH BÁO: Codex mới làm {len(rows)}/{len(pages)} trang.")
    data = [{**q, "image": pages[q["page_key"]]["image"], "doc": pages[q["page_key"]]["document_id"]} for q in qs]
    html = REVIEW_HTML.replace("__SRC__", a.source).replace(
        "__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    (work / "review.html").write_text(html, encoding="utf-8")
    print(f"ghi {work / 'review.html'}: {len(data)} câu trên {len({q['page_key'] for q in qs})} trang")


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    c, r = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - r, 4), round(c + r, 4)]


def cmd_summarize(a) -> None:
    src = SOURCES[a.source]
    if "sample" in src:
        sys.exit("Phần chạy còn lại không có cổng riêng.")
    pages, rows, qs, errors = load_proposals(src["work"])
    if errors:
        sys.exit(f"{len(errors)} lỗi định dạng trong đề xuất Codex; sửa trước khi tính cổng.")
    raw = json.loads(Path(a.decisions).read_text(encoding="utf-8"))
    if raw.get("source") != a.source:
        sys.exit(f"File quyết định là của {raw.get('source')!r}, không phải {a.source!r}.")
    dec = raw["decisions"]
    # Câu Codex viết lại sau khi người duyệt đã chấm thì quyết định cũ không còn giá trị
    stale = [q["key"] for q in qs if dec.get(q["key"]) and dec[q["key"]].get("text") != q["question"] + "\n" + q["answer"]]
    if stale:
        sys.exit(f"{len(stale)} câu đã đổi sau khi chấm, phải chấm lại: {stale[:5]}")
    v = {q["key"]: dec.get(q["key"], {}) for q in qs}
    # Chỉ tính quyết định chấm khi đúng ảnh của câu đang hiện (lỗi ảnh đứng yên của trang duyệt, sửa 24/11/2026)
    unseen = [k for k, c in v.items() if (c.get("v") or c.get("sens")) and c.get("seen") != pages[k.rsplit("_", 1)[0]]["image"]]
    if unseen and not a.attest:
        sys.exit(f"{len(unseen)} câu chấm khi chưa chắc đúng ảnh, phải chấm lại: {unseen[:5]}")
    valid = [q for q in qs if not v[q["key"]].get("sens")]
    judged = [q for q in valid if v[q["key"]].get("v") in ("pass", "weak", "fail")]
    ok = [q for q in judged if v[q["key"]]["v"] in ("pass", "weak")]
    failed = [q for q in judged if v[q["key"]]["v"] == "fail"]
    complete = len(judged) == len(valid) and len(rows) == len(pages)
    by_doc = defaultdict(lambda: [0, 0])
    for q in judged:
        d = by_doc[pages[q["page_key"]]["document_id"]]
        d[0] += v[q["key"]]["v"] != "fail"
        d[1] += 1
    usable = json.loads((src["work"] / "prepare_summary.json").read_text(encoding="utf-8"))["pages_usable"]
    res = {"source": src["hf"], "seed": SEED, "coverage": coverage(pages, rows, qs),
           "image_shown_check": {"not_logged_by_page": len(unseen), "reviewer_attestation": a.attest if unseen else None},
           "sensitive_by_reviewer": len(qs) - len(valid), "judged": len(judged), "unjudged": len(valid) - len(judged),
           "ok": len(ok), "rate": round(len(ok) / len(judged), 4) if judged else None,
           "wilson95_ignoring_page_clusters": wilson(len(ok), len(judged)),
           "weak_but_correct": sum(v[q["key"]]["v"] == "weak" for q in judged),
           "fail_reasons": dict(Counter(v[q["key"]].get("why") for q in failed)),
           "pages_with_a_fail": len({q["page_key"] for q in failed}),
           "ok_with_diacritic": sum(q["has_diacritic"] for q in ok),
           "by_document": {k: {"ok": x[0], "n": x[1]} for k, x in sorted(by_doc.items(), key=lambda y: -y[1][1])},
           "estimated_questions_full": round(len(valid) / len(pages) * usable),
           "gate": {"threshold_percent": GATE_PERCENT, "min_questions": MIN_Q, "complete": complete,
                    "need_extend": complete and len(judged) < MIN_Q,
                    "pass": complete and len(judged) >= MIN_Q and len(ok) * 100 >= GATE_PERCENT * len(judged)}}
    (src["work"] / "audit_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


REVIEW_HTML = r"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Duyệt câu hỏi Codex</title><style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#ddd;--acc:#2c5fb3}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
main{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(320px,1fr);gap:16px;padding:16px}
.box{background:var(--card);border:1px solid var(--line);overflow:auto;max-height:calc(100vh - 90px)}
.box canvas{display:block;width:100%}#cap{padding:4px 10px}#cap.bad{color:#c62828;font-weight:700}.panel{padding:12px 16px}
h3{margin:14px 0 4px;font-size:13px;color:var(--mute)}.q{font-weight:600;font-size:17px}.a{font-size:20px;font-weight:700;color:var(--acc)}
button{border:1px solid var(--line);background:#fff;padding:6px 10px;border-radius:4px;cursor:pointer;font:inherit}
button.on{background:var(--acc);color:#fff}.opts{display:flex;gap:6px;flex-wrap:wrap}.mute{color:var(--mute)}
input[type=text],textarea{width:100%;box-sizing:border-box;border:1px solid var(--line);padding:6px;font:inherit}[hidden]{display:none!important}
</style></head><body><header><b>Duyệt câu hỏi Codex · __SRC__</b><button id="prev">← Trước</button><span id="pos"></span><button id="next">Sau →</button>
<label><input type="checkbox" id="todo"> chỉ câu chưa chấm</label><label>Phóng ảnh <input type="range" id="zoom" min="100" max="300" value="100"></label>
<span id="stat" class="mute"></span><button id="exp">Tải file quyết định</button></header>
<main><div class="box" id="ibox"><div id="cap" class="mute"></div><canvas id="im"></canvas></div><div class="box panel"><div class="mute" id="meta"></div>
<h3>Câu hỏi</h3><div class="q" id="q"></div><p><button id="show">Hiện đáp án (phím cách)</button></p>
<div id="ans"><h3>Đáp án Codex</h3><div class="a" id="a"></div><h3>Dòng bằng chứng Codex chép</h3><div id="ev"></div><p class="mute" id="info"></p>
<h3>Chấm</h3><div class="opts" id="v"><button data-v="pass">1 Đạt</button><button data-v="weak">2 Đúng nhưng dở (quá dễ / chép sát)</button><button data-v="fail">3 Không đạt</button></div>
<div id="whyBox"><h3>Lý do không đạt</h3><div class="opts" id="why"><button data-v="wrong">Đáp án sai</button><button data-v="transcription">Chép sai chữ / dấu</button><button data-v="ambiguous">Mơ hồ, nhiều đáp án</button><button data-v="not_on_page">Không trả lời được từ trang</button><button data-v="other">Khác</button></div></div></div>
<p><label><input type="checkbox" id="sens"> Nhạy cảm (chính trị, tôn giáo): loại, không tính vào cổng</label></p>
<h3>Sửa câu hỏi / đáp án (nếu có; câu phải sửa mới đúng thì chấm Không đạt)</h3><input type="text" id="fq" placeholder="câu hỏi sửa"><input type="text" id="fa" placeholder="đáp án sửa">
<h3>Ghi chú</h3><textarea id="note" rows="2"></textarea></div></main><script>
const D=__DATA__,KEY='codex_page_qa___SRC___v2',OLD='codex_page_qa___SRC___v1';let dec={};try{dec=JSON.parse(localStorage.getItem(KEY)||localStorage.getItem(OLD)||'{}')}catch(e){}
let i=0,open=false;const $=x=>document.getElementById(x),txt=d=>d.question+'\n'+d.answer;
const cur=()=>dec[D[i].key]||(dec[D[i].key]={});
// Câu Codex viết lại sau khi đã chấm: bỏ quyết định cũ
D.forEach(d=>{const c=dec[d.key];if(c&&c.text!==txt(d))delete dec[d.key]});
// Quyết định không ghi ảnh đã hiện (bản v1, ảnh có thể đứng yên): không tính, giữ lại để tham khảo khi chấm lại
D.forEach(d=>{const c=dec[d.key];if(c&&(c.v||c.sens)&&c.seen!==d.image){c.old={v:c.v,why:c.why,sens:c.sens};delete c.v;delete c.why;delete c.sens;delete c.seen}});
let shown='';const VN={pass:'Đạt',weak:'Đúng nhưng dở',fail:'Không đạt'};
// Vẽ lên canvas: tiện ích trình duyệt sửa thẻ img không làm ảnh đứng yên được
function draw(d){if(shown===d.image)return;shown='';const c=$('im'),cap=$('cap');c.width=c.height=1;cap.className='mute';cap.textContent='Đang tải '+d.image;$('ibox').scrollTop=0;
const m=new Image();m.onload=()=>{if(D[i].image!==d.image)return;c.width=m.naturalWidth;c.height=m.naturalHeight;c.getContext('2d').drawImage(m,0,0);shown=d.image;cap.textContent='Ảnh: '+d.image};
m.onerror=()=>{if(D[i].image===d.image){cap.className='bad';cap.textContent='KHÔNG TẢI ĐƯỢC ẢNH '+d.image+' — không chấm câu này'}};m.src=d.image}
const ready=()=>shown===D[i].image;
const done=d=>{const c=dec[d.key];return !!c&&c.seen===d.image&&(!!c.sens||c.v==='pass'||c.v==='weak'||(c.v==='fail'&&!!c.why))};
function save(){cur().text=txt(D[i]);try{localStorage.setItem(KEY,JSON.stringify(dec))}catch(e){}stat()}
function stat(){$('stat').textContent='đã chấm '+D.filter(done).length+'/'+D.length}
function show(){const d=D[i],c=dec[d.key]||{};draw(d);$('pos').textContent=(i+1)+'/'+D.length;
$('meta').textContent=d.key+' · '+(d.doc||'');$('q').textContent=d.question;$('a').textContent=d.answer;$('ev').textContent=d.evidence_quote;
$('info').textContent='loại: '+d.evidence_type+' · độ tin Codex: '+d.confidence+' · trùng chữ '+Math.round(d.overlap*100)+'% · chép liền '+d.copied+' từ'+(d.sens.flag?' · Codex báo nhạy cảm: '+(d.sens.note||d.sens.category):'')+(d.note?' · '+d.note:'')+(c.old?' · lần chấm trước (ảnh có thể sai): '+(c.old.sens?'nhạy cảm ':'')+(VN[c.old.v]||''):'');
const o=open||!!c.v;$('ans').hidden=!o;$('show').hidden=o;$('whyBox').hidden=c.v!=='fail';
for(const id of ['v','why'])$(id).querySelectorAll('button').forEach(b=>b.classList.toggle('on',c[id]===b.dataset.v));
$('sens').checked=!!c.sens;$('fq').value=c.fq||'';$('fa').value=c.fa||'';$('note').value=c.note||'';stat()}
function setv(x){if(!ready())return;const c=cur();c.v=x;c.seen=shown;if(x!=='fail')delete c.why;save();show()}
$('v').onclick=e=>{const b=e.target.closest('button');if(b)setv(b.dataset.v)};
$('why').onclick=e=>{const b=e.target.closest('button');if(b){cur().why=b.dataset.v;save();show()}};
$('sens').onchange=e=>{if(!ready()){e.target.checked=!e.target.checked;return}const c=cur();c.sens=e.target.checked;c.seen=shown;save()};for(const f of ['fq','fa','note'])$(f).oninput=e=>{cur()[f]=e.target.value;save()};
$('show').onclick=()=>{open=true;show()};$('zoom').oninput=e=>{$('im').style.width=e.target.value+'%'};
function step(k){open=false;let j=i,n=0;do{j=(j+k+D.length)%D.length;n++}while($('todo').checked&&done(D[j])&&n<D.length);i=j;show()}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
document.addEventListener('keydown',e=>{if(e.target.tagName==='TEXTAREA'||e.target.type==='text')return;
if(e.key==='ArrowRight'&&e.target.type!=='range')step(1);else if(e.key==='ArrowLeft'&&e.target.type!=='range')step(-1);
else if(e.key===' '&&e.target.type!=='checkbox'){e.preventDefault();open=true;show()}
else if(['1','2','3'].includes(e.key)&&!$('ans').hidden)setv(['pass','weak','fail'][e.key-1])});
$('exp').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({source:'__SRC__',decisions:dec},null,1)],{type:'application/json'}));a.download='codex_page_qa___SRC___decisions.json';a.click()};
if(D.length){i=Math.max(0,D.findIndex(d=>!done(d)));show()}</script></body></html>"""


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"prepare": cmd_prepare, "check": cmd_check, "review": cmd_review, "summarize": cmd_summarize,
            "plan-full": cmd_plan_full}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--source", choices=sorted(SOURCES), required=True)
        if name == "prepare":
            p.add_argument("--n", type=int, default=100)
            p.add_argument("--extend", type=int, default=0)
        if name == "summarize":
            p.add_argument("--decisions", required=True)
            p.add_argument("--attest", help="lời người duyệt xác nhận đã thấy đúng ảnh, cho câu trang duyệt không ghi ảnh đã hiện")
    a = ap.parse_args()
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()

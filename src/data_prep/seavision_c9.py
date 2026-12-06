"""Chuẩn bị và kiểm dữ liệu câu hỏi cho pilot C9 từ phần parsing tiếng Việt của SEA-Vision (cách B, chốt 20/11/2026).

Cách B: Codex xem ảnh trang và danh sách dòng chữ, đề xuất một câu hỏi + đáp án + dòng bằng chứng cho mỗi trang;
người duyệt 100% (giữ / sửa / bỏ). Dùng cho C9 (docs/De_xuat_giam_sat_attention_Do_an_2.md). Từ 24/11/2026, phần
`pilot_train` tạm chốt đưa vào dữ liệu train chung của C6/C7 (scope mục 7.2, chờ GVHD); `pilot_holdout` thì không. Không
đụng tới VisR-Bench dev/test.

Nguồn: huggingface.co/datasets/xingranzhao/SEA-Vision (commit 49cd8bd), đã kiểm ở notebooks/seavision_check.ipynb.
Nhãn chữ của SEA-Vision lấy từ lớp chữ PDF (không do người gõ), nên:
  - lọc trang theo 4 điều kiện (mục 3.1 của đề xuất C9): mảnh âm tiết không nguyên âm ≤ 5%, không ký tự bảng mã cũ,
    ≤ 30% dòng trống, ≥ 15 dòng;
  - chữ nhãn chỉ để tham khảo; đáp án phải chép theo chữ nhìn thấy trên ảnh.

Lệnh (chạy từ gốc repo):
    python -X utf8 -m src.data_prep.seavision_c9 prepare --images <thư mục ảnh tải từ output Kaggle>
    python -X utf8 -m src.data_prep.seavision_c9 dedup          # gộp trang/tài liệu trùng -> WORK/duplicates.json
    python -X utf8 -m src.data_prep.seavision_c9 check          # kiểm các file đề xuất Codex đã ghi
    python -X utf8 -m src.data_prep.seavision_c9 review         # dựng WORK/review_c9.html để người duyệt
    python -X utf8 -m src.data_prep.seavision_c9 merge --decisions <seavision_c9_decisions.json>
Lệnh giao việc cho Codex: src/data_prep/prompts/seavision_c9_codex.md (prepare chép vào WORK/PROMPT_codex_seavision.md).
"""

import argparse
import json
import random
import re
import shutil
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "data/raw/seavision/vi_pages.jsonl"
WORK = ROOT / "data/processed/codex_seavision_c9"
SEED = 20261120
BATCH = 50

VOWELS = set("aăâeêioôơuưyáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
LEGACY = set("åïûöëƣäñæîßøç¿Ƣ\x07¥§«‹ﬁ")
# Chỉ là gợi ý cho bước lướt kiểm nội dung nhạy cảm (chính trị, tôn giáo); người duyệt quyết định
SENSITIVE_KW = ["đảng cộng sản", "chủ nghĩa mác", "mác - lênin", "mác-lênin", "tư tưởng hồ chí minh", "bộ chính trị",
                "trung ương đảng", "đảng viên", "đại hội đảng", "chính trị", "tôn giáo", "giáo hội", "thiên chúa",
                "công giáo", "tin lành", "phật giáo", "kinh thánh", "giáo xứ", "linh mục", "hòa thượng", "nhà thờ",
                "thánh lễ", "đức chúa", "phật pháp"]
STATUS = {"ok", "skip"}
SKIP_REASONS = {"unreadable_image", "text_mismatch", "sensitive", "no_good_question", "duplicate", "other"}
DUPS = WORK / "duplicates.json"
NEAR_DUP_JACCARD = 0.8  # Jaccard trên 5-gram ký tự của lớp chữ (bỏ khoảng trắng); đặt trước, không chỉnh theo kết quả
ETYPES = {"text", "table", "figure"}


def nfc(s) -> str:
    return unicodedata.normalize("NFC", s or "")


def safe(name: str) -> str:
    return name.replace("**", "__")


def doc_id(image_path: str) -> str:
    # pdf_1st**Google_VN_<hash>_<trang>.jpg -> Google_VN_<hash>
    stem = image_path.split("**")[-1].rsplit(".", 1)[0]
    return stem.rsplit("_", 1)[0]


def page_quality(p: dict) -> dict:
    n = empty = legacy = 0
    toks = []
    for b in p["blocks"]:
        for s in b["spans"]:
            if s["cat"] != "text_span":
                continue
            n += 1
            t = nfc(s.get("text"))
            empty += not t.strip()
            legacy += any(c in LEGACY for c in t)
            toks += [w for w in re.findall(r"[^\W\d_]+", t) if w.islower()]
    split = sum(1 for w in toks if not any(c in VOWELS for c in w)) / max(len(toks), 1)
    return {"lines": n, "empty": empty / max(n, 1), "legacy_lines": legacy, "split": split}


def keep_page(p: dict, q: dict) -> bool:
    return (p["page_attribute"].get("language") == "vi" and q["split"] <= 0.05 and q["legacy_lines"] == 0
            and q["empty"] <= 0.3 and q["lines"] >= 15)


def box(poly, sx: float, sy: float):
    if not (isinstance(poly, list) and len(poly) == 8):
        return None
    xs, ys = poly[0::2], poly[1::2]
    return [round(min(xs) * sx), round(min(ys) * sy), round(max(xs) * sx), round(max(ys) * sy)]


def page_items(p: dict, img_size) -> list:
    """Danh sách mục đánh số cho Codex: dòng chữ (text_span), bảng (cả khối, kèm HTML), hình. bbox theo pixel ảnh."""
    W, H = img_size
    sx, sy = W / (p.get("width") or W), H / (p.get("height") or H)
    blocks = sorted(p["blocks"], key=lambda b: (b.get("order") is None, b.get("order") or 0))
    items, i = [], 0
    for b in blocks:
        if b["cat"] == "table":
            items.append({"id": i, "kind": "table", "bbox": box(b.get("poly"), sx, sy),
                          "html": (b.get("html") or "")[:4000]})
            i += 1
            continue
        if b["cat"] == "figure":
            items.append({"id": i, "kind": "figure", "bbox": box(b.get("poly"), sx, sy)})
            i += 1
            continue
        for s in b["spans"]:
            if s["cat"] != "text_span" or not nfc(s.get("text")).strip():
                continue
            items.append({"id": i, "kind": "line", "block": b["cat"], "bbox": box(s.get("poly"), sx, sy),
                          "text": nfc(s.get("text"))})
            i += 1
    return items


def cmd_prepare(a) -> None:
    from PIL import Image
    images = Path(a.images)
    if not images.is_dir():
        sys.exit(f"Không thấy thư mục ảnh {images}. Tải seavision_vi/images từ output Kaggle (notebooks/seavision_check.ipynb).")
    pages = [json.loads(l) for l in PAGES.read_text(encoding="utf-8").split(chr(10)) if l.strip()]
    stats, kept = Counter(), []
    for p in pages:
        q = page_quality(p)
        stats["total"] += 1
        stats["lang_vi"] += p["page_attribute"].get("language") == "vi"
        if keep_page(p, q):
            kept.append(p)
    missing = [p["image_path"] for p in kept if not (images / safe(p["image_path"])).exists()]
    if missing:
        sys.exit(f"Thiếu {len(missing)} ảnh trong {images}, ví dụ {missing[:3]}")
    random.Random(SEED).shuffle(kept)  # xáo để mỗi lô trộn đủ loại tài liệu; dừng giữa chừng vẫn đại diện
    out_img = WORK / "images"
    (WORK / "pages").mkdir(parents=True, exist_ok=True)
    (WORK / "proposals").mkdir(parents=True, exist_ok=True)
    out_img.mkdir(parents=True, exist_ok=True)
    flagged = 0
    for bi in range(0, len(kept), BATCH):
        with open(WORK / "pages" / f"batch_{bi // BATCH:03d}.jsonl", "w", encoding="utf-8") as f:
            for p in kept[bi:bi + BATCH]:
                name = safe(p["image_path"])
                src = images / name
                with Image.open(src) as im:
                    size = im.size
                dst = out_img / name
                if not dst.exists():
                    shutil.copy2(src, dst)
                text = " ".join(it.get("text", "") for it in page_items(p, size)).lower()
                kw = sorted({k for k in SENSITIVE_KW if k in text})
                flagged += bool(kw)
                f.write(json.dumps({
                    "page_key": name.rsplit(".", 1)[0], "image": f"images/{name}", "image_size": list(size),
                    "document_id": doc_id(p["image_path"]), "data_source": p["page_attribute"].get("data_source"),
                    "layout": p["page_attribute"].get("layout"), "sensitive_keywords": kw,
                    "items": page_items(p, size)}, ensure_ascii=False) + "\n")
    summary = {"source": "xingranzhao/SEA-Vision@49cd8bde39f783a5404d18ac97285b9139e219a1", "seed": SEED,
               "pages_total": stats["total"], "pages_vi": stats["lang_vi"], "pages_kept": len(kept),
               "batches": (len(kept) + BATCH - 1) // BATCH, "batch_size": BATCH, "pages_with_sensitive_keywords": flagged,
               "filter": "language=vi; split<=0.05; legacy_lines==0; empty<=0.3; lines>=15",
               "data_source": Counter(p["page_attribute"].get("data_source") for p in kept).most_common()}
    (WORK / "prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy2(Path(__file__).parent / "prompts" / "seavision_c9_codex.md", WORK / "PROMPT_codex_seavision.md")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def read_pages() -> list:
    """Các trang đã chuẩn bị, theo đúng thứ tự lô và thứ tự dòng (thứ tự Codex làm)."""
    out = []
    for f in sorted((WORK / "pages").glob("batch_*.jsonl")):
        for l in f.read_text(encoding="utf-8").split(chr(10)):
            if l.strip():
                r = json.loads(l)
                r["_batch"] = f.stem
                out.append(r)
    return out


def cmd_dedup(a) -> None:
    """Gộp trang trùng và tài liệu trùng (thêm 20/11/2026, sau khi Codex báo ảnh trùng byte ở hai lô đầu).

    SEA-Vision có cùng một trang xuất hiện dưới nhiều mã Google_VN_<hash> khác nhau (cùng PDF tải từ nhiều URL),
    nên document_id lấy từ tên file không định danh được tài liệu. Hai trang cùng cụm nếu ảnh trùng byte hoặc
    lớp chữ gần trùng (Jaccard 5-gram ≥ NEAR_DUP_JACCARD). Trang đại diện của cụm là trang đứng đầu theo thứ tự lô;
    các trang còn lại Codex ghi skip "duplicate". doc_group gộp mọi document_id có chung một cụm trang, dùng để chia
    pilot_train / pilot_holdout. Hạn chế: hai trang KHÁC nhau của cùng một PDF tải trùng không bị phát hiện.
    """
    import hashlib
    pages = read_pages()
    n = len(pages)
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    by_hash = {}
    for i, p in enumerate(pages):
        h = hashlib.sha1((WORK / p["image"]).read_bytes()).hexdigest()
        if h in by_hash:
            par[find(i)] = find(by_hash[h])
        else:
            by_hash[h] = i
    grams = []
    for p in pages:
        s = re.sub(r"\s+", "", " ".join(it.get("text", "") for it in p["items"] if it["kind"] == "line").lower())
        grams.append({s[j:j + 5] for j in range(max(len(s) - 4, 0))})
    near = 0
    for i in range(n):
        for j in range(i + 1, n):
            ga, gb = grams[i], grams[j]
            if len(ga) < 50 or len(gb) < 50 or min(len(ga), len(gb)) / max(len(ga), len(gb)) < NEAR_DUP_JACCARD:
                continue
            if len(ga & gb) / len(ga | gb) >= NEAR_DUP_JACCARD and find(i) != find(j):
                par[find(i)] = find(j)
                near += 1
    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)  # i tăng dần nên phần tử đầu là trang đứng trước theo thứ tự lô
    dpar = {}

    def dfind(x):
        dpar.setdefault(x, x)
        while dpar[x] != x:
            dpar[x] = dpar[dpar[x]]
            x = dpar[x]
        return x

    canonical, skip = {}, {}
    for members in clusters.values():
        head = pages[members[0]]["page_key"]
        for i in members:
            canonical[pages[i]["page_key"]] = head
            if i != members[0]:
                skip[pages[i]["page_key"]] = head
            dpar[dfind(pages[i]["document_id"])] = dfind(pages[members[0]]["document_id"])
    doc_group = {p["page_key"]: dfind(p["document_id"]) for p in pages}
    out = {"method": f"sha1 ảnh trùng byte hoặc Jaccard 5-gram lớp chữ >= {NEAR_DUP_JACCARD}; đại diện = trang đầu theo lô",
           "pages": n, "unique_pages": len(clusters), "duplicate_pages": len(skip), "near_dup_merges": near,
           "document_ids": len({p["document_id"] for p in pages}), "doc_groups": len(set(doc_group.values())),
           "skip_as_duplicate": skip, "canonical": canonical, "doc_group": doc_group}
    DUPS.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}, ensure_ascii=False, indent=1))
    print("ghi", DUPS)


def load_dups() -> dict:
    if not DUPS.exists():
        sys.exit("thiếu WORK/duplicates.json: chạy lệnh dedup trước")
    return json.loads(DUPS.read_text(encoding="utf-8"))


def squash(s: str) -> str:
    """Bỏ khoảng trắng, dấu câu, đổi ƣ→ư, chữ thường: so khớp bất chấp lỗi chèn khoảng trắng của lớp chữ PDF."""
    s = nfc(s).lower().replace("ƣ", "ư")
    return re.sub(r"[\W_]+", "", s)


def max_copied_words(question: str, evidence: str) -> int:
    """Số từ liên tiếp dài nhất của câu hỏi xuất hiện nguyên văn (bỏ khoảng trắng) trong chữ bằng chứng."""
    words = re.findall(r"\w+", nfc(question).lower())
    ev = squash(evidence)
    best = 0
    for i in range(len(words)):
        for j in range(i + best + 1, len(words) + 1):
            if squash("".join(words[i:j])) in ev:
                best = j - i
            else:
                break
    return best


LEX_OVERLAP_WARN = 0.3  # cảnh báo khi ≥ 30% cặp âm tiết liền nhau của câu hỏi có mặt trong dòng bằng chứng
QUESTION_WORDS = set("bao nhiêu gì nào là của theo trong được có những các và ở với cho đâu ai khi mấy tại sao như thế".split())


def lexical_overlap(question: str, evidence: str) -> float:
    """Tỉ lệ cặp âm tiết liền nhau của câu hỏi (bỏ từ để hỏi, hư từ) xuất hiện trong dòng bằng chứng (đã bỏ khoảng
    trắng). Đo việc câu hỏi dò được bằng cụm từ đặc trưng, thứ mà max_copied_words (chỉ đếm cụm chép liên tiếp) bỏ sót.
    Thêm 22/11/2026 sau khi người duyệt thấy câu hỏi gần như lặp lại dòng bằng chứng."""
    q = [t for t in re.findall(r"\w+", nfc(question).lower()) if t not in QUESTION_WORDS]
    bi = [a + b for a, b in zip(q, q[1:])]
    ev = squash(evidence)
    return round(sum(b in ev for b in bi) / len(bi), 3) if bi and ev else 0.0


def load_proposals():
    """Đọc trang đã chuẩn bị và đề xuất của Codex; trả về (pages, props, errors). props có thêm các trường _ tự tính."""
    pages = {}
    for f in sorted((WORK / "pages").glob("batch_*.jsonl")):
        for l in f.read_text(encoding="utf-8").split(chr(10)):
            if l.strip():
                r = json.loads(l)
                pages[r["page_key"]] = r
    props, errors, seen = [], [], set()
    dup_skip = load_dups()["skip_as_duplicate"] if DUPS.exists() else {}
    for f in sorted((WORK / "proposals").glob("batch_*.jsonl")):
        for k, l in enumerate(f.read_text(encoding="utf-8").split(chr(10)), 1):
            if not l.strip():
                continue
            where = f"{f.name}:{k}"
            try:
                r = json.loads(l)
            except json.JSONDecodeError as e:
                errors.append(f"{where} JSON lỗi: {e}")
                continue
            key = r.get("page_key")
            if key not in pages:
                errors.append(f"{where} page_key lạ: {key}")
                continue
            if key in seen:
                errors.append(f"{where} page_key lặp: {key}")
            seen.add(key)
            st = r.get("status")
            if st not in STATUS:
                errors.append(f"{where} status sai: {st}")
                continue
            if st == "skip":
                if r.get("skip_reason") not in SKIP_REASONS:
                    errors.append(f"{where} skip_reason sai: {r.get('skip_reason')}")
                elif r.get("skip_reason") == "duplicate" and key not in dup_skip:
                    errors.append(f"{where} trang đại diện (không nằm trong skip_as_duplicate) bị bỏ là duplicate")
                props.append(r)
                continue
            items = {it["id"]: it for it in pages[key]["items"]}
            ev_ids = r.get("evidence_item_ids") or []
            if not ev_ids or any(i not in items for i in ev_ids):
                errors.append(f"{where} evidence_item_ids rỗng hoặc không tồn tại: {ev_ids}")
                continue
            if any(i not in items for i in r.get("context_item_ids") or []):
                errors.append(f"{where} context_item_ids không tồn tại")
            if r.get("evidence_type") not in ETYPES:
                errors.append(f"{where} evidence_type sai: {r.get('evidence_type')}")
            for fld in ("question", "answer"):
                if not nfc(r.get(fld)).strip():
                    errors.append(f"{where} thiếu {fld}")
            mb = r.get("evidence_bbox")
            kinds = {items[i]["kind"] for i in ev_ids}
            if kinds & {"table", "figure"}:
                W, H = pages[key]["image_size"]
                if not (isinstance(mb, list) and len(mb) == 4 and 0 <= mb[0] < mb[2] <= W and 0 <= mb[1] < mb[3] <= H):
                    errors.append(f"{where} câu hỏi bảng/hình cần evidence_bbox [x0,y0,x1,y1] hợp lệ trong ảnh {W}x{H}: {mb}")
            ev_text = " ".join(items[i].get("text") or items[i].get("html") or "" for i in ev_ids)
            r["_answer_in_layer"] = squash(r.get("answer")) in squash(ev_text) if ev_text else None
            r["_copied_words"] = max_copied_words(r.get("question", ""), ev_text)
            r["_overlap"] = lexical_overlap(r.get("question", ""), ev_text) if kinds == {"line"} else 0.0
            r["_answer_words"] = len(re.findall(r"\w+", nfc(r.get("answer"))))
            r["_evidence_boxes"] = [mb] if kinds & {"table", "figure"} else [union([items[i]["bbox"] for i in ev_ids])]
            r["_context_boxes"] = [items[i]["bbox"] for i in r.get("context_item_ids") or [] if i in items]
            props.append(r)
    return pages, props, errors


def union(boxes):
    boxes = [b for b in boxes if b]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def cmd_check(a) -> None:
    pages, props, errors = load_proposals()
    ok = [r for r in props if r.get("status") == "ok"]
    report = {
        "pages_prepared": len(pages), "proposals": len(props), "ok": len(ok),
        "skip": Counter(r.get("skip_reason") for r in props if r.get("status") == "skip"),
        "errors": len(errors), "errors_first": errors[:30],
        "evidence_type": Counter(r.get("evidence_type") for r in ok),
        "answer_in_text_layer": Counter(str(r.get("_answer_in_layer")) for r in ok),
        "copied_words_ge8": sum(r["_copied_words"] >= 8 for r in ok),
        "copied_words_hist": Counter(min(r["_copied_words"], 10) for r in ok),
        "answer_words_gt12": sum(r["_answer_words"] > 12 for r in ok),
        f"lexical_overlap_ge{LEX_OVERLAP_WARN}": sum(r["_overlap"] >= LEX_OVERLAP_WARN for r in ok),
        "lexical_overlap_pages": [r["page_key"] for r in ok if r["_overlap"] >= LEX_OVERLAP_WARN][-30:],
        "sensitive_flagged_by_codex": sum(bool((r.get("sensitive") or {}).get("flag")) for r in props),
    }
    if DUPS.exists():
        dup_skip = load_dups()["skip_as_duplicate"]
        # Trang thừa đã có câu ok (làm trước khi có duplicates.json) không phải lỗi; review và merge tự bỏ qua
        report["duplicate_pages_with_ok_proposal"] = sum(r["page_key"] in dup_skip for r in ok)
        report["pages_to_review_ok"] = sum(r["page_key"] not in dup_skip for r in ok)
    out = WORK / "check_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=dict), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1, default=dict))


REVIEW_HTML = r"""<!doctype html><html lang="vi"><meta charset="utf-8"><title>Duyệt câu hỏi SEA-Vision C9</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#222;--mute:#666;--line:#ddd;--ev:#e0442e;--ctx:#2f6fd6;--hi:#fff3c4}
body{font-family:system-ui,sans-serif;margin:0;background:var(--bg);color:var(--ink)}
#bar{position:sticky;top:0;z-index:9;background:#222;color:#fff;padding:8px 16px;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
#bar select,#bar button,#bar label{font-size:14px}
main{padding:16px;max-width:1900px;margin:auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:20px;display:flex;gap:16px;flex-wrap:wrap}
.card.done{border-left:6px solid #3a9a5b}.card.drop{border-left:6px solid #b33}.card.flag{outline:3px solid #f0a000}
.pics{display:flex;flex-direction:column;gap:8px}.form{flex:1;min-width:420px}
canvas{border:1px solid var(--line);max-width:100%}
textarea,input[type=text]{width:100%;font-size:16px;padding:4px;box-sizing:border-box}
.meta{color:var(--mute);font-size:13px;margin:4px 0}.warn{color:#b33;font-weight:600}
.row{margin:8px 0}.lbl{font-weight:600;margin-right:6px}
</style>
<div id="bar"><b>Duyệt câu hỏi C9 (SEA-Vision)</b>
<label>Lô <select id="batch"></select></label>
<label>Lọc <select id="filt"><option value="all">tất cả</option><option value="todo">chưa duyệt</option>
<option value="flag">cờ nhạy cảm / độ tin thấp / chép ≥ 8 từ</option><option value="lex">trùng chữ với dòng bằng chứng ≥ 30%</option>
<option value="table">câu hỏi bảng/hình</option></select></label>
<button onclick="exportJ()">Xuất kết quả</button>
<label>Nhập kết quả cũ <input type="file" id="imp" accept=".json"></label><span id="cnt"></span></div>
<main id="list"></main>
<script>
const DATA = __DATA__;
const KEY = "sea_c9_review_v1";
let dec = {};
try { dec = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { dec = {}; }
function save(){ try { localStorage.setItem(KEY, JSON.stringify(dec)); } catch (e) {} count(); }
const batches = [...new Set(DATA.map(d => d.batch))].sort();
const bsel = document.getElementById("batch");
batches.forEach(b => bsel.add(new Option(b, b)));
bsel.onchange = render; document.getElementById("filt").onchange = render;
function isFlag(d){ return d.sensitive_flag || d.confidence === "low" || d.copied >= 8; }
function count(){
  const n = DATA.filter(d => dec[d.key] && dec[d.key].verdict).length;
  document.getElementById("cnt").textContent = n + "/" + DATA.length + " câu đã duyệt";
}
function esc(s){ return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
// Vẽ trang và vùng phóng to; ev: khung bằng chứng hiện hành (của Codex hoặc người duyệt vẽ lại).
// Trả về phép đổi tọa độ của hai canvas để chuột kéo được khung mới theo pixel ảnh gốc.
function draw(d, img, full, zoom, ev, drag){
  const W = 760, s = W / img.naturalWidth;
  full.width = W; full.height = img.naturalHeight * s;
  const c = full.getContext("2d"); c.drawImage(img, 0, 0, full.width, full.height);
  c.lineWidth = 2;
  d.ctx_boxes.forEach(b => { c.strokeStyle = "#2f6fd6"; c.strokeRect(b[0]*s, b[1]*s, (b[2]-b[0])*s, (b[3]-b[1])*s); });
  ev.forEach(b => { c.strokeStyle = "#e0442e"; c.lineWidth = 3; c.strokeRect(b[0]*s, b[1]*s, (b[2]-b[0])*s, (b[3]-b[1])*s); });
  if (drag && drag.on === "full") { c.strokeStyle = "#0a0"; c.setLineDash([6, 4]); c.strokeRect(drag.b[0]*s, drag.b[1]*s, (drag.b[2]-drag.b[0])*s, (drag.b[3]-drag.b[1])*s); c.setLineDash([]); }
  // vùng phóng to: khung bằng chứng nới rộng để thấy chữ xung quanh
  const all = ev.concat(d.ctx_boxes);
  let x0 = Math.min(...all.map(b => b[0])), y0 = Math.min(...all.map(b => b[1]));
  let x1 = Math.max(...all.map(b => b[2])), y1 = Math.max(...all.map(b => b[3]));
  const mx = Math.max(60, (x1 - x0) * 0.3), my = Math.max(60, (y1 - y0) * 1.5);
  x0 = Math.max(0, x0 - mx); y0 = Math.max(0, y0 - my);
  x1 = Math.min(img.naturalWidth, x1 + mx); y1 = Math.min(img.naturalHeight, y1 + my);
  const z = Math.min(3, 900 / (x1 - x0));
  zoom.width = (x1 - x0) * z; zoom.height = (y1 - y0) * z;
  const zc = zoom.getContext("2d"); zc.drawImage(img, x0, y0, x1 - x0, y1 - y0, 0, 0, zoom.width, zoom.height);
  zc.lineWidth = 2;
  ev.forEach(b => { zc.strokeStyle = "#e0442e"; zc.strokeRect((b[0]-x0)*z, (b[1]-y0)*z, (b[2]-b[0])*z, (b[3]-b[1])*z); });
  if (drag && drag.on === "zoom") { zc.strokeStyle = "#0a0"; zc.setLineDash([6, 4]); zc.strokeRect((drag.b[0]-x0)*z, (drag.b[1]-y0)*z, (drag.b[2]-drag.b[0])*z, (drag.b[3]-drag.b[1])*z); zc.setLineDash([]); }
  return {full: {s, ox: 0, oy: 0}, zoom: {s: z, ox: x0, oy: y0}};
}
// Đổi tọa độ chuột trên canvas (đã co theo CSS) về pixel ảnh gốc
function toImg(ev, cv, t, img){
  const r = cv.getBoundingClientRect();
  const px = (ev.clientX - r.left) * cv.width / r.width, py = (ev.clientY - r.top) * cv.height / r.height;
  return [Math.max(0, Math.min(img.naturalWidth, Math.round(px / t.s + t.ox))),
          Math.max(0, Math.min(img.naturalHeight, Math.round(py / t.s + t.oy)))];
}
function render(){
  const b = bsel.value, f = document.getElementById("filt").value;
  const items = DATA.filter(d => d.batch === b).filter(d =>
    f === "all" || (f === "todo" && !(dec[d.key] && dec[d.key].verdict)) || (f === "flag" && isFlag(d)) ||
    (f === "lex" && d.overlap >= 0.3) || (f === "table" && d.etype !== "text"));
  const L = document.getElementById("list"); L.innerHTML = "";
  items.forEach(d => {
    const v = dec[d.key] || {};
    const card = document.createElement("section");
    card.className = "card" + (v.verdict === "drop" ? " drop" : v.verdict ? " done" : "") + (isFlag(d) ? " flag" : "");
    card.innerHTML = `<div class="pics"><canvas class="full"></canvas><canvas class="zoom"></canvas></div>
<div class="form"><div class="meta">${esc(d.key)} · ${esc(d.source)} · loại: <b>${esc(d.etype)}</b> · độ tin: ${esc(d.confidence)}
 · chép liên tiếp: <span class="${d.copied >= 8 ? "warn" : ""}">${d.copied} từ</span>
 · trùng chữ: <span class="${d.overlap >= 0.3 ? "warn" : ""}">${Math.round(d.overlap * 100)}%</span>
 · đáp án trong lớp chữ: ${esc(d.in_layer)} (${esc(d.layer)})</div>
${d.sensitive_flag ? `<div class="warn">Cờ nhạy cảm (${esc(d.sensitive_cat)}): ${esc(d.sensitive_note)}</div>` : ""}
${d.kw.length ? `<div class="meta">Từ khóa dò được: ${esc(d.kw.join(", "))}</div>` : ""}
<div class="meta">Vùng gây nhầm (Codex): ${esc(d.distractor)} ${d.note ? "· ghi chú: " + esc(d.note) : ""}</div>
<div class="row"><span class="lbl">Câu hỏi</span><textarea rows="2" class="q">${esc(v.question ?? d.question)}</textarea></div>
<div class="row"><span class="lbl">Đáp án</span><input type="text" class="a" value="${esc(v.answer ?? d.answer)}"></div>
<div class="row"><label><input type="radio" name="v_${d.key}" value="keep"> Giữ</label>
 <label><input type="radio" name="v_${d.key}" value="edit"> Sửa (đã sửa câu hỏi/đáp án/khung)</label>
 <label><input type="radio" name="v_${d.key}" value="drop"> Bỏ</label>
 <select class="why"><option value="">lý do bỏ…</option><option>đáp án sai</option><option>khung sai</option>
 <option>câu hỏi mơ hồ / nhiều đáp án</option><option>quá dễ / chép chữ</option><option>nhạy cảm</option><option>ảnh không đọc được</option><option>khác</option></select></div>
<div class="row"><span class="lbl">Ghi chú</span><input type="text" class="n" value="${esc(v.note || "")}"></div>
<div class="row"><span class="lbl">Khung bằng chứng</span><span class="boxinfo"></span>
 <button class="reset">Khôi phục khung Codex</button></div>
<div class="meta">Khung đỏ: bằng chứng · khung xanh: tiêu đề/đề mục tham chiếu. Ảnh dưới là vùng bằng chứng phóng to.
 <b>Vẽ lại khung:</b> kéo chuột trên ảnh trang (thô) hoặc ảnh phóng to (chính xác); khung mới thay toàn bộ khung đỏ cũ.
 Câu chữ: bao cả cụm đáp án (có thể cả dòng). Câu bảng/hình: chỉ bao ô hoặc vùng chứa đáp án.</div></div>`;
    L.appendChild(card);
    if (v.verdict) card.querySelector(`input[value="${v.verdict}"]`).checked = true;
    if (v.drop_reason) card.querySelector(".why").value = v.drop_reason;
    const full = card.querySelector(".full"), zoom = card.querySelector(".zoom");
    let ev = v.ev_boxes || d.ev_boxes, tf = null, drag = null;
    const info = () => { card.querySelector(".boxinfo").textContent = (v.ev_boxes ? "đã vẽ lại: " : "của Codex: ") +
      ev.map(b => "[" + b.join(", ") + "]").join(" "); };
    const img = new Image();
    const redraw = () => { tf = draw(d, img, full, zoom, ev, drag); };
    img.onload = redraw;
    img.src = d.image;
    info();
    [["full", full], ["zoom", zoom]].forEach(([name, cv]) => {
      cv.style.cursor = "crosshair";
      cv.addEventListener("mousedown", e => { if (!tf) return; e.preventDefault();
        const p = toImg(e, cv, tf[name], img); drag = {on: name, p0: p, b: [p[0], p[1], p[0], p[1]]}; });
      cv.addEventListener("mousemove", e => { if (!drag || drag.on !== name) return;
        const p = toImg(e, cv, tf[name], img);
        drag.b = [Math.min(drag.p0[0], p[0]), Math.min(drag.p0[1], p[1]), Math.max(drag.p0[0], p[0]), Math.max(drag.p0[1], p[1])];
        redraw(); });
    });
    window.addEventListener("mouseup", () => { if (!drag) return;
      const b = drag.b; drag = null;
      if (b[2] - b[0] >= 4 && b[3] - b[1] >= 4) { ev = [b]; v.ev_boxes = ev; upd(true); }
      redraw(); info(); });
    card.querySelector(".reset").onclick = () => { delete v.ev_boxes; ev = d.ev_boxes; upd(true); redraw(); info(); };
    const upd = (boxChanged) => {
      const r = card.querySelector(`input[name="v_${d.key}"]:checked`);
      const q = card.querySelector(".q").value, a = card.querySelector(".a").value;
      let verdict = r ? r.value : null;
      if ((verdict === "keep" || (boxChanged === true && v.ev_boxes && !verdict)) &&
          (q !== d.question || a !== d.answer || v.ev_boxes)) {
        verdict = "edit"; card.querySelector('input[value="edit"]').checked = true;
      }
      dec[d.key] = {verdict, question: q, answer: a, drop_reason: card.querySelector(".why").value,
                    note: card.querySelector(".n").value, at: new Date().toISOString()};
      if (v.ev_boxes) dec[d.key].ev_boxes = v.ev_boxes;
      card.className = "card" + (verdict === "drop" ? " drop" : verdict ? " done" : "") + (isFlag(d) ? " flag" : "");
      save();
    };
    card.querySelectorAll("input,textarea,select").forEach(e => e.addEventListener("change", upd));
  });
  count();
}
function exportJ(){
  const blob = new Blob([JSON.stringify({version: "sea_c9_review_v1", exported: new Date().toISOString(), decisions: dec}, null, 1)],
                        {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "seavision_c9_decisions.json"; a.click();
}
document.getElementById("imp").onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  f.text().then(t => { const j = JSON.parse(t); Object.assign(dec, j.decisions || j); save(); render(); });
};
render();
</script></html>"""


def cmd_review(a) -> None:
    """Dựng WORK/review_c9.html: ảnh tham chiếu qua đường dẫn tương đối images/, nên mở file ngay trong WORK."""
    pages, props, errors = load_proposals()
    if errors:
        print(f"CẢNH BÁO: {len(errors)} lỗi định dạng; các câu lỗi không đưa vào trang duyệt. Chạy `check` để xem.")
    batch_of = {p["page_key"]: p["_batch"] for p in read_pages()}
    dup_skip = load_dups()["skip_as_duplicate"]
    data = []
    for r in props:
        if r.get("status") != "ok" or "_evidence_boxes" not in r or r["page_key"] in dup_skip:
            continue
        pg, sens = pages[r["page_key"]], r.get("sensitive") or {}
        data.append({"key": r["page_key"], "batch": batch_of[r["page_key"]], "image": pg["image"],
                     "source": pg["data_source"], "kw": pg["sensitive_keywords"],
                     "question": nfc(r["question"]), "answer": nfc(r["answer"]), "etype": r.get("evidence_type"),
                     "ev_boxes": r["_evidence_boxes"], "ctx_boxes": r["_context_boxes"],
                     "copied": r["_copied_words"], "overlap": r["_overlap"], "in_layer": r["_answer_in_layer"], "layer": r.get("answer_text_layer"),
                     "confidence": r.get("confidence"), "distractor": r.get("distractor_note", ""), "note": r.get("note", ""),
                     "sensitive_flag": bool(sens.get("flag")), "sensitive_cat": sens.get("category", ""),
                     "sensitive_note": sens.get("note", "")})
    out = WORK / "review_c9.html"
    out.write_text(REVIEW_HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                   encoding="utf-8")
    print(f"ghi {out}: {len(data)} câu ok (không tính trang trùng), "
          f"{sum(r.get('status') == 'skip' for r in props)} trang Codex bỏ qua")


def cmd_merge(a) -> None:
    """Gộp quyết định duyệt thành data/qa/seavision_c9_v1.jsonl; chia pilot_train / pilot_holdout theo cụm tài liệu
    (doc_group của lệnh dedup, không theo document_id thô vì cùng một trang có nhiều document_id)."""
    import hashlib
    pages, props, errors = load_proposals()
    dups = load_dups()
    dec = json.loads(Path(a.decisions).read_text(encoding="utf-8"))
    dec = dec.get("decisions", dec)
    rows, verdicts = [], Counter()
    for r in props:
        if r.get("status") != "ok" or "_evidence_boxes" not in r or r["page_key"] in dups["skip_as_duplicate"]:
            continue
        d = dec.get(r["page_key"]) or {}
        verdicts[d.get("verdict") or "undecided"] += 1
        if d.get("verdict") not in ("keep", "edit"):
            continue
        rows.append(make_row(r, pages[r["page_key"]], d, dups))
    out = ROOT / "data/qa/seavision_c9_v1.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summ = {"rows": len(rows), "verdicts": verdicts, "split": Counter(r["split"] for r in rows),
            "documents": len({r["document_id"] for r in rows}), "evidence_type": Counter(r["evidence_type"] for r in rows),
            "edited_question": sum(r["question_edited"] for r in rows), "edited_answer": sum(r["answer_edited"] for r in rows),
            "edited_bbox": sum(r["bbox_edited"] for r in rows)}
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=dict))
    print("ghi", out)


def make_row(r: dict, pg: dict, d: dict, dups: dict) -> dict:
    """Một dòng của data/qa/seavision_c9_v1.jsonl. d: quyết định của người duyệt; d = {"verdict": "auto_gate"} khi câu
    được nhận tự động sau khi mẫu cổng qua (khi đó giữ nguyên câu hỏi, đáp án, khung của Codex)."""
    import hashlib
    q, ans = nfc(d.get("question") or r["question"]).strip(), nfc(d.get("answer") or r["answer"]).strip()
    # Khung người duyệt vẽ lại (trang duyệt, từ 22/11/2026) thay khung của Codex
    W, H = pg["image_size"]
    ev_boxes = d.get("ev_boxes") or r["_evidence_boxes"]
    ev_boxes = [[max(0, min(W, int(b[0]))), max(0, min(H, int(b[1]))), max(0, min(W, int(b[2]))), max(0, min(H, int(b[3])))]
                for b in ev_boxes]
    assert all(b[2] > b[0] and b[3] > b[1] for b in ev_boxes), (r["page_key"], ev_boxes)
    group = dups["doc_group"][r["page_key"]]
    h = int(hashlib.sha1(f"{SEED}:{group}".encode()).hexdigest(), 16) % 100
    return {
        "qid": f"sea_{r['page_key']}", "document_id": group, "raw_document_id": pg["document_id"],
        "page_id": r["page_key"],
        "image": pg["image"].replace("images/", "data/raw/seavision/images/"), "image_size": pg["image_size"],
        "question": q, "answer": ans, "evidence_bbox": ev_boxes, "bbox_mode": "all",
        "context_bbox": r["_context_boxes"], "evidence_type": r.get("evidence_type"),
        "has_diacritic": any(c in VOWELS - set("aeiouy") or c == "đ" for c in ans.lower()),
        "data_source": pg["data_source"], "split": "pilot_holdout" if h < 20 else "pilot_train",
        "proposer": "codex", "review_verdict": d["verdict"], "review_note": d.get("note", ""),
        "question_edited": q != nfc(r["question"]).strip(), "answer_edited": ans != nfc(r["answer"]).strip(),
        "bbox_edited": bool(d.get("ev_boxes")),
        "source": "xingranzhao/SEA-Vision@49cd8bd", "version": "seavision_c9_v1"}


# ---------------------------------------------------------------------------------------------------------------
# CỔNG 100 CÂU (thay duyệt 100%, user chọn 05/12/2026)
# Quy tắc CLAUDE.md: nhãn chỉ do LLM viết phải kiểm 100 mẫu và qua ngưỡng đặt trước. Cổng của Codex trên sách tin học
# (145/145) không chuyển sang đây vì prompt khác. Lệnh `gate` ghi khai báo (ngưỡng, bộ lọc, tập câu đóng băng, seed)
# RỒI MỚI bốc mẫu; khai báo không ghi đè được. Bộ lọc tự động đặt trước khi bốc mẫu, không chỉnh theo kết quả duyệt.
# Tập câu đóng băng = câu ok hiện có lúc khai báo; trang Codex làm sau đó KHÔNG được cổng này bảo đảm (model của các
# lượt SEA không được ghi trong NOTES_codex.md, nên không nói được lượt sau cùng model).
GATE_DECL = WORK / "gate_declaration.json"
GATE_N, GATE_PASS, GATE_SEED = 100, 95, 20261205
GATE_FILTERS = {
    "sensitive": "Codex gắn cờ sensitive, hoặc trang khớp từ khóa SENSITIVE_KW",
    "lexical_overlap": f"_overlap >= {LEX_OVERLAP_WARN} (câu hỏi lặp lại dòng bằng chứng)",
    "answer_not_in_layer": "_answer_in_layer is False (đáp án không có trong lớp chữ của dòng bằng chứng; None với hình thì giữ)",
    "low_confidence": "confidence khác 'high'",
    "copied_or_long": "_copied_words >= 8 hoặc đáp án > 12 từ",
}


def gate_filter(r: dict, pg: dict):
    """Tên bộ lọc loại câu này, hoặc None nếu câu vào tập cổng."""
    if (r.get("sensitive") or {}).get("flag") or pg.get("sensitive_keywords"):
        return "sensitive"
    if r["_overlap"] >= LEX_OVERLAP_WARN:
        return "lexical_overlap"
    if r["_answer_in_layer"] is False:
        return "answer_not_in_layer"
    if r.get("confidence") != "high":
        return "low_confidence"
    if r["_copied_words"] >= 8 or r["_answer_words"] > 12:
        return "copied_or_long"
    return None


def gate_pool(pages, props, dups):
    """(câu vào tập cổng theo page_key, số câu bị từng bộ lọc loại)."""
    pool, dropped = {}, Counter()
    for r in props:
        if r.get("status") != "ok" or "_evidence_boxes" not in r or r["page_key"] in dups["skip_as_duplicate"]:
            continue
        why = gate_filter(r, pages[r["page_key"]])
        if why:
            dropped[why] += 1
        else:
            pool[r["page_key"]] = r
    return pool, dropped


def cmd_gate(a) -> None:
    """Ghi khai báo cổng, bốc 100 câu, dựng WORK/review_gate.html (cùng giao diện trang duyệt, file quyết định riêng)."""
    import datetime
    import hashlib
    if GATE_DECL.exists() and not a.rebuild_html:
        sys.exit(f"{GATE_DECL} đã có; khai báo cổng không ghi đè. Dựng lại trang duyệt: gate --rebuild_html.")
    if a.rebuild_html and not GATE_DECL.exists():
        sys.exit("Chưa có khai báo cổng; chạy gate trước.")
    pages, props, errors = load_proposals()
    if errors:
        sys.exit(f"{len(errors)} lỗi định dạng; chạy check và sửa trước khi lập cổng.")
    dups = load_dups()
    if not GATE_DECL.exists():
        pool, dropped = gate_pool(pages, props, dups)
        keys = sorted(pool)
        if len(keys) < GATE_N:
            sys.exit(f"Tập cổng chỉ có {len(keys)} câu.")
        sample = sorted(random.Random(GATE_SEED).sample(keys, GATE_N))
        decl = {"date": datetime.date.today().isoformat(), "decided_by": "user, 05/12/2026 (thay duyệt 100%)",
                "rule": f"duyệt hết {GATE_N} câu; qua khi số câu 'keep' >= {GATE_PASS}; 'edit' và 'drop' đều tính trượt",
                "on_pass": "nhận tự động mọi câu trong frozen_pool (câu trong mẫu theo quyết định người duyệt)",
                "on_fail": "quay về duyệt 100% bằng review/merge",
                "n": GATE_N, "pass_keep": GATE_PASS, "seed": GATE_SEED, "filters": GATE_FILTERS,
                "dropped_by_filter": dropped, "frozen_pool_size": len(keys),
                "frozen_pool_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
                "frozen_pool": keys, "sample": sample,
                "prompt_sha256": hashlib.sha256((WORK / "PROMPT_codex_seavision.md").read_bytes()).hexdigest(),
                "proposal_pages_at_declaration": len(props), "pages_prepared": len(pages)}
        GATE_DECL.write_text(json.dumps(decl, ensure_ascii=False, indent=1, default=dict), encoding="utf-8")
        print(json.dumps({k: v for k, v in decl.items() if k not in ("frozen_pool", "sample")}, ensure_ascii=False,
                         indent=1, default=dict))
    decl = json.loads(GATE_DECL.read_text(encoding="utf-8"))
    batch_of = {p["page_key"]: p["_batch"] for p in read_pages()}
    byk = {r["page_key"]: r for r in props}
    data = []
    for k in decl["sample"]:
        r, pg = byk[k], pages[k]
        sens = r.get("sensitive") or {}
        data.append({"key": k, "batch": batch_of[k], "image": pg["image"], "source": pg["data_source"],
                     "kw": pg["sensitive_keywords"], "question": nfc(r["question"]), "answer": nfc(r["answer"]),
                     "etype": r.get("evidence_type"), "ev_boxes": r["_evidence_boxes"], "ctx_boxes": r["_context_boxes"],
                     "copied": r["_copied_words"], "overlap": r["_overlap"], "in_layer": r["_answer_in_layer"],
                     "layer": r.get("answer_text_layer"), "confidence": r.get("confidence"),
                     "distractor": r.get("distractor_note", ""), "note": r.get("note", ""),
                     "sensitive_flag": bool(sens.get("flag")), "sensitive_cat": sens.get("category", ""),
                     "sensitive_note": sens.get("note", "")})
    html = (REVIEW_HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
            .replace('"sea_c9_review_v1"', '"sea_c9_gate_v1"')
            .replace('"seavision_c9_decisions.json"', '"seavision_c9_gate_decisions.json"')
            .replace("<title>Duyệt câu hỏi SEA-Vision C9</title>", "<title>Cổng 100 câu SEA-Vision</title>"))
    out = WORK / "review_gate.html"
    out.write_text(html, encoding="utf-8")
    print(f"ghi {out}: {len(data)} câu mẫu cổng; qua khi giữ nguyên >= {decl['pass_keep']}")


def cmd_gate_merge(a) -> None:
    """Chấm mẫu cổng; qua thì ghi data/qa/seavision_c9_v1.jsonl từ tập đóng băng, trượt thì dừng."""
    import hashlib
    decl = json.loads(GATE_DECL.read_text(encoding="utf-8"))
    if hashlib.sha256("\n".join(decl["frozen_pool"]).encode()).hexdigest() != decl["frozen_pool_sha256"]:
        sys.exit("Tập đóng băng trong khai báo bị sửa.")
    dec = json.loads(Path(a.decisions).read_text(encoding="utf-8"))
    dec = dec.get("decisions", dec)
    v = {k: (dec.get(k) or {}).get("verdict") for k in decl["sample"]}
    if any(x is None for x in v.values()):
        sys.exit(f"Còn {sum(x is None for x in v.values())} câu mẫu chưa duyệt.")
    verdicts = Counter(v.values())
    passed = verdicts["keep"] >= decl["pass_keep"]
    res = {"verdicts": verdicts, "keep": verdicts["keep"], "n": len(v), "pass_keep": decl["pass_keep"], "pass": passed,
           "failed": {k: x for k, x in v.items() if x != "keep"},
           "drop_reasons": {k: dec[k].get("drop_reason", "") for k, x in v.items() if x == "drop"},
           "decisions_file_sha256": hashlib.sha256(Path(a.decisions).read_bytes()).hexdigest()}
    (WORK / "gate_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=dict), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=dict))
    if not passed:
        sys.exit("Mẫu không qua cổng: quay về duyệt 100% (review / merge). Không ghi file dữ liệu.")
    pages, props, errors = load_proposals()
    dups = load_dups()
    byk = {r["page_key"]: r for r in props}
    missing = [k for k in decl["frozen_pool"] if k not in byk or "_evidence_boxes" not in byk[k]]
    if missing:
        sys.exit(f"{len(missing)} câu trong tập đóng băng không còn đọc được, ví dụ {missing[:3]}.")
    changed = [k for k in decl["frozen_pool"] if gate_filter(byk[k], pages[k])]
    if changed:
        sys.exit(f"{len(changed)} câu trong tập đóng băng nay bị bộ lọc loại (đề xuất bị sửa sau khai báo?): {changed[:3]}")
    rows = []
    for k in decl["frozen_pool"]:
        d = dec[k] if k in v else {"verdict": "auto_gate"}
        if d.get("verdict") in ("keep", "edit", "auto_gate"):
            rows.append(make_row(byk[k], pages[k], d, dups))
    out = ROOT / "data/qa/seavision_c9_v1.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summ = {"rows": len(rows), "review_verdict": Counter(r["review_verdict"] for r in rows),
            "split": Counter(r["split"] for r in rows), "documents": len({r["document_id"] for r in rows}),
            "evidence_type": Counter(r["evidence_type"] for r in rows)}
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=dict))
    print("ghi", out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--images", required=True)
    sub.add_parser("dedup")
    sub.add_parser("check")
    sub.add_parser("review")
    p = sub.add_parser("merge")
    p.add_argument("--decisions", required=True, help="seavision_c9_decisions.json xuất từ trang duyệt")
    p = sub.add_parser("gate")
    p.add_argument("--rebuild_html", action="store_true", help="chỉ dựng lại review_gate.html từ khai báo đã có")
    p = sub.add_parser("gate-merge")
    p.add_argument("--decisions", required=True, help="seavision_c9_gate_decisions.json xuất từ review_gate.html")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "dedup": cmd_dedup, "check": cmd_check, "review": cmd_review, "merge": cmd_merge,
     "gate": cmd_gate, "gate-merge": cmd_gate_merge}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Bước lọc sớm cho Antigravity: trả lời 145 câu hỏi của mẫu cổng Codex (đáp án đã được người duyệt) trên đúng ảnh.

QUY TẮC (người dùng đồng ý 01/12/2026, ghi trước khi Antigravity thấy câu hỏi nào):
  - Mục đích: dừng sớm nếu Antigravity đọc chữ trên trang sách chưa đủ chính xác, để người duyệt khỏi chấm mẫu cổng.
    Bước này KHÔNG thay cổng duyệt tay của `cs_agy` (codex_page_qa.py, mục ANTIGRAVITY): nó chỉ đo điều kiện (c) (chép
    đúng từng chữ, từng dấu), không đo (a) trả lời được chỉ từ trang và (b) đáp án duy nhất, vốn thuộc việc đặt câu hỏi.
  - Dữ liệu: đủ 145 câu của mẫu cổng `cs` (77 trang, data/processed/codex_page_qa_cs), người duyệt cho đạt cả 145
    (144 đạt, 1 đúng nhưng dở), không câu nào phải sửa. Đáp án chuẩn = đáp án Codex đã được duyệt. Không bỏ câu nào.
  - Antigravity chỉ thấy ảnh và câu hỏi, không thấy đáp án, dòng bằng chứng hay loại bằng chứng. Đáp án chuẩn không chép
    vào thư mục làm việc; chỉ lệnh `score` (chạy từ repo) đọc.
  - Chỉ số quyết định: khớp chính xác sau chuẩn hóa `src.lora.common.norm_answer` (NFC, gộp khoảng trắng, gỡ khoảng trắng
    trước dấu câu, bỏ dấu chấm cuối; GIỮ dấu thanh và hoa/thường). Câu bỏ trống hoặc thiếu tính là sai.
  - NGƯỠNG: khớp chính xác ≥ 95% (≥ 138/145) thì tiếp tục, người duyệt chấm mẫu cổng như đã chốt. Dưới 95% thì dừng
    Antigravity, không duyệt mẫu cổng, không dùng câu nào của Antigravity (các lô đã giao trả lại cho Codex bằng
    `codex_page_qa plan-agy --give_back`).
  - Biết trước: khớp chính xác phạt cả khi Antigravity chọn cụm dài/ngắn hơn mà vẫn đúng. Không chấm lại theo cách khác
    sau khi thấy kết quả; các chỉ số phụ (không phân biệt hoa/thường, bỏ dấu, chứa nhau) chỉ để phân tích lỗi.
  - Chỉ chạy một lần, đúng prompt và model của mẫu cổng `cs_agy` ("Gemini 4 Hydrogen Extra"). Không sửa prompt sau khi
    Antigravity đã bắt đầu.

Lệnh (từ gốc repo):
    python -X utf8 -m src.data_prep.agy_answer_probe prepare
    python -X utf8 -m src.data_prep.agy_answer_probe score
Trong thư mục làm việc (Antigravity tự kiểm định dạng):  python -X utf8 check_answers.py
"""

import argparse
import datetime
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from src.data_prep.codex_page_qa import AGY_WORK, SOURCES, jsonl, load_proposals
from src.lora.common import norm_answer

WORK = AGY_WORK / "answer_probe"
GATE = SOURCES["cs"]["work"]
THRESHOLD = 95
MODEL = "Gemini 4 Hydrogen Extra"
PROMPT_NAME, CHECKER = "PROMPT_answer_probe.md", "check_answers.py"

PROMPT = r"""# Việc cho Antigravity: trả lời câu hỏi trên trang sách tiếng Việt

Thư mục làm việc (WORK) là thư mục bạn đang mở. Mọi đường dẫn dưới đây tính từ WORK.

## Bối cảnh

Đây là bài kiểm tra khả năng đọc chữ trên ảnh trang sách. Mỗi câu hỏi có đúng một đáp án ngắn chép nguyên văn từ trang.
Đáp án của bạn được so **từng chữ, từng dấu, cả hoa/thường** với đáp án chuẩn.

## Phạm vi (bắt buộc)

- Chỉ đọc: `questions.jsonl`, `images/*`, file này, `check_answers.py`.
- Chỉ ghi: `answers.jsonl`, `NOTES_probe.md`, `scratch/` (ảnh phóng to; tên file bắt đầu bằng `probe_key`).
- Không đọc hay ghi gì ngoài WORK. Không sửa file này, `questions.jsonl`, `images/`, `check_answers.py`, `probe_run.json`.
  Không chạy git, không cài gói, không gọi mạng hay API, không dùng trình duyệt.
- Được chạy Python để crop hoặc phóng to ảnh (PIL; nếu không có PIL thì dừng và báo người dùng).
- **Tự xem ảnh để trả lời.** Không dùng OCR, không viết script trả lời hàng loạt. Không xem được ảnh thì dừng và báo.

## Đầu vào

`questions.jsonl`, mỗi dòng một câu: `{"probe_key": "q000", "image": "images/cs_3474.jpg", "question": "..."}`.
Nhiều câu dùng chung một ảnh. Mỗi câu trả lời độc lập.

## Cách trả lời

1. Mở ảnh, tìm chỗ trả lời câu hỏi. **Phóng to (2–3 lần) vùng đó** vào `scratch/` để đọc chắc từng dấu.
2. Đáp án là **cụm ngắn nhất đủ trả lời**, liền nhau, chép nguyên văn từ ảnh, tối đa 12 từ. Không viết thành câu, không
   giải thích, không thêm chữ ngoài ảnh.
3. Chép đúng chữ, dấu thanh, hoa/thường, định dạng số. Không sửa lỗi chính tả của sách. Unicode NFC. Cụm bị ngắt dòng thì
   nối bằng một dấu cách; từ bị ngắt bằng gạch nối cuối dòng thì bỏ gạch nối.
4. Không tìm thấy đáp án trên trang thì ghi `"answer": ""` và lý do trong `note`.

## Đầu ra

`answers.jsonl`, mỗi câu một dòng, theo thứ tự trong `questions.jsonl`:

```json
{"probe_key": "q000", "answer": "Orphan", "confidence": "high", "note": ""}
```

- `confidence`: `"high"`, `"medium"` hoặc `"low"`.
- Ghi ngay dòng của câu vừa trả lời rồi mới sang câu kế tiếp. File đã có dòng thì chỉ làm câu còn thiếu, ghi nối tiếp.
- Mỗi `probe_key` đúng một dòng. Không sửa đáp án của câu đã ghi, trừ khi `check_answers.py` báo lỗi định dạng.

## Ghi chú và tự kiểm

- `NOTES_probe.md`: **đầu mỗi phiên** một dòng: ngày, tên model đúng như Antigravity hiện, chế độ, câu bắt đầu. Antigravity
  đổi model giữa chừng thì hoàn tất câu đang làm, ghi một dòng báo đổi model rồi dừng.
- Sau mỗi khoảng 25 câu và khi xong, chạy `python -X utf8 check_answers.py` và sửa lỗi định dạng nó báo.
"""

CHECK_SRC = r'''"""Tự kiểm định dạng answers.jsonl (không chấm đúng/sai). KHÔNG SỬA FILE NÀY.  python -X utf8 check_answers.py"""
import json
import sys
from pathlib import Path

w = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
keys = [json.loads(l)["probe_key"] for l in (w / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
p = w / "answers.jsonl"
rows, err = {}, []
for i, l in enumerate(p.read_text(encoding="utf-8").splitlines() if p.exists() else [], 1):
    if not l.strip():
        continue
    try:
        r = json.loads(l)
    except json.JSONDecodeError as e:
        err.append(f"dòng {i}: JSON lỗi ({e})"); continue
    k = r.get("probe_key")
    if k not in keys or k in rows:
        err.append(f"dòng {i}: probe_key {k!r} " + ("ghi hai lần" if k in rows else "không có trong questions.jsonl")); continue
    if not isinstance(r.get("answer"), str):
        err.append(f"dòng {i}: thiếu answer (chuỗi)")
    elif len(r["answer"].split()) > 12:
        err.append(f"dòng {i}: đáp án quá 12 từ")
    if r.get("confidence") not in ("high", "medium", "low"):
        err.append(f"dòng {i}: confidence phải là high/medium/low")
    rows[k] = r
order_ok = [k for k in keys if k in rows] == list(rows)
for e in err[:50]:
    print("LỖI", e)
if not order_ok:
    print("LỖI thứ tự dòng khác thứ tự questions.jsonl")
print(json.dumps({"questions": len(keys), "answered": len(rows), "missing": len(keys) - len(rows),
                  "empty_answer": sum(not (r.get("answer") or "").strip() for r in rows.values()),
                  "format_errors": len(err) + (not order_ok)}, ensure_ascii=False, indent=1))
'''


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gold() -> list:
    """145 câu của mẫu cổng `cs`, theo thứ tự trang của mẫu; kèm quyết định người duyệt."""
    pages, rows, qs, errors = load_proposals(GATE)
    assert not errors, errors[:3]
    dec = json.loads((GATE / "decisions_final.json").read_text(encoding="utf-8"))["decisions"]
    out = []
    for q in qs:
        d = dec[q["key"]]
        assert d.get("v") in ("pass", "weak") and not d.get("sens") and not d.get("fa") and not d.get("fq"), q["key"]
        assert d["text"] == q["question"] + "\n" + q["answer"], q["key"]
        out.append({"key": q["key"], "image": pages[q["page_key"]]["image"], "question": q["question"],
                    "answer": q["answer"], "verdict": d["v"], "has_diacritic": q["has_diacritic"]})
    assert len(out) == 145, len(out)
    return out


def cmd_prepare(_) -> None:
    if (WORK / "questions.jsonl").exists():
        sys.exit(f"{WORK} đã lập; không lập lại (bước này chỉ chạy một lần).")
    g = gold()
    for d in ("images", "scratch"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
    qs = []
    for i, x in enumerate(g):
        shutil.copy2(GATE / x["image"], WORK / x["image"])
        qs.append({"probe_key": f"q{i:03d}", "image": x["image"], "question": x["question"]})
    (WORK / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    (WORK / PROMPT_NAME).write_text(PROMPT, encoding="utf-8")
    (WORK / CHECKER).write_text(CHECK_SRC, encoding="utf-8")
    run = {"what": "bước lọc sớm cho Antigravity, trả lời 145 câu mẫu cổng Codex", "model": MODEL,
           "date": datetime.date.today().isoformat(), "threshold_exact_percent": THRESHOLD, "n": len(qs),
           "rule": "khớp chính xác (norm_answer, giữ dấu và hoa/thường) ≥ 95% thì tiếp tục duyệt mẫu cổng cs_agy; dưới thì "
                   "dừng Antigravity và trả lô cho Codex (docstring src/data_prep/agy_answer_probe.py)",
           "confirmed_by_user": "2026-12-01, trước khi Antigravity thấy câu hỏi",
           "prompt_sha256": sha256(WORK / PROMPT_NAME), "checker_sha256": sha256(WORK / CHECKER),
           "questions_sha256": sha256(WORK / "questions.jsonl"),
           "gold_source": "data/processed/codex_page_qa_cs (proposals + decisions_final.json)"}
    (WORK / "probe_run.json").write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{WORK}: {len(qs)} câu, {len({q['image'] for q in qs})} ảnh")


def strip_marks(s: str) -> str:
    s = unicodedata.normalize("NFD", s).replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", "".join(c for c in s if unicodedata.category(c) != "Mn"))


def cmd_score(_) -> None:
    run = json.loads((WORK / "probe_run.json").read_text(encoding="utf-8"))
    bad = [n for n, k in ((PROMPT_NAME, "prompt_sha256"), (CHECKER, "checker_sha256"), ("questions.jsonl", "questions_sha256"))
           if sha256(WORK / n) != run[k]]
    if bad:
        sys.exit(f"File bị sửa so với lúc lập: {bad}")
    g = gold()
    qs = jsonl(WORK / "questions.jsonl")
    assert [q["question"] for q in qs] == [x["question"] for x in g]
    ans = {}
    for r in jsonl(WORK / "answers.jsonl") if (WORK / "answers.jsonl").exists() else []:
        if r.get("probe_key") in ans:
            sys.exit(f"{r['probe_key']} ghi hai lần")
        ans[r.get("probe_key")] = r
    rows = []
    for q, x in zip(qs, g):
        a = (ans.get(q["probe_key"]) or {}).get("answer") or ""
        p, t = norm_answer(a), norm_answer(x["answer"])
        rows.append({"probe_key": q["probe_key"], "key": x["key"], "question": x["question"], "gold": x["answer"],
                     "pred": a, "exact": bool(p) and p == t, "casefold": bool(p) and p.casefold() == t.casefold(),
                     "no_diacritic": bool(p) and strip_marks(p).casefold() == strip_marks(t).casefold(),
                     "contains": bool(p) and (p.casefold() in t.casefold() or t.casefold() in p.casefold()),
                     "missing": q["probe_key"] not in ans, "empty": not a.strip(), "gold_has_diacritic": x["has_diacritic"],
                     "confidence": (ans.get(q["probe_key"]) or {}).get("confidence")})
    n, ex = len(rows), sum(r["exact"] for r in rows)
    complete = not any(r["missing"] for r in rows)
    dia = [r for r in rows if r["gold_has_diacritic"]]
    res = {"date": datetime.date.today().isoformat(), "model": run["model"], "n": n, "complete": complete,
           "exact": ex, "exact_percent": round(100 * ex / n, 2), "threshold_percent": THRESHOLD,
           "decision": None if not complete else ("tiếp tục duyệt mẫu cổng" if ex * 100 >= THRESHOLD * n else
                                                   "DỪNG Antigravity, trả lô cho Codex"),
           "missing": sum(r["missing"] for r in rows), "empty": sum(r["empty"] for r in rows),
           "secondary_analysis_only": {
               "casefold": sum(r["casefold"] for r in rows), "no_diacritic": sum(r["no_diacritic"] for r in rows),
               "contains_either_way": sum(r["contains"] for r in rows),
               "exact_on_gold_with_diacritic": f"{sum(r['exact'] for r in dia)}/{len(dia)}",
               "wrong_only_by_diacritic": sum(r["no_diacritic"] and not r["casefold"] for r in rows),
               "exact_by_confidence": {c: f"{sum(r['exact'] for r in rows if r['confidence'] == c)}/"
                                          f"{sum(r['confidence'] == c for r in rows)}" for c in ("high", "medium", "low")}},
           "mismatches": [{k: r[k] for k in ("probe_key", "key", "question", "gold", "pred")} for r in rows if not r["exact"]]}
    (WORK / "probe_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (WORK / "probe_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "mismatches"}, ensure_ascii=False, indent=1))
    print(f"{len(res['mismatches'])} câu không khớp: xem {WORK / 'probe_result.json'}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "score"])
    a = ap.parse_args()
    {"prepare": cmd_prepare, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()

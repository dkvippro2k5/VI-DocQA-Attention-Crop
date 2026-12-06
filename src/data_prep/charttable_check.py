"""Kiểm 100 mẫu ChartTableViVQA (câu "tra ô") trước khi đưa vào train C6/C7 (scope mục 7.2).

Bộ công khai, nhãn do GPT-4o sinh và người Việt duyệt (theo bộ), nhưng scope yêu cầu tự kiểm 100 mẫu trước khi train,
vì (1) luật "tra ô" là luật của mình, (2) với biểu đồ, số trong dữ liệu gốc có thể không in trên ảnh.

Quy trình (người dùng chọn 05/12/2026):
  1. `declare`: ghi khai báo (n, ngưỡng, seed, cách chấm, hệ quả khi trượt) RỒI MỚI bốc mẫu; khai báo không ghi đè.
  2. Codex hoặc Antigravity chấm trước 100 câu như LLM judge (WORK/PROMPT_charttable_check.md), ghi
     WORK/llm_judgments.jsonl. `check` kiểm định dạng file này.
  3. `review`: dựng WORK/review.html, hiện phán quyết LLM kèm lý do; NGƯỜI DÙNG duyệt lại từng câu (quyết định cuối).
  4. `score --decisions ...`: tỉ lệ đạt tính theo quyết định của người dùng; < 95% thì bỏ ChartTable khỏi train.

Một câu đạt khi: đáp án đúng theo ảnh VÀ giá trị đáp án in thấy được trên ảnh (đọc được, không phải tự tính).

    python -X utf8 -m src.data_prep.charttable_check declare
    python -X utf8 -m src.data_prep.charttable_check check
    python -X utf8 -m src.data_prep.charttable_check review
    python -X utf8 -m src.data_prep.charttable_check score --decisions <charttable_check_decisions.json>
"""

import argparse
import datetime
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

from src.data_prep.count_train_sources import is_strict_lookup, nfc

RAW = Path("data/raw/charttablevivqa")
WORK = Path("data/processed/charttable_check")
DECL = WORK / "declaration.json"
N, PASS_PERCENT, SEED = 100, 95, 20261206


def strict_pool() -> list:
    """Mọi câu tra ô theo luật chặt (count_train_sources.is_strict_lookup), kèm id ổn định."""
    out = []
    for kind in ("chart", "table"):
        for r in json.loads((RAW / f"{kind}.json").read_text(encoding="utf-8")):
            if kind == "table":
                cells = list(r["columns"]) + [v for row in r["rows"] for v in row.values()]
            else:
                cells = [v for row in r["data"] for v in row]
            cell_nums = {x for c in cells for x in re.findall(r"\d+(?:[.,]\d+)*", nfc(c))}
            for q in r["qa"]:
                if is_strict_lookup(q["question"], q["answer"], cell_nums):
                    out.append({"id": f"{kind}_{r['document_id']}_{q['qa_id']}", "kind": kind,
                                "document_id": f"{kind}_{r['document_id']}", "image_name": r["image_info"]["image_name"],
                                "question": nfc(q["question"]), "answer": nfc(q["answer"])})
    return out


PROMPT = """# Kiểm nhãn ChartTableViVQA (chấm trước cho người duyệt)

Thư mục này (WORK) có `items.jsonl` (100 câu) và `images/`. Mỗi câu: `id`, `image` (đường dẫn trong WORK), `question`,
`answer` (đáp án của bộ dữ liệu).

Với MỖI câu, tự mở và xem ảnh (phóng to vùng cần thiết vào `scratch/`), rồi trả lời hai ý:
1. `label_correct`: đáp án có đúng với câu hỏi theo những gì ảnh thể hiện không? Đơn vị viết kèm (ví dụ "nghìn tấn")
   hay dấu chấm cuối không quan trọng; số phải đúng.
2. `printed_on_image`: giá trị trong đáp án có IN THẤY ĐƯỢC trên ảnh không (đọc được trực tiếp: ô bảng, nhãn số trên
   biểu đồ, trục có vạch đúng giá trị)? Nếu phải ước lượng theo chiều cao cột/đường hoặc tự tính thì là false.

`verdict` = "pass" khi cả hai đều true, ngược lại "fail". `reason`: một câu tiếng Việt nêu căn cứ (ví dụ "ô hàng 2020,
cột Đồng bằng sông Hồng ghi 1.012,3").

Ghi đúng một dòng JSON cho mỗi câu, theo thứ tự `items.jsonl`, vào `llm_judgments.jsonl`:
{"id": "...", "label_correct": true, "printed_on_image": true, "verdict": "pass", "reason": "..."}

Quy định:
- Chỉ đọc `items.jsonl`, `images/`, file này. Chỉ ghi `llm_judgments.jsonl`, `NOTES_check.md`, `scratch/`.
- Không sửa câu hỏi hay đáp án. Không dùng OCR, không viết script tự chấm. Không chạy git, không gọi mạng.
- Đầu phiên ghi một dòng vào `NOTES_check.md`: ngày, tên model, chế độ/mức suy luận.
- Xong thì chạy: python -X utf8 -m src.data_prep.charttable_check check   (nếu chạy từ gốc repo), sửa hết lỗi định dạng.
"""


def cmd_declare(a) -> None:
    if DECL.exists():
        sys.exit(f"{DECL} đã có; khai báo không ghi đè.")
    pool = strict_pool()
    by_img = {}
    for q in pool:
        by_img.setdefault(q["document_id"], []).append(q)
    rng = random.Random(SEED)
    imgs = sorted(by_img)
    pick_imgs = sorted(rng.sample(imgs, N))
    sample = [rng.choice(by_img[d]) for d in pick_imgs]   # mỗi ảnh một câu: phủ nhiều ảnh hơn
    decl = {"date": datetime.date.today().isoformat(), "decided_by": "user, 05/12/2026",
            "pool": "câu tra ô theo luật chặt (count_train_sources.is_strict_lookup)", "pool_size": len(pool),
            "pool_images": len(imgs), "n": N, "seed": SEED, "sampling": "bốc 100 ảnh, mỗi ảnh một câu",
            "pass_rule": f"tỉ lệ câu đạt >= {PASS_PERCENT}% theo quyết định cuối của người dùng",
            "item_pass": "đáp án đúng theo ảnh VÀ giá trị đáp án in thấy được trên ảnh",
            "pre_judge": "Codex hoặc Antigravity chấm trước (LLM judge), người dùng duyệt lại từng câu; chỉ quyết định "
                         "của người dùng được tính",
            "on_fail": "bỏ ChartTableViVQA khỏi dữ liệu train C6/C7, không bù",
            "on_pass": "dùng các câu tra ô của ChartTableViVQA (theo hạn mức và giới hạn câu mỗi ảnh của danh sách train)",
            "pool_sha256": hashlib.sha256("\n".join(q["id"] for q in pool).encode()).hexdigest(),
            "sample": [q["id"] for q in sample]}
    WORK.mkdir(parents=True, exist_ok=True)
    DECL.write_text(json.dumps(decl, ensure_ascii=False, indent=1), encoding="utf-8")
    (WORK / "images").mkdir(exist_ok=True)
    (WORK / "scratch").mkdir(exist_ok=True)
    z = zipfile.ZipFile(RAW / "images.zip")
    names = set(z.namelist())
    rows = []
    for q in sample:
        src = f"images/{q['image_name']}"
        assert src in names, src
        dst = f"images/{q['kind']}_{q['image_name']}"
        (WORK / dst).write_bytes(z.read(src))
        rows.append({"id": q["id"], "kind": q["kind"], "image": dst, "question": q["question"], "answer": q["answer"]})
    (WORK / "items.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (WORK / "PROMPT_charttable_check.md").write_text(PROMPT, encoding="utf-8")
    print(json.dumps({k: v for k, v in decl.items() if k != "sample"}, ensure_ascii=False, indent=1))
    print(f"ghi {WORK}: {len(rows)} câu, {Counter(r['kind'] for r in rows)}")


def items() -> list:
    return [json.loads(l) for l in (WORK / "items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def load_judgments() -> tuple:
    p = WORK / "llm_judgments.jsonl"
    want = [it["id"] for it in items()]
    errs, got = [], {}
    if not p.exists():
        return {}, ["chưa có llm_judgments.jsonl"]
    for i, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except json.JSONDecodeError as e:
            errs.append(f"dòng {i}: JSON lỗi ({e})")
            continue
        if r.get("id") not in want:
            errs.append(f"dòng {i}: id lạ {r.get('id')}")
            continue
        if r["id"] in got:
            errs.append(f"dòng {i}: id lặp {r['id']}")
        for k in ("label_correct", "printed_on_image"):
            if not isinstance(r.get(k), bool):
                errs.append(f"dòng {i}: {k} phải là true/false")
        exp = "pass" if r.get("label_correct") is True and r.get("printed_on_image") is True else "fail"
        if r.get("verdict") != exp:
            errs.append(f"dòng {i}: verdict phải là {exp}")
        if not nfc(r.get("reason")):
            errs.append(f"dòng {i}: thiếu reason")
        got[r["id"]] = r
    missing = [k for k in want if k not in got]
    if missing:
        errs.append(f"thiếu {len(missing)} câu, ví dụ {missing[:3]}")
    return got, errs


def cmd_check(a) -> None:
    got, errs = load_judgments()
    print(json.dumps({"judged": len(got), "llm_verdict": Counter(r.get("verdict") for r in got.values()),
                      "errors": len(errs), "errors_first": errs[:20]}, ensure_ascii=False, indent=1, default=dict))


REVIEW_HTML = r"""<!doctype html><html lang="vi"><meta charset="utf-8"><title>Kiểm 100 mẫu ChartTableViVQA</title>
<style>body{font-family:system-ui,sans-serif;margin:0;background:#f4f4f4}header{position:sticky;top:0;background:#222;color:#fff;padding:8px 14px;z-index:2}
.card{display:flex;gap:16px;background:#fff;margin:12px;padding:12px;border-left:6px solid #bbb}.card.pass{border-left-color:#3a9a5b}.card.fail{border-left-color:#b33}
.card img{max-width:60%;max-height:80vh;object-fit:contain;border:1px solid #ddd}.side{flex:1;font-size:15px}.q{font-weight:600;margin:6px 0}.a{background:#eef;padding:4px 8px;display:inline-block}
.llm{margin:10px 0;padding:6px 8px;background:#fafafa;border:1px solid #e3e3e3}.llm.fail{background:#fff0f0}button{margin-left:8px}</style>
<header>Kiểm 100 mẫu ChartTableViVQA · đạt khi: đáp án đúng VÀ giá trị in thấy được trên ảnh · <span id="cnt"></span>
<button id="exp">Xuất quyết định</button> <label>Nhập: <input type="file" id="imp" accept=".json"></label></header><main id="m"></main>
<script>
const DATA = __DATA__; const KEY = "charttable_check_v1"; let dec = {};
try { dec = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
function save(){ try { localStorage.setItem(KEY, JSON.stringify(dec)); } catch (e) {} cnt(); }
function cnt(){ const n = DATA.filter(d => dec[d.id] && dec[d.id].verdict).length, p = DATA.filter(d => dec[d.id] && dec[d.id].verdict === "pass").length;
  document.getElementById("cnt").textContent = `đã duyệt ${n}/${DATA.length} · đạt ${p}`; }
function render(){ const m = document.getElementById("m"); m.innerHTML = "";
  DATA.forEach((d, i) => { const v = dec[d.id] || {}; const c = document.createElement("div");
    c.className = "card" + (v.verdict ? " " + v.verdict : "");
    const l = d.llm || {};
    c.innerHTML = `<img src="${d.image}" loading="lazy"><div class="side"><div>#${i + 1} · ${d.id} · ${d.kind}</div>
      <div class="q">${d.question}</div><div>Đáp án: <span class="a">${d.answer}</span></div>
      <div class="llm ${l.verdict === "fail" ? "fail" : ""}"><b>LLM judge:</b> ${l.verdict || "(chưa có)"} · đúng nhãn: ${l.label_correct} · in trên ảnh: ${l.printed_on_image}<br>${l.reason || ""}</div>
      <label><input type="radio" name="v${i}" value="pass"> Đạt</label> <label><input type="radio" name="v${i}" value="fail"> Không đạt</label>
      <div><input class="note" placeholder="ghi chú (nếu không đạt: lý do)" style="width:95%;margin-top:6px"></div></div>`;
    if (v.verdict) c.querySelector(`input[value="${v.verdict}"]`).checked = true;
    c.querySelector(".note").value = v.note || "";
    c.querySelectorAll("input[type=radio]").forEach(r => r.onchange = () => { dec[d.id] = {...(dec[d.id] || {}), verdict: r.value}; c.className = "card " + r.value; save(); });
    c.querySelector(".note").oninput = e => { dec[d.id] = {...(dec[d.id] || {}), note: e.target.value}; save(); };
    m.appendChild(c); }); cnt(); }
document.getElementById("exp").onclick = () => { const b = new Blob([JSON.stringify({decisions: dec}, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "charttable_check_decisions.json"; a.click(); };
document.getElementById("imp").onchange = e => { const f = e.target.files[0]; if (!f) return; f.text().then(t => { const j = JSON.parse(t); Object.assign(dec, j.decisions || j); save(); render(); }); };
render();
</script></html>"""


def cmd_review(a) -> None:
    got, errs = load_judgments()
    if errs:
        print(f"CẢNH BÁO: file chấm của LLM có {len(errs)} lỗi; trang vẫn dựng, câu thiếu hiện '(chưa có)'.")
    import base64
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    # Nhúng ảnh (data URI) để trang mở được ở mọi nơi, kể cả khung xem trước của IDE (không đọc được file cạnh trang)
    data = [{**it, "llm": got.get(it["id"]),
             "image": f"data:{mime[Path(it['image']).suffix.lower()]};base64,"
                      + base64.b64encode((WORK / it["image"]).read_bytes()).decode()} for it in items()]
    (WORK / "review.html").write_text(REVIEW_HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                                      encoding="utf-8")
    print(f"ghi {WORK / 'review.html'}: {len(data)} câu")


def cmd_score(a) -> None:
    decl = json.loads(DECL.read_text(encoding="utf-8"))
    dec = json.loads(Path(a.decisions).read_text(encoding="utf-8"))
    dec = dec.get("decisions", dec)
    v = {k: (dec.get(k) or {}).get("verdict") for k in decl["sample"]}
    if any(x not in ("pass", "fail") for x in v.values()):
        sys.exit(f"Còn {sum(x not in ('pass', 'fail') for x in v.values())} câu chưa duyệt.")
    got, _ = load_judgments()
    n_pass = sum(x == "pass" for x in v.values())
    res = {"n": len(v), "pass": n_pass, "rate_percent": round(100 * n_pass / len(v), 1), "threshold_percent": PASS_PERCENT,
           "gate_pass": 100 * n_pass >= PASS_PERCENT * len(v),
           "failed": {k: dec[k].get("note", "") for k, x in v.items() if x == "fail"},
           "llm_vs_human_agree": sum((got.get(k) or {}).get("verdict") == x for k, x in v.items()),
           "decisions_file_sha256": hashlib.sha256(Path(a.decisions).read_bytes()).hexdigest()}
    (WORK / "check_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("QUA: dùng ChartTable trong train." if res["gate_pass"] else "TRƯỢT: bỏ ChartTable khỏi train (khai báo trước).")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("declare", "check", "review"):
        sub.add_parser(name)
    p = sub.add_parser("score")
    p.add_argument("--decisions", required=True)
    a = ap.parse_args()
    {"declare": cmd_declare, "check": cmd_check, "review": cmd_review, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()

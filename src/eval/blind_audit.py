"""Chấm mù kiểm judge trên nhánh can thiệp (scope mục 6.1, khai báo 19/11/2026; phần bổ sung khai báo 22/12/2026).

Mẫu (VisR-Bench tiếng Việt, dev, nhóm short, seed cố định):
  (a) Mọi cặp C4/C5 (s* = 0,45) mà judge chấm đảo đúng/sai, tối đa 40 cặp. Trên dev có 0 cặp: judge chấm C4 và C5
      giống nhau ở cả 168 câu (162 câu hai nhánh trả lời giống hệt từng ký tự), nên (a) rỗng; ghi vào kết quả.
  (b) 30 câu ngẫu nhiên trong nhóm judge chấm C4, C5 giống nhau; mỗi câu lấy dự đoán của một nhánh chọn ngẫu nhiên.
  (c) Bổ sung (22/12/2026, vì (a) rỗng; không thay (a), (b)): 15 cặp B0/C5 và 15 cặp B0/C7 v2 (công thức D, bước 333)
      mà judge chấm đảo, chọn ngẫu nhiên. Đây là hai so sánh phụ đại diện cho crop và LoRA.
Người chấm thấy câu hỏi, đáp án chuẩn, dự đoán; không thấy nhánh, nhãn judge; thứ tự xáo. Cùng (câu hỏi, dự đoán)
chỉ hiện một lần. Không đổi judge hay prompt judge theo kết quả này (scope 6.1).

    python -X utf8 -m src.eval.blind_audit build      # -> results/analysis/blind_audit/index.html + khóa ẩn
    python -X utf8 -m src.eval.blind_audit score <file quyết định .json tải từ trang>
"""

import argparse
import hashlib
import html
import json
import random
import sys
from datetime import date
from pathlib import Path

from src.crop.run_dev import read_jsonl
from src.eval.judge import item_key
from src.eval.stats import JUDGE_SELECTION, load_judge_labels

SEED = 0
FILES = {
    "B0": "results/B0_base/dev_visr_bench_vi.jsonl",
    "C4": "results/C4_havc_en/dev_sweep_s0.45_visr_bench_vi.jsonl",
    "C5": "results/C5_havc_vi/dev_sweep_s0.45_visr_bench_vi.jsonl",
    "C7v2": "results/C7_lora_full/dev_v2_D_step333_visr_bench_vi.jsonl",
}
KEY = Path("results/judge/blind_audit_key.json")  # chứa nhánh và nhãn judge: người chấm KHÔNG mở file này
PAGE = Path("results/analysis/blind_audit/index.html")
RESULT = Path("results/judge/blind_audit_result.json")


def setup():
    jm = json.loads(JUDGE_SELECTION.read_text(encoding="utf-8"))["main_judge"]
    labels = load_judge_labels(jm)
    rows = {b: {r["qid"]: r for r in read_jsonl(Path(p)) if r.get("answer_form") == "short"} for b, p in FILES.items()}
    assert len({len(v) for v in rows.values()}) == 1, "số câu short khác nhau giữa các nhánh"

    def lab(r):
        v = labels.get(item_key(jm, r["question"], r.get("answers") or [r["gold"]], r["pred"]))
        assert v is not None, ("thiếu nhãn judge", r["qid"])
        return int(v)
    return jm, rows, lab


def cmd_build(a):
    jm, rows, lab = setup()
    rng = random.Random(SEED)
    qids = sorted(rows["C4"])
    entries = []  # mỗi entry: một dự đoán thuộc một nhóm mẫu

    def add(group, pair, branch, q):
        r = rows[branch][q]
        entries.append({"group": group, "pair": pair, "branch": branch, "qid": q, "pred": r["pred"], "judge": lab(r)})

    flip45 = [q for q in qids if lab(rows["C4"][q]) != lab(rows["C5"][q])]
    for k, q in enumerate(rng.sample(flip45, min(40, len(flip45)))):
        add("a", f"a{k}", "C4", q); add("a", f"a{k}", "C5", q)
    same45 = [q for q in qids if q not in set(flip45)]
    for q in rng.sample(same45, 30):
        add("b", None, rng.choice(["C4", "C5"]), q)
    for other in ("C5", "C7v2"):
        fl = [q for q in qids if lab(rows["B0"][q]) != lab(rows[other][q])]
        for k, q in enumerate(rng.sample(fl, min(15, len(fl)))):
            add("c", f"c_{other}_{k}", "B0", q); add("c", f"c_{other}_{k}", other, q)

    # gộp (câu hỏi, dự đoán) trùng để người chấm chỉ thấy một lần
    items = {}
    for e in entries:
        iid = hashlib.sha1(f"{SEED}|{e['qid']}|{e['pred']}".encode()).hexdigest()[:10]
        e["item"] = iid
        if iid not in items:
            r = rows[e["branch"]][e["qid"]]
            items[iid] = {"item": iid, "question": r["question"], "answers": r.get("answers") or [r["gold"]],
                          "pred": e["pred"]}
    order = list(items)
    rng.shuffle(order)
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps({"date": date.today().isoformat(), "seed": SEED, "judge_model": jm, "files": FILES,
                               "n_flip_C4_C5": len(flip45), "n_items_shown": len(order), "entries": entries},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(render([items[i] for i in order]), encoding="utf-8")
    g = {k: sum(e["group"] == k for e in entries) for k in "abc"}
    print(f"cặp C4/C5 chấm đảo: {len(flip45)} | dự đoán theo nhóm {g} | hiện {len(order)} mục (sau khi gộp trùng)")
    print(f"trang: {PAGE} | khóa (không mở trước khi chấm xong): {KEY}")


def render(items):
    data = json.dumps(items, ensure_ascii=False)
    return """<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Chấm mù kiểm judge</title>
<style>
:root{--bg:#fafaf9;--card:#fff;--ink:#1c1917;--mute:#57534e;--line:#e7e5e4;--ok:#15803d;--bad:#b91c1c;--unk:#a16207}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--card:#292524;--ink:#f5f5f4;--mute:#a8a29e;--line:#44403c;--ok:#4ade80;--bad:#f87171;--unk:#facc15}}
body{font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink);margin:0}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 20px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
main{max-width:860px;margin:0 auto;padding:16px 20px 80px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:12px 0}
.k{color:var(--mute);font-size:13px;margin-top:6px}.v{white-space:pre-wrap}
.pred{font-weight:600}
.btns{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
button{font:inherit;border:1px solid var(--line);background:transparent;color:var(--ink);border-radius:6px;padding:4px 12px;cursor:pointer}
button.on.correct{border-color:var(--ok);color:var(--ok);font-weight:600}
button.on.wrong{border-color:var(--bad);color:var(--bad);font-weight:600}
button.on.unsure{border-color:var(--unk);color:var(--unk);font-weight:600}
input.note{flex:1;min-width:200px;font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:transparent;color:var(--ink)}
.n{color:var(--mute);font-size:13px}
</style></head><body>
<header><b>Chấm mù kiểm judge</b><span id="prog" class="n"></span>
<label class="n"><input type="checkbox" id="todo"> chỉ hiện câu chưa chấm</label>
<button id="exp">Tải file quyết định (.json)</button></header>
<main>
<div class="card n">Chấm theo cùng tiêu chí với judge: dự đoán <b>đúng</b> nếu nêu đúng nội dung đáp án chuẩn (chấp nhận khác
cách viết, thừa chữ không làm sai nghĩa; câu nhiều ý phải đủ ý). Không biết dự đoán thuộc nhánh nào, không thấy nhãn judge.
Phím tắt cho câu đang trỏ chuột: <b>1</b> đúng, <b>2</b> sai, <b>3</b> không chắc. Quyết định lưu trong trình duyệt; chấm xong bấm
"Tải file quyết định".</div>
<div id="list"></div></main>
<script>
const ITEMS=""" + data + """;
const KEY='blind_audit_v1';
let st=JSON.parse(localStorage.getItem(KEY)||'{}');
const esc=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function save(){localStorage.setItem(KEY,JSON.stringify(st));prog()}
function prog(){const n=ITEMS.filter(i=>st[i.item]&&st[i.item].verdict).length;document.getElementById('prog').textContent=n+' / '+ITEMS.length+' đã chấm'}
function draw(){
 const only=document.getElementById('todo').checked;
 document.getElementById('list').innerHTML=ITEMS.map((it,k)=>{
  const d=st[it.item]||{};if(only&&d.verdict)return'';
  return `<div class="card" data-i="${it.item}"><div class="n">#${k+1}</div>
  <div class="k">Câu hỏi</div><div class="v">${esc(it.question)}</div>
  <div class="k">Đáp án chuẩn</div><div class="v">${it.answers.map(esc).join('<br>— hoặc —<br>')}</div>
  <div class="k">Dự đoán</div><div class="v pred">${esc(it.pred)}</div>
  <div class="btns">${['correct','wrong','unsure'].map(v=>`<button class="${v} ${d.verdict===v?'on':''}" data-v="${v}">${{correct:'Đúng',wrong:'Sai',unsure:'Không chắc'}[v]}</button>`).join('')}
  <input class="note" placeholder="ghi chú (tuỳ chọn)" value="${esc(d.note||'')}"></div></div>`}).join('');
 prog()}
document.getElementById('list').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;
 const id=b.closest('.card').dataset.i;st[id]=Object.assign(st[id]||{},{verdict:b.dataset.v});save();draw()});
document.getElementById('list').addEventListener('change',e=>{if(!e.target.classList.contains('note'))return;
 const id=e.target.closest('.card').dataset.i;st[id]=Object.assign(st[id]||{},{note:e.target.value});save()});
let hover=null;document.getElementById('list').addEventListener('mouseover',e=>{const c=e.target.closest('.card[data-i]');if(c)hover=c.dataset.i});
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'||!hover)return;const v={'1':'correct','2':'wrong','3':'unsure'}[e.key];
 if(v){st[hover]=Object.assign(st[hover]||{},{verdict:v});save();draw()}});
document.getElementById('todo').addEventListener('change',draw);
document.getElementById('exp').addEventListener('click',()=>{const out={date:new Date().toISOString().slice(0,10),n_items:ITEMS.length,
 decisions:ITEMS.map(i=>({item:i.item,verdict:(st[i.item]||{}).verdict||null,note:(st[i.item]||{}).note||''}))};
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));
 a.download='blind_audit_decisions.json';a.click()});
draw();
</script></body></html>"""


def cmd_score(a):
    from src.eval.judge import cohen_kappa
    key = json.loads(KEY.read_text(encoding="utf-8"))
    dec = {d["item"]: d for d in json.loads(Path(a.decisions).read_text(encoding="utf-8"))["decisions"]}
    missing = [e["item"] for e in key["entries"] if not dec.get(e["item"], {}).get("verdict")]
    if missing:
        sys.exit(f"còn {len(set(missing))} mục chưa chấm")
    for e in key["entries"]:
        e["human"] = {"correct": 1, "wrong": 0, "unsure": None}[dec[e["item"]]["verdict"]]
        e["note"] = dec[e["item"]].get("note", "")
    res = {"date": date.today().isoformat(), "judge_model": key["judge_model"], "n_flip_C4_C5": key["n_flip_C4_C5"],
           "groups": {}}
    for g in "abc":
        es = [e for e in key["entries"] if e["group"] == g]
        sure = [e for e in es if e["human"] is not None]
        r = {"n": len(es), "unsure": len(es) - len(sure)}
        if sure:
            r["agreement"] = round(sum(e["human"] == e["judge"] for e in sure) / len(sure), 4)
            if len({e["judge"] for e in sure}) > 1 or len({e["human"] for e in sure}) > 1:
                r["kappa"] = round(cohen_kappa([e["human"] for e in sure], [e["judge"] for e in sure]), 4)
            r["disagreements"] = [{k: e[k] for k in ("qid", "branch", "pred", "judge", "human", "note")}
                                  for e in sure if e["human"] != e["judge"]]
        pairs = {}
        for e in es:
            if e["pair"]:
                pairs.setdefault(e["pair"], []).append(e)
        if pairs:
            # chiều của hiệu (nhánh can thiệp − nhánh so) theo judge và theo người, từng cặp
            agree = n_ok = 0
            for p in pairs.values():
                base, other = (p[0], p[1]) if p[0]["branch"] in ("B0", "C4") else (p[1], p[0])
                if base["human"] is None or other["human"] is None:
                    continue
                n_ok += 1
                agree += (other["judge"] - base["judge"]) == (other["human"] - base["human"])
            r["pairs"] = len(pairs)
            r["pair_direction_same"] = agree
            r["pair_direction_n"] = n_ok
            by = {}
            for p in pairs.values():
                o = [e for e in p if e["branch"] not in ("B0", "C4")][0]["branch"]
                b = [e for e in p if e["branch"] in ("B0", "C4")][0]
                oo = [e for e in p if e is not b][0]
                if b["human"] is None or oo["human"] is None:
                    continue
                d = by.setdefault(o, {"judge_net": 0, "human_net": 0, "n": 0})
                d["judge_net"] += oo["judge"] - b["judge"]
                d["human_net"] += oo["human"] - b["human"]
                d["n"] += 1
            r["net_by_branch"] = by
        res["groups"][g] = r
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({g: {k: v for k, v in r.items() if k != "disagreements"} for g, r in res["groups"].items()},
                     ensure_ascii=False, indent=1))
    print("->", RESULT)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    s = sub.add_parser("score")
    s.add_argument("decisions")
    a = ap.parse_args()
    {"build": cmd_build, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()

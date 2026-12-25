"""Phụ lục 50 mẫu dev của báo cáo tuần 7: so câu trả lời giữa các nhánh (chỉ để quan sát, không dùng để chọn cấu hình).

    python -X utf8 -m src.eval.sample_gallery            # chọn mẫu, dựng ảnh, ghi docs/Bao_cao_Tuan_7_Phu_luc_mau.md

Chọn theo luật và seed cố định, không chọn tay. Ba loại câu bị loại trước khi chọn: câu đang nằm trong bộ chấm mù
(để trang này không lộ phán quyết của judge), câu vừa sửa nhãn, và cặp nhánh chỉ khác nhau do judge
chấm lệch (cùng luật nghiêm và nới của case_atlas.sensitivity). Nhận xét từng câu nằm ở sample_notes_week7.json.
"""

import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from src.crop.run_dev import DATASETS, read_jsonl
from src.data_prep import eval_sets
from src.eval.judge import item_key
from src.eval.score import contains_gold, normalize, strip_diacritics
from src.eval.week7_report_stats import load

SEED = 0
# loại theo nội dung (ảnh biểu ngữ chính trị, không đưa vào tài liệu gửi đi), không theo kết quả; câu vẫn nằm trong dev
SENSITIVE = {"vitextvqa_48909"}
BIG_DOC, BIG_DOC_CAP = "04520097", 5
OUT = Path("docs/Bao_cao_Tuan_7_Phu_luc_mau.md")
IMG = Path("docs/img/mau_tuan_7")
NOTES = Path("src/eval/sample_notes_week7.json")
SHOW = ["B0", "B1a", "R", "C3", "C5", "C6v2", "C7v1", "C7v2"]
ALL = SHOW + ["C4"]
NAMES = {"B0": "B0 (gốc)", "B1a": "B1a (nhiều điểm ảnh)", "R": "R (crop ngẫu nhiên)", "C3": "C3 (ViCrop)",
         "C5": "C5 (HAVC)", "C6v2": "C6 v2 (LoRA 12 layer)", "C7v1": "C7 v1 (LoRA)", "C7v2": "C7 v2 (LoRA)",
         "O": "O (crop đúng vùng đáp án)"}
DS = {"textvqa": "TextVQA", "docvqa": "DocVQA", "vitextvqa": "ViTextVQA", "visr_bench_vi": "VisR-Bench"}
# (khóa, tiêu đề, số mẫu, điều kiện đúng/sai, cặp đối lập để lọc judge lệch)
GROUPS = [
    ("all_ok", "Mọi nhánh đều đúng", 4, {b: 1 for b in ALL}, []),
    ("all_wrong", "Mọi nhánh đều sai", 5, {b: 0 for b in ALL}, []),
    ("crop_wins", "Crop (C5) đúng, LoRA (C7 v2) và model gốc sai", 7, {"C5": 1, "C7v2": 0, "B0": 0}, [("C5", "C7v2"), ("C5", "B0")]),
    ("lora_wins", "LoRA (C7 v2) đúng, crop (C5) và model gốc sai", 7, {"C7v2": 1, "C5": 0, "B0": 0}, [("C7v2", "C5"), ("C7v2", "B0")]),
    ("lora_breaks", "Model gốc đúng, LoRA (C7 v2) làm sai", 6, {"B0": 1, "C7v2": 0}, [("B0", "C7v2")]),
    ("crop_breaks", "Model gốc đúng, crop (C5) làm sai", 5, {"B0": 1, "C5": 0}, [("B0", "C5")]),
    ("havc_over_vicrop", "HAVC (C5) đúng, ViCrop (C3) sai", 5, {"C5": 1, "C3": 0}, [("C5", "C3")]),
    ("vicrop_over_havc", "ViCrop (C3) đúng, HAVC (C5) sai", 3, {"C3": 1, "C5": 0}, [("C3", "C5")]),
    ("v2_over_v1", "LoRA vòng 2 đúng, vòng 1 sai", 4, {"C7v2": 1, "C7v1": 0}, [("C7v2", "C7v1")]),
    ("c6_c7", "C6 v2 và C7 v2 cho kết quả khác nhau", 4, None, [("C6v2", "C7v2")]),
]


# Đánh giá tổng hợp đặt đầu phụ lục; số lấy từ week7_report_stats (cập nhật tay khi số đổi).
SUMMARY = [
    '## Đánh giá rút ra',
    '',
    'Số liệu trên dev (chưa chạy test), % judge chấm đúng; số trong ngoặc là mẫu minh họa ở dưới.',
    '',
    '### Điểm mạnh và điểm yếu của từng phương pháp',
    '',
    '| Phương pháp | Điểm mạnh | Điểm yếu |',
    '|---|---|---|',
    '| **B1a** (gấp đôi điểm ảnh) | VisR-Bench 62,2 so với 51,0 của model gốc; tra đúng dòng bảng, phân biệt một chữ cái (13, 15) | Không giúp ViTextVQA (66,3 so với 66,7); TextVQA chỉ hơn 0,7 điểm |',
    '| **R** (crop ngẫu nhiên, đối chứng) | TextVQA và ViTextVQA vẫn hơn model gốc (78,0; 70,0): chỉ thêm một lần đọc đã có lợi | Gần như không giúp VisR-Bench (52,2); hộp chỉ phủ 30% vùng đáp án |',
    '| **C3** (ViCrop) | Ngang HAVC ở TextVQA (79,3) và DocVQA (90,3) | Kém ở tiếng Việt (ViTextVQA 69,3; VisR-Bench 55,8); hộp phủ 39% vùng đáp án, hay cắt mất tiêu đề, chữ số (35, 36) |',
    '| **C4, C5** (HAVC) | Cao nhất ở ViTextVQA (74,3) và VisR-Bench (64,5); C5 sửa 114 câu, làm hỏng 36; đọc được chữ, logo nhỏ (13, 50) | Cần thêm một lượt lấy attention; yếu ở chữ viết tay (32), lấy nhầm mục liền kề (31); chẩn đoán bằng tiếng Việt (C5) không hơn tiếng Anh (C4) |',
    '| **C6 v1** (LoRA 12 layer) | TextVQA 82,3 so với 75,3; ít tham số hơn C7 ba lần | ViTextVQA 63,0 và VisR-Bench 50,6, không hơn model gốc (66,7; 51,0); câu liệt kê 23,2 so với 31,9, dừng sớm ở 48% số câu; gộp bốn bộ sửa 90 câu, làm hỏng 77 |',
    '| **C6 v2** | TextVQA 81,7 so với 75,3; VisR-Bench 53,8, hơn v1 (50,6); ít tham số hơn C7 ba lần | ViTextVQA 62,0, thấp hơn model gốc (66,7); thấp hơn C7 v2 (19 so với 53 câu) |',
    '| **C7 v1** (LoRA 36 layer) | TextVQA cao nhất (83,3), phần lớn nhờ cách trả lời | Trả lời quá ngắn: câu liệt kê 26,1 so với 31,9; dừng sớm ở 46% số câu |',
    '| **C7 v2** | VisR-Bench 59,0 so với 51,0; sửa 108 câu, làm hỏng 62 | ViTextVQA chỉ bằng model gốc; vẫn dừng sớm ở 25% số câu liệt kê; cụt, bỏ ý, mất chữ số (25, 27, 28); thấp hơn C5 ở tiếng Việt |',
    '| **H** (ghép C5 và C7 v2) | VisR-Bench 64,9, ngang C5 | ViTextVQA 72,0, thấp hơn C5 (74,3); gần như luôn chọn câu của C5 |',
    '',
    '### Nhận xét chung',
    '',
    '- **Phần lớn câu không phụ thuộc cách can thiệp:** trong 1.151 câu dev, 642 câu mọi nhánh đúng và 122 câu mọi nhánh sai.',
    '- **Câu khó chung:** chữ viết tay, chữ rất nhỏ cần đúng dấu, tra ô trong bảng dày (mẫu 6, 7, 9).',
    '- **Vòng 2 hơn vòng 1:** C7 có 62 câu chỉ v2 đúng, 40 câu chỉ v1 đúng.',
    '- **Crop và LoRA đúng ở những câu khác nhau,** nhưng cách ghép đã thử (H) không hơn C5.',
    '- **Judge và nhãn còn nhiễu:** 4,7% nhóm câu trả lời gần giống nhau bị chấm khác; một số mẫu cần xem lại (08, 12, 16, 30, 33, 46).',
]


def judge_noise(a, b, answers):
    """Hai câu trả lời bị chấm khác nhau nhưng thực chất giống nhau (luật nghiêm + nới của case_atlas)."""
    x, y = normalize(a), normalize(b)
    cont = lambda p: any(contains_gold(p, g) for g in answers)
    return x == y or ((x in y or y in x) and ";" not in x + y and cont(a) == cont(b))


def select(V, rows, items):
    ref = rows["B0"]
    audit = {e["qid"] for e in json.loads(Path("results/judge/blind_audit_key.json").read_text(encoding="utf-8"))["entries"]}
    fixed = {f["qid"] for f in json.loads(Path("data/qa/visr_bench_vi_v2_gold_fixes.json").read_text(encoding="utf-8"))["fixes"]}
    rng = random.Random(SEED)
    used, images, chosen, full = set(), set(), [], {}
    big = 0
    for key, title, n, cond, pairs in GROUPS:
        if cond is None:
            match = lambda k: V["C6v2"][k] != V["C7v2"][k]
        else:
            match = lambda k, c=cond: all(V[b][k] == v for b, v in c.items())
        pool = [k for k in ref if match(k)]
        full[key] = (len(pool), Counter(ref[k]["dataset"] for k in pool))
        usable = []
        for k in pool:
            answers = ref[k].get("answers") or [ref[k]["gold"]]
            noisy = any(V[a][k] != V[b][k] and judge_noise(rows[a][k]["pred"], rows[b][k]["pred"], answers) for a, b in pairs)
            if k not in audit and k not in fixed and not noisy:
                usable.append(k)
        # xoay vòng theo bộ; trong VisR xoay vòng theo dạng đáp án
        queues = {}
        for d in DATASETS:
            ks = sorted(k for k in usable if ref[k]["dataset"] == d)
            rng.shuffle(ks)
            forms = [[k for k in ks if ref[k]["answer_form"] == f] for f in ("list", "short", "long")]
            queues[d] = [f[i] for i in range(len(ks)) for f in forms if i < len(f)]
        order = list(DATASETS)
        rng.shuffle(order)
        picked, i = [], 0
        while len(picked) < n and any(queues.values()):
            q = queues[order[i % len(order)]]
            i += 1
            while q:
                k = q.pop(0)
                doc = ref[k]["document_id"].startswith(BIG_DOC)
                if k in used or k in SENSITIVE or items[k]["image"] in images or (doc and big >= BIG_DOC_CAP):
                    continue
                big += doc
                used.add(k)
                images.add(items[k]["image"])
                picked.append(k)
                break
        assert len(picked) == n, (key, len(picked), n)
        chosen += [(key, k) for k in picked]
    assert len(used) == 50 and not used & audit
    return chosen, full


def dashed(draw, box, color, width):
    x0, y0, x1, y1 = box
    for a, b, horizontal, fix in ((x0, x1, True, y0), (x0, x1, True, y1), (y0, y1, False, x0), (y0, y1, False, x1)):
        t = a
        while t < b:
            u = min(t + 5 * width, b)
            draw.line([(t, fix), (u, fix)] if horizontal else [(fix, t), (fix, u)], fill=color, width=width)
            t = u + 3 * width


def render(job):
    path, c3, c5, ev, zoom_box, dest = job
    src = Image.open(path).convert("RGB")
    W, H = src.size
    s = min(620 / W, 860 / H)
    full = src.resize((round(W * s), round(H * s)), Image.LANCZOS)
    d = ImageDraw.Draw(full)
    scaled = lambda b: [v * s for v in b]
    d.rectangle(scaled(c3), outline="#e8710a", width=4)
    d.rectangle(scaled(c5), outline="#2a78d6", width=4)
    for e in ev:
        dashed(d, scaled(e), "#008300", 3)
    x0, y0, x1, y1 = zoom_box
    mx, my = 0.08 * (x1 - x0) + 0.01 * W, 0.08 * (y1 - y0) + 0.01 * H
    crop = src.crop((max(0, round(x0 - mx)), max(0, round(y0 - my)), min(W, round(x1 + mx)), min(H, round(y1 + my))))
    z = min(760 / crop.width, 860 / crop.height)
    crop = crop.resize((max(1, round(crop.width * z)), max(1, round(crop.height * z))), Image.LANCZOS)
    canvas = Image.new("RGB", (full.width + 24 + crop.width, max(full.height, crop.height)), "white")
    canvas.paste(full, (0, 0))
    canvas.paste(crop, (full.width + 24, 0))
    ImageDraw.Draw(canvas).line([(full.width + 11, 0), (full.width + 11, canvas.height)], fill="#c9c8c0", width=2)
    canvas.save(dest, quality=85)


def cell(text):
    t = " / ".join(x.strip() for x in str(text).split("\n") if x.strip()).replace("|", "\\|").replace("<", "&lt;")
    return t if len(t) <= 900 else t[:900] + " […còn nữa]"


def facts(k, V, rows):
    out = []
    r = rows["B0"][k]
    if r["dataset"] == "visr_bench_vi":
        cov = lambda b: f"{100 * rows[b][k]['evidence_coverage']:.0f}%"
        out.append(f"hộp phủ vùng đáp án: C3 {cov('C3')}, C5 {cov('C5')}, crop ngẫu nhiên {cov('R')}")
        out.append("số từ trả lời: đáp án chuẩn {}, B0 {}, C7 v1 {}, C7 v2 {}".format(
            len(r["gold"].split()), *[len(rows[b][k]["pred"].split()) for b in ("B0", "C7v1", "C7v2")]))
    answers = r.get("answers") or [r["gold"]]
    marks = [b for b in SHOW
             if not any(contains_gold(rows[b][k]["pred"], g) for g in answers)
             and any(strip_diacritics(g) != g and contains_gold(strip_diacritics(rows[b][k]["pred"]), strip_diacritics(g)) for g in answers)]
    for label, v in (("chỉ sai ở dấu, bị chấm sai", 0), ("khác dấu nhưng vẫn được chấm đúng", 1)):
        names = [NAMES[b].split(" (")[0] for b in marks if V[b][k] == v]
        if names:
            out.append(f"{label}: " + ", ".join(names))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    V, rows, labels, jm = load()
    items = {it["qid"]: it for d in DATASETS for it in eval_sets.load(d, "dev")}
    orows = {r["qid"]: r for r in read_jsonl(Path("results/O_oracle_crop/dev_visr_bench_vi.jsonl"))}
    V["O"], rows["O"] = {}, orows
    for k, r in orows.items():
        v = labels.get(item_key(jm, r["question"], r.get("answers") or [r["gold"]], r["pred"]))
        if v is not None:
            V["O"][k] = int(v)
    chosen, full = select(V, rows, items)
    notes = json.loads(NOTES.read_text(encoding="utf-8")) if NOTES.exists() else {}
    IMG.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, (_, k) in enumerate(chosen, 1):
        it = items[k]
        ev = it.get("evidence_bbox") or []
        zoom = ([min(e[0] for e in ev), min(e[1] for e in ev), max(e[2] for e in ev), max(e[3] for e in ev)]
                if ev else rows["C5"][k]["bbox"])
        jobs.append((str(it["image"]), rows["C3"][k]["bbox"], rows["C5"][k]["bbox"], ev, zoom, str(IMG / f"{i:02d}.jpg")))
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(render, jobs))

    md = [
        "# Phụ lục báo cáo tuần 7: 50 mẫu dev so câu trả lời giữa các thí nghiệm", "",
        *SUMMARY, "",
        "**Cách đọc.** Ảnh bên trái là cả trang (hoặc cả ảnh): khung **cam** là crop của C3, khung **xanh dương** là crop của "
        "C5, khung **xanh lá nét đứt** là vùng chứa đáp án (chỉ VisR-Bench có). Ảnh bên phải là phóng to vùng đáp án "
        "(VisR-Bench) hoặc vùng crop của C5 (ba bộ còn lại). ✓/✗ là phán quyết của judge. C4 gần như trùng C5 nên không "
        "liệt kê riêng.", "",
        "**Cách chọn.** Mẫu được lấy theo 10 kiểu đúng/sai, chọn ngẫu nhiên có seed trong từng kiểu, xoay vòng qua 4 bộ. "
        "Đã loại trước: câu đang nằm trong bộ chấm mù, câu vừa sửa nhãn, và cặp câu trả lời thực chất giống "
        "nhau nhưng bị judge chấm khác. Một câu có ảnh mang nội dung chính trị nhạy cảm được thay bằng câu kế tiếp. **50 mẫu này để minh họa, không đại diện cho tỉ lệ**: hãy xem số câu của từng kiểu "
        "trên toàn dev (1.151 câu) ở bảng dưới. Các kiểu chồng lên nhau nên tổng không bằng 1.151.", "",
        "| Kiểu | Mẫu ở đây | Trên toàn dev | TextVQA | DocVQA | ViTextVQA | VisR-Bench |", "|---|---|---|---|---|---|---|"]
    for key, title, n, *_ in GROUPS:
        total, c = full[key]
        md.append(f"| {title} | {n} | {total} | " + " | ".join(str(c.get(d, 0)) for d in DATASETS) + " |")
    i = 0
    for key, title, n, *_ in GROUPS:
        md += ["", f"## {title} ({n} trong {full[key][0]} câu)"]
        for k in [q for g, q in chosen if g == key]:
            i += 1
            r = rows["B0"][k]
            golds = list(dict.fromkeys(r.get("answers") or [r["gold"]]))[:5]
            md += ["", f"### Mẫu {i:02d} · {DS[r['dataset']]}", "", f"![Mẫu {i:02d}](img/mau_tuan_7/{i:02d}.jpg)", "",
                   f"**Câu hỏi:** {cell(r['question'])}  ", f"**Đáp án chuẩn:** {cell(' ; '.join(golds))}", "",
                   "| Nhánh | | Câu trả lời |", "|---|---|---|"]
            for b in SHOW + (["O"] if k in V["O"] else []):
                md.append(f"| {NAMES[b]} | {'✓' if V[b][k] else '✗'} | {cell(rows[b][k]['pred'])} |")
            f = facts(k, V, rows)
            if f:
                md += ["", "*Đo được:* " + "; ".join(f) + "."]
            if k in notes:
                md += ["", "**Nhận xét:** " + notes[k]]
            md += ["", f"<sub>qid: {k}</sub>"]
    review = [(i, notes[k]) for i, (_, k) in enumerate(chosen, 1) if "**" in notes.get(k, "")]
    md += ["", "## Các câu nên xem lại nhãn, câu hỏi hoặc phán quyết", "",
           "Danh sách này chưa làm thay đổi nhãn, điểm số hay cách chọn mẫu.", ""] + [f"- **Mẫu {i:02d}.** {t}" for i, t in review]
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("đã ghi", OUT, "| nhận xét:", sum(k in notes for _, k in chosen), "/ 50")
    dump = [{"i": n, "group": g, "qid": k} for n, (g, k) in enumerate(chosen, 1)]
    Path("src/eval/sample_list_week7.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    print({g: full[g][0] for g, *_ in GROUPS})


if __name__ == "__main__":
    main()

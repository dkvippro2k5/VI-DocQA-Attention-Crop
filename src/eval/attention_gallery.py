"""Thẻ trực quan bản đồ attention C3 và C5 (câu hỏi, đáp án, câu trả lời) ở cuối báo cáo tuần 7.

    python -X utf8 -m src.eval.attention_gallery

Mỗi bộ 6 câu dev theo kiểu kết quả (2 chỉ C5 đúng, 2 chỉ C3 đúng, 1 cả hai đúng, 1 cả hai sai), chọn ngẫu
nhiên có seed. Loại như phụ lục mẫu (bộ chấm mù, câu sửa nhãn, ảnh nhạy cảm, cặp bị judge chấm lệch) và
loại câu đã có ở phụ lục hoặc Hình 2, 3. Chạy lại thì phần cuối báo cáo được dựng lại.
"""
import json
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.crop.run_dev import DATASETS
from src.data_prep import eval_sets
from src.eval.sample_gallery import BIG_DOC, SENSITIVE, dashed, judge_noise
from src.eval.week7_report_stats import load

REPORT = Path("docs/Bao_cao_Tuan_7_Do_an_2.md")
IMG = Path("docs/img/attn_tuan_7")
MARK = "<!-- attention-gallery -->"
SEED = 0
NAMES = {"textvqa": "TextVQA", "docvqa": "DocVQA", "vitextvqa": "ViTextVQA", "visr_bench_vi": "VisR-Bench"}
# (nhãn, V[C3], V[C5], số câu mỗi bộ)
KINDS = (("Chỉ C5 đúng", 0, 1, 2), ("Chỉ C3 đúng", 1, 0, 2), ("Cả hai đúng", 1, 1, 1), ("Cả hai sai", 0, 0, 1))
SHOWN = {"textvqa_34665", "04520097db669156861e11f50b026e22_p8_v24", "docvqa_51140", "vitextvqa_41828"}  # Hình 2, 3
# Không đưa vào báo cáo: phiếu khai có thông tin cá nhân, ảnh nội dung chính trị, ảnh chế giễu trẻ em.
# Lọc sau khi xáo để các câu khác ít đổi nhất.
PRIVATE = {"docvqa_6035", "textvqa_39285", "vitextvqa_1494", "vitextvqa_24997"}
GREEN, RED, INK, MUTE, BLUE = "#1a7f37", "#c62828", "#1f1f1f", "#666666", "#2a78d6"
W, PANEL, GAP, PAD = 1400, 670, 20, 20


def font(size, bold=False):
    return ImageFont.truetype(f"C:/Windows/Fonts/segoeui{'b' if bold else ''}.ttf", size)


def wrap(text, f, width, limit):
    lines = []
    for part in str(text).split("\n"):
        cur = ""
        words = []
        for word in part.split():
            while f.getlength(word) > width:  # chuỗi không có dấu cách (vd. dãy số 0 lặp) thì cắt theo ký tự
                cut = next(i for i in range(len(word), 0, -1) if f.getlength(word[:i]) <= width)
                words.append(word[:cut])
                word = word[cut:]
            words.append(word)
        for word in words:
            trial = f"{cur} {word}".strip()
            if f.getlength(trial) <= width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
    if len(lines) > limit:
        lines = lines[:limit]
        lines[-1] += " …"
    return lines


def heat(img, m):
    v = np.clip(m.astype(float) / np.percentile(m.astype(float), 99.5), 0, 1)
    v = np.array(Image.fromarray((v * 255).astype(np.uint8)).resize(img.size, Image.NEAREST)) / 255
    gray = np.array(img.convert("L"), dtype=float)[..., None] / 255
    out = 0.5 * gray + 0.5 * matplotlib.colormaps["Reds"](v)[..., :3]
    return Image.fromarray((out * 255).astype(np.uint8))


def card(no, path, question, gold, branches, ev, dest):
    src = Image.open(path).convert("RGB")
    s = min(PANEL / src.width, 760 / src.height)
    small = src.resize((max(1, round(src.width * s)), max(1, round(src.height * s))), Image.LANCZOS)
    ft, fq, fa = font(21, True), font(27, True), font(22)
    qlines = wrap(question, fq, W - 2 * PAD, 3)
    glines = wrap(f"Đáp án chuẩn: {gold}", fa, W - 2 * PAD, 3)
    alines = [wrap(pred, fa, PANEL - 24, 7) for _, pred, _, _, _ in branches]
    head = 16 + 30 + 36 * len(qlines) + 30 * len(glines) + 14
    foot = 30 * max(map(len, alines)) + 24
    canvas = Image.new("RGB", (W, head + 46 + small.height + foot + PAD), "white")
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, W, head - 8], fill="#f2f4f7")
    y = 12
    d.text((PAD, y), no, font=ft, fill=MUTE)
    y += 32
    for line in qlines:
        d.text((PAD, y), line, font=fq, fill=INK)
        y += 36
    for line in glines:
        d.text((PAD, y), line, font=fa, fill="#0b5a1e")
        y += 30
    for j, (name, _, ok, m, box) in enumerate(branches):
        x = PAD - 10 + j * (PANEL + GAP)
        color = GREEN if ok else RED
        d.rectangle([x, head, x + PANEL - 1, head + 38], fill=color)
        d.text((x + 12, head + 4), f"{name}: {'ĐÚNG' if ok else 'SAI'}", font=ft, fill="white")
        pic = heat(small, m)
        p = ImageDraw.Draw(pic)
        p.rectangle([v * s for v in box], outline=BLUE, width=4)
        for e in ev:
            dashed(p, [v * s for v in e], "#008300", 3)
        canvas.paste(pic, (x + (PANEL - pic.width) // 2, head + 46))
        y = head + 46 + small.height + 10
        d.rectangle([x, y - 4, x + 5, y + 30 * len(alines[j])], fill=color)
        for line in alines[j]:
            d.text((x + 16, y), line, font=fa, fill=INK)
            y += 30
    canvas.save(dest, quality=85)


def pick(V, rows, items):
    ref = rows["B0"]
    skip = SHOWN | SENSITIVE
    skip |= {e["qid"] for e in json.loads(Path("results/judge/blind_audit_key.json").read_text(encoding="utf-8"))["entries"]}
    skip |= {f["qid"] for f in json.loads(Path("data/qa/visr_bench_vi_v2_gold_fixes.json").read_text(encoding="utf-8"))["fixes"]}
    sample = json.loads(Path("src/eval/sample_list_week7.json").read_text(encoding="utf-8"))
    skip |= {e["qid"] for e in sample}
    images = {items[k]["image"] for k in skip if k in items}
    rng, chosen, big = random.Random(SEED), [], 0

    def take(d, label, v3, v5, n, big_cap):
        nonlocal big
        used = {k for _, _, k in chosen}
        pool = sorted(k for k in rows["B0"] if ref[k]["dataset"] == d and V["C3"][k] == v3 and V["C5"][k] == v5
                      and k not in skip and k not in used)
        rng.shuffle(pool)
        got = 0
        for k in pool:
            if got == n:
                break
            answers = ref[k].get("answers") or [ref[k]["gold"]]
            doc = ref[k]["document_id"].startswith(BIG_DOC)
            noisy = v3 != v5 and judge_noise(rows["C3"][k]["pred"], rows["C5"][k]["pred"], answers)
            if k in PRIVATE or items[k]["image"] in {items[x]["image"] for x in PRIVATE | SENSITIVE if x in items} | images or noisy or (doc and big >= big_cap):
                continue
            big += doc
            images.add(items[k]["image"])
            chosen.append((d, label, k))
            got += 1
        return got

    for d in DATASETS:
        for label, v3, v5, n in KINDS:
            assert take(d, label, v3, v5, n, 3) == n, (d, label)
    first = len(chosen)
    # Đợt 2: gấp đôi số câu mỗi kiểu; kiểu nào không đủ câu thì bù bằng kiểu khác (xem vòng lặp dưới).
    for d in DATASETS:
        short = sum(2 * n - take(d, label, v3, v5, 2 * n, 9) for label, v3, v5, n in KINDS)
        for label, v3, v5 in (("Chỉ C5 đúng", 0, 1), ("Cả hai sai", 0, 0), ("Cả hai đúng", 1, 1)):
            if short:
                got = take(d, label, v3, v5, short, 9)
                print("bù", d, label, got)
                short -= got
        assert not short, (d, short)
    return chosen, first


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    V, rows, _, _ = load()
    items = {it["qid"]: it for d in DATASETS for it in eval_sets.load(d, "dev")}
    chosen, first = pick(V, rows, items)
    m3, mh = {}, {}
    for f in Path("results/_shards/c3sweep").glob("maps_shard*.npz"):
        m3.update(np.load(f))
    for f in Path("results/_shards/sweep").glob("maps_shard*.npz"):
        mh.update(np.load(f))
    IMG.mkdir(parents=True, exist_ok=True)
    mark = lambda b, k: "✅" if V[b][k] else "❌"
    cell = lambda t: " ".join(str(t).split()).replace("|", "\\|")
    index = ["| Mẫu | Bộ | Câu hỏi | C3 | C5 |", "|---|---|---|---|---|"]
    body, last = [], None
    for i, (d, label, k) in enumerate(chosen, 1):
        r, it = rows["B0"][k], items[k]
        gold = " ; ".join(list(dict.fromkeys(r.get("answers") or [r["gold"]]))[:4])
        branches = [(name, rows[b][k]["pred"], V[b][k], m, rows[b][k]["bbox"])
                    for b, m, name in (("C3", m3[k], "C3 (ViCrop)"), ("C5", mh[k + "__C5"], "C5 (HAVC)"))]
        card(f"A{i:02d} · {NAMES[d]} · {label}", it["image"], r["question"], gold, branches,
             it.get("evidence_bbox") or [], IMG / f"A{i:02d}.jpg")
        q = cell(r["question"])
        index.append(f"| [A{i:02d}](#a{i:02d}) | {NAMES[d]} | {q if len(q) <= 90 else q[:88] + '…'} | {mark('C3', k)} | {mark('C5', k)} |")
        head = NAMES[d] + (" (đợt 2)" if i > first else "")
        if head != last:
            body += ["", f"### {head}"]
            last = head
        body += ["", f'<a id="a{i:02d}"></a>', "", f"![A{i:02d}: {label}](img/attn_tuan_7/A{i:02d}.jpg)", "",
                 f"<sub>qid: {k}</sub>"]
        print(f"A{i:02d}", d, label, k)
    md = [MARK, "", f"## Phụ lục hình: bản đồ attention của C3 và C5 trên {len(chosen)} câu", "",
          "Mỗi thẻ gồm câu hỏi, đáp án chuẩn, hai bản đồ attention (đỏ), hộp crop (xanh dương), vùng chứa đáp án "
          "(xanh lá, nét đứt; chỉ VisR-Bench có) và câu trả lời của từng nhánh. Thanh xanh là judge chấm đúng, đỏ là sai.", "",
          "Mỗi bộ 18 câu dev (A01–A24 là đợt 1, từ A25 là đợt 2), tỉ lệ 6 chỉ C5 đúng, 6 chỉ C3 đúng, 3 cả hai đúng, "
          "3 cả hai sai; riêng DocVQA đã hết câu hai nhánh khác nhau chưa dùng nên có 2 chỉ C5 đúng, 2 chỉ C3 đúng, 3 cả hai đúng, 11 cả hai sai. Chọn ngẫu nhiên có seed. **Tỉ lệ giữa các kiểu là cố định khi chọn, không phản ánh tỉ lệ trên toàn dev** (Bảng 9). Câu trả lời "
          "dài được rút gọn bằng dấu …; judge chấm trên câu đầy đủ. Câu có ảnh chứa thông tin cá nhân hoặc nội dung nhạy cảm được thay bằng câu kế tiếp.", "", *index, *body]
    raw = REPORT.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n").split(MARK)[0].rstrip() + "\n\n" + "\n".join(md) + "\n"
    REPORT.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


if __name__ == "__main__":
    main()

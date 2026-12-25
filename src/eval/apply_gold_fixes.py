"""Áp các lần sửa đáp án chuẩn (data/qa/visr_bench_vi_v2_gold_fixes.json) vào file kết quả đã chạy.

File kết quả mỗi nhánh lưu bản sao gold/answers lúc chạy; judge và stats đọc gold từ đó. Sửa nhãn thì chỉ thay
gold/answers của đúng câu đó (dự đoán giữ nguyên), ghi trường gold_fixed. Sau đó nhãn judge cũ không còn khớp khóa
(khóa gồm đáp án chuẩn), nên stats sẽ dừng ở câu này cho tới khi chấm judge lại (judge pack + judge_local).

    python -X utf8 -m src.eval.apply_gold_fixes            # áp vào results/*/{dev,test}*visr_bench_vi*.jsonl
"""

import json
import sys
import unicodedata
from pathlib import Path

FIXES = Path("data/qa/visr_bench_vi_v2_gold_fixes.json")
QA = Path("data/qa/visr_bench_vi_v2.jsonl")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    fixes = json.loads(FIXES.read_text(encoding="utf-8"))["fixes"]
    qa = {json.loads(l)["qid"]: json.loads(l) for l in QA.read_text(encoding="utf-8").split("\n") if l.strip()}
    new_gold = {f["qid"]: unicodedata.normalize("NFC", qa[f["qid"]]["answer"]) for f in fixes}
    for f in fixes:
        assert f["new"] in new_gold[f["qid"]], f"{f['qid']}: nhãn trong {QA} chưa được sửa"
    changed = {}
    for p in sorted(Path("results").rglob("*visr_bench_vi*.jsonl")):
        if p.name.endswith("_judge.jsonl") or {"superseded", "_shards", "lora_probe"} & set(p.parts):
            # lora_probe: loss teacher forcing đã tính trên gold cũ, đổi gold trong file sẽ lệch với số liệu
            continue
        lines = p.read_text(encoding="utf-8").split("\n")
        n = 0
        for i, l in enumerate(lines):
            if not l.strip():
                continue
            r = json.loads(l)
            q = r.get("qid")
            if q in new_gold and r.get("gold") != new_gold[q]:
                r["gold"], r["answers"] = new_gold[q], [new_gold[q]]
                r["gold_fixed"] = FIXES.name
                lines[i] = json.dumps(r, ensure_ascii=False)
                n += 1
        if n:
            p.write_text("\n".join(lines), encoding="utf-8")
            changed[p.as_posix()] = n
    print(json.dumps(changed, ensure_ascii=False, indent=1))
    print(f"{len(changed)} file, {sum(changed.values())} dòng")


if __name__ == "__main__":
    main()

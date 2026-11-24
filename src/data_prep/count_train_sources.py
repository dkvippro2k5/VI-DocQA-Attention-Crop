"""Đếm dữ liệu train ứng viên cho C6/C7 (scope mục 7.2; thêm ChartTableViVQA theo quyết định 23/11/2026).

Chỉ đếm và phân loại, chưa chọn mẫu. Với mỗi bộ: số câu, số ảnh, độ dài đáp án (số từ), tỉ lệ đáp án có dấu,
loại câu (theo nhãn của bộ, hoặc luật đơn giản khi bộ không có nhãn), và kiểm trùng ảnh với tập đánh giá.

Luật "tra ô" cho ChartTableViVQA (bộ không có nhãn loại câu; đáp án thường kèm đơn vị, ví dụ "3550,7 nghìn tấn."):
đáp án có số thì tính là tra ô khi mọi số trong đáp án đều có trong các ô (bảng) hoặc dữ liệu (biểu đồ), ngược lại là
kết quả tính hoặc loại khác; đáp án không có số thì tra ô khi khớp hoặc nằm trong chữ của các ô. Đây là xấp xỉ để ước
lượng, không phải nhãn. Lưu ý dữ liệu biểu đồ là số liệu gốc, số đọc trên ảnh có thể không hiện đủ.

Luật chặt (24/11/2026, `lookup_strict`, dùng để chọn câu train): đáp án có đúng một số, số đó có trong ô, đáp án ≤ 8 từ, và
câu hỏi không có từ chỉ so sánh, đếm, tính, diễn giải (NOT_LOOKUP). Luật cũ tính cả "năm nào thấp nhất", "nội dung gì".

Chạy từ gốc repo: python -X utf8 -m src.data_prep.count_train_sources [--mtvqa-vi-train N_CÂU:N_ẢNH]
Ghi data/processed/train_sources_count.json.
"""

import argparse
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

RAW = Path("data/raw")
VI_MARKS = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")


def nfc(s) -> str:
    return unicodedata.normalize("NFC", str(s or "")).strip()


def words(s) -> int:
    return len(re.findall(r"\w+", nfc(s)))


def has_dia(s) -> bool:
    return any(c in VI_MARKS for c in nfc(s).lower())


def norm(s) -> str:
    s = nfc(s).lower()
    s = re.sub(r"[\s]+", " ", s)
    return s.strip(" .,:;!?\"'")


def summarize(name, qs, n_images, types=None, extra=None):
    """qs: danh sách đáp án (mỗi câu một đáp án chính)."""
    w = [words(a) for a in qs]
    out = {"questions": len(qs), "images": n_images,
           "answer_words_median": statistics.median(w) if w else None,
           "answer_words_p90": sorted(w)[int(0.9 * len(w))] if w else None,
           "answer_le5_words": round(sum(x <= 5 for x in w) / max(len(w), 1), 3),
           "answer_has_diacritic": round(sum(has_dia(a) for a in qs) / max(len(qs), 1), 3)}
    if types is not None:
        out["types"] = dict(Counter(types).most_common())
    if extra:
        out.update(extra)
    print(f"\n== {name}")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def eval_image_ids() -> set:
    """Ảnh ViTextVQA đã lấy vào dev/test của thiết kế 2 × 2 (data/qa/public/vitextvqa.jsonl, document_id = image_id)."""
    p = Path("data/qa/public/vitextvqa.jsonl")
    return {json.loads(l)["document_id"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


NOT_LOOKUP = re.compile(
    r"nhất|chênh lệch|khác biệt|so với|so sánh|tăng|giảm|tổng|trung bình|gấp|hơn|kém|có bao nhiêu|nội dung|thể hiện|xu hướng|"
    r"bao nhiêu (năm|tháng|vùng|nước|quốc gia|loại|nhóm|mặt hàng|tỉnh)|đơn vị|mấy|nhận xét|tốc độ|trở lên|trên \d|dưới \d|"
    r"từ năm .* đến|giai đoạn|năm nào|những|liệt kê|lớn|vượt|ít|nhiều")


def is_strict_lookup(question: str, answer: str, cell_nums: set) -> bool:
    nums = re.findall(r"\d+(?:[.,]\d+)*", nfc(answer))
    return len(nums) == 1 and nums[0] in cell_nums and words(answer) <= 8 and not NOT_LOOKUP.search(nfc(question).lower())


def vitextvqa():
    d = RAW / "vitextvqa"
    res = {}
    ev = eval_image_ids()
    split_imgs = {}
    for s in ("train", "dev", "test_gt"):
        j = json.loads((d / f"ViTextVQA_{s}.json").read_text(encoding="utf-8"))
        split_imgs[s] = {str(i["id"]) for i in j["images"]}
        if s == "test_gt":
            continue
        anns = j["annotations"]
        res[s] = summarize(f"ViTextVQA {s}", [a["answers"][0] for a in anns], len(j["images"]), extra={
            "images_in_eval_2x2": len(split_imgs[s] & ev),
            "images_shared_with_test_split": len(split_imgs[s] & split_imgs.get("test_gt", set()))})
    res["overlap"] = {"train_dev": len(split_imgs["train"] & split_imgs["dev"]),
                      "train_test": len(split_imgs["train"] & split_imgs["test_gt"]),
                      "dev_test": len(split_imgs["dev"] & split_imgs["test_gt"]),
                      "eval_2x2_images": len(ev), "eval_2x2_from_test_split": len(ev & split_imgs["test_gt"])}
    print("ViTextVQA trùng ảnh:", res["overlap"])
    return res


def viinfographic():
    rows = json.loads((RAW / "viinfographicvqa/data/single_train.json").read_text(encoding="utf-8"))
    test = json.loads((RAW / "viinfographicvqa/data/single_test.json").read_text(encoding="utf-8"))
    res = {"all": summarize("ViInfographicVQA single_train (tất cả)", [r["answer"] for r in rows],
                            len({r["image_path"] for r in rows}), [r["answer_source"] for r in rows],
                            {"image_overlap_single_test": len({r["image_path"] for r in rows} & {r["image_path"] for r in test})})}
    keep = [r for r in rows if r["answer_source"] in ("image-span", "multi-span")]
    res["image_or_multi_span"] = summarize("ViInfographicVQA single_train, image-span + multi-span", [r["answer"] for r in keep],
                                           len({r["image_path"] for r in keep}), [str(r["element"]) for r in keep],
                                           {"by_image_type": dict(Counter(r["image_type"] for r in keep).most_common())})
    img = [r for r in rows if r["answer_source"] == "image-span"]
    res["image_span"] = summarize("ViInfographicVQA single_train, chỉ image-span", [r["answer"] for r in img],
                                  len({r["image_path"] for r in img}))
    return res


def charttable():
    d = RAW / "charttablevivqa"
    res = {}
    for kind in ("chart", "table"):
        rows = json.loads((d / f"{kind}.json").read_text(encoding="utf-8"))
        qs, lab, strict, strict_imgs = [], [], 0, set()
        for r in rows:
            if kind == "table":
                cells = list(r["columns"]) + [v for row in r["rows"] for v in row.values()]
            else:
                cells = [v for row in r["data"] for v in row]
            cn = {norm(c) for c in cells if norm(c)}
            cell_nums = {n for c in cells for n in re.findall(r"\d+(?:[.,]\d+)*", nfc(c))}
            blob = " | ".join(norm(c) for c in cells)
            for q in r["qa"]:
                a = norm(q["answer"])
                nums = re.findall(r"\d+(?:[.,]\d+)*", nfc(q["answer"]))
                qs.append(q["answer"])
                if is_strict_lookup(q["question"], q["answer"], cell_nums):
                    strict += 1
                    strict_imgs.add(r["document_id"])
                # Đáp án thường kèm đơn vị ("3550,7 nghìn tấn."): tính là tra ô khi mọi số trong đáp án có trong các ô
                # (không phải kết quả tính); đáp án không có số thì tra ô khi khớp / nằm trong chữ của các ô.
                if nums:
                    lab.append("lookup_number" if all(n in cell_nums for n in nums) else "computed_or_other")
                else:
                    lab.append("lookup_text" if a and (a in cn or a in blob) else "text_other")
        res[kind] = summarize(f"ChartTableViVQA {kind}", qs, len(rows), lab,
                              {"lookup_strict": strict, "lookup_strict_images": len(strict_imgs)})
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mtvqa-vi-train", default=None, help="số câu:số ảnh tiếng Việt của MTVQA train nếu đã đếm")
    a = ap.parse_args()
    out = {"date": "2026-11-23", "vitextvqa": vitextvqa(), "viinfographicvqa": viinfographic(), "charttablevivqa": charttable()}
    if a.mtvqa_vi_train:
        q, i = a.mtvqa_vi_train.split(":")
        out["mtvqa_vi_train"] = {"questions": int(q), "images": int(i), "source": "đếm qua datasets-server / card"}
    p = Path("data/processed/train_sources_count.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nghi", p)


if __name__ == "__main__":
    main()

"""Kiểm định theo tài liệu cho vòng LoRA v2 trên dev (phân tích độ nhạy, Codex nêu 13/12/2026; không dùng để chọn).

Câu cùng tài liệu không độc lập. Ở dev, chỉ VisR-VI có cụm (251 câu / 8 tài liệu, một tài liệu 103 câu); ViTextVQA,
TextVQA, DocVQA mỗi câu một ảnh nên cụm = câu. Với 8 cụm, bootstrap theo tài liệu không đáng tin, nên báo cáo thêm:
  - kiểm định đảo dấu chính xác theo tài liệu (2^8 tổ hợp; thống kê = tổng hiệu số câu đúng của cả tài liệu);
  - bảng theo từng tài liệu và kết quả khi bỏ lần lượt từng tài liệu.
Tiêu chí tiếng Việt = trung bình độ chính xác của ViTextVQA và VisR (scope 8.1). Bootstrap của tiêu chí này lấy mẫu
lại phân tầng: ViTextVQA theo câu, VisR theo tài liệu.
Chạy: python -m src.lora.v2_cluster_stats  →  results/stats/lora_v2_cluster.json
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

C7 = Path("results/C7_lora_full")
TAGS = {"B0": None, "v1_829": "step829", "D333": "v2_D_step333", "D667": "v2_D_step667", "D1000": "v2_D_step1000",
        "DT333": "v2_DT_step333", "DT667": "v2_DT_step667", "DT1000": "v2_DT_step1000"}
COMPARE = [("D333", "v1_829"), ("D333", "B0"), ("v1_829", "B0")] + \
          [(t, "v1_829") for t in ("D667", "D1000", "DT333", "DT667", "DT1000")]
N_BOOT, SEED = 10000, 0


def judge(tag, d):
    p = Path(f"results/B0_base/dev_{d}_judge.jsonl") if tag is None else C7 / f"dev_{tag}_{d}_judge.jsonl"
    return {x["qid"]: int(x["judge"]) for x in map(json.loads, p.read_text(encoding="utf-8").splitlines())}


def docs(d):
    p = C7 / f"dev_step829_{d}.jsonl"
    return {x["qid"]: x["document_id"] for x in map(json.loads, p.read_text(encoding="utf-8").splitlines())}


def sign_flip(doc_sums):
    """p hai phía chính xác: đổi dấu tổng hiệu của từng tài liệu, đếm tổ hợp có |tổng| ≥ quan sát."""
    obs = abs(sum(doc_sums))
    hits = sum(abs(sum(s * v for s, v in zip(signs, doc_sums))) >= obs - 1e-9
               for signs in itertools.product((1, -1), repeat=len(doc_sums)))
    return hits / 2 ** len(doc_sums)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(SEED)
    J = {(n, d): judge(t, d) for n, t in TAGS.items() for d in ("vitextvqa", "visr_bench_vi")}
    vdoc = docs("visr_bench_vi")
    vq = sorted(vdoc)
    tq = sorted(J[("B0", "vitextvqa")])
    udocs = sorted(set(vdoc.values()), key=lambda u: -sum(1 for q in vq if vdoc[q] == u))
    out = {"note": "phân tích độ nhạy theo tài liệu, chỉ dev, không dùng để chọn", "n_boot": N_BOOT, "seed": SEED,
           "visr_docs": {u[:8]: sum(1 for q in vq if vdoc[q] == u) for u in udocs}, "comparisons": []}
    print("VisR: số câu theo tài liệu", out["visr_docs"])
    for b, a in COMPARE:
        dv = {u: np.array([J[(b, "visr_bench_vi")][q] - J[(a, "visr_bench_vi")][q] for q in vq if vdoc[q] == u])
              for u in udocs}
        dt = np.array([J[(b, "vitextvqa")][q] - J[(a, "vitextvqa")][q] for q in tq])
        sums = np.array([dv[u].sum() for u in udocs]); cnts = np.array([len(dv[u]) for u in udocs])
        # bootstrap theo tài liệu cho VisR; phân tầng cho tiêu chí tiếng Việt
        pick = rng.integers(0, len(udocs), size=(N_BOOT, len(udocs)))
        visr_bs = sums[pick].sum(1) / cnts[pick].sum(1)
        vt_bs = dt[rng.integers(0, len(dt), size=(N_BOOT, len(dt)))].mean(1)
        vi_bs = (visr_bs + vt_bs) / 2
        ci = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
        pb = lambda x: round(min(1.0, 2 * (min((x <= 0).sum(), (x >= 0).sum()) + 1) / (N_BOOT + 1)), 4)
        visr_diff = sums.sum() / cnts.sum()
        loo = {u[:8]: round(float((sums.sum() - s) / (cnts.sum() - c)), 4) for u, s, c in zip(udocs, sums, cnts)}
        r = {"B": b, "A": a,
             "visr": {"diff": round(float(visr_diff), 4), "ci95_doc_bootstrap": ci(visr_bs), "p_doc_bootstrap": pb(visr_bs),
                      "p_sign_flip_exact": round(sign_flip(list(sums)), 4),
                      "per_doc": {u[:8]: {"n": int(c), "up": int((dv[u] > 0).sum()), "down": int((dv[u] < 0).sum())}
                                  for u, c in zip(udocs, cnts)},
                      "docs_up_down_tie": [int((sums > 0).sum()), int((sums < 0).sum()), int((sums == 0).sum())],
                      "leave_one_doc_out_diff": loo},
             "vitextvqa": {"diff": round(float(dt.mean()), 4), "ci95_bootstrap": ci(vt_bs), "p_bootstrap": pb(vt_bs)},
             "vi_mean": {"diff": round(float((visr_diff + dt.mean()) / 2), 4), "ci95_stratified": ci(vi_bs),
                         "p_stratified": pb(vi_bs)}}
        out["comparisons"].append(r)
        print(f"\n{b} − {a}")
        print(f"  VisR   {r['visr']['diff']:+.3f}  CI95 theo tài liệu {r['visr']['ci95_doc_bootstrap']}  "
              f"p_boot={r['visr']['p_doc_bootstrap']}  p_đảo_dấu={r['visr']['p_sign_flip_exact']}  "
              f"tài liệu lên/xuống/hòa={r['visr']['docs_up_down_tie']}")
        print("         theo tài liệu (n: lên/xuống):",
              "  ".join(f"{k}({v['n']}): +{v['up']}/-{v['down']}" for k, v in r["visr"]["per_doc"].items()))
        print("         bỏ từng tài liệu:", " ".join(f"{k}:{v:+.3f}" for k, v in loo.items()))
        print(f"  ViTextVQA {r['vitextvqa']['diff']:+.3f}  CI95 {r['vitextvqa']['ci95_bootstrap']}  p={r['vitextvqa']['p_bootstrap']}")
        print(f"  TB tiếng Việt {r['vi_mean']['diff']:+.4f}  CI95 phân tầng {r['vi_mean']['ci95_stratified']}  "
              f"p={r['vi_mean']['p_stratified']}")
    Path("results/stats").mkdir(parents=True, exist_ok=True)
    Path("results/stats/lora_v2_cluster.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

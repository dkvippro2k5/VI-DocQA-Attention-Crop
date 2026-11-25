"""Chẩn đoán HAVC trên dev VisR-Bench: lưu bản đồ và độ nhạy gradient của TỪNG head, để giải thích kết quả C4, C5.

Không phải nhánh mới và không chọn cấu hình: C4, C5 giữ nguyên siêu tham số theo paper (scope mục 6.2). Phần này chỉ trả lời
"vì sao hộp crop sai", nên chỉ dùng dev và đọc kết quả như quan sát (các quy tắc được thử sau khi đã thấy số dev).

Câu hỏi:
  1. Có head nào định vị tốt hơn head được chọn không? Trần head tốt nhất (nhìn khung bằng chứng, nên chỉ là cận trên):
     trong các expert head, và trong cả 36 × 16 head của LLM.
  2. Entropy, gradient hay cả hai mới có ích khi chọn head?
  3. Nhân gradient vào bản đồ (kiểu ViCrop grad_att) có hơn chỉ dùng gradient để xếp head không?
  4. Lấy gradient theo vài token trả lời đầu (không chỉ token đầu tiên y*) có khác không?

`run` (GPU): mỗi câu, sau prefill N−1 token không gradient, chạy từng token sinh (token cuối của đầu vào rồi các token trả
lời, giải mã tham lam, tối đa ANSWER_TOKENS, dừng ở token kết thúc), mỗi bước có gradient riêng trên đồ thị một token như
src/crop/havc.py. Bước 0 phải trùng HAVC của lượt sweep: lệnh tự so y* và danh sách head với dev_sweep của C5.
Lưu mỗi câu một file results/_shards/dump/<qid>.npz (tiếp tục khi bị ngắt):
  a0, ag0      bản đồ attention / attention × max(0, gradient) ở bước 0, các expert head (hợp của C4 và C5)
  am, agm      trung bình attention / tổng attention × max(0, gradient) qua các token trả lời (cùng các head)
  (bản đồ lưu float16 sau khi chia cho cực đại của head; cực đại ở *_scale)
  G            độ nhạy từng head từng bước (bước, 36, 16); y: token; cov0, ins0, peak0, cov_ag0, ins_ag0: phủ bằng chứng của
               hộp từ từng head riêng ở ba kích thước, với bản đồ a0 và ag0, cho mọi head.

Chạy (từ gốc repo):
    python -m src.crop.dump_heads run --shard 0 --nshard 2          # GPU; notebooks/havc_dump_heads.ipynb
    python -X utf8 -m src.crop.dump_heads analyze                     # máy local, không GPU
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.crop import havc
from src.crop.run_dev import HEAD_FILES, SHARDS, SIZES, out_path, read_jsonl
from src.crop.vicrop_relatt import bbox_from_att_map

VISR = "visr_bench_vi"
DUMP = SHARDS / "dump"
ANSWER_TOKENS = 8
N_LAYER_HEADS = 16


def side_px(size, image_size):
    W, H = image_size
    return size * (W * H) ** 0.5


def coverage_fast(box, ev):
    """Như run_dev.coverage, trả về (tỉ lệ diện tích, phủ trọn)."""
    x0, y0, x1, y1 = box
    tot = ins = 0.0
    full = True
    for a0, b0, a1, b1 in ev:
        area = max(0, a1 - a0) * max(0, b1 - b0)
        w = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
        tot, ins, full = tot + area, ins + w, full and w >= area - 1e-6
    return (ins / tot if tot else 0.0), bool(full)


def head_steps(model, inp, n_steps, eos_ids):
    """Chạy từng token trả lời có gradient (không sinh đáp án đầy đủ). Trả về (danh sách bước, y): mỗi bước có
    a, ag (tensor CPU float32, (L, H, n_vis)), G (L, H). Bước 0 = token cuối của đầu vào, như havc._attn_rows_incremental."""
    import torch
    ids, mask = inp["input_ids"], inp["attention_mask"]
    n = ids.shape[1]
    dev = ids.device
    vis = (ids[0] == model.config.image_token_id).nonzero().flatten()
    pos = model.model.compute_3d_position_ids(
        input_ids=ids, image_grid_thw=inp["image_grid_thw"], video_grid_thw=None, inputs_embeds=None,
        attention_mask=mask, past_key_values=None, mm_token_type_ids=inp["mm_token_type_ids"])
    assert pos is not None and pos.shape[-1] == n
    pre = {k: v[:, :-1] if v.dim() == 2 and tuple(v.shape) == (1, n) else v for k, v in inp.items()}
    with torch.no_grad():
        cache = model(**pre, position_ids=pos[..., :-1], use_cache=True).past_key_values
    hook = model.get_input_embeddings().register_forward_hook(lambda m_, i, o: o.requires_grad_(True))
    steps, ys, tok = [], [], ids[:, -1:]
    try:
        for t in range(n_steps):
            cur = n - 1 + t
            p = pos[..., -1:] + t  # chữ nối sau prompt: ba chiều vị trí tăng một mỗi token
            m = torch.cat([mask, torch.ones((1, t), dtype=mask.dtype, device=dev)], 1)
            with torch.enable_grad():
                out = model(input_ids=tok, attention_mask=m, position_ids=p, past_key_values=cache, use_cache=True,
                            cache_position=torch.tensor([cur], device=dev), output_attentions=True)
                logp = out.logits[0, -1].float().log_softmax(-1)
                y = int(logp.argmax())
                grads = torch.autograd.grad(logp[y] * havc.GRAD_SCALE, list(out.attentions))
            a, ag, g = [], [], []
            for at, gr in zip(out.attentions, grads):
                aq = at[0, :, -1, vis.to(at.device)].detach().float()
                gq = gr[0, :, -1, vis.to(gr.device)].float() / havc.GRAD_SCALE
                w = aq * gq.clamp(min=0)
                a.append(aq.cpu()), ag.append(w.cpu()), g.append(w.sum(-1).cpu())
            for layer in cache.layers:  # KV của token vừa thêm: cắt khỏi đồ thị, giữ giá trị
                layer.keys, layer.values = layer.keys.detach(), layer.values.detach()
            if y in eos_ids and steps:
                break
            steps.append((torch.stack(a), torch.stack(ag), torch.stack(g)))
            ys.append(y)
            tok = torch.tensor([[y]], device=dev)
            del out, grads, logp
            if y in eos_ids:
                break
    finally:
        hook.remove()
    return steps, ys


def pack_maps(x):
    """(K, gh, gw) -> float16 đã chia cực đại từng head, và cực đại."""
    sc = x.reshape(len(x), -1).max(1)
    return (x / np.maximum(sc, 1e-30)[:, None, None]).astype(np.float16), sc.astype(np.float32)


def all_head_metrics(maps, image_size, ev):
    """maps (576, gh, gw). Trả về cov (576, 3), inside (576, 3), peak-in-evidence (576,)."""
    n = len(maps)
    cov, ins, peak = np.zeros((n, len(SIZES)), np.float32), np.zeros((n, len(SIZES)), bool), np.zeros(n, bool)
    W, H = image_size
    gh, gw = maps.shape[1:]
    for k, m in enumerate(maps):
        i, j = np.unravel_index(m.argmax(), m.shape)
        cx, cy = (j + .5) * W / gw, (i + .5) * H / gh
        peak[k] = any(a0 <= cx <= a1 and b0 <= cy <= b1 for a0, b0, a1, b1 in ev)
        for s, size in enumerate(SIZES):
            cov[k, s], ins[k, s] = coverage_fast(bbox_from_att_map(m, image_size, side_px(size, image_size)), ev)
    return cov, ins, peak


def cmd_run(a):
    import unicodedata
    from PIL import Image
    from src.data_prep import eval_sets
    from src.crop.run_dev import Runner, load_heads
    from src.vlm.prompts import answer_suffix
    run, heads = Runner(), load_heads()
    union = sorted(set().union(*heads.values()))
    sweep = {r["qid"]: r for r in read_jsonl(out_path("C5", VISR, SIZES[1]))}
    items = [it for it in eval_sets.load(VISR, "dev") if it.get("evidence_bbox")]
    assert all(it["split"] == "dev" for it in items), "chỉ chạy dev"
    items = [it for k, it in enumerate(items[:a.limit]) if k % a.nshard == a.shard]
    gen = getattr(run.model, "generation_config", None)
    eos = getattr(gen, "eos_token_id", None)
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    DUMP.mkdir(parents=True, exist_ok=True)
    t0, n_ok, n_diff = time.time(), 0, []
    print(f"shard {a.shard}/{a.nshard}: {len(items)} câu, đã xong {sum((DUMP / (it['qid'] + '.npz')).exists() for it in items)}", flush=True)
    for n, it in enumerate(items, 1):
        f = DUMP / f"{it['qid']}.npz"
        if f.exists():
            continue
        img = Image.open(it["image"]).convert("RGB")
        q = unicodedata.normalize("NFC", it["question"]) + answer_suffix(VISR)
        run.reset_peak()
        inp = havc.build_inputs(run.processor, img, q, run.model.device)
        _, gh2, gw2 = inp["image_grid_thw"][0].tolist()
        grid = (gh2 // 2, gw2 // 2)
        steps, ys = head_steps(run.model, inp, a.tokens, eos)
        L, H = steps[0][0].shape[:2]
        A = np.stack([s[0].numpy() for s in steps]).reshape(len(steps), L, H, *grid)   # (T, L, H, gh, gw)
        AG = np.stack([s[1].numpy() for s in steps]).reshape(len(steps), L, H, *grid)
        G = np.stack([s[2].numpy() for s in steps])
        ev = it["evidence_bbox"]
        cov0, ins0, peak0 = all_head_metrics(A[0].reshape(-1, *grid), img.size, ev)
        cova, insa, _ = all_head_metrics(AG[0].reshape(-1, *grid), img.size, ev)
        idx = np.array([l * H + h for l, h in union])
        flat = lambda x: x.reshape(L * H, *grid)
        arr = {}
        for key, m in (("a0", flat(A[0])), ("ag0", flat(AG[0])), ("am", flat(A.mean(0))), ("agm", flat(AG.sum(0)))):
            arr[key], arr[key + "_scale"] = pack_maps(m[idx].astype(np.float32))
        # khớp với lượt sweep: cùng y* và cùng 8 head khi gộp theo HAVC
        maps = {h: A[0][h] for h in union}
        gr = {h: float(G[0][h]) for h in union}
        _, info = havc.guidance_map(maps, gr, heads["C5"])
        ref = sweep.get(it["qid"])
        same = None if ref is None else (ys[0] == ref["first_token"], info["top_heads"] == ref["top_heads"])
        if same is not None and not all(same):
            n_diff.append((it["qid"], same))
        n_ok += 1
        np.savez_compressed(f.with_suffix(".tmp.npz"), **arr, G=G.astype(np.float32), y=np.array(ys), heads=np.array(union),
                            grid=np.array(grid), image_size=np.array(img.size), cov0=cov0, ins0=ins0, peak0=peak0,
                            cov_ag0=cova, ins_ag0=insa,
                            same_as_sweep=np.array([-1, -1] if same is None else [int(x) for x in same]))
        f.with_suffix(".tmp.npz").replace(f)
        if n % 10 == 0 or n <= 2:
            el = time.time() - t0
            print(f"[{a.shard}] {n}/{len(items)} | {el / n_ok:.1f} s/câu | đỉnh {run.peak_gb()} GB | bước {len(steps)} | "
                  f"khác sweep {len(n_diff)}", flush=True)
    print(f"[{a.shard}] xong: {n_ok} câu mới, khác lượt sweep (y*, top-8 head): {len(n_diff)} {n_diff[:3]}", flush=True)


# ---------- phân tích offline ----------

def sign_counts(diff, docs):
    """diff (kích thước, câu, 2) -> mỗi kích thước một chuỗi 'hơn-kém (phủ trung bình), hơn-kém (phủ trọn)' đếm theo tài liệu."""
    out = []
    for d in diff:
        m = np.array([d[docs == x].mean(0) for x in sorted(set(docs))])
        out.append(", ".join(f"{(m[:, k] > 1e-9).sum()}-{(m[:, k] < -1e-9).sum()}" for k in range(2)))
    return out


def cmd_analyze(a):
    from src.data_prep import eval_sets
    items = {it["qid"]: it for it in eval_sets.load(VISR, "dev") if it.get("evidence_bbox")}
    heads = {b: [tuple(h) for h in json.loads(Path(p).read_text(encoding="utf-8"))["heads"]] for b, p in HEAD_FILES.items()}
    recs = []
    for f in sorted(DUMP.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        recs.append((f.stem, {k: z[k] for k in z.files}))
    print(f"{len(recs)} câu; khác sweep (y*): {sum(r[1]['same_as_sweep'][0] == 0 for r in recs)}, "
          f"(top-8): {sum(r[1]['same_as_sweep'][1] == 0 for r in recs)}, không có sweep để so: "
          f"{sum(r[1]['same_as_sweep'][0] < 0 for r in recs)}")
    short = [(q, r) for q, r in recs if items[q]["answer_form"] == "short"]
    if not short:
        return

    def rule_maps(r, rule):
        """Trả về bản đồ hướng dẫn của một quy tắc chọn (chỉ dùng head C5 trừ khi ghi khác)."""
        un = [tuple(h) for h in r["heads"]]
        pos = {h: i for i, h in enumerate(un)}
        hs = heads["C5"]
        sc = {k: r[k].astype(float) * r[k + "_scale"][:, None, None] for k in ("a0", "ag0", "am", "agm")}
        a0 = {h: sc["a0"][pos[h]] for h in hs}
        g0 = {h: float(r["G"][0][h]) for h in hs}
        gm = {h: float(r["G"][:, h[0], h[1]].sum()) for h in hs}
        if rule == "HAVC (C5, như sweep)":
            return havc.guidance_map(a0, g0, hs)[0]
        if rule == "chỉ entropy (α = 1)":
            return havc.guidance_map(a0, g0, hs, alpha=1.0)[0]
        if rule == "chỉ gradient (α = 0)":
            return havc.guidance_map(a0, g0, hs, alpha=0.0)[0]
        if rule == "trung bình 44 head":
            return sum(a0.values()) / len(hs)
        if rule == "gradient × attention, 1 token":
            ag = {h: sc["ag0"][pos[h]] for h in hs}
            return havc.guidance_map(ag, g0, hs)[0]
        if rule == "tổng gradient × attention, 1 token":
            return sum(sc["ag0"][pos[h]] for h in hs)
        if rule == "HAVC theo nhiều token trả lời":
            am = {h: sc["am"][pos[h]] for h in hs}
            return havc.guidance_map(am, gm, hs)[0]
        if rule == "tổng gradient × attention, nhiều token":
            return sum(sc["agm"][pos[h]] for h in hs)
        raise ValueError(rule)

    rules = ["HAVC (C5, như sweep)", "chỉ entropy (α = 1)", "chỉ gradient (α = 0)", "trung bình 44 head",
             "gradient × attention, 1 token", "tổng gradient × attention, 1 token",
             "HAVC theo nhiều token trả lời", "tổng gradient × attention, nhiều token"]
    print("\nVisR short, n =", len(short), "| mỗi ô: phủ trung bình / phủ trọn (%) ở s = 0.20, 0.30, 0.45")
    docs = np.array([items[q]["document_id"] for q, _ in short])
    base, per_doc = None, []  # chênh với HAVC theo từng tài liệu (chỉ có ít tài liệu nên đếm dấu, không chỉ nhìn trung bình)
    for rule in rules:
        cells, vals = [], []
        for s, size in enumerate(SIZES):
            c = []
            for q, r in short:
                size_img = tuple(int(x) for x in r["image_size"])
                box = bbox_from_att_map(rule_maps(r, rule), size_img, side_px(size, size_img))
                c.append(coverage_fast(box, items[q]["evidence_bbox"]))
            vals.append(c)
            cells.append("%3.0f/%3.0f" % (100 * np.mean([x[0] for x in c]), 100 * np.mean([x[1] for x in c])))
        print(f"{rule:44s}", "   ".join(cells))
        vals = np.array(vals, float)  # (kích thước, câu, 2)
        if base is None:
            base = vals
        else:
            per_doc.append((rule, sign_counts(vals - base, docs)))
    print(f"\nSố tài liệu (trên {len(set(docs))}) hơn/kém HAVC: phủ trung bình, phủ trọn ở s = 0.20, 0.30, 0.45")
    for rule, cells in per_doc:
        print(f"{rule:44s}", "   ".join(cells))
    un_idx = {h: i for i, h in enumerate(map(tuple, short[0][1]["heads"]))}
    c5_flat = [h[0] * N_LAYER_HEADS + h[1] for h in heads["C5"]]
    un_flat = [h[0] * N_LAYER_HEADS + h[1] for h in un_idx]
    # Nền cho cận trên: lấy tối đa từ N hộp ngẫu nhiên cùng cỡ hộp HAVC của câu. Cần có vì lấy tối đa trên nhiều head
    # tự nhiên đã cao: model trọng số ngẫu nhiên cũng phủ trọn gần hết ở s = 0.45.
    rng = np.random.default_rng(0)
    havc_wh, havc_box, null = [], [], {}
    for q, r in short:
        size_img = tuple(int(x) for x in r["image_size"])
        m = rule_maps(r, "HAVC (C5, như sweep)")
        bx = [bbox_from_att_map(m, size_img, side_px(sz, size_img)) for sz in SIZES]
        havc_box.append(bx)
        havc_wh.append([(b[2] - b[0], b[3] - b[1]) for b in bx])
    for n in {len(c5_flat), len(un_flat), 36 * N_LAYER_HEADS}:
        out = np.zeros((len(short), len(SIZES), 2))
        for i, (q, r) in enumerate(short):
            W, H = (int(x) for x in r["image_size"])
            for s, (w, h) in enumerate(havc_wh[i]):
                xs, ys = rng.integers(0, max(W - w, 0) + 1, n), rng.integers(0, max(H - h, 0) + 1, n)
                c = [coverage_fast((x, y, x + w, y + h), items[q]["evidence_bbox"]) for x, y in zip(xs, ys)]
                out[i, s] = max(v[0] for v in c), max(v[1] for v in c)
        null[n] = "   ".join(f"{100 * out[:, s, 0].mean():3.0f}/{100 * out[:, s, 1].mean():3.0f}" for s in range(len(SIZES)))
    print("\nCận trên: chọn head tốt nhất cho từng câu, NHÌN khung bằng chứng (không dùng được khi suy luận)")
    for name, cols in (("44 expert head C5", c5_flat), ("46 head (C4 ∪ C5)", un_flat), ("cả 576 head", list(range(36 * N_LAYER_HEADS)))):
        print(f"  {name:20s} {'nền: N hộp ngẫu nhiên':22s}", null[len(cols)])
        for label, key in (("attention", "cov0"), ("gradient × attention", "cov_ag0")):
            cov = np.array([[r[key][cols, s].max() for s in range(len(SIZES))] for _, r in short])
            ins = np.array([[r["ins" + key[3:]][cols, s].max() for s in range(len(SIZES))] for _, r in short])
            print(f"  {name:20s} {label:22s}", "   ".join(f"{100 * cov[:, s].mean():3.0f}/{100 * ins[:, s].mean():3.0f}" for s in range(len(SIZES))))
    print("\nSố head (trên 576) mà hộp phủ trọn bằng chứng ở s = 0.45, trung vị mỗi câu:",
          np.median([r["ins0"][:, 2].sum() for _, r in short]), "| đỉnh attention trong bằng chứng:",
          np.median([r["peak0"].sum() for _, r in short]))
    # bản đồ dựng lại từ file (float16) có cho đúng hộp của lượt sweep không
    for s, size in enumerate(SIZES):
        ref = {r["qid"]: r["bbox"] for r in read_jsonl(out_path("C5", VISR, size))}
        pairs = [(list(havc_box[i][s]), ref[q]) for i, (q, _) in enumerate(short) if q in ref]
        if pairs:
            print(f"hộp dựng lại trùng lượt sweep ở s = {size}: {100 * np.mean([a == b for a, b in pairs]):.0f}% ({len(pairs)} câu)")
        else:
            print(f"không có file sweep s = {size} để đối chiếu hộp")
    print("\nĐịnh vị không nhìn bằng chứng lúc chọn: head cố định chọn trên câu short của các tài liệu khác (phủ trung bình), so với HAVC")
    others = [(q, r) for q, r in recs if items[q]["answer_form"] != "short"]
    docs2 = np.array([items[q]["document_id"] for q, _ in others])

    def havc_cov(rows, s):
        out = []
        for q, r in rows:
            size_img = tuple(int(x) for x in r["image_size"])
            out.append(coverage_fast(bbox_from_att_map(rule_maps(r, rules[0]), size_img, side_px(SIZES[s], size_img)), items[q]["evidence_bbox"]))
        return np.array(out, float)

    for name, pool in (("44 expert head C5", np.array(c5_flat)), ("cả 576 head", np.arange(36 * N_LAYER_HEADS))):
        for s in range(len(SIZES)):
            train = np.array([r["cov0"][:, s] for _, r in short])[:, pool]
            for label, rows, dd in (("short", short, docs), ("không short", others, docs2)):
                if not rows:
                    continue
                pick = {d: int(pool[train[docs != d].mean(0).argmax()]) for d in set(dd)}
                got = np.array([(r["cov0"][pick[d], s], r["ins0"][pick[d], s]) for (_, r), d in zip(rows, dd)], float)
                hv = havc_cov(rows, s)
                names = sorted({divmod(v, N_LAYER_HEADS) for v in pick.values()})
                print(f"  {name:18s} s = {SIZES[s]} {label:12s} n = {len(rows):3d}: {100 * got[:, 0].mean():3.0f}/{100 * got[:, 1].mean():3.0f}"
                      f" | HAVC {100 * hv[:, 0].mean():3.0f}/{100 * hv[:, 1].mean():3.0f} | tài liệu hơn-kém {sign_counts((got - hv)[None], dd)[0]}"
                      f" | head {names}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tokens", type=int, default=ANSWER_TOKENS)
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

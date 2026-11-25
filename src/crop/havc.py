"""HAVC lúc inference (nhánh C4, C5) cho Qwen2.5-VL: lọc expert head theo entropy không gian và độ nhạy gradient,
gộp K head thành bản đồ hướng dẫn, rồi lấy hộp crop như ViCrop.

Theo Xie và cs., arXiv:2601.22483, mục 2.2 (đã đọc toàn văn phần phương pháp):
  - Entropy không gian (Eq. 5): bản đồ attention của head chuẩn hóa về [0,1], nhị phân bằng Otsu, tách C_h thành
    phần liên thông; E_h = min(λ_c (C_h - 1) + λ_d · d̄_h / d_max, 1), d̄_h = khoảng cách trung bình giữa các tâm
    thành phần, d_max = đường chéo bản đồ. Chỉ giữ head có E_h < 0,3.
  - Độ nhạy gradient (Eq. 6-7): S_h^sens = ∂ log p(y*) / ∂ a_h, G_h = <a_h, max(0, S_h^sens)>.
  - Gộp (Eq. 8): S_h = α N(1 - E_h) + (1 - α) N(G_h), N = min-max trên các head; lấy top-K theo S_h.
  - Trọng số (Eq. 9-10): w_h = softmax(S_h / τ) trên K head; M_final = Σ w_h A_h. Hộp lấy từ M_final theo ViCrop.
  Siêu tham số theo paper: K = 8, α = 0,4, τ = 0,1, ngưỡng entropy 0,3 (ngưỡng 0,5 của bước chọn expert head nằm
  ở src/diagnosis/analyze_heads.py).

Chỗ paper không nói rõ, tự chọn (phải nêu trong báo cáo):
  - λ_c, λ_d: paper ghi "theo [8]" (Kang và cs., CVPR 2025) nhưng [8] dùng công thức entropy Shannon khác, không
    có λ. Tự đặt LAMBDA_C, LAMBDA_D bên dưới; đã lưu bản đồ từng head để xem lại trên dev.
  - Liên thông 8 hướng (theo [8]); paper HAVC không nói.
  - a_h = attention của token đầu vào cuối cùng (vị trí sinh token đầu tiên) lên các token ảnh, như ViCrop;
    y* = token đầu tiên mô hình đoán (argmax). Paper chỉ nói "truy vấn giải mã hiện tại" và "token dự đoán".
  - Bản đồ thô, không chia cho attention của prompt chung như rel_att của ViCrop (paper không nhắc).
  - Entropy và gradient chỉ tính trên expert head của bước chẩn đoán.
  - Còn ít hơn K head qua ngưỡng entropy thì dùng hết số còn lại; không còn head nào thì lấy K head entropy thấp
    nhất và đánh dấu fallback.
  - Đạo hàm nhân GRAD_SCALE trước backward để tránh underflow ở fp16, rồi chia lại; N(G_h) không đổi.
"""

import numpy as np

K = 8
ALPHA = 0.4
TAU = 0.1
ENTROPY_THRESH = 0.3
LAMBDA_C = 0.1  # tự chọn, paper không cho giá trị
LAMBDA_D = 0.5  # tự chọn, paper không cho giá trị
GRAD_SCALE = 1024.0


def otsu_threshold(x: np.ndarray, bins: int = 256) -> float:
    """Ngưỡng Otsu cho giá trị trong [0, 1]: cực đại phương sai giữa hai lớp."""
    hist, edges = np.histogram(x.ravel(), bins=bins, range=(0.0, 1.0))
    p = hist.astype(float) / max(1, hist.sum())
    mid = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    mu = np.cumsum(p * mid)
    w1 = 1.0 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu[-1] * w0 - mu) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = -1
    return float(edges[int(np.argmax(between)) + 1])


def spatial_entropy(att_map: np.ndarray, lam_c: float = LAMBDA_C, lam_d: float = LAMBDA_D):
    """Trả về (E_h, C_h, d̄_h / d_max) của một bản đồ attention (H_grid, W_grid)."""
    from scipy import ndimage
    m = att_map.astype(float)
    m = (m - m.min()) / (m.max() - m.min() + 1e-12)
    labels, c = ndimage.label(m > otsu_threshold(m), structure=np.ones((3, 3)))
    if c < 2:
        return 0.0, int(c), 0.0
    cent = np.array(ndimage.center_of_mass(np.ones_like(m), labels, range(1, c + 1)))
    dist = np.sqrt(((cent[:, None] - cent[None]) ** 2).sum(-1))
    d_rel = float(dist[np.triu_indices(c, 1)].mean() / np.hypot(*m.shape))
    return float(min(lam_c * (c - 1) + lam_d * d_rel, 1.0)), int(c), d_rel


def _minmax(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def build_inputs(processor, image, prompt: str, device):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[image], return_tensors="pt").to(device)


def head_maps_and_grads(model, processor, image, prompt: str, heads):
    """Trả về (maps {(l, h): (H_grid, W_grid)}, grads {(l, h): G_h}, y*). Xem maps_and_grads_from_inputs."""
    return maps_and_grads_from_inputs(model, build_inputs(processor, image, prompt, model.device), heads)


def _attn_rows_full(model, inp, layers):
    """Cách cũ (đến 22/11/2026): một forward giữ đồ thị qua cả 36 layer, lấy attention đầy đủ. Đúng nhưng tốn bộ nhớ
    (khoảng 9 GB đồ thị ở khoảng 1.200 token), không vừa một T4 khi model nằm trọn trên GPU đó. Giữ lại để đối chiếu."""
    import torch
    out = model(**inp, output_attentions=True)
    return out.logits[0, -1], [out.attentions[l] for l in layers]


def _attn_rows_incremental(model, inp, layers):
    """Cách hiện hành (23/11/2026), cùng giá trị với _attn_rows_full:
    prefill N−1 token đầu không giữ gradient (lấy KV cache), rồi chạy lại riêng token cuối có gradient.
    Hàng attention của token cuối ở layer l chỉ ảnh hưởng tới logit của token cuối qua trạng thái của chính token cuối
    ở các layer sau; K, V của các token trước không phụ thuộc vào nó (attention nhân quả). Nên ∂ log p(y*) / ∂ a_l[cuối]
    tính trên đồ thị một token cho đúng cùng giá trị như đồ thị đầy đủ. Đã kiểm trên model tí hon trọng số ngẫu nhiên với
    input của processor thật (sai khác cỡ sai số làm tròn fp32).

    Sửa 25/11/2026: processor trả thêm `mm_token_type_ids` theo chiều chuỗi, phải cắt cùng input_ids; và position_ids (M-RoPE)
    tính một lần trên cả chuỗi rồi truyền tường minh, vì khi forward chỉ một token mà kèm mask N token, transformers tự suy
    ra position_ids dài N. Bản 23/11 dừng lỗi ở prefill nên chưa sinh kết quả nào."""
    import torch
    ids, mask = inp["input_ids"], inp["attention_mask"]
    n = ids.shape[1]
    pos = model.model.compute_3d_position_ids(
        input_ids=ids, image_grid_thw=inp["image_grid_thw"], video_grid_thw=None, inputs_embeds=None,
        attention_mask=mask, past_key_values=None, mm_token_type_ids=inp["mm_token_type_ids"])
    assert pos is not None and pos.shape[-1] == n, "không tính được position_ids 3 chiều"
    # cắt mọi tensor theo chiều chuỗi (input_ids, attention_mask, mm_token_type_ids)
    pre = {k: v[:, :-1] if v.dim() == 2 and tuple(v.shape) == (1, n) else v for k, v in inp.items()}
    with torch.no_grad():
        cache = model(**pre, position_ids=pos[..., :-1], use_cache=True).past_key_values
    out = model(input_ids=ids[:, -1:], attention_mask=mask, position_ids=pos[..., -1:], past_key_values=cache,
                use_cache=True, cache_position=torch.tensor([n - 1], device=ids.device), output_attentions=True)
    return out.logits[0, -1], [out.attentions[l] for l in layers]


def maps_and_grads_from_inputs(model, inp, heads, incremental: bool = True):
    """Attention của token đầu vào cuối lên token ảnh và độ nhạy gradient G_h của từng head.

    Cần attn_implementation='eager' và tham số model đã requires_grad_(False) (chỉ cần gradient theo attention).
    Gradient chạy được nhờ hook đặt requires_grad cho embedding đầu vào; phần vision encoder không giữ đồ thị.
    """
    import torch
    vis = (inp["input_ids"][0] == model.config.image_token_id).nonzero().flatten()
    t, gh2, gw2 = inp["image_grid_thw"][0].tolist()
    m = model.config.vision_config.spatial_merge_size
    grid = (gh2 // m, gw2 // m)
    assert t == 1 and len(vis) == grid[0] * grid[1], (t, grid, len(vis))

    layers = sorted({l for l, _ in heads})
    hook = model.get_input_embeddings().register_forward_hook(lambda m_, i, o: o.requires_grad_(True))
    try:
        with torch.enable_grad():
            logits, atts = (_attn_rows_incremental if incremental else _attn_rows_full)(model, inp, layers)
            logp = logits.float().log_softmax(-1)
            y = int(logp.argmax())
            grads = torch.autograd.grad(logp[y] * GRAD_SCALE, atts)
    finally:
        hook.remove()

    maps, g_h = {}, {}
    for l, a, g in zip(layers, atts, grads):
        v = vis.to(a.device)
        a_q = a[0, :, -1, v].detach().float()  # (heads, n_vis)
        g_q = g[0, :, -1, v].float() / GRAD_SCALE
        sens = (a_q * g_q.clamp(min=0)).sum(-1).cpu().numpy()
        a_q = a_q.cpu().numpy().reshape(-1, *grid)
        for (ll, h) in heads:
            if ll == l:
                maps[(l, h)], g_h[(l, h)] = a_q[h], float(sens[h])
    del atts, grads, logits
    return maps, g_h, y


def guidance_map(maps, grads, heads, k=K, alpha=ALPHA, tau=TAU, e_thresh=ENTROPY_THRESH,
                 lam_c=LAMBDA_C, lam_d=LAMBDA_D):
    """Lọc entropy, gộp với gradient, lấy top-K, trả về (M_final, info). heads: expert head theo thứ tự chẩn đoán."""
    ent = {h: spatial_entropy(maps[h], lam_c, lam_d) for h in heads}
    kept = [h for h in heads if ent[h][0] < e_thresh]
    fallback = not kept
    if fallback:
        kept = sorted(heads, key=lambda h: ent[h][0])[:k]
    s = alpha * _minmax(np.array([1 - ent[h][0] for h in kept])) + \
        (1 - alpha) * _minmax(np.array([grads[h] for h in kept]))
    order = np.argsort(-s, kind="stable")[:k]
    top = [kept[i] for i in order]
    w = np.exp((s[order] - s[order].max()) / tau)
    w /= w.sum()
    m_final = sum(wi * maps[h] for wi, h in zip(w, top))
    info = {"n_experts": len(heads), "n_pass_entropy": 0 if fallback else len(kept), "fallback": fallback,
            "top_heads": [[int(l), int(h)] for l, h in top], "weights": [round(float(x), 4) for x in w],
            "entropy_top": [round(ent[h][0], 3) for h in top],
            "median_components": float(np.median([ent[h][1] for h in heads]))}
    return m_final, info

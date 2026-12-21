"""ViCrop `rel_att` cho Qwen2.5-VL (nhánh C3) và hàm lấy hộp dùng chung với HAVC.

Đối chiếu với code gốc saccharomycetes/mllms_know (MIT; qwen2_5_methods.py, utils.py, run.py; nhánh main, tải
21/12/2026):

- `rel_att_maps`: cùng cơ chế với `rel_attention_qwen2_5` của bản gốc: hai lượt forward cùng ảnh (prompt câu hỏi và
  prompt chung), attention của token cuối tới token ảnh ở layer 22, trung bình theo head, chia cho nhau, reshape về
  lưới (h/2, w/2). Bản gốc nối cùng câu chỉ dẫn trả lời vào CẢ prompt câu hỏi và prompt chung; C3 làm giống vậy với
  câu chỉ dẫn p2 (tham số general_prompt). Khác bản gốc: fp16 thay bf16 (T4 không có bf16), vision tower fp32, cộng
  1e-8 vào mẫu số; ảnh đưa thẳng vào processor thay vì qua base64 PNG + qwen_vl_utils (bản gốc resize hai lần: smart_resize của
  qwen_vl_utils rồi processor; ở đây một lần, nên điểm ảnh gần như nhau, không bảo đảm trùng từng điểm).
- `bbox_from_att_image_adaptive`: chép nguyên văn hàm cùng tên trong utils.py của bản gốc, chỉ thêm comment tiếng Việt.
  Nhánh C3 dùng hàm này.
- `bbox_from_att_map`: bản tự cài trước khi có code gốc, đang dùng cho C4, C5, dump_heads (kết quả dev đã chạy với
  hàm này nên giữ nguyên). Khác hàm gốc ở 3 điểm, phải ghi vào báo cáo; C4 và C5 cùng dùng nên so sánh chính
  C5 vs C4 không bị ảnh hưởng:
    1. số ô lưới của cửa sổ làm tròn (round) thay vì lấy phần nguyên (int);
    2. độ nhọn so với trung bình 8 cửa sổ lân cận thay vì 4 (trên, dưới, trái, phải);
    3. không có nhánh "cửa sổ phủ cả bản đồ thì trả về cả ảnh / bỏ tỉ lệ đó".
"""

import numpy as np

ATT_LAYER = 22  # mặc định của repo gốc
RATIOS = (1, 1.2, 1.4, 1.6, 1.8, 2)
GENERAL_PROMPT = "Write a general description of the image."  # như run.py của bản gốc (general_question)


def bbox_from_att_map(att_map: np.ndarray, image_size: tuple, bbox_size: int):
    """Chọn hộp vuông quanh vùng attention cao nhất.

    att_map: (H_grid, W_grid). image_size: (W, H) pixel. bbox_size: cạnh hộp cơ sở (pixel).
    Trả về (x1, y1, x2, y2) pixel, nằm trong ảnh.
    """
    W, H = image_size
    gh, gw = att_map.shape
    bw, bh = W / gw, H / gh  # kích thước 1 ô lưới theo pixel

    best = None  # (độ nhọn, tâm_x, tâm_y, cạnh)
    for r in RATIOS:
        side = bbox_size * r
        nx, ny = max(1, round(side / bw)), max(1, round(side / bh))
        nx, ny = min(nx, gw), min(ny, gh)

        # tổng attention của mọi cửa sổ nx x ny, qua ảnh tích phân
        ii = np.pad(att_map, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        sums = ii[ny:, nx:] - ii[:-ny, nx:] - ii[ny:, :-nx] + ii[:-ny, :-nx]
        y, x = np.unravel_index(np.argmax(sums), sums.shape)
        peak = sums[y, x]

        # độ nhọn: đỉnh so với trung bình các cửa sổ lân cận, chuẩn hóa theo diện tích
        neigh = [sums[j, i] for j in (y - 1, y, y + 1) for i in (x - 1, x, x + 1)
                 if (j, i) != (y, x) and 0 <= j < sums.shape[0] and 0 <= i < sums.shape[1]]
        sharp = (peak - (np.mean(neigh) if neigh else 0.0)) / (nx * ny)
        if best is None or sharp > best[0]:
            best = (sharp, (x + nx / 2) * bw, (y + ny / 2) * bh, side)

    _, cx, cy, side = best
    side = min(side, W, H)
    cx = min(max(cx, side / 2), W - side / 2)
    cy = min(max(cy, side / 2), H - side / 2)
    return (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))


def rel_att_map(model, processor, image, question_prompt: str, layer: int = ATT_LAYER):
    """Trả về rel_att (H_grid, W_grid) của một layer."""
    return rel_att_maps(model, processor, image, question_prompt, (layer,))[layer]


def rel_att_maps(model, processor, image, question_prompt: str, layers=(ATT_LAYER,), general_prompt: str = GENERAL_PROMPT):
    """Trả về {layer: rel_att (H_grid, W_grid)}. Một lần forward cho mọi layer.

    Bản gốc: general_prompt = GENERAL_PROMPT + cùng câu chỉ dẫn trả lời đã nối vào question_prompt.

    Chạy trên GPU, cần attn_implementation='eager'.
    """
    import torch

    def run(prompt):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**inp, output_attentions=True)
        ids = inp["input_ids"][0]
        tok = processor.tokenizer
        pos = (ids == tok.convert_tokens_to_ids("<|vision_start|>")).nonzero()[0].item() + 1
        end = (ids == tok.convert_tokens_to_ids("<|vision_end|>")).nonzero()[0].item()
        grid = (inp["image_grid_thw"][0, 1:] // 2).tolist()
        return {l: out.attentions[l][0, :, -1, pos:end].mean(dim=0).float().cpu().numpy().reshape(grid)
                for l in layers}

    q, g = run(question_prompt), run(general_prompt)
    return {l: q[l] / (g[l] + 1e-8) for l in layers}


def bbox_from_att_image_adaptive(att_map, image_size, bbox_size=336):
    """Chép nguyên văn từ mllms_know/utils.py (MIT). Dùng cho nhánh C3.

    att_map: (H_grid, W_grid); image_size: (W, H) pixel; bbox_size: cạnh hộp cơ sở (pixel).
    Thử các tỉ lệ 1–2 lần cạnh cơ sở, mỗi tỉ lệ tìm cửa sổ có tổng attention lớn nhất, chọn tỉ lệ có độ nhọn
    (đỉnh trừ trung bình 4 cửa sổ kề, chia diện tích) lớn nhất. Trả về (x1, y1, x2, y2), có thể là số thực
    (bbox_size * ratio); nơi gọi làm tròn.
    Giữ nguyên một lỗi nhỏ của bản gốc: khi một tỉ lệ > 1 bị bỏ qua (cửa sổ phủ cả bản đồ), chỉ số
    ratios[np.argmax(differences)] lệch khỏi tỉ lệ thật của cửa sổ được chọn. run_c3 ghi lại số lần gặp (n_ratio_skip).
    """

    # the ratios corresponds to the bounding box we are going to crop the image
    ratios = [1, 1.2, 1.4, 1.6, 1.8, 2]

    max_att_poses = []
    differences = []
    block_nums = []

    for ratio in ratios:
        # the size of each block in the attention map, in the original image
        block_size = image_size[0] / att_map.shape[1], image_size[1] / att_map.shape[0]

        # if I want a bbox_size*r width and bbox_size*r height crop from the original image, the number of blocks I need (x, y)
        block_num = min(int(bbox_size*ratio/block_size[0]), att_map.shape[1]), min(int(bbox_size*ratio/block_size[1]), att_map.shape[0])
        if att_map.shape[1]-block_num[0] < 1 and att_map.shape[0]-block_num[1] < 1:
            if ratio == 1:
                return 0, 0, image_size[0], image_size[1]
            else:
                continue
        block_nums.append((block_num[0], block_num[1]))

        # attention aggregation map
        sliding_att = np.zeros((att_map.shape[0]-block_num[1]+1, att_map.shape[1]-block_num[0]+1))
        max_att = -np.inf
        max_att_pos = (0, 0)

        # sliding window to find the block with the highest attention
        for x in range(att_map.shape[1]-block_num[0]+1):
            for y in range(att_map.shape[0]-block_num[1]+1):
                att = att_map[y:y+block_num[1], x:x+block_num[0]].sum()
                sliding_att[y, x] = att
                if att > max_att:
                    max_att = att
                    max_att_pos = (x, y)

        # we choose the best ratio r according to their attention difference
        adjcent_atts = []
        if max_att_pos[0] > 0:
            adjcent_atts.append(sliding_att[max_att_pos[1], max_att_pos[0]-1])
        if max_att_pos[0] < sliding_att.shape[1]-1:
            adjcent_atts.append(sliding_att[max_att_pos[1], max_att_pos[0]+1])
        if max_att_pos[1] > 0:
            adjcent_atts.append(sliding_att[max_att_pos[1]-1, max_att_pos[0]])
        if max_att_pos[1] < sliding_att.shape[0]-1:
            adjcent_atts.append(sliding_att[max_att_pos[1]+1, max_att_pos[0]])
        difference = (max_att - np.mean(adjcent_atts)) / (block_num[0] * block_num[1])
        differences.append(difference)
        max_att_poses.append(max_att_pos)
    max_att_pos = max_att_poses[np.argmax(differences)]
    block_num = block_nums[np.argmax(differences)]
    selected_bbox_size = bbox_size * ratios[np.argmax(differences)]

    x_center = int(max_att_pos[0] * block_size[0] + block_size[0] * block_num[0] / 2)
    y_center = int(max_att_pos[1] * block_size[1] + block_size[1] * block_num[1] / 2)

    x_center = selected_bbox_size//2 if x_center < selected_bbox_size//2 else x_center
    y_center = selected_bbox_size//2 if y_center < selected_bbox_size//2 else y_center
    x_center = image_size[0] - selected_bbox_size//2 if x_center > image_size[0] - selected_bbox_size//2 else x_center
    y_center = image_size[1] - selected_bbox_size//2 if y_center > image_size[1] - selected_bbox_size//2 else y_center

    x1 = max(0, x_center - selected_bbox_size//2)
    y1 = max(0, y_center - selected_bbox_size//2)
    x2 = min(image_size[0], x_center + selected_bbox_size//2)
    y2 = min(image_size[1], y_center + selected_bbox_size//2)

    return x1, y1, x2, y2

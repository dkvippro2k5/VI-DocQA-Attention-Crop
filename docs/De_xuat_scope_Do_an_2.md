# ĐỀ XUẤT SCOPE ĐỒ ÁN 2

**Tên đề tài đề xuất:** Can thiệp dựa trên attention cho Vision-Language Model khi đọc trang tài liệu tiếng Việt: crop training-free theo head chẩn đoán bằng chữ có dấu và LoRA trên các layer chọn theo chẩn đoán

*Tên cũ (đến 14/11/2026): Can thiệp training-free dựa trên attention cho Vision-Language Model trong hỏi đáp tài liệu tiếng Việt: so sánh với OCR+LLM và các pipeline Multimodal RAG*

**Vai trò:** Giai đoạn 1 của khóa luận tốt nghiệp. ĐA2 tập trung vào bài toán hẹp và sâu: VLM đọc chi tiết nhỏ và dấu thanh trên **một trang**. Gồm can thiệp training-free (crop theo attention) và LoRA trên các layer chứa head đã chẩn đoán. Truy xuất trên tài liệu nhiều trang (OCR+LLM, RAG văn bản, Multimodal RAG) và agent để dành cho khóa luận.

**Thời lượng:** 1 học kỳ (~14 tuần)

**Tài nguyên:** GPU T4 16GB free (Google Colab / Kaggle); LLM-judge chạy cục bộ trên Kaggle (`llama.cpp`); API cho sinh nháp dữ liệu

**Tài liệu liên quan:** [Related_work_References.md](Related_work_References.md), [Giai_dap_gop_y_GVHD_tuan_4.md](Giai_dap_gop_y_GVHD_tuan_4.md), [Nguon_du_lieu_tieng_Viet.md](Nguon_du_lieu_tieng_Viet.md)

**Lịch sử thay đổi:**
- 15/11/2026, theo góp ý của GVHD sau báo cáo tuần 4 (GVHD đã đồng ý 5 điểm ở mục 5 file giải đáp):
  - gác phần truy xuất sang khóa luận;
  - thêm thiết kế 2 × 2 (ngôn ngữ × loại ảnh);
  - thêm baseline theo bậc;
  - bỏ bước khôi phục dấu, chỉ chấm thêm điểm khi bỏ dấu;
  - đưa LoRA (C6, C7) vào ĐA2, train trên dữ liệu tiếng Việt công khai có người viết hoặc người duyệt.
- 19/11/2026, trước khi có kết quả dev của bất kỳ nhánh can thiệp hay LoRA nào:
  - C6 đổi tên thành "LoRA trên các layer chọn theo chẩn đoán". Lý do: head chọn bằng tiếng Anh (35 head) và tiếng Việt (44 head) phủ đúng cùng 12 layer, nên C6 gắn theo layer không phân biệt được hai cách chọn head. RQ4 viết lại tương ứng (mục 4);
  - bỏ biến thể che gradient theo head và không thêm C6-R (layer ngẫu nhiên). Lượt GPU đó dành để bảo đảm C6, C7 train xong và đánh giá đủ (mục 6);
  - C6 vs C5 trong nhóm so sánh phụ thay bằng C6 vs B0 và C7 vs B0;
  - thêm bước chấm mù kiểm judge (mục 6.1) và ba phân tích bổ sung không kiểm định (mục 9);
  - chạy thử C7 song song với các nhánh crop ở tuần 6–7 (mục 11).
- 20/11/2026, trước khi chạy bất kỳ nhánh crop nào trên dev 4 bộ: thêm mục 6.2, gồm cách định nghĩa kích thước crop, lưới kích thước, quy tắc chọn s* và cách dựng B1a, R, O.
- 24/11/2026, trước khi train C6/C7 và trước khi có kết quả nào của hai nhánh này (**tạm chốt, chờ GVHD đồng ý**): dữ liệu train C6/C7 thêm trang tài liệu dày chữ và ChartTableViVQA (mục 7.2). Nhãn Computer Science là LLM viết, người duyệt một mẫu. RQ4 viết lại (mục 4).
- 28/12/2026, sau khi mở test: thêm mục 6.6 ghi kết quả test. Không đổi cấu hình, nhánh hay chỉ số.

---

## 1. Bối cảnh và khoảng trống nghiên cứu

Tài liệu tiếng Việt thực tế (PDF, ảnh scan) có chữ nhỏ, dày đặc và dấu thanh. VLM đọc trực tiếp ảnh trang đã vượt OCR+LLM ở tiếng Anh (ColPali, VisRAG – ICLR 2025). Tuy vậy VLM vẫn gặp khó với chi tiết nhỏ, và với ngôn ngữ ít tài nguyên có thể "đoán" thay vì "đọc" (*Reading or Guessing?*, 2026). Với tiếng Việt, một dấu sai là thành một từ khác.

Một hướng sửa không cần huấn luyện là **crop theo attention**: dùng attention của chính VLM để xác định vùng cần nhìn, phóng to vùng đó rồi hỏi lại.
- **ViCrop** (*MLLMs Know Where to Look*, ICLR 2025) cải thiện TextVQA, DocVQA mà không cần train.
- **HAVC** (2026) chọn ra các attention head "biết đọc chữ" bằng một tác vụ chẩn đoán OCR, rồi chỉ dùng các head đó để crop, và vượt ViCrop.

**Khoảng trống (theo khảo sát hiện tại):**
1. ViCrop và HAVC được đánh giá chủ yếu trên ảnh cảnh có ít chữ, bằng tiếng Anh, với model độ phân giải thấp (LLaVA-1.5, InstructBLIP). HAVC không có bộ tài liệu nào; ViCrop chỉ có DocVQA, mức tăng nhỏ. Chưa rõ các phương pháp này có còn tác dụng trên trang tài liệu dày chữ và trên tiếng Việt hay không.
2. HAVC chẩn đoán head bằng chữ Latin không dấu (Synthdog). Chưa ai kiểm tra liệu head chọn theo chữ tiếng Anh có định vị tốt chữ **tiếng Việt có dấu** hay không.
3. Chưa rõ **fine-tune nhẹ (LoRA) trên các layer chứa các head đó** có chuyển được từ dữ liệu tiếng Việt giàu chữ khác miền sang trang tài liệu hay không, khi không có dữ liệu train cùng miền.

## 2. Phát biểu bài toán

Cho một ảnh trang (hoặc ảnh có chữ) và câu hỏi q, VLM sinh câu trả lời a bằng cách đọc chữ trên ảnh. Trang đưa vào là trang chứa đáp án (chế độ "trang đúng"), không có bước truy xuất. ĐA2 nghiên cứu:
- **can thiệp training-free vào cách VLM nhìn ảnh** (crop theo attention của các head được chọn) có cải thiện câu trả lời không, và cách chọn head theo ngôn ngữ đích có quan trọng không;
- **fine-tune nhẹ (LoRA) trên các layer chứa các head đó** chuyển sang trang tài liệu tới đâu, và đánh đổi gì so với LoRA trên mọi layer attention.

## 3. Mục tiêu

**Mục tiêu tổng quát:** Đánh giá có kiểm soát các can thiệp dựa trên attention cho VLM khi đọc ảnh có chữ, theo hai yếu tố ngôn ngữ (Anh / Việt) và loại ảnh (ảnh cảnh / tài liệu dày chữ). Đề xuất và kiểm chứng (i) bước chẩn đoán head bằng chữ tiếng Việt có dấu cho crop training-free, (ii) LoRA trên các layer chọn theo chẩn đoán, so với LoRA trên mọi layer attention.

**Mục tiêu cụ thể:**
- Xây dựng dataset hỏi đáp tài liệu tiếng Việt có dev và test chia theo tài liệu, có bbox vùng đáp án và nhãn loại câu hỏi.
- Lấy mẫu ba bộ công khai cho thiết kế 2 × 2: TextVQA, DocVQA, ViTextVQA.
- Chạy baseline theo bậc: model gốc → tiền xử lý → can thiệp.
- Chẩn đoán head/layer của VLM: head nào định vị đúng vùng chữ tiếng Việt, so với head chọn theo chữ tiếng Anh (đã làm).
- Triển khai ViCrop (C3), HAVC tái hiện (C4), HAVC với chẩn đoán tiếng Việt (C5), crop ngẫu nhiên (đối chứng).
- Triển khai LoRA trên các layer chọn theo chẩn đoán (C6) và LoRA trên mọi layer attention (C7).
- Phân tích kết quả theo loại câu hỏi (chi tiết nhỏ / dấu thanh / bảng / văn bản thường), có kiểm định thống kê.

## 4. Câu hỏi nghiên cứu

- **RQ1:** Mức cải thiện của crop theo attention (ViCrop, HAVC) so với model gốc thay đổi thế nào khi đổi **loại ảnh** (ảnh cảnh / tài liệu dày chữ) và **ngôn ngữ** (Anh / Việt)?
- **RQ2:** Trên tài liệu tiếng Việt, crop training-free có cải thiện VLM không, đặc biệt ở câu hỏi cần đọc chi tiết nhỏ / dấu thanh?
- **RQ3 (đóng góp chính):** Chọn head bằng tác vụ chẩn đoán **tiếng Việt có dấu** có cho crop tốt hơn chọn head bằng chữ tiếng Anh như HAVC gốc không?
- **RQ4:** LoRA trên các layer chọn theo chẩn đoán, train trên dữ liệu VQA tiếng Việt giàu chữ mà chỉ một phần là trang tài liệu dày chữ (khoảng 38%, chủ yếu sách tin học), chuyển được sang tài liệu của VisR-Bench tiếng Việt đến mức nào, và đánh đổi gì về độ chính xác và chi phí so với LoRA trên toàn bộ layer attention? *(Viết lại 19/11/2026; bản trước hỏi về LoRA "chỉ gắn vào các head đã chẩn đoán" và so với C5. Sửa 24/11/2026: dữ liệu train có thêm trang dày chữ; bản trước ghi "không phải tài liệu".)*

**Giả thuyết cho RQ3:** dấu thanh là chi tiết nhỏ, nằm trên/dưới ký tự; head định vị tốt chữ Latin không dấu chưa chắc khoanh đủ vùng dấu. Kết quả âm (không khác biệt) vẫn được báo cáo như một phát hiện. Kết quả chẩn đoán đã có: head chọn bằng tiếng Việt định vị chữ tiếng Việt tốt hơn head chọn bằng tiếng Anh khoảng 2 điểm %, rõ hơn ở chữ có dấu (báo cáo tuần 4). Câu hỏi còn mở là chênh lệch này có chuyển thành chênh lệch về câu trả lời không.

**Giả thuyết cho RQ4:** LoRA trên 12 layer chọn theo chẩn đoán có khoảng 1/3 số tham số của LoRA trên 36 layer, nên ít bị quá khớp khi dữ liệu nhỏ và chỉ gần miền một phần, và có thể đạt gần C7 với chi phí thấp hơn. Thiết kế không trả lời được câu "chọn layer theo chẩn đoán có hơn chọn layer ngẫu nhiên không" (không có đối chứng C6-R cùng số tham số); báo cáo không kết luận về điều đó. Thiết kế cũng không tách được riêng phần đóng góp của trang dày chữ, vì không có lượt train bỏ phần này. Kết quả âm (không chuyển được sang tài liệu, hoặc C6 kém rõ so với C7) vẫn được báo cáo.

## 5. Phạm vi

- **Huấn luyện chỉ ở nhánh C6, C7**, dưới dạng LoRA/QLoRA; trọng số gốc giữ nguyên. Các nhánh còn lại là can thiệp lúc inference, trọng số giữ nguyên.
- **Dữ liệu train chỉ lấy từ bộ công khai có người viết hoặc người duyệt** (mục 7). Không dùng nhãn LLM chưa duyệt. Không dùng bất kỳ tài liệu nào của dev/test.
- VLM open-source cỡ 1–3B (chạy được và lấy được attention trên T4). Model chính là Qwen2.5-VL-3B; Vintern-1B chỉ dùng ở baseline. Cỡ 7B 4-bit chỉ dùng nếu đủ VRAM.
- Đầu vào là một ảnh trang (chế độ trang đúng).
- **Không đưa vào ĐA2:**
  - truy xuất trên tài liệu nhiều trang (OCR+LLM, RAG văn bản, ColVintern/ColQwen), chuyển sang khóa luận;
  - khôi phục dấu cho văn bản;
  - text–image fusion (UniDoc-Bench), PAI, gộp patch retriever (Light-ColPali), prompt engineering.
  
  Các hướng này chỉ trích trong Related Work.

## 6. Các nhánh thí nghiệm

Các nhánh chạy trên **cùng câu hỏi, cùng prompt sinh đáp án, cùng script chấm**. Mọi nhánh chạy trên dev; danh sách chạy test ở mục 6.5 (sửa 25/12/2026).

| Nhánh | Nội dung | Vai trò |
|---|---|---|
| **B0** | Model gốc: Qwen2.5-VL-3B (và Vintern-1B để tham khảo), ảnh nguyên, `max_pixels` mặc định của dự án | Baseline bậc 0 |
| **B1** | Tiền xử lý: (a) tăng `max_pixels`, cân số token ảnh với các nhánh crop; (b) xử lý ảnh (phóng to, làm nét, xoay thẳng trang scan) | Baseline bậc 1: biện pháp đơn giản không đụng tới model |
| **C3** | Qwen2.5-VL-3B + **ViCrop** (`rel_att`, theo code gốc) | Can thiệp đã công bố |
| **C4** | Qwen2.5-VL-3B + **HAVC** (head chọn bằng chữ tiếng Anh, theo paper) | Can thiệp đã công bố (tái hiện) |
| **C5** | Qwen2.5-VL-3B + **HAVC với chẩn đoán tiếng Việt có dấu** | **Đề xuất của ĐA2** |
| **R** | Qwen2.5-VL-3B + crop ngẫu nhiên cùng kích thước với C5 | Đối chứng: lợi ích có đến từ vị trí crop không |
| **O** | Qwen2.5-VL-3B + crop theo `evidence_bbox` chuẩn, cùng kích thước và cách đưa ảnh với C5 (chỉ VisR-Bench tiếng Việt) | Trần trên của crop; chỉ để phân tích (mục 6.1) |
| **C6** | Qwen2.5-VL-3B + **LoRA trên các layer chọn theo chẩn đoán**: chỉ gắn vào phép chiếu attention của 12 layer chứa head đã chẩn đoán | Đề xuất của ĐA2 (fine-tune) |
| **C7** | Qwen2.5-VL-3B + **LoRA trên mọi layer attention** (36 layer), cùng dữ liệu và cùng số bước với C6 | Mốc fine-tune chuẩn; đối chứng cho C6 |

- **So sánh chính (khai báo trước):** C5 vs C4, trên tài liệu tiếng Việt.
- **So sánh phụ (hiệu chỉnh Holm):**
  - C3/C4/C5 vs B0 và vs B1;
  - C5 vs R;
  - C6 vs B0 và C7 vs B0 (lợi ích của fine-tune, cùng thiết lập suy luận);
  - C6 vs C7 (độ chính xác; số tham số và chi phí báo cáo kèm);
  - mức chênh của từng can thiệp giữa 4 ô của thiết kế 2 × 2.
- Mọi siêu tham số (của crop và của LoRA) chọn trên **dev**, không chọn trên test.
- Mỗi nhánh chọn **một cấu hình chung cho cả 4 bộ** trên dev gộp (khoảng 1.150 câu), không chọn riêng từng bộ: 300 câu dev mỗi bộ vẫn quá ít để phân biệt các cấu hình chênh nhau vài điểm, và thiết kế 2 × 2 so mức chênh của *cùng một* can thiệp giữa các ô (chốt 18/11/2026).
- **Chỉ số chính** cho so sánh chính và cho quy tắc mở rộng (mục 6.1): tỉ lệ đúng theo LLM-judge có đáp án chuẩn, trên nhóm `short` của VisR-Bench tiếng Việt; EM, F1, tỉ lệ chứa đáp án báo cáo kèm (sửa đổi 18/11/2026, lý do ở mục 6.1).

**Chẩn đoán head (dùng cho C4, C5, C6):** theo quy trình HAVC. Đưa ảnh chữ vào VLM; khi model đọc đúng thì ghi vị trí đỉnh attention của từng head; giữ head có điểm trùng vùng chữ ≥ ngưỡng; rồi lọc bằng entropy không gian và độ nhạy gradient. Siêu tham số theo paper: K = 8, ngưỡng 0,5, α = 0,4, τ = 0,1; tinh chỉnh trên dev.
- C4: ảnh chữ tiếng Anh (như paper).
- C5: ảnh chữ tiếng Việt có dấu, cùng số lượng và cùng font/cỡ chữ với C4, để **chỉ thay đổi một biến là ngôn ngữ**.

**Phạm vi gắn LoRA của C6 và C7:** cả hai chỉ gắn vào các phép chiếu attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) của phần LLM. Vision tower, merger và MLP không gắn ở cả hai nhánh, để C6 và C7 chỉ khác nhau ở chỗ gắn.
- C6: 12 layer chứa head đã chẩn đoán: 5, 7, 20, 22, 25, 26, 27, 28, 29, 30, 31, 32 (`results/C5_havc_vi/expert_heads_config.json`). Bộ head chọn bằng tiếng Anh (`results/C4_havc_en/`) phủ đúng cùng 12 layer, nên C6 không phụ thuộc ngôn ngữ chẩn đoán và không dùng để kiểm RQ3.
- C7: cả 36 layer của LLM. "Mọi layer attention" không có nghĩa là toàn bộ model.
- **Không làm trong ĐA2 (chốt 19/11/2026):**
  - Biến thể che gradient theo head: Qwen2.5-VL-3B dùng GQA (16 query head, 2 KV head mỗi layer), nên chỉ che được hoàn toàn ở `q_proj`/`o_proj`, tốn công mà vẫn không sạch.
  - Đối chứng C6-R (12 layer ngẫu nhiên, cùng số tham số): cần thêm một lượt train. Ưu tiên bảo đảm C6, C7 train xong, nạp lại được adapter và đánh giá đủ.

### 6.1. Trần trên và quy tắc mở rộng (khai báo trước, 17/11/2026)

Mục này được ghi trước khi có kết quả dev của bất kỳ nhánh crop nào trên bộ nhãn mới, để nhánh thêm (nếu có) không bị coi là chọn sau khi thấy số liệu.

**Nhánh O, crop theo bbox chuẩn (chỉ để phân tích, không phải phương pháp):**
- Vùng crop là hợp các khung `evidence_bbox` (với `bbox_mode = "any"` lấy khung đầu tiên), nới ra tâm giữ nguyên cho tới ít nhất kích thước crop đã chọn cho C5, cắt theo mép trang.
- Cùng cách đưa ảnh vào model như C5 (ảnh nguyên + vùng crop), cùng prompt, cùng `max_pixels`. O chỉ khác C5 ở vị trí vùng crop.
- Chỉ chạy trên VisR-Bench tiếng Việt (bộ duy nhất có bbox đáp án). Chạy trên dev để ra quyết định; chạy trên test như một dòng tham chiếu, không đưa vào kiểm định giả thuyết.
- O dùng nhãn nên là trần trên của mọi cách crop cùng kích thước, không phải kết quả của ĐA2.

**Đại lượng dùng để quyết định** (VisR-Bench tiếng Việt, dev, nhóm `short`, tỉ lệ đúng theo LLM-judge, ký hiệu J):
- Δ_O = J(O) − J(B1a), với B1a là baseline tăng `max_pixels` cân số token ảnh;
- Δ_best = max(J(C3), J(C4), J(C5)) − J(B1a).

*Sửa đổi 18/11/2026 (EM → LLM-judge).* Bản ghi ngày 17/11 dùng EM. Kết quả B0 trên dev cho thấy EM không đo được việc đọc đúng trên bộ này: với cùng prompt p2, model trả lời dài hơn đáp án chuẩn ở tiếng Việt (VisR `short`: trung vị 15 từ so với 6 từ của đáp án; 35% câu dài hơn 3 lần), nên EM chỉ 13,7% trong khi 50,6% câu trả lời chứa đáp án (DocVQA: EM 81, chứa 83). Khi đó Δ theo EM chủ yếu đo việc crop có làm model trả lời ngắn lại hay không. Tỉ lệ chứa đáp án cũng không dùng được vì tính đúng cả câu trả lời sai có lẫn chuỗi đáp án. Sửa đổi được ghi khi mới có kết quả B0 trên dev, **trước khi có kết quả dev của B1, O hay bất kỳ nhánh crop nào**; ngưỡng X, Y và bảng quy tắc giữ nguyên. LLM-judge chỉ được dùng khi Cohen's κ với người chấm trên 50 câu `short` của dev (seed cố định) đạt ≥ 0,6; nhãn người được duyệt từng câu từ đề xuất của Codex (chấm chỉ từ chữ, không thấy judge), báo cáo kèm số câu người sửa đề xuất và κ judge – Codex; không đạt thì quay về EM và ghi rõ trong báo cáo. Prompt sinh đáp án p2 giữ nguyên.

*Judge cụ thể (chốt 18/11/2026, trước khi chạy judge trên bất kỳ nhánh nào).* Gemini API gói miễn phí chỉ cho 20 lượt/ngày, không đủ cho khoảng 20–30 nghìn lượt chấm, nên judge chạy cục bộ trên Kaggle bằng `llama.cpp` (`notebooks/judge_local.ipynb`, `src/eval/judge.py`; prompt `j1`, temperature 0, đầu ra JSON giới hạn bằng schema, tắt chế độ suy nghĩ; judge không xem ảnh). Trọng số cố định nên tái lập được; phiên bản llama.cpp (commit) được ghi cùng kết quả.
- Judge chính: Qwen3.8-27B, GGUF `UD-Q4_K_M` (`unsloth/Qwen3.8-27B-GGUF`), chia layer qua 2 T4. Cách xa Qwen2.5 của model đang được chấm nhiều thế hệ.
- Judge đối chứng: Gemma 4 12B-it, GGUF QAT `q4_0` của Google (`google/gemma-4-12B-it-qat-q4_0-gguf`), khác họ; chấm 50 câu mẫu để báo cáo κ giữa hai judge và kiểm thiên vị của judge Qwen.
- Quy tắc chọn: Qwen3.8-27B là judge chính nếu chấm ≤ 2 giây/câu trên 50 câu mẫu; chậm hơn thì đổi vai cho Gemma 4 12B. Judge được chọn vẫn phải đạt κ ≥ 0,6. Không chọn judge theo κ.
- Mốc so sánh báo cáo kèm: luật "câu trả lời chứa đáp án chuẩn" (κ = 0,72 với nhãn người trên 50 câu mẫu). Judge LLM không vượt mốc này thì ghi rõ trong báo cáo.
- **Kết quả (19/11/2026):** Qwen3.8-27B chấm 1,94 s/câu, nên làm judge chính. κ với nhãn người = 0,92 (đồng thuận 96%), vượt ngưỡng 0,6 và vượt mốc luật "chứa đáp án" (0,72). Gemma 4 12B đạt κ 0,88; κ giữa hai judge 0,96. Người không sửa đề xuất nào của Codex trên 50 câu (κ người – Codex = 1,0), nên κ judge – Codex trùng κ judge – người. Llama.cpp commit `b5dbca1`. Chi tiết: `results/judge/judge_selection.json`. Judge cho qua một số lỗi dấu của model nhưng không nhất quán (`results/B0_base/README.md`), nên phần lỗi do dấu vẫn đo bằng F1 có dấu / bỏ dấu.
- **Chấm mù kiểm judge trên nhánh can thiệp (chốt 19/11/2026, làm trên dev trước khi chốt test):**
  - Lý do: κ = 0,92 chỉ đo trên câu trả lời của B0, còn so sánh chính được quyết định ở các câu mà C4 và C5 cho kết quả khác nhau.
  - Mẫu, lấy theo seed cố định:
    - (a) mọi cặp câu C4/C5 trong nhóm `short` của VisR dev mà judge chấm đảo đúng/sai (tối đa 40 cặp);
    - (b) 30 câu ngẫu nhiên trong nhóm judge chấm hai nhánh giống nhau.
  - Cách chấm: người chấm thấy câu hỏi, đáp án chuẩn và dự đoán, nhưng không biết dự đoán thuộc nhánh nào, không thấy nhãn judge, thứ tự câu xáo.
  - Báo cáo: tỉ lệ đồng ý với judge ở (a) và (b); với (a), chiều của C5 − C4 theo người và theo judge có trùng nhau không. Không đổi judge hay prompt judge dựa trên kết quả này; nếu lệch nhiều thì ghi vào báo cáo như một giới hạn.
  - *Bổ sung 22/12/2026, trước khi người chấm.* Trên dev ở s\* = 0,45, judge chấm C4 và C5 giống nhau ở cả 168 câu `short`; 162 câu hai nhánh trả lời giống hệt từng ký tự. Vì vậy (a) rỗng.
    - Giữ nguyên (b).
    - Thêm (c): 15 cặp B0/C5 và 15 cặp B0/C7 v2 (công thức D, bước 333) mà judge chấm đảo, chọn ngẫu nhiên (seed 0). Hai cặp này đại diện cho so sánh phụ của crop và của LoRA.
    - Cùng cách chấm mù. Cùng (câu hỏi, dự đoán) chỉ hiện một lần, nên trang có 83 mục.
    - Báo cáo (c) như (a): tỉ lệ đồng ý, và chiều của hiệu theo người so với theo judge.
    - Code: `src/eval/blind_audit.py`. Khóa (nhánh, nhãn judge) ở `results/judge/blind_audit_key.json`, người chấm không mở.
  - *Kết quả 26/12/2026 (một người chấm, 83 mục).* 67 mục có kết luận, 16 mục "không chắc" (12 mục trong đó judge chấm sai).
    - Trên 67 mục: trùng judge 62 (92,5%), κ = 0,83. Theo nhóm, bỏ mục không chắc: (b) 24/25, κ = 0,86; (c) 43/47, κ = 0,82.
    - Chiều của hiệu ở (c): 14/17 cặp đủ kết luận có hiệu trùng nhau. Tổng hiệu so với B0 trên các cặp đó, judge và người: C5 +7 và +5 (9 cặp); C7 v2 +8 và +7 (8 cặp).
    - Trên đủ 15 cặp mỗi nhánh, dù xếp mọi mục không chắc theo hướng bất lợi nhất cho nhánh can thiệp, hiệu theo người vẫn dương: C5 +2 (judge +7), C7 v2 +6 (judge +11).
    - Giới hạn: một người chấm, tỉ lệ không chắc 19%, cặp chỉ lấy từ các câu judge chấm đảo nên không ước lượng được độ lớn của mức tăng; so sánh chính C5 với C4 không được kiểm ở đây vì (a) rỗng.
    - Đã xem ảnh trang của 8 câu có đáp án chuẩn bị nghi ngờ hoặc cần đối chiếu: cả 8 đáp án chuẩn đều đúng, không sửa nhãn. Judge và prompt judge giữ nguyên. Quyết định của người chấm: `results/judge/blind_audit_decisions.json`.
- Đã loại: Granite 4.2 8B (tiếng Việt không có trong danh sách ngôn ngữ đã kiểm thử), UniRRM-14B (reward model tự sinh tiêu chí và chấm thang 1–5, sinh hàng nghìn token mỗi câu, không hợp chấm đúng/sai theo đáp án).

**Ngưỡng: Y = 8 điểm %, X = 4 điểm %.**
- Dev có 168 câu `short` (bộ nhãn cuối, 18/11/2026; bản ghi 17/11 dự kiến 140–150). Với 15–20% câu đổi kết quả giữa hai cấu hình, sai số chuẩn của hiệu ghép cặp khoảng 3–3,5 điểm %. Y = 8 điểm là khoảng 2,3–2,7 lần sai số chuẩn, và lớn hơn mức chênh test phát hiện được (khoảng 4,5–6,4 điểm với 387 câu `short` ở test, mục 7.1). Dưới mức này, khoảng trống của cả họ phương pháp crop không đủ lớn để một nhánh mới có cơ hội cho kết quả kiểm định được trên test.
- X = 4 điểm = Y/2: các nhánh crop theo attention lấy được dưới một nửa mức trần.

**Quy tắc:**

| Tình huống trên dev | Quyết định |
|---|---|
| Δ_O ≥ 8 và Δ_best < 4 | Khâu định vị là nút thắt. Thêm **C8** (dưới đây) |
| Δ_O ≥ 8 và Δ_best ≥ 4 | Crop theo attention đã lấy được phần đáng kể của trần. Không thêm nhánh; phân tích phần còn hụt bằng tỷ lệ crop chứa bbox |
| Δ_O < 8 | Phóng to không phải nút thắt chính trên tài liệu tiếng Việt. Không thêm nhánh crop; thời gian dành cho C6/C7 và phân tích lỗi (lỗi do dấu, theo `question_type`) |

**C8, Qwen2.5-VL tự khoanh vùng (chỉ chạy khi tình huống 1 xảy ra):**
- Bước 1: hỏi Qwen2.5-VL-3B tọa độ vùng chứa đáp án (đầu ra bbox dạng JSON mà model đã được huấn luyện). Prompt khoanh vùng chốt một lần trước khi chạy dev, không dò prompt.
- Bước 2: crop và trả lời giống hệt C5 (cùng kích thước crop tối thiểu, cùng cách đưa ảnh, cùng prompt p2). Không đọc được bbox thì dùng ảnh nguyên và ghi tỷ lệ lỗi đọc bbox.
- Không cần attention hay backward. Siêu tham số duy nhất được dò trên dev là kích thước crop, cùng lưới với C5.

**Ràng buộc:**
- Quyết định được ghi vào `results/extension_decision.json` (các giá trị Δ_O, Δ_best, số câu, ngày) ngay khi có kết quả dev của C3–C5 và O, dự kiến cuối tuần 7.
- C8 phải chạy được trên dev trước khi chốt cấu hình ở tuần 10; không kịp thì không chạy trên test và ghi rõ trong báo cáo.
- Nhiều nhất một nhánh thêm. So sánh chính vẫn là C5 vs C4. C8 vs C5 và C8 vs B1 thêm vào nhóm so sánh phụ, hiệu chỉnh Holm.
- Ngưỡng X, Y và quy tắc trên không được đổi sau khi đã thấy kết quả dev.

### 6.2. Cấu hình crop trên dev và cách chọn (khai báo trước, 20/11/2026)

Ghi trước khi chạy C4, C5, B1a, R, O trên dev 4 bộ (`src/crop/run_dev.py`, `notebooks/crop_dev.ipynb`).

**Cố định, không dò:**
- Siêu tham số HAVC theo paper: K = 8, α = 0,4, τ = 0,1, ngưỡng entropy 0,3; λ_c, λ_d như trong `src/crop/havc.py`. Scope mục 6 cho phép tinh chỉnh trên dev, nhưng không làm vì chi phí GPU; ghi là giới hạn.
- Cách đưa ảnh: ảnh gốc + ảnh crop (như mục 6.1), không quét chế độ chỉ ảnh crop.
- Ảnh crop phóng (bicubic) tới diện tích `max_pixels`, nên khoảng 1.024 token ảnh. Không phóng thì crop của ảnh cảnh, vốn nhỏ hơn `max_pixels`, không thêm điểm ảnh nào so với ảnh gốc.
- Prompt p2, giải mã tham lam, LLM fp16, vision tower fp32, như B0.

**Kích thước crop:**
- Cạnh cơ sở = s · √(W·H) của ảnh gốc. Dùng kích thước tương đối vì phải chọn một cấu hình chung cho 4 bộ có diện tích ảnh chênh nhau khoảng 8 lần; ViCrop dùng cạnh theo pixel. Hàm lấy hộp của ViCrop giữ nguyên (thử các tỉ lệ 1–2 lần cạnh cơ sở, chọn theo độ nhọn).
- Lưới: s ∈ {0,20; 0,30; 0,45}, tức diện tích cơ sở 4%, 9%, 20% ảnh. Ba mức thay cho bốn mức của lượt quét C3 cũ, để lượt quét vừa khoảng 5–7 giờ trên 2 × T4.

**Quy tắc chọn s\*:**
- s\* = argmax theo s của trung bình J(C4, s) và J(C5, s), với J là tỉ lệ đúng theo judge chính trên dev gộp 4 bộ (1.151 câu, mọi dạng đáp án). Bằng nhau thì lấy s nhỏ hơn.
- C4 và C5 dùng chung s\*, vì hai nhánh chỉ được khác nhau ở bộ head. Lấy trung bình hai nhánh để không nghiêng về nhánh nào.
- Kết quả ghi vào `results/crop_size_selection.json` (lệnh `python -m src.crop.run_dev select`). Không đổi lưới hay quy tắc sau khi thấy kết quả.

**B1a, R, O:**
- **B1a:** ảnh gốc với `max_pixels` gấp đôi (2 × 1.024 · 28 · 28), tức cùng ngân sách token ảnh với nhánh crop; không phóng ảnh. Ảnh nhỏ hơn mức này (TextVQA, ViTextVQA) thì B1a trùng B0; phóng to thuộc B1b. Số token ảnh được ghi từng câu để báo cáo.
- **R:** hộp cùng chiều rộng, chiều cao với hộp C5 của từng câu ở s\*, đặt ngẫu nhiên đều trong trang (seed theo `qid`).
- **O:** hợp các `evidence_bbox`, nới ra (giữ tâm) tới ít nhất kích thước hộp C5 của câu đó ở s\*, dời vào trong trang; hợp lớn hơn thì giữ nguyên. Đây là cách hiểu cụ thể của "kích thước crop đã chọn cho C5" ở mục 6.1.
- Với VisR-Bench, mỗi nhánh crop ghi thêm tỉ lệ diện tích bằng chứng nằm trong hộp, dùng cho phân tích ở mục 6.1 và mục 9.

**C3 (ViCrop `rel_att`), khai báo 21/12/2026, trước khi chạy C3 trên dev mới** (`src/crop/run_c3.py`, `notebooks/c3_dev.ipynb`):
- Bản đồ: theo code gốc mllms_know (`qwen2_5_methods.py`, tải 21/12/2026). Lấy attention ở layer 22 (mặc định của bản gốc), không dò layer. Lượt quét C3 cũ (p1, tháng 10) có thử layer 14/22/30, nhưng không dùng lại kết quả đó.
  - Prompt câu hỏi = câu hỏi + câu chỉ dẫn p2.
  - Prompt chung = "Write a general description of the image." + cùng câu chỉ dẫn, vì bản gốc nối cùng câu chỉ dẫn vào cả hai prompt.
- Hộp: hàm gốc `bbox_from_att_image_adaptive`, chép nguyên văn. Cạnh cơ sở theo cùng lưới tương đối với C4, C5: s ∈ {0,20; 0,30; 0,45}, cạnh = s·√(W·H). Bản gốc dùng 224 px với `max_pixels` 256·28·28; cạnh cố định không dùng chung được cho 4 bộ.
- Trả lời: giống hệt C4, C5 (ảnh gốc + crop phóng tới `max_pixels`, p2, greedy, 384 token). Bản gốc dùng câu chỉ dẫn "single word or phrase" và 20 token; C3 dùng prompt chung của mọi nhánh.
- Chọn s\*_C3 = argmax J(C3, s) trên dev gộp 4 bộ (1.151 câu, judge chính). Bằng nhau thì lấy s nhỏ hơn. Ghi vào `results/C3_vicrop/size_selection.json`.
  - C3 có s\* riêng vì là phương pháp khác.
  - C4, C5 giữ s\* = 0,45 đã chọn.
  - Không đổi lưới hay quy tắc sau khi thấy kết quả.
- Sau khi có J(C3), tính lại Δ_best ở mục 6.1 và ghi vào `results/extension_decision.json`. Quyết định 30/11/2026 (Δ_O = 5,36 < 8, nên không thêm nhánh) không phụ thuộc Δ_best, nên không đổi.
- Ghi chú đối chiếu (21/12/2026): hàm lấy hộp `bbox_from_att_map` mà C4, C5 đã dùng là bản tự cài trước khi có code gốc. Nó khác hàm gốc ở 3 điểm:
  - làm tròn số ô lưới (round thay vì int);
  - so độ nhọn với 8 cửa sổ lân cận thay vì 4;
  - không có nhánh xử lý cửa sổ phủ cả bản đồ.

  Không chạy lại C4, C5, vì cả hai dùng cùng hàm nên so sánh chính C5 vs C4 không bị ảnh hưởng. Đây là sai khác so với "lấy hộp như ViCrop" của paper HAVC và phải nêu trong báo cáo.
  - Mức ảnh hưởng, đo lại trên bản đồ HAVC thật đã lưu ở lượt sweep (s = 0,45, dev, không cần GPU): IoU giữa hộp của hàm gốc và hộp đã dùng có trung vị 0,93–1,00 tùy bộ; 69–78% câu có IoU > 0,8; 7–12% câu có IoU < 0,5.
  - Trên VisR, tỉ lệ phủ bằng chứng trung bình: C4 0,698 (hàm gốc) so với 0,728 (đã dùng); C5 0,716 so với 0,732.
  - Do đó C3 và C4/C5 khác nhau ở cả cách lấy bản đồ lẫn hàm lấy hộp. Để tách hai yếu tố, mỗi dòng kết quả C3 ghi thêm hộp của hàm tự cài (`bbox_selfimpl`).

### 6.3. Nhánh ghép H: chọn giữa crop và LoRA theo độ tin cậy (khai báo 22/12/2026, trước khi chạy)

Ngoài các nhánh đã duyệt; chỉ thay đổi inference, không train thêm. Cần báo GVHD.

**Lý do (số liệu dev, đã biết trước khi khai báo).**
- C5 và C7 v2 (công thức D, bước 333) đúng ở những câu khác nhau. Ở ViTextVQA, 41 câu C5 đúng còn C7 v2 sai, và 18 câu ngược lại. Ở VisR là 43 và 28 câu.
- Nếu luôn chọn được câu đúng trong hai câu trả lời, trần lý thuyết cao hơn C5 18 câu (ViTextVQA) và 28 câu (VisR).
- Ghép kiểu chồng lên (C7 v1 đọc thêm crop C5, mục 8.1) chỉ có lợi ở tiếng Anh. Ở tiếng Việt nó thua C5: ViTextVQA 212 so với 223, VisR 137 so với 162.

**Quy tắc chọn (cố định, không dò):** `src/hybrid/run_hybrid.py`.
- Mỗi câu dùng hai câu trả lời đã sinh sẵn của C5 và C7 v2, không sinh mới. Hai câu giống hệt từng ký tự thì lấy luôn.
- Model gốc (không adapter) đọc ảnh gốc ở `max_pixels` mặc định, với prompt p2 theo ngôn ngữ của bộ. Nối câu trả lời ứng viên và `<|im_end|>`, chạy một lượt forward.
- Điểm của ứng viên = trung bình log xác suất mỗi token (kể cả `<|im_end|>`). Chọn ứng viên có điểm cao hơn; bằng nhau thì lấy C5.
- Tổng log xác suất được ghi để báo cáo, nhưng không được thay quy tắc sau khi thấy kết quả dev.

**Tiêu chí đưa vào test:**
- Điều kiện: trên dev, trung bình 2 bộ tiếng Việt (ViTextVQA, VisR, mọi dạng đáp án) của J(H) − J(C5) ≥ 2 điểm %. J là tỉ lệ đúng theo judge chính. Kết quả ghi vào `results/H_hybrid/dev_decision.json`.
- Nếu đạt: trên test, H dùng chính đáp án test của C5 và C7 v2, cộng một lượt chấm xác suất.
  - Thêm H vs C5 và H vs C7 v2 vào nhóm so sánh phụ (hiệu chỉnh Holm).
  - So sánh chính C5 vs C4 không đổi.
- Nếu không đạt: không chạy H trên test, và báo cáo kết quả dev như một kết quả âm.

Báo cáo kèm, chỉ để mô tả: trần lý thuyết; tỉ lệ chọn đúng khi đúng một trong hai câu trả lời; tỉ lệ chọn C7 v2 theo từng bộ. Model gốc có thể thiên về câu trả lời viết hoa giống kiểu của chính nó (tức thiên về C5); đây là giới hạn đã biết của quy tắc.

**Kết quả dev (24/12/2026): không đạt tiêu chí, không chạy H trên test.** J(H) lần lượt ở TextVQA, DocVQA, ViTextVQA, VisR: 79,33 / 88,67 / 72,00 / 64,94 (C5: 79,33 / 90,67 / 74,33 / 64,54). Trung bình hai bộ tiếng Việt J(H) − J(C5) = −0,97 điểm. Khi chỉ một trong hai câu trả lời đúng, H chọn đúng 102/196 câu; H chọn C7 v2 ở 81/820 câu có hai đáp án khác nhau. Quy tắc chọn giữ nguyên, không dò lại.

### 6.4. Mốc tham chiếu: các VLM công khai (khai báo 25/12/2026, trước khi chạy)

**Lý do.** Mọi nhánh hiện chỉ so với Qwen2.5-VL-3B gốc, nên chưa biết các con số judge là cao hay thấp so với model đã được công khai tinh chỉnh cho tiếng Việt. GVHD yêu cầu bổ sung mốc này. Đây là tham chiếu, không phải phương pháp của đồ án và không vào nhóm kiểm định Holm. Mục này thay cho dòng "Vintern-1B để tham khảo" của B0.

**Model** (`src/vlm/run_reference.py`; revision ghim trong code):

| Model | Cỡ | Bản gốc để đo mức tăng | Vai trò |
|---|---|---|---|
| Vintern-1B-v3.5 | 1B | InternVL2.5-1B | Tinh chỉnh tiếng Việt |
| EraX-VL-2B-V1.5 | 2B | Qwen2-VL-2B | Tinh chỉnh tiếng Việt |
| Vintern-3B-beta | 3B | Không có (ghép Qwen2.5-3B với InternViT-300M) | Tinh chỉnh tiếng Việt, cùng cỡ với model của đồ án |
| EraX-VL-7B-V1.5 | 7B | Qwen2-VL-7B | Tinh chỉnh tiếng Việt, lớn hơn; báo cáo riêng |

Không chạy: Vintern-3B-R-beta (sinh chuỗi suy luận dài, khác dạng đầu ra), SenOCR-Vi (chỉ OCR), các repo tinh chỉnh không có mô tả dữ liệu và cách train.

**Hai chế độ, chỉ dev 4 bộ (1.151 câu):**
- `same` (chính), mọi model: prompt p2, greedy, 384 token và ngân sách ảnh như B0. Họ InternVL dùng tối đa 4 ô 448 × 448 = 802.816 điểm ảnh, đúng bằng `max_pixels` của B0, cộng một ảnh thu nhỏ theo code gốc. Đây là mức tối đa: code gốc chọn lưới ô theo tỉ lệ ảnh, nên một trang dọc thường chỉ nhận lưới 1 × 2 (khoảng 0,4 triệu điểm ảnh). Vì vậy Vintern có thể bị thiệt ở chế độ này trên trang tài liệu; chế độ `author` (tối đa 6 ô) bù phần đó. Số token ảnh được ghi từng câu.
- `author`, mọi model: số ô hoặc `max_pixels`, beam và repetition penalty theo model card của bản tinh chỉnh; bản gốc dùng đúng cấu hình của bản tinh chỉnh đi cùng; chỉ đưa câu hỏi, không nối câu chỉ dẫn p2; vẫn 384 token. Mục đích là không để model tham chiếu bị thiệt vì cấu hình. Lý do bỏ p2: khi chạy thử 8 câu dev trên CPU (25/12/2026, trước lượt chạy chính, chưa chấm điểm), Vintern-1B chép lại câu chỉ dẫn tiếng Anh ở 2/2 câu TextVQA. Số câu chép lại câu chỉ dẫn được đếm và báo cáo ở mọi model.
- `repetition_penalty` ở chế độ `same` theo file `generation_config` của từng repo, như B0 đã làm: Qwen2.5-VL-3B là 1,05, các model khác là 1,0. Giá trị thực dùng được ghi vào `dev_<model>_<chế độ>_config.json`.
- Model 1B và 2B chạy fp32; 3B và 7B chạy phần ngôn ngữ fp16, phần ảnh fp32. Đếm câu suy biến và câu chạm giới hạn 384 token.

**Đại lượng báo cáo:**
1. Điểm judge tuyệt đối. Khi so với các nhánh của đồ án, lấy chế độ có điểm VisR-Bench cao hơn của mỗi model tham chiếu.
2. Mức tăng so với chính bản gốc, ở cả hai chế độ (Vintern-1B − InternVL2.5-1B, EraX − Qwen2-VL), đặt cạnh C5 − B0 và C7 v2 − B0. Các model gốc khác nhau nên mức tăng công bằng hơn điểm tuyệt đối. Ở chế độ `same`, mức tăng lẫn cả khả năng làm theo câu chỉ dẫn p2, nên phải đọc cùng chế độ `author`.
3. Trung vị số từ của câu trả lời, để nhận ra model tả ảnh hoặc trả lời lan man thay vì trả lời thẳng.

**Kiểm tra độ tin cậy:**
- **Pipeline:** so TextVQA và DocVQA ở chế độ `author` với số trên model card (Vintern-1B 68,2 và 78,8; InternVL2.5-1B 72,0 và 84,8). Chỉ số và split khác nhau nên chỉ cần gần đúng; lệch lớn thì kiểm lại tiền xử lý trước khi kết luận model yếu.
  - *Kết quả kiểm 26/12/2026 (dev, 300 câu mỗi bộ, tỉ lệ câu trả lời chứa đáp án; khác chỉ số và split với model card nên chỉ so gần đúng):* Vintern-1B TextVQA 67,3 và DocVQA 70,0; InternVL2.5-1B 74,0 và 75,0 (DocVQA theo ANLS: 80,4). Mức này hợp lý, không thấy dấu hiệu lỗi tiền xử lý. EraX-2B thấp ở DocVQA (55,7, bản gốc 84,0) vì hay trả lời bằng tiếng Việt cho câu hỏi tiếng Anh. Giới hạn: phép kiểm này không có số trên model card cho Vintern-3B, model được chọn ở mục 6.5.
- **Trùng dữ liệu:** paper Vintern-1B (arXiv 2408.12480, đọc các đoạn về dữ liệu, chưa đọc toàn văn) liệt kê Viet-ViTextVQA-gemini-VQA trong dữ liệu train, và ViTextVQA dev/test của đồ án lấy từ tập test gốc. Chưa biết họ dùng ảnh của split nào. Model card InternVL và EraX đã đọc cũng không loại trừ được điều này. Vì vậy cột ViTextVQA của model tham chiếu ghi "có thể đã thấy ảnh", và kết luận dựa trên VisR-Bench. VisR-Bench cũng không kiểm được với model không công bố dữ liệu.
- **Judge:** κ = 0,92 chỉ đo trên đáp án của B0. Chấm thêm bằng judge đối chứng Gemma 4 12B trên 50 câu VisR `short` (seed 0) của mỗi model tham chiếu được đưa vào so sánh cuối, báo cáo tỉ lệ đồng ý; kèm EM, F1, tỉ lệ chứa đáp án.
  - *Làm rõ 26/12/2026, trước khi có điểm của model tham chiếu nào.* Gemma chấm mọi model đã tinh chỉnh tiếng Việt ở cả hai chế độ, không chờ biết model nào vào so sánh cuối. Mọi model dùng chung 50 câu. Thêm B0 trên đúng 50 câu đó làm mốc cho tỉ lệ đồng ý. Kết quả không đổi judge chính và không đổi điểm. Code: `src/eval/second_judge.py`.

### 6.5. Danh sách chạy test (chốt 25/12/2026 theo góp ý của GVHD, trước khi mở test)

GVHD đề nghị chỉ chạy test cho một vài phương pháp tốt nhất, để tránh trùng lặp và các nhánh không cải thiện đáng kể. Danh sách dưới đây đã được người dùng xác nhận ngày 25/12/2026, khi chưa có kết quả test của nhánh nào và chưa có điểm của model tham chiếu nào:

| Chạy test | Lý do |
|---|---|
| B0 | Mốc gốc |
| B1a | Mốc đơn giản nhất: chỉ tăng điểm ảnh. C5 phải hơn mốc này mới có ý nghĩa |
| C4, C5 | So sánh chính đã khai báo. C4 dùng chung lượt lấy attention với C5 nên thêm ít chi phí |
| C7 v2 | Nhánh fine-tune tốt nhất trên dev |
| Một model tham chiếu | Trong nhóm ≤ 3B đã tinh chỉnh tiếng Việt, lấy model và chế độ có điểm VisR-Bench dev cao nhất |

| Chỉ báo cáo trên dev | Hệ quả |
|---|---|
| C3, R, O | Phần ViCrop của RQ1 và đối chứng vị trí crop chỉ có kết luận trên dev |
| C6 (v1, v2) | So sánh C6 với C7 của RQ4 chỉ có kết luận trên dev |
| C7 v1, công thức DT, H | Các vòng thử trước khi chọn C7 v2; H đã không đạt tiêu chí ở mục 6.3 |

So sánh chính vẫn là C5 vs C4. Nhóm so sánh phụ hiệu chỉnh Holm trên test gồm: C4, C5, C7 v2 so với B0; C4, C5, C7 v2 so với B1a; C7 v2 so với C5. Model tham chiếu chỉ báo cáo mô tả, không vào nhóm Holm. Mục này thay cho danh sách so sánh phụ ở mục 6 và các câu nói mọi nhánh, nhánh O đều chạy test ở mục 6, 6.1 và 11.

**Quy trình chạy test một lần (viết 26/12/2026, chưa chạy test).** Code ở `src/eval/run_test.py` và `notebooks/test_run.ipynb`:

1. *Diễn tập trên dev:* 40 câu dev (mỗi bộ 10: 4 câu có hộp C4 khác C5, 3 câu nhiều token ảnh nhất ở B1a, 3 câu đầu còn lại). Đáp án của cả năm nhánh và hộp crop của C4, C5 phải trùng hẳn kết quả dev đã lưu; khác một câu thì không chạy test.
2. *Khóa cấu hình:* sau khi chọn được model tham chiếu trên dev và người dùng xác nhận lần cuối, ghi `results/test_run_lock.json` (siêu tham số, sha256 của adapter, danh sách head, code và dữ liệu, phiên bản thư viện). Có gì đổi sau khi khóa thì chương trình dừng.
3. *Chạy test:* diễn tập lại trong cùng phiên rồi mới đọc câu test. Phiên bị cắt thì chạy tiếp các câu còn thiếu. Notebook không in câu trả lời hay điểm trên test. Chỉ gộp khi đủ 2.080 câu của cả năm nhánh và không ghi đè kết quả đã có.
4. Model tham chiếu chạy test bằng `src/vlm/run_reference.py --split test`, chỉ nhận đúng model và chế độ đã khóa.

*Kết quả diễn tập 26/12/2026 (Kaggle T4 x2, chữ ký cấu hình `ac1479d51a99`):* cả năm nhánh trùng 40/40 câu dev, kể cả hộp crop của C4, C5; phiên bản thư viện giống lượt dev; VRAM đỉnh 10,6 GB; không có câu suy biến.

*Đổi thứ tự, ghi 26/12/2026 trước khi chạy test:* theo yêu cầu của người dùng, năm nhánh B0, B1a, C4, C5, C7 v2 được khóa và chạy test trước, song song với lượt dev của các model tham chiếu (thay cho bước 2 ở trên, vốn chờ chọn xong model tham chiếu). Cấu hình năm nhánh không phụ thuộc model tham chiếu. Model tham chiếu vẫn chọn theo đúng quy tắc đã khai báo, chỉ dựa trên điểm VisR-Bench dev, và phải ghi vào file khóa trước khi chấm judge kết quả test.

*Đã chạy xong test năm nhánh, nhập về ngày 26/12/2026:* đủ 2.080 câu mỗi nhánh, khớp shard gốc và file khóa; diễn tập trong cùng phiên trùng 40/40 ở cả năm nhánh; không có câu suy biến hay câu rỗng. Chưa tính điểm và chưa chấm judge kết quả test: chờ chọn model tham chiếu trên VisR-Bench dev.

*Chọn model tham chiếu 27/12/2026, trước khi chấm bất kỳ kết quả test nào:* **Vintern-3B-beta, chế độ `author`**. Điểm judge trên VisR-Bench dev (251 câu) của nhóm ≤ 3B đã tinh chỉnh tiếng Việt:

| Model | `same` | `author` |
|---|---|---|
| Vintern-1B-v3.5 | 34,3 | 49,8 |
| **Vintern-3B-beta** | 38,6 | **54,2** |
| EraX-VL-2B-V1.5 | 37,8 | 40,6 |

- Model này cũng cao nhất khi chỉ tính 168 câu `short` (65,5). Chênh với Vintern-1B `author` chưa có ý nghĩa thống kê (27/16, p = 0,13), nên đây là kết quả của quy tắc chọn, không phải kết luận model nào tốt hơn.
- Lượt chấm: judge chính tái lập 50/50 câu mẫu; Gemma đồng ý 49/50 câu với Vintern-3B `author`, thấp nhất là 43/50 với EraX-2B `same`.
- Đã ghi vào `results/test_run_lock.json`. Chạy test bằng `notebooks/reference_test.ipynb`: diễn tập 40 câu dev (10 câu đầu mỗi bộ) phải trùng hẳn đáp án dev đã lưu rồi mới đọc câu test.
- Judge chấm test năm nhánh có thể chạy trước khi model tham chiếu chạy xong test, vì model và chế độ đã khóa.

### 6.6. Kết quả test (ghi 28/12/2026, sau khi mở test)

Test chạy một lần với cấu hình đã khóa (chữ ký `ac1479d51a99`): 2.080 câu cho mỗi nhánh. Judge chính tái lập 50/50 câu mẫu và chấm đủ mọi câu test. Từ thời điểm này không đổi cấu hình, danh sách nhánh, chỉ số chính hay nhãn dựa trên kết quả test.

**Tỉ lệ đúng theo LLM-judge (%).** Cột đầu là chỉ số chính đã khai báo.

| Nhánh | Thay đổi so với model gốc | VisR `short` (387) | VisR mọi dạng (580) | ViTextVQA (500) | TextVQA (500) | DocVQA (500) |
|---|---|---|---|---|---|---|
| B0 | Không | 72,6 | 64,5 | 61,4 | 75,6 | 89,6 |
| B1a | Gấp đôi `max_pixels` | 77,8 | 68,4 | 62,6 | 76,4 | 89,8 |
| C4 | Thêm ảnh crop; head chọn bằng ảnh chẩn đoán tiếng Anh | 79,3 | 70,2 | 68,2 | 78,4 | 91,4 |
| C5 | Như C4; head chọn bằng ảnh chẩn đoán tiếng Việt có dấu | 78,8 | 69,7 | 68,8 | 78,4 | 91,6 |
| C7 v2 | LoRA trên 36 layer; không crop | 76,0 | 63,4 | 65,2 | 79,0 | 89,4 |
| Vintern-3B `author` | Model khác, đã tinh chỉnh tiếng Việt; chỉ tham chiếu | 73,1 | 60,7 | 77,2 | 73,8 | 77,2 |

**So sánh chính, C5 với C4 (VisR `short`): không phát hiện khác biệt.** Hiệu −0,5 điểm %, CI 95% [−1,8; +0,8], McNemar 2/4, p = 0,69.

- Bốn cột còn lại của bảng cho cùng kết luận (hiệu từ −0,5 đến +0,6 điểm %).
- Bỏ lần lượt từng tài liệu, hiệu nằm trong khoảng −0,6 đến −0,3 điểm %.
- Hai nhánh cắt đúng cùng một cửa sổ ở 487/580 câu VisR (84%) và trả lời giống hệt nhau ở 544/580 câu. Đổi bộ ảnh chẩn đoán vì vậy ít khi đổi được đầu vào của model.

**So sánh phụ trên VisR `short`** (hiệu theo điểm %, CI bootstrap theo câu, p McNemar đã hiệu chỉnh Holm trong nhóm 7 so sánh):

| So sánh | Hiệu | CI 95% | Đúng thêm / mất đi | p Holm |
|---|---|---|---|---|
| C4 − B0 | +6,7 | [+3,1; +10,3] | 40 / 14 | **0,004** |
| C5 − B0 | +6,2 | [+2,6; +10,1] | 40 / 16 | **0,011** |
| C7 v2 − B0 | +3,4 | [−1,3; +8,0] | 46 / 33 | 0,88 |
| C4 − B1a | +1,6 | [−2,6; +5,4] | 34 / 28 | 1,00 |
| C5 − B1a | +1,0 | [−2,8; +4,9] | 30 / 26 | 1,00 |
| C7 v2 − B1a | −1,8 | [−6,7; +2,8] | 41 / 48 | 1,00 |
| C7 v2 − C5 | −2,8 | [−7,2; +1,8] | 33 / 44 | 1,00 |

**Trên các bộ khác, so sánh phụ có ý nghĩa sau Holm (hiệu chỉnh riêng trong từng bộ):**

- ViTextVQA: C4 và C5 hơn B0 (+6,8 và +7,4; p = 0,001 và < 0,001) và hơn B1a (+5,6 và +6,2; p = 0,011 và 0,004).
- VisR mọi dạng: C4 và C5 hơn B0 (+5,7 và +5,2; p = 0,003 và 0,011); C7 v2 kém C5 (−6,2; p = 0,011).
- TextVQA, DocVQA: không so sánh nào có ý nghĩa.

**Trả lời các câu hỏi nghiên cứu**

- **RQ1:** mức tăng của crop so với B0 lớn hơn ở hai bộ tiếng Việt (5,2–7,4 điểm %) so với hai bộ tiếng Anh (1,8–2,8). Đây là mô tả, chưa kiểm định tương tác. Các bộ còn khác nhau về nguồn ảnh, cách đặt câu hỏi và điểm xuất phát, nên không quy hết chênh lệch cho ngôn ngữ. Phần ViCrop (C3) chỉ có kết quả dev.
- **RQ2:** crop cải thiện model gốc trên tài liệu tiếng Việt. Chưa chứng minh được crop hơn cách đơn giản là tăng số pixel trên VisR; trên ảnh cảnh tiếng Việt thì crop hơn.
- **RQ3: kết quả âm.** Chọn head bằng ảnh tiếng Việt có dấu không cho câu trả lời tốt hơn chọn bằng ảnh tiếng Anh.
- **RQ4:** C7 v2 chưa cho thấy cải thiện so với B0 trên tài liệu tiếng Việt. So sánh C6 với C7 chỉ có kết quả dev.

**C7 v2 theo dạng đáp án trên VisR (mô tả, không kiểm định)**

| Dạng | Số câu | B0 | C7 v2 | Số từ trả lời trung vị, B0 → C7 v2 |
|---|---|---|---|---|
| `short` | 387 | 72,6 | 76,0 | 12 → 5 |
| `list` | 158 | 46,8 | 36,7 | 63 → 31 |
| `long` | 35 | 54,3 | 45,7 | 57 → 31 |

- Trên `short`, EM của C7 v2 là 43,7% so với 23,3% của B0, trong khi judge chỉ tăng 3,4 điểm % và chưa có ý nghĩa. Phần lớn mức tăng EM đến từ câu trả lời gọn hơn.
- Đọc 25 câu `list` mà B0 đúng còn C7 v2 sai, Claude phân loại sơ bộ, chưa có người duyệt: 12 câu thiếu ý, 9 câu chung chung hoặc lạc ý, 4 câu chỉ sai vài ký tự.
- Mức tăng ở `list` trên dev (10 câu đúng thêm, 5 câu mất đi trên 69 câu; bản ghi đầu ngày 28/12 ghi nhầm 5 và 3, là số của công thức DT) không lặp lại trên test (9 và 25 trên 158 câu).

**Thời gian trung bình mỗi câu (gộp bốn bộ, T4):** B0 3,5 giây; B1a 5,2; C4 và C5 8,5 (gồm 2,4 giây lấy attention); C7 v2 3,3. C4 và C5 đo trong cùng một lượt lấy attention.

**Giới hạn**

- VisR test chỉ có 11 tài liệu, 3 tài liệu lớn nhất chiếm 62% số câu `short`. Bootstrap theo tài liệu cho C4 − B0 [+1,4; +12,0] và C5 − B0 [+0,6; +12,0]: vẫn dương nhưng gần 0 hơn. Các p bootstrap tương ứng (0,016 và 0,035) chưa hiệu chỉnh Holm và sẽ không còn dưới 0,05 nếu hiệu chỉnh cho 7 so sánh. McNemar giả định các câu độc lập. Bỏ lần lượt từng tài liệu, C5 − B0 vẫn dương (+4,3 đến +8,7).
- "Không phát hiện khác biệt" không đồng nghĩa với "bằng nhau". Với C5 − B1a, CI vẫn chứa mức chênh tới khoảng 5 điểm %.
- Scope không khai báo trước cách gộp Holm giữa các bộ. Ở đây hiệu chỉnh trong từng bộ; kết luận chính dựa vào VisR `short`.
- Trên ViTextVQA, 357/500 ảnh test đã nhỏ hơn `max_pixels` của B0, nên B1a gần như trùng B0 (422/500 câu trả lời giống hệt). Nhánh crop thì phóng to vùng cắt. Vì vậy mức C4, C5 hơn B1a ở bộ này lẫn cả tác dụng của việc phóng to ảnh, chưa tách được khỏi việc chọn đúng vùng (cần B1b, chưa chạy). Bổ sung khi viết báo cáo tổng kết, 28/12/2026.
- Vintern-3B hơn mọi nhánh trên ViTextVQA nhưng chưa kiểm tra model này có được huấn luyện trên ViTextVQA hay không. Kết quả chỉ để tham chiếu.

File kiểm định: `results/stats/test_*.json`.

## 7. Dataset

### 7.1. Đánh giá: thiết kế 2 × 2

| | Ảnh cảnh, ít chữ | Tài liệu, dày chữ |
|---|---|---|
| **Tiếng Anh** | TextVQA (tập validation) | DocVQA (tập validation) |
| **Tiếng Việt** | ViTextVQA (tập test) | **VisR-Bench tiếng Việt** (tự xây, có bbox) |

- **Ba bộ công khai:** lấy ngẫu nhiên với seed cố định, gồm 300 câu dev và 500 câu test mỗi bộ, không trùng ảnh/tài liệu giữa dev và test. Ban đầu dev có 100 câu; ngày 18/11/2026 (mới chạy B0, chưa chạy nhánh nào khác) thêm 200 câu dev mỗi bộ, lấy từ các nhóm ngay sau 600 nhóm đầu của cùng thứ tự xáo, nên 500 câu test và 100 câu dev cũ giữ nguyên từng câu (`dev_batch` = `orig` / `ext1`). Lý do: với 100 câu, chênh lệch nhỏ nhất giữa hai nhánh phát hiện được là khoảng 9–12 điểm; 300 câu còn khoảng 5–7 điểm.
- **VisR-Bench tiếng Việt:** 831 câu trên 19 tài liệu, 320 trang (bộ nhãn cuối sau hai vòng duyệt, 18/11/2026). Chia dev/test theo `document_id`, khoảng 30/70, chốt và ghi lại trước khi chạy nhánh nào. Quy tắc (script `src/data_prep/split_visr.py`):
  - duyệt hết 2^19 cách gán tài liệu vào dev, nên kết quả tất định, không cần seed;
  - ràng buộc: phần dev 27–33% số câu (chia theo tài liệu nên không đạt đúng 30%); dev ít nhất 5 tài liệu; không tài liệu nào chiếm quá nửa test;
  - trong các cách thỏa ràng buộc, chọn cách có tổng khoảng cách biến phân toàn phần (TVD) giữa dev và test nhỏ nhất trên ba phân bố: `question_type`, dạng đáp án, cờ dấu; hòa thì lấy cách có phần dev gần 30% hơn;
  - chỉ dùng nhãn, không dùng kết quả model. Chạy một lần sau khi loại bằng chứng đã chốt; cấu hình, phân bố hai phần và 10 cách gán tốt nhất lưu ở `data/qa/visr_bench_vi_v2_split.json`.
- *Soát lại nhãn test 26/12/2026, trước khi chạy model nào trên test.* Claude đọc ảnh vùng bằng chứng của 100/580 câu test chọn ngẫu nhiên (seed 0): không thấy đáp án chép sai chữ, số hay dấu. Ba câu được đưa cho người dùng quyết định: sửa hai (một ý bị tách thành hai; mất chữ "hoặc"), giữ một (câu hỏi hơi mơ hồ). Giới hạn: người soát thấy đáp án trước khi đọc ảnh, và chỉ 8 câu được xem cả trang. Danh sách: `data/qa/visr_test_recheck_100.json`; bằng chứng: `data/qa/visr_bench_vi_v2_gold_fixes.json`.
  - Lý do chọn 30/70: dev cần đủ câu `short` cho quy tắc mở rộng (mục 6.1; với khoảng 166 câu, sai số chuẩn của Δ_O khoảng 4 điểm, nên Y = 8 xấp xỉ 2 lần sai số chuẩn) và để chọn siêu tham số LoRA. Hạ dev xuống 20% chỉ làm test nhạy hơn khoảng 0,3–0,5 điểm, còn nâng lên 50% làm test kém nhạy hơn khoảng 1 điểm (McNemar, α = 0,05, power 80%). Với khoảng 390 câu `short` ở test, độ lệch nhỏ nhất C5 – C4 phát hiện được là khoảng 4,5–6,4 điểm (tùy tỉ lệ câu bất đồng giữa hai nhánh, 10–20%); đây là giới hạn của bộ dữ liệu, ghi vào báo cáo.
- So sánh giữa các ô dựa trên **mức chênh trước và sau can thiệp** trong cùng một bộ, không so điểm tuyệt đối giữa các bộ. Lý do: Qwen2.5-VL có thể đã học tập train của TextVQA/DocVQA.

### 7.2. Train cho C6, C7

**Tạm chốt 24/11/2026, GVHD đã đồng ý (người dùng báo 05/12/2026), khoảng 18.000 câu, C6 và C7 dùng cùng một danh sách:**

| Loại | Bộ, phần dùng | Câu (xấp xỉ) | Tỉ lệ | Nhãn |
|---|---|---|---|---|
| Trang dày chữ | Viet-ComputerScience-VQA: **chỉ lấy ảnh**, Codex và Antigravity viết câu hỏi và đáp án ngắn | 6.000 | 33% | LLM viết; mỗi người gán có cổng riêng: Codex 145/145, Antigravity 168/168 (dưới đây) |
| Trang dày chữ | SEA-Vision phần parsing, chỉ `pilot_train` | 592 | 3% | Codex đề xuất; cổng 100 câu đạt 99/100 (sửa 05/12/2026, trước đây duyệt 100%) |
| Infographic | ViInfographicVQA single-image train, `image-span` và `multi-span` | 5.000 | 28% | Gemini sinh, người duyệt |
| Biểu đồ, bảng | ChartTableViVQA, chỉ câu tra ô | 1.900 | 10% | GPT-4o sinh, người Việt duyệt |
| Ảnh cảnh và tài liệu | MTVQA tiếng Việt, tập train (4.011 câu) | 2.300 | 13% | Người bản ngữ gán |
| Ảnh cảnh | ViTextVQA, tập train | 2.000 | 11% | Người gán (16 sinh viên được huấn luyện, trưởng nhóm giám sát; xác minh 05/12/2026, dưới đây) |

- **Vì sao đổi:** danh sách cũ (ViInfographicVQA, ViTextVQA, MTVQA) gần như không có trang tài liệu dày chữ như VisR-Bench.
- **Quy tắc khóa (đặt trước):**
  - Thêm nguồn mới chỉ trước lượt train đầu tiên của C7, và phải qua cùng các cổng: kiểm trùng với mọi tập đánh giá; nhãn LLM chưa duyệt hết thì qua cổng duyệt mẫu. Bộ đang chờ quyền tải (Viet-Doc-VQA-II, Viet-Doc-VQA-verIII) thuộc trường hợp này.
  - Thành phần và tỉ lệ khóa tại lượt train đầu tiên (không tính lượt chạy thử đo VRAM). Không đổi sau khi có bất kỳ kết quả dev nào của C6/C7. *(Sửa đổi 14/12/2026: vòng v2 dùng danh sách mới, khai báo ở mục 8.1; danh sách và kết quả v1 giữ nguyên.)*
  - Danh sách mẫu lấy bằng script với seed cố định, lưu cùng kết quả.
- **Computer Science (`src/data_prep/codex_page_qa.py`):** ngưỡng đặt trước và commit trước khi Codex chạy (23/11): ≥ 95% câu đạt, trên ít nhất 100 câu. Kết quả 24/11: 145/145 câu trên 77 trang (1 câu "đúng nhưng dở", không đưa vào train). Ba lưu ý phải ghi khi báo cáo:
  - người duyệt chấm trên trang duyệt không ghi ảnh đã hiện; có lời xác nhận của người duyệt và Claude kiểm chéo cả 145 câu;
  - chỉ có 31 cuốn sách; 50% đáp án mẫu có dấu;
  - ảnh rộng 700 px nên vào model gần như không bị thu nhỏ, còn trang VisR (mẫu 30 ảnh: rộng khoảng 1.550–3.300 px) bị thu nhỏ mạnh. Nguồn này gần VisR về mật độ chữ, không gần về cỡ chữ thực tế.

  Chạy phần còn lại phải đúng prompt và model của mẫu (Codex sol, mức ultra), có giới hạn số trang mỗi sách đặt trước khi chạy.
- **Người gán thứ hai cho Computer Science: Antigravity** (thêm 01/12/2026, model "Gemini 4 Hydrogen", chế độ XHigh; quy tắc ghi trong `codex_page_qa.py`, mục ANTIGRAVITY):
  - cổng riêng, cùng ngưỡng với Codex (≥ 95% trên ≥ 100 câu, câu phải sửa tính trượt), mẫu là lô 161→158 của cs_full; prompt chỉ khác prompt Codex ở phần thao tác (thư mục, lệnh kiểm);
  - lọc sớm trước cổng (khai báo trước, ngưỡng 95%): trả lời 145 câu mẫu cổng Codex, khớp chính xác 138/145 = 95,2%;
  - kết quả cổng 05/12/2026: **168/168** câu trên 84 trang (Wilson 95%: 0,978–1,0, chưa tính cụm theo trang);
  - phần chạy tiếp (lô 157→118, 1.579 câu) được giao trước khi duyệt mẫu, song song với Codex, với điều kiện chỉ dùng nếu mẫu qua cổng. Nay mẫu đã qua.
  - *Sửa quy tắc danh sách train cs_full:* tập câu xác định theo lô giao (Codex đi lên từ lô 000, Antigravity đi xuống từ lô 161, không lô nào hai bên cùng làm), dừng khi đủ khoảng 6.000 câu; mỗi câu ghi người gán (`annotator`) để phân tích theo người gán.
- **SEA-Vision:** phần VQA không dùng (đáp án là bản dịch ngược). `pilot_holdout` **không** vào dữ liệu train của C6/C7, để đo cổng dừng của C9.
  - *Sửa 05/12/2026 (người dùng chọn), thay duyệt 100% bằng cổng 100 câu:* cổng Codex của Computer Science không áp sang được vì prompt khác. Trước khi bốc mẫu đã ghi `data/processed/codex_seavision_c9/gate_declaration.json`: ngưỡng giữ nguyên ≥ 95/100, seed 20261205, bộ lọc tự động (loại 132 câu nhạy cảm theo cờ Codex hoặc từ khóa, 25 câu trùng dòng bằng chứng, 4 câu đáp án lệch lớp chữ PDF, 2 câu độ tin thấp), tập đóng băng 743 câu. Kết quả: **99/100** giữ nguyên, 1 sửa → qua. `gate-merge` ghi `data/qa/seavision_c9_v1.jsonl`: 743 câu (643 nhận tự động), 592 `pilot_train`, 151 `pilot_holdout`.
  - Ít hơn mức 800 dự kiến, chủ yếu do lọc nội dung nhạy cảm; phần thiếu bù bằng Computer Science. 257 trang SEA Codex chưa làm không thuộc cổng (model của các lượt SEA không được ghi lại) và không dùng.
- **ChartTableViVQA:** "tra ô" là câu có đáp án là một con số in sẵn trong bảng hoặc trên biểu đồ, không cần so sánh, đếm hay tính (luật ở `src/data_prep/count_train_sources.py`). Luật cũ đếm khoảng 3.900 câu là quá lỏng; luật chặt còn 1.906 câu (717 biểu đồ, 1.189 bảng). Xem 36 câu biểu đồ ngẫu nhiên: 36/36 có in con số trên hình, 1 câu nhãn sai. Đây là kiểm sơ bộ; phải kiểm 100 mẫu trước khi train.
  - *Kiểm 100 mẫu, khai báo 05/12/2026 trước khi bốc mẫu* (`src/data_prep/charttable_check.py`, `data/processed/charttable_check/declaration.json`): 100 ảnh của tập tra ô, mỗi ảnh một câu, seed 20261206. Câu đạt khi đáp án đúng theo ảnh **và** giá trị đáp án in thấy được trên ảnh. Codex hoặc Antigravity chấm trước như LLM judge; người dùng duyệt lại từng câu và chỉ quyết định của người dùng được tính. Đạt ≥ 95% thì dùng; dưới 95% thì bỏ ChartTableViVQA khỏi train, không bù.
- **ViTextVQA, quy trình gán nhãn (xác minh 05/12/2026):** theo arXiv 2404.10652 v5 (đọc nguyên văn mục 1–3.2.3 bản HTML, gồm toàn bộ mục 3.1 "Dataset Creation"; chưa đọc phụ lục), câu hỏi và đáp án do 16 sinh viên được huấn luyện viết tay; mỗi 4 người có một thành viên giám sát; kiểm chính tả, chuẩn hóa định dạng, giám sát viên kiểm; người gán phải đạt F1 > 70% so với đáp án tham chiếu của giám sát viên trên 100 mẫu (vòng 1 trung bình 81,83%, vòng 2 85,34%). Mô hình chỉ dùng để lọc ảnh (SwinTextSpotter), không viết câu. Bộ này thuộc loại "có người viết", không cần cổng.
- **Danh sách train (`src/lora/build_train.py`, khai báo 05/12/2026 trước khi dựng):**
  - Kiểm trùng ảnh thống nhất: dHash 256 bit của mọi ảnh train so với mọi ảnh dev và test của cả 4 bộ đánh giá; khoảng cách ≤ 20 bit thì loại (cùng ngưỡng `EVAL_BITS` của Computer Science). Số ảnh bị loại ghi theo từng nguồn.
  - Mỗi ảnh tối đa **3 câu** với các bộ công khai (ViTextVQA, MTVQA, ViInfographicVQA, ChartTableViVQA); Computer Science giữ giới hạn 2 câu mỗi trang của prompt. Bốc theo ảnh với seed cố định khi nguồn nhiều hơn hạn mức.
  - Computer Science: lấy mọi câu hợp lệ của các lượt còn hiệu lực đã qua cổng (Codex, Antigravity), bỏ câu lỗi định dạng hoặc còn trùng từ, bỏ câu thuộc trang có cờ nhạy cảm, bỏ câu "đúng nhưng dở" của mẫu cổng Codex; mỗi câu ghi `annotator`. Mọi nguồn đều ghi người gán.
  - C6 và C7 dùng đúng một file `train.jsonl` cùng thứ tự; mẫu dài hơn 1.500 token bị bỏ và đếm lại bằng processor.
  - Giới hạn câu mỗi ảnh được ưu tiên hơn hạn mức trong bảng: bản nháp 05/12 cho ViInfographicVQA 4.574/5.000 (1.642 ảnh) và ChartTableViVQA 1.765/1.900; tổng dự kiến khoảng 17.700 câu khi Computer Science gán xong.
  - **Bản dựng chính thức 06/12/2026** (`data/processed/lora_train/meta.json`, `draft: false`, sha256 `train.jsonl` b8ce8646…38b2bc): **17.755 câu** = Computer Science 6.525 (Codex + Antigravity, sau khi bỏ 6 câu có cờ nhạy cảm và 1 câu "weak" ở cổng) + ViInfographicVQA 4.574 + MTVQA-VI 2.299 (bỏ 1 câu dài hơn 1.500 token) + ViTextVQA 2.000 (bỏ 14 ảnh giống ảnh đánh giá) + ChartTableViVQA 1.765 (kiểm 100 mẫu: người duyệt 100/100 đạt, Codex chấm trước 98/100) + SEA-Vision 592. Tỉ lệ đáp án có dấu 0,659; dài nhất 1.431 token. 1 epoch = 17.755 // 8 = 2.219 bước; adapter lưu ở bước 739, 1.479, 2.219.
  - **Mở rộng 07/12/2026 (người dùng chọn, trước lượt train thật đầu tiên, chưa có kết quả nào của C6/C7):** thêm phần còn lại của Viet-ComputerScience-VQA trong giới hạn 250 trang mỗi sách (tính cả mẫu và `cs_full`), cùng thứ tự seed: 1.372 trang, dự kiến khoảng 2.100 câu, tổng khoảng 19.900 câu. Cùng nguồn, cùng prompt đóng băng, cùng hai người gán đã qua cổng (Codex model `sol`/`ultra`, Antigravity "Gemini 4 Hydrogen" XHigh) nên không có cổng riêng. Codex làm lô 000–015 (`cs_ext`), Antigravity lô 054–016 (`cs_agy_ext`, sổ giao `cs_ext_agy_ledger.json`). Bản dựng 17.755 câu ở trên bị thay bằng bản dựng sau khi gán xong; số bước 1 epoch và các mốc lưu adapter tính lại theo số câu mới. Không thêm nguồn khác (đã cân nhắc nới giới hạn câu mỗi ảnh, Viet-Doc-VQA-II chưa được cấp quyền, Vi-VLM/Vista là nhãn LLM dạng hội thoại trên ảnh không phải tài liệu).
  - **Bản dựng chính thức 07/12/2026, thay bản 06/12** (`draft: false`, sha256 `train.jsonl` 0c556f55…151bf502): **19.913 câu** = Computer Science 8.683 (mẫu cổng Codex 143, `cs_full` 3.846, mẫu cổng Antigravity 168, `cs_agy_full` 2.368, `cs_ext` 591, `cs_agy_ext` 1.567; tổng cộng bỏ 12 câu có cờ nhạy cảm, trong đó 6 câu ở phần mở rộng, và 1 câu "weak" ở cổng) + ViInfographicVQA 4.574 + MTVQA-VI 2.299 + ViTextVQA 2.000 + ChartTableViVQA 1.765 + SEA-Vision 592. Phần mở rộng: Codex 400 trang (101 bỏ, 595 câu), Antigravity 972 trang (176 bỏ, 1.569 câu), 0 lỗi định dạng. Tỉ lệ đáp án có dấu 0,664; dài nhất 1.431 token. 1 epoch = 19.913 // 8 = 2.489 bước; adapter lưu ở bước 829, 1.659, 2.489.
  - **Rò rỉ ảnh của ViTextVQA (phát hiện 05/12/2026):** 14 ảnh trong tập train công khai cách ảnh đánh giá 2 × 2 (lấy từ tập test) 0–16 bit dHash, phần lớn 0–2 bit, tức tập train và test gốc có chung ảnh dưới id khác. Bước kiểm dHash đã loại các ảnh này. Dữ liệu chạy thử LoRA (`trial_data.py`) chỉ loại theo id, nên adapter chạy thử có thể đã thấy vài ảnh này; lượt thử chỉ dùng kiểm pipeline và chọn độ chính xác số học, nên chỉ ghi là hạn chế của lượt thử.
- **ViInfographicVQA:** giữ 443 câu ảnh loại "Quốc phòng - An ninh" (người dùng quyết 24/11: bộ công khai, đã có người duyệt). Đây là ngoại lệ so với quy tắc lọc nội dung nhạy cảm áp cho dữ liệu tự làm.
- **Chuẩn hóa đáp án, chung cho mọi bộ:** NFC, bỏ khoảng trắng thừa, bỏ dấu chấm cuối câu; giữ đơn vị và cách viết số.
  - *Thêm 30/11/2026, trước lượt train đầu tiên (`src/lora/common.py`, `norm_answer`):* gỡ khoảng trắng trước `, . : ; ? ! )` và sau `(`, gỡ khoảng trắng giữa chữ số và `. , : /` ("27 / 03" → "27/03", "p . 1 , phu nhuan" → "p. 1, phu nhuan"); giữ " - " giữa các từ, không đổi hoa/thường. Lý do: đáp án ViTextVQA được tách token sẵn (17% có khoảng trắng quanh dấu câu, so với 1% ở VisR-Bench), adapter chạy thử học theo kiểu viết đó, làm EM/F1 lệch dù nội dung đúng. Chỉ áp cho đáp án train; câu hỏi giữ nguyên. Đổi 6.247/35.159 đáp án ViTextVQA train. Mọi đáp án ViTextVQA vẫn toàn chữ thường (không khôi phục được hoa/thường); EM/F1 và judge đều không phân biệt hoa/thường.
  - *Thêm 30/11/2026, trước lượt train đầu tiên:* xuống dòng giữa các ý đổi thành "; " (bỏ `,` hoặc `;` ở cuối dòng để không thành ",;"). Lý do: MTVQA ghi đáp án liệt kê mỗi ý một dòng (197/4.011 câu); gộp thành khoảng trắng sẽ mất ranh giới giữa các ý, trong khi prompt p2 và đáp án chuẩn VisR-Bench ngăn các ý bằng dấu chấm phẩy. Các nguồn khác không có đáp án nhiều dòng.
- **Độ dài tối đa mỗi mẫu train: 1.500 token** (chốt 30/11/2026, trước lượt train đầu tiên; `--max_len` trong `src/lora/train.py`). Mẫu dài hơn bị bỏ khi dựng danh sách train và số mẫu bị bỏ ghi cùng kết quả. Lý do: LoRA fp16 sát trần VRAM của T4 (mục 8); lượt chạy thử đã chạy tới 1.278 token. Theo cận trên (1.024 token ảnh cộng phần chữ, sau chuẩn hóa), chỉ 3 câu MTVQA vượt 1.500 (dài nhất 1.754); các nguồn khác dài nhất 1.467 (ViInfographicVQA). Số câu bị bỏ thật tính bằng processor khi dựng danh sách.
- Ô ảnh cảnh tiếng Việt (ViTextVQA) cùng loại với một phần dữ liệu train; ô tài liệu tiếng Việt chỉ gần một phần. Phân tích RQ4 dựa trên sự khác biệt này.
- Chi tiết các nguồn ở [Nguon_du_lieu_tieng_Viet.md](Nguon_du_lieu_tieng_Viet.md).

### 7.3. Ảnh chẩn đoán head

Khoảng 1.000 ảnh tiếng Anh và 1.000 ảnh tiếng Việt, tự sinh, dùng cho C4, C5 (đã làm).

### 7.4. Quy định chung

- **Chia theo tài liệu:** không tài liệu nào xuất hiện ở cả dev và test. Tài liệu dev/test không bao giờ dùng để train.
- **Trường dữ liệu:** `document_id`, `page_id`, `image`, `question`, `answer`, `evidence_bbox`, `question_type` (small_detail / table / text, gán bằng luật ở mục 9), `has_diacritic`, `split`.
- **Quy trình tạo (VisR-Bench tiếng Việt):** câu hỏi gốc của VisR-Bench → VLM mạnh sinh nháp đáp án + bbox → người duyệt 100% (vòng 1: 109 câu; vòng 2: 936 câu).
- **Kiểm tra chất lượng:** 2 người gán độc lập trên ≥20% test, báo cáo Cohen's κ (đáp án) và IoU (bbox).

## 8. Mô hình và công nghệ

| Thành phần | Lựa chọn |
|---|---|
| VLM | Qwen2.5-VL-3B (chính); Vintern-1B (baseline tham khảo) |
| Can thiệp crop | Code ViCrop ([mllms_know](https://github.com/saccharomycetes/mllms_know), MIT, đã hỗ trợ Qwen2.5-VL); HAVC **tự cài đặt** trên nền code ViCrop (paper không công bố code) |
| LoRA | PEFT; LoRA fp16 cho C6, C7 (sửa đổi 30/11/2026, dưới đây; bản trước: QLoRA 4-bit nếu thiếu VRAM); chỉ cập nhật adapter |
| Đánh giá | EM, F1, LLM-judge cục bộ (`llama.cpp` trên Kaggle) |

Lưu ý kỹ thuật:
- Lấy attention cần chế độ eager attention; T4 không hỗ trợ bf16 gốc và FlashAttention-2, nên dùng fp16 và giới hạn `max_pixels`.
- Ngoại lệ (từ 17/11/2026): **vision tower chạy fp32**, phần LLM giữ fp16. Với vision tower fp16, 6/409 câu dev bị tràn số ở `visual.blocks.31.mlp.down_proj`; đổi sang fp32 sửa cả 6 câu, tốn thêm khoảng 1,4 GB VRAM. Áp dụng cho mọi nhánh và cho chẩn đoán head (`src/vlm/qwen.py`, `notebooks/fp16_overflow_diag.ipynb`).
- HAVC và `grad_att` cần backward lúc inference, nên tốn VRAM; đo trước trên dev.
- Lúc train LoRA không cần lấy attention weights, nên không bắt buộc eager. Dùng gradient checkpointing và giới hạn `max_pixels`.
- **Sửa đổi 30/11/2026: C6, C7 train bằng LoRA fp16, không dùng QLoRA.** Ghi trước lượt train đầu tiên và trước khi có bất kỳ kết quả đánh giá nào của C6/C7 (chỉ mới có lượt chạy thử, `notebooks/lora_trial.ipynb`, `results/C7_lora_full/trial/`, `results/C7_lora_full/lora_precision_decision.json`).
  - Quy tắc ghi trong notebook chạy thử trước khi chạy: chọn LoRA fp16 nếu chạy hết 50 bước không hết VRAM, không quá 3 bước bị GradScaler bỏ, và VRAM *reserved* đỉnh chừa ít nhất 1 GB; ngược lại QLoRA. Lượt fp16 qua hai điều kiện đầu nhưng reserved đỉnh 14,42 GB, nên theo chữ thì ra QLoRA.
  - Lý do sửa: (1) tiêu chí reserved không phân biệt được hai cấu hình: QLoRA allocated 9,28 GB nhưng reserved cũng 14,18 GB, vì bộ cấp phát giữ lại bộ nhớ khi ảnh có kích thước khác nhau; (2) chính mục này ghi "QLoRA 4-bit nếu thiếu VRAM", trong khi LoRA fp16 chạy hết 50 bước (allocated đỉnh 13,1 GB) không hết VRAM; (3) adapter QLoRA đem sang nền fp16 (thiết lập suy luận của B0, mục 6) chỉ cho cùng đáp án với nền 4-bit ở 8/16 câu dev chạy thử, tức train và suy luận lệch nền. Phép so này là kiểm nhất quán đã lên kế hoạch, không phải độ chính xác, nhưng có dùng đáp án dev nên ghi rõ ở đây.
  - Giảm rủi ro hết VRAM: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, checkpoint mỗi 10 bước và chạy tiếp được (đã kiểm). Mẫu dài nhất của các nguồn dự kiến khoảng 1.467 token (15 câu ViInfographicVQA vượt 1.278 token, mức dài nhất đã chạy trong lượt thử).
  - Chi phí đo trong lượt thử: LoRA fp16 6,5 s/mẫu (QLoRA 7,3 s/mẫu); 7,37 triệu tham số train ở C7, 2,46 triệu ở C6.
- Hạn mức Kaggle khoảng 30 giờ GPU/tuần; đo thời gian một lượt train trước khi lên kế hoạch số cấu hình.
- **Siêu tham số và chọn số bước của C6, C7 (khai báo 05/12/2026, trước lượt train đầu tiên và trước mọi kết quả dev của C6/C7; người dùng chọn):**
  - Cố định cho cả hai nhánh, lấy theo lượt chạy thử: LoRA r = 16, α = 32, dropout 0,05; AdamW lr 2e-4; batch hiệu dụng 8 (tích lũy gradient); `max_grad_norm` 1,0; seed 0; LoRA fp16 + GradScaler; `max_pixels` và prompt như B0. Lịch lr: khởi động tuyến tính 2% số bước, rồi giảm tuyến tính về 0 ở cuối **1 epoch** của danh sách train.
  - Lưu adapter ở 1/3, 2/3 và cuối epoch (làm tròn xuống theo bước). Đánh giá cả 3 checkpoint của **cả C6 và C7** trên dev 4 bộ, chấm bằng judge đã chốt.
  - Chọn **một** số bước chung cho hai nhánh: số bước có trung bình độ chính xác judge của C6 và C7 trên dev gộp 4 bộ cao nhất (cùng cách chọn s\*, mục 6.2); hòa thì lấy số bước nhỏ hơn. Test chạy một lần với checkpoint đã chọn của mỗi nhánh. Không đổi r, α, lr theo kết quả dev (không đủ GPU để dò); ghi là giới hạn.
  - C6 và C7 train trên cùng loại GPU, đánh giá trên T4 như các nhánh khác. GPU train là **T4**, cùng loại GPU với lúc đánh giá: chạy trên Kaggle T4 x2, C7 ở GPU 0 và C6 ở GPU 1 song song, mỗi nhánh một tiến trình một GPU như lượt chạy thử (`notebooks/lora_train_kaggle.ipynb`; mỗi phiên tự dừng sau checkpoint khi đã train khoảng 630 phút, phiên sau chạy tiếp); smoke trên Colab T4 ngày 05/12 (7,1 s/mẫu, VRAM đỉnh 13,1 GB, model gốc 16/16 trùng B0) xác nhận cài đặt; sửa đổi 06/12/2026, trước lượt train thật đầu tiên: dự định ban đầu là A100, nhưng gói Colab Pro không cấp ổn định A100 hay L4 (phiên chọn hai loại này nhiều lần bị cấp T4). Cài đặt đã chạy thử trên Kaggle T4 (30/11/2026: 6,5 s/mẫu, VRAM đỉnh 13,1/15 GB), nên mỗi nhánh mất khoảng 30 giờ, chạy qua nhiều phiên bằng checkpoint. Đổi GPU train không ảnh hưởng phép so C6 vs C7 vì hai nhánh dùng cùng GPU; siêu tham số giữ nguyên.

### 8.1. Vòng LoRA v2 (khai báo 14/12/2026, trước mọi lượt train v2; người dùng chọn thiết kế)

**Đây là sửa đổi có chủ ý quy tắc khóa ở mục 7.2** ("không đổi sau khi có bất kỳ kết quả dev nào của C6/C7").
- Danh sách v1 (19.913 câu), các adapter v1 và mọi kết quả dev v1 giữ nguyên. Chúng được báo cáo dù v2 tốt hay xấu.
- v2 là một danh sách train mới, khóa tại lượt train v2 đầu tiên. Thay đổi sau đó tính là vòng v3 và phải khai báo riêng.
- Test vẫn chỉ chạy một lần, sau khi đã chọn xong giữa v1 và v2.
- Lý do: mục tiêu là phân tích rồi cải thiện trên dev (người dùng quyết 12/12/2026), không phải kết luận sau một lượt.

**Những gì đã thấy trước khi viết khai báo này (đều trên dev):**
- **Chọn bước v1.** Bước 829 được chọn theo quy tắc ở trên. Trung bình C6 và C7 theo bước: 829 → 0,7254; 1.659 → 0,7238; 2.489 → 0,7172.
- **C7 và C6 so với B0:** chỉ tăng có ý nghĩa ở TextVQA. Hai bộ tiếng Việt không tăng.
  - ViTextVQA: B0 0,667, C7 0,647, C6 0,630.
  - VisR: B0 0,510, C7 0,522, C6 0,502.
  - VisR list: C7 0,261, B0 0,319.
- **C7 + crop C5 (phân tích bổ sung 2):** 0,765 trên dev gộp. Thấp hơn C5 ở VisR list.
- **Phân tích lỗi** (`docs/LoRA_v2_ghi_chu.md`, có đính chính sau phản biện độc lập, mục 7):
  - LoRA trả lời câu list quá ngắn.
  - Chưa có bằng chứng LoRA làm tăng lỗi dấu.
  - Judge không nhất quán ở lỗi dấu.
- **Teacher forcing** (`results/lora_probe/tf_summary.json`). Ở VisR list, nếu phần trước đã viết đúng gold, giải mã tham lam vẫn dừng ở một ranh giới ";" trong:
  - 46,2% câu với C7 và 47,7% với C6;
  - 7,7% câu với B0.
  - NLL trên nội dung gold của C7 không cao hơn B0.
- **C7 + B1a:** VisR 0,566; list 0,275. Thêm pixel không cứu được câu list của C7.
- **Thống kê phân bố đáp án** (`src/data_prep/v2_pool_stats.py`). Câu dài (≥ 13 từ) và câu liệt kê:
  - dev VisR: 47% và 35%;
  - train v1: 6% và 10%.
- **Giả thuyết của v2:** adapter học quyết định dừng từ phân bố đáp án ngắn của train v1. Loss trung bình theo mẫu khiến token `<|im_end|>` của đáp án ngắn chiếm tỉ trọng lớn.

**Phạm vi v2:**
- Chỉ dùng dữ liệu đã có người viết hoặc đã qua cổng duyệt của v1 (v2a). Không gán nhãn mới.
- Phương án v2b (tài liệu mới, nhãn LLM qua cổng 100 mẫu) nếu làm sẽ là một vòng riêng, có khai báo và cổng riêng.
- Ngân sách vòng lặp trước test: v2, cộng tối đa một vòng nữa.

**Danh sách train v2** (script dựng mới, cùng các cổng của v1: kiểm dHash ≤ 20 bit với mọi ảnh dev/test của 4 bộ, tối đa 3 câu mỗi ảnh với bộ công khai, `norm_answer`, `max_len` 1.500, bỏ câu có cờ nhạy cảm; seed 20261214):
- Tổng **8.000 mẫu** = 1.000 bước × batch 8. Mỗi mẫu học đúng một lần (thiết kế theo số mẫu thực sự học; ở v1, bước 829 mới thấy 1/3 danh sách).
- **Nhóm dài/liệt kê:** đáp án đã chuẩn hóa có dấu ";" (gồm cả xuống dòng đã đổi thành "; ") hoặc dài ≥ 13 từ.
  - Lấy **toàn bộ** câu thuộc nhóm này của ViInfographicVQA (single-image, `image-span` và `multi-span` như v1), MTVQA-VI và ViTextVQA train, trong hạn 3 câu/ảnh.
  - Kho đếm ngày 14/12 (trước kiểm dHash): ViInfographicVQA 1.202, MTVQA 586, ViTextVQA 930, tổng khoảng 2.700 câu (khoảng 34%).
  - Computer Science, SEA-Vision, ChartTableViVQA gần như không có câu loại này.
  - Đáp án liệt kê bằng dấu phẩy không có ";" và ngắn hơn 13 từ không tính vào nhóm này.
- **Nhóm ngắn:** phần còn lại tới 8.000 câu, chia theo nguồn:

  | Nguồn | Số câu |
  |---|---|
  | ViTextVQA | 1.850 |
  | Computer Science | 1.350 |
  | ViInfographicVQA | 650 |
  | MTVQA-VI | 550 |
  | ChartTableViVQA | 450 |
  | SEA-Vision `pilot_train` | 450 |

  - Nếu nhóm dài thiếu so với 2.700 sau khi kiểm dHash, phần thiếu bù bằng nhóm ngắn của ViTextVQA, để tổng giữ 8.000.
  - Hạn 3 câu/ảnh tính chung cho cả hai nhóm. Nhóm dài được bốc trước.
- **Không dùng:**
  - ViInfographicVQA multi-image (pipeline chỉ nhận một ảnh mỗi mẫu; scope chỉ duyệt phần single-image);
  - các phần `non-extractive` và `Non-Span` (đáp án một từ, không chép từ ảnh).
- Thứ tự mẫu xáo theo seed. C6 và C7 dùng đúng một file v2.
- **Bản dựng 14/12/2026** (`src/lora/build_train_v2.py`; `data/processed/lora_train_v2/meta.json`; sha256 `train.jsonl` 3052a029…485c8f0e): **8.000 câu**.
  - Nhóm dài 2.703 câu: ViInfographicVQA 1.202, ViTextVQA 917 (26 ảnh ViTextVQA bị loại vì giống ảnh đánh giá), MTVQA 584.
  - Nhóm ngắn: ViTextVQA 1.847, Computer Science 1.350, ViInfographicVQA 650, MTVQA 550, ChartTableViVQA 450, SEA-Vision 450.
  - 2 câu MTVQA dài quá 1.500 token bị bỏ và được bù bằng câu ngắn ViTextVQA dự phòng.
  - Đáp án: trung vị 4 từ, p90 22 từ; 2.654 câu dài ≥ 13 từ.
  - Token mỗi mẫu: trung bình 950, dài nhất 1.431.
  - 75,9% đáp án có dấu thanh. 4.433 câu trùng với danh sách v1.
  - **Hạn chế ghi nhận khi dựng:** chỉ 225 đáp án có ";".
    - Phần lớn đáp án liệt kê của ViInfographicVQA và ViTextVQA ngăn các ý bằng dấu phẩy. Theo luật nhóm dài, chúng vào nhóm nhờ độ dài ≥ 13 từ, không nhờ dấu ";".
    - Không đổi dấu phẩy thành ";" vì nhiều đáp án như địa chỉ cũng chứa dấu phẩy mà không phải danh sách. Vì vậy v2 dạy model trả lời đủ nhiều ý, nhưng không dạy đúng định dạng ";" mà prompt p2 yêu cầu.
    - Judge chấm theo nội dung nên không bị ảnh hưởng. `item_cover` thì có thể bị ảnh hưởng.
- **Ghi rõ khi báo cáo:** tỉ lệ nhóm dài (khoảng 34%) được chọn **sau khi xem thống kê độ dài đáp án của dev**, tức là khớp theo thống kê của dev. Đây là một nguồn quá khớp dev. Không khớp theo nội dung hay tài liệu dev.

**Hai công thức, cùng danh sách v2:**
- **D:** loss như v1, trung bình theo mẫu rồi chia cho 8 khi tích lũy gradient.
- **DT:** loss theo token. Tổng cross-entropy trên mọi token đáp án (gồm `<|im_end|>`) của cả nhóm 8 mẫu, chia cho tổng số token đáp án của nhóm.
  - Cài đặt: dựng đủ 8 mẫu và đếm `labels != -100` trước khi backward, vì `train.py` hiện backward từng mẫu ngay khi dựng.
- **Giữ như v1:**
  - r 16, α 32, dropout 0,05, AdamW lr 2e-4, batch hiệu dụng 8, `max_grad_norm` 1,0, LoRA fp16 + GradScaler;
  - module gắn LoRA (C6: 12 layer đã chẩn đoán; C7: 36 layer), vision và merger đóng băng;
  - `max_pixels` và prompt p2.
- **Lịch:** khởi động tuyến tính 20 bước (2%), giảm tuyến tính về 0 ở bước 1.000. Lưu adapter ở bước 333, 667, 1.000.
  - Khác v1: ở bước 829 của v1, lr còn khoảng 2/3 mức đỉnh. Lịch v2 kết thúc ở lr 0.

**Trình tự và quy tắc chọn (tách hai yếu tố, người dùng chọn):**
1. **Tuần 1:** train C7-D và C7-DT song song trên Kaggle T4 x2, mỗi lượt khoảng 15 giờ. Sinh đáp án cho 6 adapter trên dev 4 bộ (đường suy luận như B0) và chấm bằng judge đã chốt.
2. **Chọn công thức và số bước.** Tiêu chí chính là **trung bình độ chính xác judge của hai bộ tiếng Việt** (ViTextVQA, VisR-VI), người dùng chọn.
   - Điều kiện kèm: trung bình hai bộ tiếng Anh (TextVQA, DocVQA) không thấp hơn C7 v1 bước 829 (0,8600) quá 2 điểm phần trăm.
   - Hòa thì ưu tiên D, rồi số bước nhỏ hơn.
   - Nếu không adapter v2 nào có tiêu chí chính cao hơn C7 v1 bước 829 (0,5843), dừng v2: không train C6 v2, giữ v1, ghi kết quả âm.
3. **Tuần 2:** train C6 với đúng công thức và lịch đã chọn (1.000 bước, cùng file v2), rồi đánh giá ở đúng số bước đã chọn cho C7.
   - C6 không được chọn công thức hay số bước riêng.
   - Hai mốc còn lại của C6 có thể chạy để báo cáo, nhưng không dùng để chọn.
4. **Chọn v1 hay v2 cho test:** so trung bình của C6 và C7 theo tiêu chí chính.
   - v1 tính ở bước 829: C6 0,5660, C7 0,5843, trung bình 0,5751.
   - v2 tính ở công thức và số bước đã chọn.
   - Bản nào cao hơn thì dùng cho cả hai nhánh; hòa thì giữ v1. Báo cáo cả hai bản trên dev.
5. **Teacher forcing** (`src/lora/teacher_force.py`) chạy trên mọi adapter v2 **chỉ để chẩn đoán** (tỉ lệ dừng sớm ở VisR list và ViTextVQA). Không dùng để chọn.

**Không đổi:** prompt p2, judge (Qwen3.8-27B, `j1`), cách chấm, `max_pixels`, mọi nhánh không phải LoRA. Vì vậy không phải chạy lại nhánh nào khác.

**Giới hạn ghi khi báo cáo:**
- Công thức, số bước và việc chọn v1 hay v2 đều chọn trên cùng dev 2 × 2 đã dùng để phân tích lỗi, nên con số dev của bản được chọn lạc quan hơn thực tế. Chỉ số kết luận là test.
- Tỉ lệ nhóm dài khớp theo thống kê dev (ghi ở trên).
- r, α, lr không được dò.

**Kết quả tuần 1 (17/12/2026, `results/lora_v2_selection.json`):**
- Train 15–16/12: C7-D và C7-DT đủ 1.000 bước (2 phiên Kaggle, nối ở bước 690 và 730), 14,7 và 15,1 giờ, VRAM đỉnh 13,1 GB, bỏ 9 và 3 bước do tràn fp16; nạp lại adapter khớp, adapter rỗng trùng B0 16/16. Sinh đáp án dev: model gốc trùng B0 20/20 mỗi GPU, 2 câu suy biến (VisR, cùng ở bước 333).
- Judge (Qwen3.8-27B, `j1`; lượt chấm lại 50 câu trùng cache 50/50):

  | Adapter | ViTextVQA | VisR-VI | TB tiếng Việt | TextVQA | DocVQA | TB tiếng Anh |
  |---|---|---|---|---|---|---|
  | B0 | 0,667 | 0,510 | 0,588 | 0,753 | 0,877 | 0,815 |
  | C7 v1 bước 829 | 0,647 | 0,522 | 0,5843 | 0,833 | 0,887 | 0,8600 |
  | **D bước 333** | **0,667** | **0,586** | **0,6262** | 0,823 | 0,893 | 0,8583 |
  | D bước 667 | 0,657 | 0,566 | 0,6112 | 0,820 | 0,897 | 0,8583 |
  | D bước 1.000 | 0,653 | 0,546 | 0,5996 | 0,823 | 0,900 | 0,8617 |
  | DT bước 333 | 0,643 | 0,550 | 0,5966 | 0,823 | 0,903 | 0,8633 |
  | DT bước 667 | 0,650 | 0,562 | 0,6059 | 0,817 | 0,903 | 0,8600 |
  | DT bước 1.000 | 0,653 | 0,574 | 0,6135 | 0,817 | 0,900 | 0,8583 |

- Cả 6 adapter qua điều kiện tiếng Anh (≥ 0,8400) và đều cao hơn C7 v1 ở tiêu chí chính. **Theo quy tắc: chọn D, bước 333; tuần 2 train C6 với công thức D, đánh giá ở bước 333.**
- Thăm dò (không dùng để chọn, không hiệu chỉnh Holm), D bước 333 so với C7 v1 bước 829: VisR 32 câu sai → đúng, 16 đúng → sai (McNemar chính xác p = 0,029); ViTextVQA 21/15 (p = 0,41); hiệu trung bình tiếng Việt, bootstrap ghép cặp 95%: [+0,008; +0,075]. So với B0: ViTextVQA 28/28 (p = 1,0), VisR 42/23 (p = 0,025). VisR theo dạng đáp án: `list` 0,319 (B0) / 0,261 (v1) / 0,377 (D 333); `short` 0,583 / 0,637 / 0,667; `long` (14 câu) 0,571 / 0,429 / 0,643.
- Lưu ý: bước 333 tốt nhất trong khi loss train còn giảm tới bước 1.000; chênh giữa các mốc (0,60–0,63) nằm trong cỡ sai số của dev nên thứ tự các mốc không chắc chắn. Con số của mốc được chọn lạc quan hơn thực tế (giới hạn ở trên).
- **Cập nhật 24/12/2026, sau khi sửa một đáp án chuẩn sai dấu** (`data/qa/visr_bench_vi_v2_gold_fixes.json`) và chấm judge lại: 9 phán quyết của C6, C7 đổi từ sai thành đúng, nên VisR của 6 adapter v2 trong bảng trên tăng khoảng 0,4 điểm (D bước 333: VisR 0,590, trung bình tiếng Việt 0,6282). C7 v1 bước 829 không đổi; C6 v1 bước 829 đổi trung bình tiếng Việt từ 0,5660 thành 0,5680. Chạy lại hai lệnh chọn: công thức D bước 333 vẫn đứng đầu; v2 vẫn được chọn cho test (trung bình C6 và C7: v2 0,6035, v1 0,5761); s*_C3 = 0,45 không đổi.

## 9. Đánh giá

| Nhóm | Chỉ số |
|---|---|
| Câu trả lời | EM, token-level F1 (chuẩn hóa Unicode NFC, hoa/thường), LLM-judge có đáp án chuẩn (đo Cohen's κ với người trên ~50 câu) |
| Lỗi do dấu | EM/F1 khi bỏ dấu cả đáp án lẫn dự đoán. Chênh lệch giữ dấu – bỏ dấu là phần lỗi do dấu (chỉ để phân tích, không thay chỉ số chính) |
| Định vị của can thiệp | Tỷ lệ vùng crop chứa bbox đáp án; IoU giữa vùng crop và bbox |
| Cơ chế HAVC | Entropy của từng head, số head qua lọc, diện tích vùng crop; so giữa ảnh cảnh và tài liệu |
| Chẩn đoán head | Độ trùng attention với vùng chữ (head chọn bằng tiếng Anh vs tiếng Việt), riêng cho vùng dấu thanh |
| Chi phí | Thời gian/câu, VRAM đỉnh, số forward/backward pass; với C6/C7 thêm số tham số train, thời gian train, VRAM đỉnh lúc train |

**Prompt sinh đáp án (chốt 11/2026, trước khi chạy các nhánh trên bộ nhãn mới; code: `src/vlm/prompts.py`):**
- Một prompt cho mọi câu và mọi nhánh, nối sau câu hỏi: *"Trả lời câu hỏi dựa vào tài liệu. Chép nguyên văn từ tài liệu, ngắn nhất mà vẫn đủ ý. Nếu câu hỏi yêu cầu nhiều ý (liệt kê, các bước, các điều kiện, các thành phần), nêu đủ mọi ý, mỗi ý ngắn gọn, ngăn cách bằng dấu chấm phẩy. Chỉ ghi đáp án, không giải thích."*
- `max_new_tokens = 384`, giải mã tham lam (greedy). Đáp án nhiều ý có trung vị 41 từ, 10% dài hơn 139 từ.
- Không chọn prompt theo `question_type` hay dạng đáp án, vì đó là thông tin nhãn.
- Bản trước (p1: *"Trả lời ngắn gọn bằng một cụm từ hoặc một câu."*, 64 token) chỉ dùng cho C3 trên dev cũ; mọi nhánh chạy lại với bản p2.
- Bộ tiếng Anh (TextVQA, DocVQA) dùng bản dịch tiếng Anh của cùng câu chỉ dẫn; cố định trước khi chạy.
- C6/C7 train với cùng câu chỉ dẫn nối sau câu hỏi.

**Dạng đáp án (tự gán từ đáp án chuẩn, `src/eval/score.py`):**
- `list`: từ 2 ý trở lên, ngăn bằng "; ";
- `long`: một ý dài hơn 25 từ (hoặc người duyệt đánh dấu);
- `short`: còn lại.

Báo cáo kết quả tách theo dạng đáp án; câu `list` chấm thêm độ phủ theo ý (`item_cover`). Phân tích chính của RQ2 (crop) dựa trên nhóm `short`, vì đáp án dài trải trên vùng lớn mà crop không nhắm tới.

**Trục độ khó và `question_type` (VisR-Bench tiếng Việt; chốt 18/11/2026, trước khi chạy bất kỳ nhánh nào trên dev):**

Câu hỏi lấy từ VisR-Bench, không được soạn theo mức độ khó, nên độ khó được tính sau từ nhãn đã duyệt (bbox, đáp án, kích thước ảnh), không gán tay. Các trục chỉ dùng để chia nhóm khi báo cáo và để cân dev/test; không dùng để chọn prompt, cấu hình hay nhánh.

| Trục | Cách tính | Nhóm | Áp dụng |
|---|---|---|---|
| Kích thước đích | Diện tích vùng bằng chứng / diện tích trang. `bbox_mode = "all"`: hộp bao các khung; `"any"`: khung nhỏ nhất | nhỏ < 0,5% · vừa 0,5–5% · lớn > 5% | Mọi câu; phân tích chính trên `short` |
| Độ phân giải hiệu dụng | Chiều cao khung thấp nhất × s, với s = min(1, √(`max_pixels` / (W·H))), `max_pixels` = 1024·28·28. Xấp xỉ chiều cao một dòng chữ trong ảnh model nhận (có lẫn phần đệm của khung) | thấp < 15 px · vừa 15–25 px · cao > 25 px | Chỉ `short` |
| Dấu | Đáp án có ít nhất một ký tự mang dấu tiếng Việt (dấu thanh, dấu mũ/móc, đ) | có / không | Mọi câu |
| Loại bằng chứng | `evidence_type` của nháp Gemini; các câu `table` và các câu Gemini bỏ trống được Codex kiểm trên ảnh, người duyệt các câu Codex không đồng ý với Gemini hoặc không chắc | text · table · figure | Mọi câu |
| Dạng đáp án | `answer_form` (mục trên) | short · list · long | Mọi câu |

Lý do chọn trục: kích thước đích là trục ViCrop dùng để chỉ ra MLLM kém với chi tiết nhỏ (*ngưỡng cụ thể của ViCrop chưa đối chiếu*), nên kết quả tiếng Việt so được với phát hiện gốc. Độ phân giải hiệu dụng đo trực tiếp hệ quả của việc thu ảnh: trang trung vị 3,9 MP bị thu về khoảng 0,8 MP, một token ảnh của Qwen2.5-VL phủ 28 px, trong khi dấu thanh chỉ cao vài pixel.

`question_type` gán bằng luật, theo thứ tự ưu tiên, mỗi câu một nhãn:
1. `table`: loại bằng chứng là bảng (đã kiểm như trên);
2. `small_detail`: còn lại, dạng `short`, kích thước đích nhỏ (< 0,5%);
3. `text`: còn lại.

`diacritic` không còn là một giá trị của `question_type` mà thành cờ `has_diacritic` (trục "Dấu"). Lý do: 83% đáp án `short` hiện có mang dấu (183/221), nên làm một loại riêng không tách được nhóm nào. Lỗi do dấu được đo trên mọi câu bằng chênh lệch điểm giữ dấu – bỏ dấu (bảng chỉ số ở trên).

Phân bố trên 418 câu đã duyệt (17/11/2026, để tham khảo; tính lại khi có bộ nhãn cuối): `short` 221 câu, trong đó 82 câu kích thước đích nhỏ; độ phân giải hiệu dụng thấp / vừa / cao = 37 / 88 / 96 câu; loại bằng chứng text 335, table 64, figure 10.

Giới hạn cần nêu trong báo cáo:
- Ít câu hỏi về hình (39/831 câu figure, 5 câu ở dev): dataset mô tả là "trang tài liệu dày chữ và bảng", không phải tài liệu chứa hình. Nhóm figure chỉ báo cáo mô tả, không kiểm định.
- Ít tài liệu và lệch: 19 tài liệu, 5 tài liệu lớn nhất chiếm 64% số câu. Khoảng tin cậy báo cáo thêm bằng bootstrap theo tài liệu (`src/eval/stats.py`); báo cáo cả kết quả khi bỏ từng tài liệu lớn (leave-one-document-out) cho so sánh chính.
- Nhóm có dưới 30 câu ở test chỉ báo cáo mô tả, không kiểm định riêng.

**Phân tích bổ sung (chốt 19/11/2026; chỉ báo cáo mô tả kèm khoảng tin cậy, không đưa vào nhóm kiểm định Holm):**

1. **Độ trùng head và cửa sổ crop giữa C4 và C5.**
   - HAVC chọn tối đa 8 head **cho từng câu** từ 35 (C4) hoặc 44 (C5) head ứng viên: lọc entropy rồi chấm lại bằng gradient (`src/crop/havc.py`, `guidance_map`). Tập head thực tế vì vậy có thể khác nhau giữa hai nhánh ở từng câu.
   - Trên lượt dev đã phải chạy, ghi `top_heads`, `weights` và cửa sổ crop từng câu. Báo cáo Jaccard của tập head, IoU giữa hai cửa sổ crop, và tỉ lệ câu có cửa sổ gần như trùng (IoU ≥ 0,9).
   - Dùng để giải thích độ lớn của C5 − C4.
2. **Fine-tune và crop có bổ sung cho nhau không** (VisR dev và test, nhóm `short`).
   - B0 và C7, mỗi model đọc (i) ảnh nguyên và (ii) ảnh nguyên kèm cùng một cửa sổ crop C5. Cửa sổ do model gốc sinh ra, dùng chung cho cả hai model.
   - Đại lượng báo cáo: (C7 có crop − C7 không crop) − (B0 có crop − B0 không crop), khoảng tin cậy bằng paired bootstrap theo câu.
   - Chỉ cần checkpoint C7 và các cửa sổ crop đã có, không train thêm.
3. **Cặp ảnh chỉ khác dấu.**
   - Ảnh tổng hợp ghép cặp: giữ nguyên font, cỡ chữ, bố cục và câu hỏi, chỉ đổi dấu ở từ đích (ví dụ *mã / mạ*).
   - Đo tỉ lệ model chép đúng **cả hai** ảnh của cặp, ở vài mức thu nhỏ, cho B0, C4, C5.
   - Dùng bộ sinh ảnh chẩn đoán, nhưng chữ và font khác với ảnh đã dùng để chọn head. Số cặp, danh sách mức thu nhỏ và câu hỏi chốt trước khi chạy.

**Kiểm định thống kê:**
- Các quyết định thiết kế dựa trên dev được ghi rõ là đến từ dev. Cấu hình, giả thuyết, chỉ số và nhóm so sánh khóa ở tuần 10, trước khi mở test.
- So sánh ghép cặp giữa các nhánh trên cùng câu hỏi bằng **McNemar** (đúng/sai) và **paired bootstrap** (F1, LLM-judge), báo cáo khoảng tin cậy 95%.
- So sánh chính (C5 vs C4) khai báo trước; các so sánh phụ hiệu chỉnh **Holm**.
- Ước lượng (power 80%, α = 0,05): với 10–20% câu đổi kết quả giữa hai cấu hình, 387 câu `short` ở test VisR phát hiện được chênh lệch khoảng 4,5–6,4 điểm %; 500 câu test mỗi bộ công khai khoảng 4,0–5,6 điểm %.

## 10. Đóng góp dự kiến

1. **Phương pháp:** biến thể HAVC với tác vụ chẩn đoán head theo ngôn ngữ đích (tiếng Việt có dấu), kèm so sánh có kiểm soát với ViCrop và HAVC gốc (RQ2, RQ3).
2. **Phân tích:** crop theo attention còn tác dụng tới đâu khi đổi loại ảnh và ngôn ngữ (RQ1); head/layer nào của VLM định vị chữ tiếng Việt, khác gì so với chữ tiếng Anh.
3. **Khả năng chuyển miền của LoRA trên các layer chọn theo chẩn đoán**, so với LoRA trên mọi layer attention, về độ chính xác và chi phí, khi dữ liệu train chỉ gần miền một phần (RQ4); thêm phân tích fine-tune và crop có bổ sung cho nhau không.
4. **Tài nguyên:** dataset dev/test tài liệu tiếng Việt có bbox và nhãn loại câu hỏi; bộ ảnh chẩn đoán tiếng Việt; code tái hiện HAVC; code LoRA và hai adapter đã train.

## 11. Kế hoạch thực hiện (14 tuần)

| Tuần | Công việc | Sản phẩm |
|---|---|---|
| 1–4 (đã xong) | Đọc tài liệu; pilot ViCrop; xây quy trình gán nhãn, duyệt vòng 1; quét C3 trên dev cũ; chẩn đoán head EN/VI | Báo cáo tuần 1–4 |
| 5–6 (đang làm) | Duyệt xong vòng 2, chia dev/test, gán `question_type`; script kiểm định thống kê; tải và lấy mẫu TextVQA, DocVQA, ViTextVQA; chạy B0 trên 4 bộ (dev) | Dataset v2; bảng B0 |
| 6–7 | B1; C3, C4, C5, R trên dev 4 bộ; O (crop theo bbox chuẩn) trên dev VisR-Bench; đo VRAM/thời gian của HAVC; áp quy tắc mở rộng mục 6.1. Song song: chạy thử C7 QLoRA trên tập nhỏ (VRAM, thời gian, lưu/nạp adapter, sinh đáp án); chốt danh sách mẫu train chung cho C6/C7 | Kết quả RQ1–RQ3 trên dev; `extension_decision.json`; pipeline LoRA chạy trọn |
| 7–9 | Train C7, rồi C6 cùng dữ liệu và số bước; chọn siêu tham số trên dev; chấm mù kiểm judge (mục 6.1); C8 nếu quy tắc 6.1 kích hoạt | C6, C7 (và C8 nếu có) chạy được trên dev |
| 10 | Chốt toàn bộ cấu hình và ghi lại (khai báo trước khi chạy test) | Cấu hình cuối |
| 11 | Chạy **một lần** các nhánh ở mục 6.5 trên test 4 bộ | Bảng kết quả |
| 12 | Kiểm định thống kê, phân tích lỗi theo loại câu hỏi, phân tích head | Phân tích |
| 13 | Viết báo cáo | Báo cáo |
| 14 | Chuẩn bị bảo vệ | Đồ án hoàn chỉnh |

**Tiến độ đến 18/11/2026 (tuần 5–6):**

| Việc | Trạng thái |
|---|---|
| Lấy mẫu 3 bộ công khai (`src/data_prep/sample_public.py`) | Xong: TextVQA, DocVQA, ViTextVQA, mỗi bộ 300 dev (100 ban đầu + 200 thêm ngày 18/11) + 500 test, một câu mỗi ảnh/tài liệu, dev và test không chung ảnh/tài liệu |
| Bộ đọc chung 4 bộ đánh giá (`src/data_prep/eval_sets.py`) | Xong; VisR-Bench đọc từ `visr_bench_vi_v2.jsonl`, kèm các trục độ khó |
| Script kiểm định (`src/eval/stats.py`) | Xong: McNemar chính xác, paired bootstrap (theo câu và theo tài liệu), Holm cho so sánh phụ |
| Prompt sinh đáp án p2, dạng đáp án, `item_cover` | Xong (mục 9) |
| Duyệt vòng 2 VisR-Bench tiếng Việt | Xong (18/11/2026): duyệt tay đủ 936 câu (Codex kiểm và đề xuất, người quyết định từng câu); giữ 831 câu (769 đúng, 62 sửa), bỏ 105 câu (46 cần nhiều trang, 29 trang không có đáp án, 28 câu hỏi mơ hồ, 1 đáp án ở trang khác, 1 lý do khác) |
| Chia dev/test VisR-Bench, gán `question_type` | Xong (18/11/2026), `data/qa/visr_bench_vi_v2.jsonl`: dev 251 câu (30,2%, 8 tài liệu), test 580 câu (11 tài liệu); `question_type` small_detail / table / text = 29 / 46 / 176 (dev) và 64 / 106 / 410 (test); tổng TVD 0,010. Loại bằng chứng: Codex kiểm 187 câu, người duyệt 55 câu |
| B0 trên dev 4 bộ | Chạy lại với vision tower fp32 (18/11/2026): hết 6 câu suy biến, điểm không giảm (`results/B0_base/README.md`). Xong cả 4 bộ dev (19/11/2026): VisR 251 câu; ba bộ công khai 300 câu mỗi bộ, 100 câu cũ chạy lại cho câu trả lời giống hệt từng ký tự (tái lập 300/300). Lượt fp16 cũ giữ ở `results/B0_base/superseded_fp16_vision/` |
| Chẩn đoán head EN/VI (C4, C5) | Xong, chạy lại với vision tower fp32 (17/11/2026). Danh sách expert head **trùng hoàn toàn** với lượt fp16 (EN 35/35, VI 44/44, cùng thứ tự top-8); tỉ lệ đọc đúng token VI tăng nhẹ 99,17% → 99,46%, EN giữ 99,68%. Chi phí: 1,24–1,26 s/ảnh (gấp khoảng 2 lần fp16), VRAM đỉnh 6,66 GB. Code inference HAVC đã có |
| Dữ liệu train C6/C7 | Tạm chốt hỗn hợp khoảng 18.000 câu (24/11/2026, mục 7.2), chờ GVHD. Đã tải ViInfographicVQA, ViTextVQA, ChartTableViVQA, Viet-ComputerScience-VQA, MTVQA tiếng Việt train (30/11/2026: 1.139 ảnh, 4.011 câu, revision `7cdca63`, không ảnh nào trùng y hệt ảnh đánh giá; `src/data_prep/download_mtvqa.py`). Còn: Codex viết phần còn lại của Computer Science, người duyệt SEA, kiểm 100 mẫu ChartTableViVQA |

| LLM-judge cục bộ | Xong (19/11/2026): Qwen3.8-27B, κ = 0,92 trên 50 câu; đã chấm B0 cả 4 bộ dev. Judge đúng: TextVQA 75,3, DocVQA 87,7, ViTextVQA 66,7, VisR `short` 58,3 (`results/B0_base/README.md`) |

**Cập nhật 21/11/2026 (tuần 6–7):**

| Việc | Trạng thái |
|---|---|
| Chỉ số judge trong `src/eval/stats.py` | Xong (20/11): tra nhãn theo khóa cache của judge chính; câu chưa chấm thì dừng |
| C4, C5, B1a, R, O trên dev 4 bộ | Code và notebook xong (`src/crop/run_dev.py`, `notebooks/crop_dev.ipynb`); quy tắc chọn kích thước crop khai báo trước ở mục 6.2 (20/11). Chưa chạy trên Kaggle |
| C3 (ViCrop) trên dev 4 bộ | Chưa làm; cần cho Δ_best ở mục 6.1. Sẽ dùng cùng lưới kích thước và cách đưa ảnh |
| Chạy thử C7 QLoRA, danh sách mẫu train chung C6/C7 | Chưa bắt đầu |
| Đề xuất C9 (giám sát attention, ngoài phạm vi đã duyệt) | Bản đề xuất đã viết (`docs/De_xuat_giam_sat_attention_Do_an_2.md`), chờ gửi GVHD. Dữ liệu pilot: SEA-Vision 1.351 trang (1.198 sau khi bỏ trùng); Codex đề xuất câu hỏi, người duyệt 100%. Đến 21/11: 354/1.351 trang, 295 câu chờ duyệt, 0 lỗi định dạng |

Việc tiếp theo: chạy `crop_dev.ipynb` (sweep), chấm judge, chọn s*, chạy final; thêm C3; chạy thử C7.

## 12. Rủi ro và phương án dự phòng

| Rủi ro | Ảnh hưởng | Phương án |
|---|---|---|
| Lấy attention / backward vượt VRAM T4 | Không chạy được C3–C5 | Dùng ViCrop `rel_att` (chỉ forward); giảm `max_pixels`; dùng Kaggle 2×T4; bỏ thành phần gradient của HAVC (ghi rõ sai khác); chuyển sang FOCUS (không cần gradient) |
| Tự cài HAVC sai khác paper | C4 không tái hiện được | Kiểm tra trên TextVQA một tập nhỏ, so với số trong paper; báo cáo rõ sai khác |
| Can thiệp không cải thiện trên tiếng Việt | RQ2/RQ3 cho kết quả âm | Vẫn báo cáo được; nhánh O (crop theo bbox chuẩn) tách lỗi định vị khỏi lỗi đọc; thiết kế 2 × 2 và phân tích cơ chế (entropy, số head qua lọc) giải thích nguyên nhân; nhánh thêm C8 chỉ theo quy tắc khai báo trước ở mục 6.1 |
| QLoRA vượt VRAM hoặc quá chậm trên T4 | Không chạy được C6/C7 | Giảm `max_pixels`, rank, độ dài chuỗi; gradient checkpointing; giảm số mẫu train; dùng Vintern-1B nếu Qwen 3B không vừa (ghi rõ) |
| Dữ liệu train lệch miền | LoRA không chuyển được sang tài liệu | Là một kết quả của RQ4, vẫn báo cáo. Từ 24/11/2026 thêm khoảng 38% trang dày chữ (mục 7.2); phần còn lệch là thể loại (sách tin học) và cỡ chữ thực tế |
| Hết hạn mức Kaggle | Chậm tiến độ | Đo trước thời gian mỗi lượt; ưu tiên C5, C4, C6, C7; giảm số cấu hình dò |
| Annotation chậm | Không đủ câu test | Ưu tiên test hơn dev; giữ đủ nhóm chi tiết nhỏ; nếu dưới 300 câu thì báo cáo là kết quả khảo sát, không kết luận mạnh |
| LLM-judge thiếu ổn định | Đánh giá kém tin cậy | Đáp án chuẩn do người duyệt; đo κ với người; báo cáo kèm EM/F1 |

## 13. Kết quả đầu ra

- Dataset dev/test tài liệu tiếng Việt có bbox và nhãn loại câu hỏi; bộ ảnh chẩn đoán head tiếng Việt.
- Code các nhánh B0, B1, C3–C7 và R; code tái hiện HAVC; code LoRA (C6, C7); script đánh giá và kiểm định thống kê.
- Bảng kết quả 2 × 2, phân tích theo loại câu hỏi, phân tích head/layer, case study crop đúng/sai.
- Báo cáo ĐA2.

## 14. Liên kết với khóa luận

Khóa luận mở rộng trên kết quả của ĐA2:

- **Truy xuất trên tài liệu nhiều trang:** OCR + LLM (A), RAG văn bản + VLM (B), Multimodal RAG có sẵn (C1: ColVintern-1B + Vintern-1B; C2: ColQwen + Qwen2.5-VL-3B), rồi đặt C5/C6 lên trên nhánh truy xuất tốt nhất. Đo Recall@K, MRR cấp trang.
- **LoRA với dữ liệu cùng miền** ở quy mô lớn hơn, nếu xin được dữ liệu trang tài liệu tiếng Việt có nhãn người.
- **Agentic RAG (tùy chọn):** đưa crop theo attention thành một tool mà agent tự quyết định gọi, so với crop cố định ở C5.

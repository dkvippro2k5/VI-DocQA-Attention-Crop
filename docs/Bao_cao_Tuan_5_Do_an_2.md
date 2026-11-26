# BÁO CÁO TUẦN 5 ĐỒ ÁN 2

**Đề tài:** Vision-Language Model trong hỏi đáp tài liệu tiếng Việt
**Sinh viên:** Dương Văn Kiên
**MSSV:** 20233857
**GVHD:** Dr. Đỗ Thị Ngọc Diệp
**Thời gian:** 13/11/2026 – 25/11/2026
**Nội dung:** Điều chỉnh scope, chốt bộ dữ liệu, baseline B0, đổi chỉ số chính sang LLM-judge, chạy C4, C5, B1a trên dev, dữ liệu train cho C6 và C7; nối tiếp báo cáo tuần 4

---

## 1. Tóm tắt

- **Dữ liệu đánh giá đã chốt:** VisR-Bench tiếng Việt giữ 831 câu (dev 251, test 580, chia theo tài liệu). TextVQA, DocVQA, ViTextVQA mỗi bộ 300 câu dev và 500 câu test.
- **B0 (model gốc) đã chạy xong trên dev 4 bộ.** Tỉ lệ đúng theo judge: TextVQA 75,3%, DocVQA 87,7%, ViTextVQA 66,7%, VisR-Bench đáp án ngắn 58,3%.
- **Chỉ số chính đổi từ EM sang LLM-judge,** vì ở tiếng Việt model trả lời dài hơn đáp án nhiều. Judge Qwen3.8-27B đạt κ = 0,92 với nhãn người. Việc đổi được ghi trước khi có kết quả của bất kỳ nhánh can thiệp nào.
- **Đã chạy xong lượt quét dev cho C4, C5 (3 kích thước crop) và B1a.** Judge chưa chấm phần này, nên **chưa chọn được kích thước crop s\* và chưa kết luận được nhánh nào hơn B0**.
- **Số sơ bộ (chứa đáp án, chưa kiểm định):** gộp 4 bộ B0 64,9, B1a 67,4, C5 67,2–69,8. Trên DocVQA và VisR-Bench, C5 không tách được khỏi B1a. Trên ViTextVQA, C5 cao hơn B0 và B1a, nhưng chưa tách được định vị khỏi phóng to ảnh. Mục 6.7 ghi các nguyên nhân có thể có và cách kiểm.
- **C4 và C5 gần như trùng nhau:** cùng hộp crop ở 87–88% câu, trả lời giống hệt nhau ở 96% câu. So sánh chính C5 vs C4 rất có thể không có ý nghĩa thống kê trên test. Đây là điểm cần GVHD cho ý kiến nhất (mục 7 và mục 12).
- **Chẩn đoán từng head (mục 6.8):** không cách chọn head nào đã thử hơn HAVC ở cả ba kích thước; lấy trung bình đều 44 head, không chọn, cũng gần bằng HAVC. Cách chọn head chưa cho thấy là đòn bẩy rõ. Đây là quan sát trên 8 tài liệu dev, không đổi C4, C5.
- **Dữ liệu train C6, C7 tạm chốt khoảng 18.000 câu,** khoảng 38% là trang dày chữ. Nguồn chính của phần này do LLM viết nhãn, người duyệt một mẫu (145/145 câu đạt, ngưỡng đặt trước 95%). Cách làm này nới quy định hiện hành nên cần GVHD đồng ý.
- **Chậm so với kế hoạch tuần 6–7:** C3, R, O và lượt chạy thử C7 chưa bắt đầu.

## 2. Điều chỉnh scope

Theo góp ý sau tuần 4 (GVHD đồng ý ngày 15/11): ĐA2 chỉ còn bài toán đọc **một trang**, phần truy xuất nhiều trang chuyển sang khóa luận; thêm hai nhánh LoRA. So sánh chính khai báo trước vẫn là C5 vs C4. Chi tiết ở `docs/De_xuat_scope_Do_an_2.md`.

*Bảng 1. Các nhánh thí nghiệm*

| Nhánh | Nội dung | Huấn luyện |
|---|---|---|
| B0 | Model gốc Qwen2.5-VL-3B [4], ảnh nguyên | Không |
| B1 | B1a: tăng `max_pixels` cân số token ảnh với nhánh crop; B1b: xử lý ảnh | Không |
| C3 | ViCrop [1] (`rel_att`) | Không |
| C4 / C5 | HAVC [2], head chọn bằng ảnh chữ tiếng Anh / tiếng Việt có dấu | Không |
| R | Crop cùng kích thước tại vị trí ngẫu nhiên | Không |
| O | Crop theo khung bằng chứng chuẩn (trần trên, chỉ để phân tích) | Không |
| C6 | LoRA chỉ ở các layer có head đã chẩn đoán | LoRA, attention của LLM |
| C7 | LoRA ở cả 36 layer attention | LoRA, attention của LLM |
| C8 | Qwen tự khoanh vùng rồi crop (chỉ chạy nếu quy tắc mở rộng kích hoạt) | Không |

*Bảng 2. Bốn bộ đánh giá của thiết kế 2 × 2*

| | Ảnh cảnh, ít chữ | Tài liệu, dày chữ |
|---|---|---|
| **Tiếng Anh** | TextVQA [5] (validation) | DocVQA [6] (validation) |
| **Tiếng Việt** | ViTextVQA [7] (test) | VisR-Bench tiếng Việt [3] (tự làm đáp án và khung bằng chứng) |

- So sánh giữa các ô dựa trên **mức chênh trước và sau can thiệp** trong cùng một bộ, không so điểm tuyệt đối giữa các bộ, vì Qwen2.5-VL có thể đã học tập train của TextVQA và DocVQA.
- **Quy tắc mở rộng, khai báo trước:** trên dev VisR-Bench, nhóm đáp án ngắn, nếu O hơn B1a ít nhất 8 điểm % mà các nhánh crop theo attention lấy được dưới 4 điểm % thì thêm C8. Thêm tối đa một nhánh.
- **Cách chọn cấu hình:** mỗi nhánh dùng một cấu hình chung cho cả 4 bộ, chọn trên dev gộp (1.151 câu).

## 3. Dữ liệu đánh giá

**VisR-Bench tiếng Việt:**
- Duyệt tay đủ 936 câu vòng 2. Codex (một LLM khác) kiểm và đề xuất, người quyết định từng câu. Ở 578 câu chưa duyệt, người đồng ý giữ/bỏ với Codex cả 578 câu, và tự sửa hoặc vẽ lại khung ở 148 câu.
- Giữ **831 câu** (769 giữ nguyên đáp án nháp, 62 sửa), 19 tài liệu, 320 trang. Bỏ 105 câu: 46 câu cần nhiều trang, 29 câu trang không có đáp án, 28 câu mơ hồ hoặc sai, 2 câu lý do khác.
- Độ khó **tính từ nhãn** (diện tích và chiều cao khung bằng chứng, loại bằng chứng, dấu, dạng đáp án), không gán tay; quy tắc chốt ngày 18/11 trước khi chạy nhánh can thiệp nào.
- Chia dev/test theo tài liệu. Script duyệt hết các cách chia, chọn cách mà hai phần giống nhau nhất về loại câu hỏi, dạng đáp án và cờ dấu; chỉ dùng nhãn, không dùng kết quả model.

*Bảng 3. Bộ VisR-Bench tiếng Việt sau khi chia*

| | Dev | Test |
|---|---|---|
| Câu / tài liệu | 251 (30,2%) / 8 | 580 / 11 |
| small_detail · table · text | 29 · 46 · 176 | 64 · 106 · 410 |
| short · list · long | 168 · 69 · 14 | 387 · 158 · 35 |
| Có dấu | 82,1% | 82,1% |

**Ba bộ công khai:** lấy mẫu với seed cố định, mỗi ảnh hoặc tài liệu một câu, dev và test không chung ảnh/tài liệu. Ngày 18/11, khi mới chạy B0, thêm 200 câu dev mỗi bộ (100 lên 300) để chênh lệch nhỏ nhất phát hiện được giảm từ khoảng 9–12 điểm xuống 5–7 điểm. 500 câu test giữ nguyên.

## 4. Baseline B0

**Lỗi tràn số đã sửa.** Vision tower chạy fp16 bị tràn số ở lớp cuối (`visual.blocks.31.mlp.down_proj`), làm 6/409 câu dev sinh chuỗi "!!!!…". T4 không hỗ trợ bf16 nên vision tower chuyển sang fp32, LLM giữ fp16; cả 6 câu hết lỗi. Chẩn đoán head chạy lại cho **cùng danh sách head** (35/35 tiếng Anh, 44/44 tiếng Việt), nên kết quả chẩn đoán ở báo cáo tuần 4 vẫn dùng được. Tỉ lệ đọc đúng token tiếng Việt lên 99,46% (tiếng Anh 99,68%); chi phí tăng từ 0,59 lên 1,24 giây/ảnh và VRAM đỉnh từ 4,6 lên 6,66 GB.

*Bảng 4. B0 trên 100 câu dev mỗi bộ: vision fp16 và fp32*

| Bộ | EM fp16 → fp32 | F1 fp16 → fp32 | Câu suy biến | Câu trả lời giống hệt |
|---|---|---|---|---|
| TextVQA | 63,0 → 65,0 | 73,2 → 76,1 | 2 → 0 | 96/100 |
| DocVQA | 81,0 → 81,0 | 86,9 → 86,9 | 0 → 0 | 100/100 |
| ViTextVQA | 25,0 → 25,0 | 51,5 → 51,6 | 4 → 0 | 91/100 |

**Cấu hình B0:** `max_pixels` = 1024·28·28, prompt chung p2, giải mã tham lam, tối đa 384 token, Kaggle T4 × 2.

*Bảng 5. B0 trên dev (%)*

| Bộ | n | Judge đúng (KTC 95%) | EM | Chứa đáp án | F1 | F1 bỏ dấu − F1 | Số từ trả lời / đáp án (trung vị) |
|---|---|---|---|---|---|---|---|
| TextVQA | 300 | 75,3 (70,3–80,3) | 62,7 | 78,3 | 72,8 | +0,3 | 1 / 1 |
| DocVQA | 300 | 87,7 (84,0–91,3) | 82,0 | 86,0 | 88,3 | +0,0 | 2 / 2 |
| ViTextVQA | 300 | 66,7 (61,3–72,0) | 25,7 | 50,7 | 51,4 | +3,3 | 4 / 3 |
| VisR-Bench-VI (đáp án ngắn) | 168 | 58,3 (51,2–66,1) | 13,7 | 50,6 | 44,6 | +0,6 | 15 / 6 |

*Bảng 6. B0 trên dev VisR-Bench, nhóm đáp án ngắn, theo loại câu hỏi (%)*

| Loại câu hỏi | n | EM | Chứa đáp án | F1 | Judge đúng |
|---|---|---|---|---|---|
| small_detail | 29 | 27,6 | 65,5 | 45,6 | 72,4 |
| table | 40 | 12,5 | 22,5 | 28,3 | 17,5 |
| text | 99 | 10,1 | 57,6 | 51,0 | 70,7 |

Nhận xét (quan sát trên dev, chưa qua kiểm định):
- **Model trả lời dài khi làm việc bằng tiếng Việt:** chép cả câu, có khi cả điều khoản, nên EM thấp xa so với tỉ lệ chứa đáp án.
- **Bảng là nhóm yếu nhất** trên VisR-Bench (judge 17,5%; small_detail 72,4%, text 70,7%). Tuy nhiên 34/40 câu bảng có đáp án ngắn ở dev thuộc một tài liệu, nên chưa tách được ảnh hưởng của "bảng" khỏi tài liệu đó.
- **Lỗi chỉ do dấu ít:** F1 bỏ dấu cao hơn F1 giữ dấu 0,6 điểm trên VisR-Bench và 3,3 điểm trên ViTextVQA.
- **Có thể vì sao B0 yếu ở tiếng Việt:** model trả lời bằng câu dài thay vì chép cụm ngắn; trên bảng thì đọc nhầm ký tự trong tên và số (ví dụ "NHAN MY" thành "NAM MY").
- **Tái lập được:** 300/300 câu cũ của ba bộ công khai chạy lại giống hệt từng ký tự.

## 5. Đổi chỉ số chính sang LLM-judge

- **Lý do:** EM đo việc model trả lời có gọn đúng khuôn hay không hơn là đọc đúng. Nếu giữ EM, mức tăng của nhánh crop có thể chỉ vì crop làm model trả lời ngắn lại. Tỉ lệ "chứa đáp án" lại tính đúng cả câu sai có lẫn chuỗi đáp án.
- **Sửa đổi (18/11, khi mới có B0):** chỉ số chính cho so sánh chính và quy tắc mở rộng là tỉ lệ đúng theo judge, trên nhóm đáp án ngắn của VisR-Bench. EM, F1 và tỉ lệ chứa đáp án vẫn báo cáo kèm. Ngưỡng và prompt giữ nguyên.
- **Judge:** nhận câu hỏi, đáp án chuẩn và câu trả lời, không xem ảnh; sai dấu tiếng Việt tính là từ khác. Chạy cục bộ trên Kaggle bằng `llama.cpp` [13]. Judge chính là Qwen3.8-27B (4-bit), chọn theo quy tắc tốc độ ghi trước (1,94 giây/câu, ngưỡng 2); Gemma 4 12B làm đối chứng.
- **Độ tin cậy:** trên 50 câu có nhãn người, κ = 0,92 (Qwen) và 0,88 (Gemma); luật "chứa đáp án" đạt 0,72; ngưỡng dùng judge là 0,6.
- **Hạn chế:** nhãn người để đo κ được duyệt từ đề xuất của Codex (người không sửa câu nào). Judge cho qua một số lỗi dấu, không nhất quán, nên lỗi do dấu vẫn đo bằng F1 có dấu và bỏ dấu.

## 6. Lượt quét dev: C4, C5, B1a

### 6.1. Thiết lập

Cấu hình và quy tắc chọn được ghi trong scope (mục 6.2) ngày 20/11, trước khi chạy.

- **C4, C5:** HAVC với siêu tham số theo paper (K = 8, α = 0,4, τ = 0,1, ngưỡng entropy 0,3), không tinh chỉnh. Model nhận ảnh gốc kèm ảnh crop.
- **Kích thước crop:** cạnh cơ sở = s·√(W·H), với s ∈ {0,20; 0,30; 0,45}. C4 và C5 dùng chung một s\*, chọn theo trung bình tỉ lệ đúng của hai nhánh **theo judge** trên dev gộp 4 bộ.
- **B1a:** ảnh gốc với `max_pixels` gấp đôi, cùng ngân sách token ảnh với nhánh crop. Ảnh nhỏ không được phóng to, nên phần lớn câu TextVQA và ViTextVQA dùng cùng ảnh đầu vào như B0.
- **Môi trường:** Kaggle 2 × T4, `transformers` 5.20.2, torch 2.11.0. Trước khi chạy, 20 câu B0 chạy lại giống hệt từng ký tự, nên kết quả B0 cũ dùng được để so sánh.

### 6.2. Kết quả theo bộ

*Bảng 7. Tỉ lệ câu trả lời chứa đáp án chuẩn trên dev (%)*

| Nhánh | TextVQA (300) | DocVQA (300) | ViTextVQA (300) | VisR-Bench-VI (251) | VisR đáp án ngắn (168) | Gộp 4 bộ (1.151) |
|---|---|---|---|---|---|---|
| B0 | 78,3 | 86,0 | 50,7 | 40,6 | 50,6 | 64,9 |
| B1a | 79,0 | 88,3 | 51,3 | 47,8 | 59,5 | 67,4 |
| C4, s = 0,20 | 78,7 | 87,3 | 54,3 | 44,2 | 57,1 | 67,1 |
| C4, s = 0,30 | 80,0 | 87,3 | 56,0 | 46,6 | 58,3 | 68,4 |
| C4, s = 0,45 | 79,7 | 88,3 | 57,3 | 49,0 | 61,9 | 69,4 |
| C5, s = 0,20 | 78,7 | 87,0 | 55,3 | 44,2 | 57,1 | 67,2 |
| C5, s = 0,30 | 79,7 | 87,7 | 56,7 | 46,2 | 58,3 | 68,5 |
| C5, s = 0,45 | 79,7 | 88,7 | 58,7 | 48,6 | 61,9 | 69,8 |

*Bảng 8. EM / F1 trên dev (%)*

| Nhánh | TextVQA | DocVQA | ViTextVQA | VisR đáp án ngắn |
|---|---|---|---|---|
| B0 | 62,7 / 72,8 | 82,0 / 88,3 | 25,7 / 51,4 | 13,7 / 44,6 |
| B1a | 63,3 / 73,6 | 84,7 / 90,0 | 26,0 / 52,0 | 17,3 / 48,9 |
| C4, s = 0,20 | 67,0 / 75,3 | 83,3 / 88,9 | 26,7 / 54,3 | 18,5 / 48,4 |
| C4, s = 0,30 | 66,0 / 74,4 | 84,0 / 89,7 | 26,3 / 53,6 | 17,9 / 49,2 |
| C4, s = 0,45 | 65,7 / 75,3 | 84,3 / 90,1 | 28,3 / 57,3 | 20,2 / 48,9 |
| C5, s = 0,20 | 67,0 / 75,1 | 83,0 / 88,6 | 27,3 / 55,1 | 18,5 / 48,0 |
| C5, s = 0,30 | 66,0 / 74,3 | 84,3 / 90,1 | 26,7 / 54,2 | 18,5 / 50,0 |
| C5, s = 0,45 | 65,3 / 75,1 | 84,7 / 90,3 | 29,0 / 57,9 | 20,2 / 49,1 |

Cách đọc hai bảng:
- **Đây là chỉ số phụ, chưa qua kiểm định, và không dùng để chọn s\*.** Trên B0, tỉ lệ chứa đáp án khác judge ở 5% câu DocVQA, 10% TextVQA, 14% VisR-Bench và 21% ViTextVQA; trên ViTextVQA có 55 câu judge cho đúng mà không chứa đáp án.
- **Các chỉ số không luôn cùng chiều.** Trên VisR đáp án ngắn, C5 ở s = 0,45 có tỉ lệ chứa đáp án cao nhất (61,9; B1a 59,5) nhưng F1 (49,1) gần như bằng B1a (48,9).
- **Trên TextVQA, EM tăng rõ hơn tỉ lệ chứa đáp án** (62,7 lên 65–67, trong khi chứa đáp án 78,3 lên 79–80). Có thể một phần do cách viết câu trả lời chứ không phải đọc đúng hơn; judge sẽ cho biết.
- Không câu nào sinh chuỗi suy biến. Độ dài câu trả lời gần như không đổi: trung vị VisR đáp án ngắn là 15 từ ở B0, 14 ở B1a, 13 ở các nhánh crop.
- **Chỉ số tăng theo s ở phần lớn cột, và 0,45 là mức lớn nhất của lưới.** Nếu judge cho cùng xu hướng thì s\* nằm ở biên lưới, và báo cáo phải ghi mức tốt nhất có thể nằm ngoài lưới. Lưới giữ nguyên như đã khai báo.

### 6.3. So từng câu với B0 và B1a

*Bảng 9. Số câu chứa đáp án: nhánh có mà mốc không / mốc có mà nhánh không*

| Nhánh | TextVQA | DocVQA | ViTextVQA | VisR-Bench-VI | Gộp |
|---|---|---|---|---|---|
| **So với B0** | | | | | |
| B1a | 2 / 0 | 15 / 8 | 6 / 4 | 37 / 19 | 60 / 31 |
| C5, s = 0,20 | 13 / 12 | 12 / 9 | 21 / 7 | 27 / 18 | 73 / 46 |
| C5, s = 0,30 | 13 / 9 | 14 / 9 | 25 / 7 | 30 / 16 | 82 / 41 |
| C5, s = 0,45 | 14 / 10 | 14 / 6 | 29 / 5 | 35 / 15 | 92 / 36 |
| **So với B1a** | | | | | |
| C5, s = 0,20 | 12 / 13 | 10 / 14 | 22 / 10 | 25 / 34 | 69 / 71 |
| C5, s = 0,30 | 11 / 9 | 9 / 11 | 25 / 9 | 29 / 33 | 74 / 62 |
| C5, s = 0,45 | 13 / 11 | 9 / 8 | 30 / 8 | 25 / 23 | 77 / 50 |

C4 cho số gần như C5 (chênh tối đa 2 câu mỗi ô so với B0, 3 câu so với B1a), nên không liệt kê.

- **Trên hai bộ tài liệu, crop không tách được khỏi tăng độ phân giải.** Ở đây B1a và C5 cùng dùng khoảng 2.000 token ảnh. So với B1a, C5 ở s = 0,45 được 9 câu và mất 8 câu (DocVQA), được 25 và mất 23 (VisR-Bench).
- **Phần lớn chênh lệch gộp với B1a đến từ ViTextVQA.** Ở đây B1a không phóng được ảnh nhỏ nên phần lớn trùng B0 (mục 6.5).

### 6.4. VisR-Bench: crop có trúng vùng bằng chứng không

*Bảng 10. Tỉ lệ diện tích bằng chứng nằm trong hộp crop, VisR-Bench-VI (251 câu)*

| | s = 0,20 | s = 0,30 | s = 0,45 |
|---|---|---|---|
| C4: trung bình / tỉ lệ câu phủ trọn | 33% / 10% | 52% / 20% | 73% / 49% |
| C5: trung bình / tỉ lệ câu phủ trọn | 34% / 11% | 52% / 21% | 73% / 49% |

*Bảng 11. Tỉ lệ chứa đáp án theo vùng hộp phủ, VisR đáp án ngắn, hộp của C5 (%)*

| s | Hộp so với bằng chứng | Số câu | B0 | B1a | C5 |
|---|---|---|---|---|---|
| 0,20 | Phủ trọn | 27 | 48,1 | 63,0 | 74,1 |
| 0,20 | Phủ một phần | 100 | 61,0 | 70,0 | 65,0 |
| 0,20 | Trượt | 41 | 26,8 | 31,7 | 26,8 |
| 0,30 | Phủ trọn | 48 | 54,2 | 62,5 | 72,9 |
| 0,30 | Phủ một phần | 90 | 55,6 | 67,8 | 60,0 |
| 0,30 | Trượt | 30 | 30,0 | 30,0 | 30,0 |
| 0,45 | Phủ trọn | 105 | 57,1 | 65,7 | 70,5 |
| 0,45 | Phủ một phần | 48 | 45,8 | 58,3 | 56,2 |
| 0,45 | Trượt | 15 | 20,0 | 20,0 | 20,0 |

*Bảng 12. Vì sao hộp C5 không phủ trọn, VisR đáp án ngắn (số câu)*

| s | Không phủ trọn | Hộp nhỏ hơn vùng bằng chứng | Hộp đủ to nhưng đặt lệch (trong đó trượt hẳn) |
|---|---|---|---|
| 0,20 | 141 | 89 | 52 (23) |
| 0,30 | 120 | 60 | 60 (21) |
| 0,45 | 63 | 18 | 45 (15) |

- **Khi hộp phủ trọn, C5 có tỉ lệ chứa đáp án cao hơn B1a 5–11 điểm; khi phủ một phần thì thấp hơn B1a 2–8 điểm.** Chênh lệch này tính ra ít câu: ở s = 0,45 là 5 câu trên 105 câu phủ trọn. Các nhóm được chia sau khi thấy kết quả dev, và câu được phủ trọn có thể vốn dễ hơn (vùng bằng chứng nhỏ, gọn). Vì vậy đây chỉ là giả thuyết, nhánh O mới kiểm được.
- **Ở s nhỏ, nguyên nhân phần lớn là hộp quá nhỏ; ở s lớn, phần lớn là đặt lệch** (45/63 câu ở s = 0,45).

*Bảng 13. Tỉ lệ chứa đáp án theo loại câu hỏi, VisR đáp án ngắn (%)*

| Loại câu hỏi | n | B0 | B1a | C5, s = 0,20 | C5, s = 0,30 | C5, s = 0,45 |
|---|---|---|---|---|---|---|
| small_detail | 29 | 65,5 | 75,9 | 72,4 | 69,0 | 65,5 |
| table | 40 | 22,5 | 27,5 | 37,5 | 35,0 | 40,0 |
| text | 99 | 57,6 | 67,7 | 60,6 | 64,6 | 69,7 |

*Bảng 14. Tỉ lệ chứa đáp án theo dấu, cỡ đích và độ phân giải hiệu dụng, VisR đáp án ngắn (%)*

| Nhóm | n | B0 | B1a | C5, s = 0,20 | C5, s = 0,30 | C5, s = 0,45 |
|---|---|---|---|---|---|---|
| Đáp án có dấu | 127 | 53,5 | 61,4 | 55,9 | 59,8 | 60,6 |
| Đáp án không dấu | 41 | 41,5 | 53,7 | 61,0 | 53,7 | 65,9 |
| Đích nhỏ | 53 | 43,4 | 49,1 | 52,8 | 50,9 | 49,1 |
| Đích vừa | 105 | 53,3 | 63,8 | 60,0 | 61,9 | 65,7 |
| Đích lớn | 10 | 60,0 | 70,0 | 50,0 | 60,0 | 90,0 |
| Độ phân giải hiệu dụng cao | 118 | 55,9 | 63,6 | 59,3 | 63,6 | 67,8 |
| Độ phân giải hiệu dụng vừa | 43 | 37,2 | 48,8 | 51,2 | 44,2 | 48,8 |
| Độ phân giải hiệu dụng thấp | 7 | 42,9 | 57,1 | 57,1 | 57,1 | 42,9 |

- **Crop không hơn B1a ở đáp án có dấu và đích nhỏ,** là hai nhóm đề tài kỳ vọng nhất. Đáp án có dấu: C5 thấp hơn B1a ở cả ba kích thước (0,8–5,5 điểm). Đích nhỏ: ngang hoặc hơn tối đa 4 điểm. Phần hơn B1a rõ nhất là đáp án không dấu ở s = 0,20 và 0,45.
- **Chênh này nhiều khả năng do độ dài đáp án, không do dấu:** đáp án có dấu dài trung vị 8 từ, không dấu 1 từ (chủ yếu là số). Vùng bằng chứng lớn hơn nên hộp C5 phủ trọn ít hơn hẳn: 6% / 21% / 56% câu có dấu ở ba kích thước, so với 46% / 51% / 83% câu không dấu. Vì vậy không kết luận gì về khả năng đọc dấu từ bảng này. Các nhóm chia sau khi thấy số, nhiều nhóm ít câu.
- Nhóm bảng là nơi C5 cao hơn cả B0 (22,5) và B1a (27,5) nhiều nhất về điểm, nhưng chỉ có 40 câu, trong đó 34 câu từ một tài liệu. Chưa suy rộng được.
- Nhóm small_detail thì ngược lại: crop càng lớn càng thấp, thấp hơn B1a ở cả ba kích thước (29 câu).

### 6.5. Cỡ ảnh và độ phóng chữ

*Bảng 15. Độ phóng của phần ảnh mô hình nhìn thấy so với ảnh gốc (trung vị; 1,0 = đúng số điểm ảnh gốc)*

| Bộ | B0 | B1a | Crop, s = 0,20 | Crop, s = 0,30 | Crop, s = 0,45 |
|---|---|---|---|---|---|
| TextVQA | 1,00 | 1,00 | 5,05 | 3,16 | 2,24 |
| DocVQA | 0,46 | 0,65 | 2,25 | 1,48 | 1,00 |
| ViTextVQA | 1,00 | 1,00 | 6,03 | 3,95 | 2,63 |
| VisR-Bench-VI | 0,46 | 0,64 | 2,28 | 1,51 | 1,01 |

*Bảng 16. Tỉ lệ chứa đáp án theo cỡ ảnh, bộ ảnh cảnh (%)*

| Bộ, nhóm | n | B0 | B1a | C5, s = 0,20 | C5, s = 0,30 | C5, s = 0,45 |
|---|---|---|---|---|---|---|
| ViTextVQA, ảnh nhỏ (B1a trùng ảnh vào của B0) | 203 | 49,8 | 49,8 | 54,2 | 56,7 | 58,6 |
| ViTextVQA, ảnh lớn | 97 | 52,6 | 54,6 | 57,7 | 56,7 | 58,8 |
| TextVQA, ảnh nhỏ | 254 | 78,7 | 78,7 | 78,3 | 79,5 | 79,5 |
| TextVQA, ảnh lớn | 46 | 76,1 | 80,4 | 80,4 | 80,4 | 80,4 |

- Crop cho phần chữ trong hộp nhiều điểm ảnh hơn B0 ở cả bốn bộ. Trên tài liệu, crop s = 0,45 đạt đúng số điểm ảnh gốc, gấp hơn hai lần B0.
- Trên ViTextVQA, C5 cao hơn B1a ở cả hai nhóm cỡ ảnh; trên TextVQA thì gần như bằng. Ở nhóm ảnh nhỏ, B1a không thể thêm điểm ảnh, còn crop thì có: **chưa tách được lợi ích của định vị khỏi lợi ích của phóng to**.

### 6.6. Chi phí

*Bảng 17. Thời gian trung bình mỗi câu (giây) và số token ảnh trung vị*

| Bộ | B0 | B1a (token ảnh) | Một lượt HAVC | Sinh đáp án C5, s = 0,30 (token ảnh) |
|---|---|---|---|---|
| TextVQA | 2,96 | 2,63 (999) | 2,43 | 5,19 (2.004) |
| DocVQA | 3,26 | 5,51 (1.989) | 2,59 | 5,32 (2.032) |
| ViTextVQA | 2,82 | 3,04 (617) | 1,71 | 4,89 (1.641) |
| VisR-Bench-VI | 6,73 | 8,52 (2.014) | 2,59 | 7,88 (2.012) |

- VRAM đỉnh 10,6 GB, vừa một T4 (14,6 GB). Lượt HAVC gồm một lần prefill và một lần forward, backward riêng token cuối.
- Một câu C5 hết khoảng 1,6–2,6 lần thời gian B0 tùy bộ (lượt HAVC cộng lượt sinh đáp án).
- HAVC không câu nào phải dùng phương án dự phòng: luôn có head qua ngưỡng entropy (trung vị 16/35 head ở C4, 19/44 ở C5). Head đứng đầu thuộc layer 27–32 ở 94% câu.

### 6.7. Nguyên nhân có thể có

Cột "Bằng chứng" là các số ở mục 6.2–6.6, 6.8 và mục 7, đều quan sát trên dev. Phần lớn nguyên nhân là giả thuyết; cột cuối nêu cách kiểm, không có cách nào dùng test.

*Bảng 18. Quan sát, nguyên nhân có thể có và cách kiểm*

| Quan sát | Nguyên nhân có thể có | Bằng chứng hiện có | Cách kiểm |
|---|---|---|---|
| Trên tài liệu, C4, C5 không hơn B1a | Crop chỉ thêm độ phân giải ở một vùng, còn B1a thêm ở cả trang với cùng số token | Bảng 9, s = 0,45: 9/8 (DocVQA), 25/23 (VisR) | Nhánh R (crop ngẫu nhiên cùng kích thước) |
| | Phần lớn câu không thiếu độ phân giải: lỗi còn lại là đọc, hiểu câu hỏi hoặc trả lời dài | 118/168 câu VisR đáp án ngắn có độ phân giải hiệu dụng cao, B0 chỉ chứa đáp án 55,9% ở nhóm này; DocVQA đã 86–89% nên ít chỗ tăng | Phân tích lỗi thủ công trên dev; O |
| | Hộp crop không phủ được vùng bằng chứng | Phủ trọn chỉ 11% (s = 0,20) tới 49% (s = 0,45) câu | Nhánh O: crop đúng khung bằng chứng |
| Crop phủ một phần thì kém B1a | Crop cắt mất một phần câu trả lời hoặc làm model tập trung nhầm vùng, và chiếm nửa số token | Bảng 11: thấp hơn B1a 2–8 điểm | O; phân tích câu đổi từ đúng sang sai |
| Hộp đặt lệch ở s lớn | Attention của token đầu vào cuối không trỏ đúng chỗ của đáp án khi trang có nhiều vùng liên quan | 45/63 câu không phủ trọn ở s = 0,45 là đặt lệch chứ không phải hộp quá nhỏ | O; gradient của nhiều token trả lời đã thử ở mục 6.8, không nhất quán giữa các kích thước |
| Crop không có lợi ở đáp án có dấu và đích nhỏ | Đáp án có dấu thường dài (vùng bằng chứng rộng), hộp crop vuông khó phủ trọn; không phải vấn đề đọc dấu | Đáp án có dấu 8 từ, không dấu 1 từ; tỉ lệ phủ trọn 6% / 21% / 56% so với 46% / 51% / 83% | So O với B1a riêng nhóm có dấu; judge |
| ViTextVQA cao hơn B0, TextVQA gần như không | Ảnh ViTextVQA nhỏ (B1a chỉ trung vị 617 token ảnh) nên vào mô hình ở độ phân giải gốc; crop phóng to 2,6–6 lần. TextVQA tiếng Anh, model đã quen, và ảnh đã gần độ phân giải gốc | Bảng 15 và 16: nhóm ảnh nhỏ của ViTextVQA cao hơn B0 4–9 điểm | B1b: phóng to toàn ảnh để tách riêng phóng to và định vị |
| C4 và C5 gần như trùng | Head định vị chữ ít phụ thuộc ngôn ngữ của chữ; chữ tiếng Việt vẫn là chữ Latin | Head trùng 33/35; hộp trùng 87–88% (mục 7) | Phân tích cơ chế ở mục 7; không đổi cấu hình |
| | τ = 0,1 khiến một head chiếm khoảng 75% trọng số | Trọng số head đầu trung vị 0,73–0,76; head đầu trùng 92%. Trung bình đều 44 head cũng cho mức phủ gần như HAVC (Bảng 19) | Chỉ ghi nhận, không dò τ trên dev sau khi đã thấy số |
| Các chỉ số không cùng chiều (EM, F1, chứa đáp án) | Câu trả lời ngắn hoặc dài hơn làm EM và F1 đổi mà nội dung đọc được không đổi | Bảng 7 và 8 lệch nhau trên TextVQA, VisR | Judge |

Các nguyên nhân không loại trừ nhau. Nhánh O quyết định hướng tiếp theo: nếu O hơn B1a nhiều thì định vị là nút thắt; nếu O xấp xỉ B1a thì crop không phải nút thắt chính trên tài liệu, và trọng tâm chuyển sang C6, C7.

### 6.8. Chẩn đoán từng head: chọn head có phải nút thắt không

Lượt chẩn đoán riêng trên 251 câu dev VisR-Bench (2 × T4), không phải nhánh mới và không đổi cấu hình C4, C5. Mỗi câu lưu attention và gradient của cả 576 head, ở token cuối của prompt và tối đa 8 token trả lời đầu. Kiểm tra: token đầu tiên và 8 head đứng đầu trùng lượt quét ở 251/251 câu; hộp dựng lại từ file trùng 100% ở cả ba kích thước (168 câu đáp án ngắn).

*Bảng 19. Phủ bằng chứng trung bình / phủ trọn (%) theo cách chọn và gộp head, VisR đáp án ngắn, 44 head của C5*

| Cách chọn và gộp | s = 0,20 | s = 0,30 | s = 0,45 |
|---|---|---|---|
| HAVC (C5, như lượt quét) | 42 / 16 | 59 / 29 | 80 / 62 |
| Chỉ entropy (α = 1) | 41 / 14 | 58 / 29 | 75 / 57 |
| Chỉ gradient (α = 0) | 43 / 17 | 59 / 28 | 79 / 62 |
| Trung bình đều 44 head, không chọn | 39 / 14 | 60 / 28 | 78 / 61 |
| HAVC trên bản đồ gradient × attention, 1 token | 43 / 19 | 60 / 32 | 78 / 58 |
| Tổng gradient × attention, 1 token | 44 / 17 | 60 / 27 | 79 / 61 |
| HAVC theo nhiều token trả lời | 47 / 18 | 62 / 33 | 78 / 59 |
| Tổng gradient × attention, nhiều token | 42 / 17 | 61 / 30 | 79 / 61 |

- **Không cách nào hơn HAVC ở cả ba kích thước.** Trung bình đều 44 head, không chọn head, chênh HAVC tối đa 3 điểm. Vì vậy thứ hạng theo entropy hay gradient ít ảnh hưởng tới vị trí hộp; một giải thích là nhiều head cùng trỏ về gần một vùng.
- **Chỉ dùng entropy thấp hơn ở s = 0,45:** phủ trung bình kém HAVC 6/8 tài liệu, hơn 1/8. Gradient nhiều khả năng có đóng góp nhỏ ở bước xếp head.
- **Nhân gradient vào bản đồ không cho chênh lệch nhất quán.** Lấy gradient của nhiều token trả lời hơn HAVC ở s = 0,20 (phủ trung bình 7/8 tài liệu) nhưng kém ở s = 0,45 (hơn 2/8, kém 5/8). Một phần chênh lệch có thể do ngẫu nhiên, vì phép so gồm 7 cách × 3 kích thước × 2 thước đo.

*Bảng 20. Một head cố định so với HAVC, phủ trung bình / phủ trọn (%)*

| Nhóm câu | Cách chọn | s = 0,20 | s = 0,30 | s = 0,45 |
|---|---|---|---|---|
| Đáp án ngắn (168) | Head cố định | 51 / 19 | 67 / 33 | 82 / 62 |
| | HAVC | 42 / 16 | 59 / 29 | 80 / 62 |
| Không phải đáp án ngắn (83) | Head cố định | 22 / 0 | 43 / 2 | 62 / 18 |
| | HAVC | 18 / 0 | 39 / 5 | 58 / 20 |

Head cố định lấy từ 44 head của C5, chọn theo phủ trung bình trên câu đáp án ngắn của các tài liệu khác. Tài liệu đang đo không tham gia chọn. Head được chọn là (layer 29, head 3), hoặc (27, 3) ở vài lần chọn tại s = 0,30 và s = 0,45; (29, 3) nằm trong danh sách head của cả C4 và C5, còn (27, 3) chỉ có ở C5.

- **Head cố định hơn HAVC ở phủ trung bình khi hộp nhỏ** (8–9 điểm ở s = 0,20 và 0,30, hơn ở 7/8 và 6/8 tài liệu). Phủ trọn hơn 3–4 điểm, và ở s = 0,45 bằng nhau.
- **Phủ trọn không lặp lại ở 83 câu không phải đáp án ngắn:** head cố định thấp hơn HAVC ở s = 0,30 và 0,45. Các câu này có thể cùng tài liệu với nhóm trên, nên chưa phải phép kiểm độc lập.
- **Phủ trung bình cao hơn không suy ra trả lời đúng hơn:** ở Bảng 11, câu chỉ phủ một phần vẫn kém B1a.

**Cận trên.** Chọn head tốt nhất cho từng câu khi đã nhìn khung bằng chứng (không dùng được khi suy luận) cho phủ trọn 42% / 70% / 90% với 44 head. Lấy tốt nhất trong 44 hộp ngẫu nhiên cùng cỡ đã được 31% / 53% / 78%; mức nền này dao động vài điểm. Với cả 576 head: 52% / 83% / 95%, nền 45% / 64% / 89%. Vậy phần do head là khoảng 11–17 điểm phủ trọn với 44 head, và các cách chọn ở trên chưa lấy được.

**Nhận xét.** Trong phạm vi đã thử, cách chọn head không cho thấy là đòn bẩy rõ để hộp crop tốt hơn, hợp với việc C4 và C5 gần như trùng nhau (mục 7). Đây là quan sát trên 8 tài liệu dev, các cách được thử sau khi đã thấy số dev; không dùng để đổi C4, C5. Muốn có nhánh head cố định thì phải khai báo trước và đo trên dữ liệu khác. Nhánh O vẫn là phép quyết định.

Chi phí lượt chẩn đoán: khoảng 6,0 giây/câu, VRAM đỉnh 10,27–10,35 GB ở các câu được in log. Con số này gồm gradient tới 8 token và tính phủ cho 576 head trên CPU, không phải chi phí của HAVC.

### 6.9. Ba lỗi phải sửa để chạy được

*Bảng 21. Các lỗi và cách sửa*

| Ngày | Lỗi | Cách sửa |
|---|---|---|
| 22/11 | HAVC hết VRAM: backward giữ đồ thị qua cả 36 layer (khoảng 9 GB) | Prefill N−1 token không giữ gradient, rồi chạy lại riêng token cuối có gradient; cùng giá trị về mặt toán |
| 25/11 | Bản sửa trên dừng ngay vì sai kích thước tensor (`mm_token_type_ids`); bài kiểm cũ dùng input tự dựng, thiếu trường này | Cắt đủ các tensor theo chuỗi, tính `position_ids` một lần trên cả chuỗi. Kiểm lại bằng processor thật trên model nhỏ: lệch tối đa khoảng 4·10⁻⁶ |
| 25/11 | B1a hết VRAM ở vision tower với ảnh khoảng 8.100 patch | Tính attention từng head khi ảnh trên 4.200 patch; ảnh của B0, C4, C5 (tối đa 4.096 patch) vẫn chạy code cũ |

Kết quả trong báo cáo lấy từ lượt chạy cuối, sau khi đã sửa cả ba lỗi.

## 7. C4 và C5 gần như trùng nhau

*Bảng 22. Mức khác nhau giữa C4 và C5 trên dev*

| | s = 0,20 | s = 0,30 | s = 0,45 |
|---|---|---|---|
| Cùng hộp crop, gộp 4 bộ | 88,1% | 87,1% | 87,0% |
| Trả lời giống hệt, gộp 4 bộ | 96,3% | 96,2% | 96,4% |
| Số câu trả lời khác nhau, gộp 4 bộ (1.151 câu) | 43 | 44 | 42 |
| Số câu một nhánh chứa đáp án, nhánh kia không (C5 có / C4 có) | 8 / 6 | 6 / 5 | 8 / 4 |
| **VisR-Bench, đáp án ngắn (168 câu, nhóm của so sánh chính):** số câu trả lời khác nhau | 11 | 10 | 6 |
| Cùng nhóm: số câu chỉ một nhánh chứa đáp án | 6 | 2 | 0 |

**Nguyên nhân có thể có:**
- Hai danh sách head gần giống nhau: 33/35 head của C4 nằm trong 44 head của C5. Báo cáo tuần 4 đã thấy điều này (Spearman 0,988).
- Với τ = 0,1 theo paper, head đứng đầu chiếm trung vị khoảng 75% trọng số của bản đồ gộp. Head đứng đầu của hai nhánh trùng nhau ở 92% câu, nên hộp crop thường giống nhau dù bộ 8 head chỉ trùng hoàn toàn ở 15% câu.

**Hệ quả cho so sánh chính.** Kiểm định McNemar chỉ dùng những câu mà đúng một trong hai nhánh trả lời đúng; cần ít nhất 6 câu như vậy, tất cả cùng một chiều, mới có p < 0,05. Ngoại suy từ dev sang 387 câu đáp án ngắn ở test (ước lượng thô), hai nhánh sẽ trả lời khác nhau ở khoảng 14–25 câu, và số câu khác nhau về đúng/sai còn ít hơn. Nếu các câu đó chia cho cả hai chiều như trên dev thì so sánh sẽ không có ý nghĩa thống kê. Số chính xác phải chờ judge.

**Ý nghĩa với RQ3:**
- Kết quả âm ở đây vẫn trả lời được câu hỏi: đổi ảnh chẩn đoán từ tiếng Anh sang tiếng Việt có dấu hầu như không đổi hộp crop, vì hai bộ ảnh chọn ra gần cùng các head.
- Lợi thế định vị 2,1 điểm % ở bước chẩn đoán (báo cáo tuần 4) không chuyển thành khác biệt đáng kể về hộp crop.
- **Không đổi danh sách head, τ hay so sánh chính** sau khi thấy các số này. Nếu GVHD muốn đổi thì phải quyết định trước khi chạy test, và báo cáo ghi rõ đây là sửa đổi sau khi đã thấy kết quả dev.

## 8. Dữ liệu train cho C6, C7

Danh sách cũ (ViInfographicVQA [9], ViTextVQA [7], MTVQA [8]) gần như không có trang dày chữ như VisR-Bench. Tìm lại trên arXiv, ACL Anthology và Hugging Face vẫn không thấy bộ hỏi đáp tiếng Việt công khai nào trên trang dày chữ có nhãn người. Vì vậy phải lấy ảnh trang rồi tự làm nhãn.

*Bảng 23. Hỗn hợp tạm chốt ngày 24/11 (chờ GVHD), C6 và C7 dùng chung*

| Nguồn | Câu (xấp xỉ) | Nhãn |
|---|---|---|
| Trang sách tin học (chỉ lấy ảnh của Viet-ComputerScience-VQA [12]) | 6.000 | LLM (Codex) viết, người duyệt một mẫu |
| Trang tài liệu SEA-Vision [10] | 800 | Codex đề xuất, người duyệt từng câu |
| ViInfographicVQA | 5.000 | Bộ công khai, LLM sinh và người duyệt |
| ChartTableViVQA [11], chỉ câu đọc một con số có sẵn | 1.900 | Bộ công khai, LLM sinh và người duyệt |
| MTVQA tiếng Việt | 2.300 | Người gán |
| ViTextVQA | 2.000 | Người gán (chưa kiểm chứng quy trình) |

**Trang sách tin học:**
- Bỏ hẳn nhãn Gemini có sẵn, vì đáp án quá dài (trung vị 62 từ). Codex viết lại câu hỏi với đáp án tối đa 12 từ, chép từ ảnh.
- Bỏ trang gần trùng nhau và trang giống ảnh VisR-Bench hoặc SEA-Vision; còn 6.809/6.899 trang.
- **Cổng chất lượng, ghi và commit trước khi Codex chạy:** ít nhất 95% câu đạt trên ít nhất 100 câu. Kết quả: 145/145 câu đạt trên 77 trang (khoảng tin cậy Wilson 95%: 97,4–100%, chưa tính các câu cùng trang). Một câu đúng nhưng hỏi chưa tốt, không đưa vào train.
- **Hạn chế của lần duyệt:** trang duyệt lúc đó chưa ghi lại ảnh đã hiện cho người duyệt. Người duyệt xác nhận ảnh có đổi theo trang; thêm một lượt LLM khác (Claude) đối chiếu cả 145 câu với ảnh, đáp án đều khớp. Trang duyệt đã được sửa để ghi lại.
- **Phần còn lại, chưa xong:** 4.050 trang, tối đa 250 trang mỗi sách, đúng prompt của mẫu. Đến 25/11 xong 326 trang, 500 câu, không lỗi định dạng. So với mẫu: tỉ lệ trang bỏ qua bằng nhau (23%), số câu mỗi trang gần nhau (1,53 và 1,45), nhưng tỉ lệ đáp án có dấu cao hơn (63% và 50%). Chưa rõ nguyên nhân; một khả năng là các sách đã chạy khác cơ cấu mẫu. Phần này không có người duyệt từng câu.

**SEA-Vision:** Codex đã xử lý 1.094/1.351 trang. 679 câu đã lên trang duyệt, người duyệt chưa chấm.

**Quy tắc khóa:** chỉ thêm nguồn trước lượt train đầu tiên của C7, qua cùng các bước kiểm. Sau khi có kết quả dev của C6/C7 thì không đổi dữ liệu nữa.

**Giới hạn phải ghi khi bàn RQ4:** sách tin học chỉ có 31 cuốn; chữ trong ảnh lớn hơn chữ trên trang VisR khi vào model; thiết kế không tách riêng được phần đóng góp của trang dày chữ.

## 9. Thảo luận: khoảng cách tiếng Anh và tiếng Việt

*Bảng 24. B0 theo bốn ô của thiết kế 2 × 2, tỉ lệ chứa đáp án / judge đúng (%)*

| | Ảnh cảnh | Tài liệu |
|---|---|---|
| Tiếng Anh | TextVQA 78,3 / 75,3 | DocVQA 86,0 / 87,7 |
| Tiếng Việt | ViTextVQA 50,7 / 66,7 | VisR-Bench đáp án ngắn 50,6 / 58,3 |

**Quan sát.** Trên dev, B0 làm tốt hơn hẳn trên hai bộ tiếng Anh: chênh 28–35 điểm chứa đáp án, hoặc 9–29 điểm judge.

**Chưa quy được khoảng cách này cho ngôn ngữ.** Có ba lý do:
- **Mỗi ô chỉ có một bộ dữ liệu, nên ngôn ngữ trùng với bộ.** DocVQA là trang scan, câu hỏi trích một trường ngắn, và có thể đã có trong dữ liệu huấn luyện của Qwen2.5-VL (chưa kiểm). VisR-Bench tiếng Việt là trang sách hướng dẫn dày chữ, đáp án có dấu dài trung vị 8 từ. Khác bộ là khác độ khó, khác kiểu đáp án và khác mức quen thuộc với model; thiết kế hiện tại không tách được các yếu tố này khỏi ngôn ngữ.
- **Một phần khoảng cách là do cách chấm.** Trên ViTextVQA, EM chỉ 25,7, chứa đáp án 50,7, judge 66,7: model tiếng Việt hay trả lời dài hoặc diễn đạt khác đáp án chuẩn.
- **Lỗi chỉ do dấu ít** (mục 4). Lỗi chủ yếu là trả lời dài và đọc nhầm tên, số.

Vì vậy báo cáo viết "trên các bộ tiếng Việt đã dùng", không viết "trên tiếng Việt" nói chung.

**Điều thiết kế 2 × 2 hỏi** là phần tăng do can thiệp có khác giữa hai ngôn ngữ không (tương tác), chứ không phải B0 tiếng nào cao hơn.

*Bảng 25. Phần tăng của C5 (s = 0,45) so với B0 và B1a, tỉ lệ chứa đáp án (điểm %, chưa judge, chưa kiểm định)*

| Bộ | So với B0 | So với B1a |
|---|---|---|
| TextVQA | +1,4 | +0,7 |
| DocVQA | +2,7 | +0,4 |
| ViTextVQA | +8,0 | +7,4 |
| VisR-Bench đáp án ngắn | +11,3 | +2,4 |

- So với B0, phần tăng ở hai ô tiếng Việt lớn hơn. Một lý do là B0 tiếng Anh đã gần trần nên ít chỗ tăng.
- So với B1a, chỉ ViTextVQA còn chênh rõ, và ở đó chưa tách được phóng to ảnh khỏi định vị (cần B1b, mục 6.5).
- Trên VisR-Bench, phần lớn mức tăng đến từ việc thêm điểm ảnh: B1a đã cao hơn B0 8,9 điểm.
- s = 0,45 ở đây chỉ để minh họa, chưa phải s\* (chọn theo judge). Kết luận về tương tác chờ judge, s\* và kiểm định trên test.

## 10. Tình trạng các nhánh

*Bảng 26. Tình trạng đến 25/11*

| Nhánh | Tình trạng |
|---|---|
| B0 | Xong trên dev 4 bộ, đã chấm judge |
| B1a | Chạy xong trên dev, chưa chấm judge |
| B1b | Chưa chạy; cần để tách phóng to ảnh khỏi định vị (mục 6.5) |
| C4, C5 | Chạy xong 3 kích thước trên dev, chưa chấm judge, chưa chọn s\* |
| R, O | Code xong; chạy sau khi có s\* |
| C3 | Chưa đưa vào script chạy chung; cần cho quy tắc mở rộng |
| C6, C7 | Dữ liệu tạm chốt, chờ GVHD; chưa chạy thử QLoRA |
| C8 | Chỉ chạy nếu quy tắc mở rộng kích hoạt |
| C9 (LoRA có giám sát attention) | Đã viết bản đề xuất, ngoài phạm vi đã duyệt, chờ GVHD |

## 11. Hạn chế và rủi ro

- **Nhánh crop có thể không hơn B1a trên tài liệu** (mục 6.3). Khi đó RQ1, RQ2 trả lời bằng kết quả âm kèm phân tích nguyên nhân (mục 6.7), và O, R, B1b là các phép kiểm cần có.
- **So sánh chính có thể cho kết quả âm** (mục 7). Các so sánh phụ vẫn có giá trị: nhánh crop với B0, B1a và R; C6 với C7.
- **Dữ liệu lệch về vài tài liệu:** 19 tài liệu, 5 tài liệu lớn nhất chiếm 64% số câu; 41% dev đến từ một tài liệu. Khoảng tin cậy báo cáo thêm bằng bootstrap theo tài liệu, và báo cáo kết quả khi bỏ lần lượt từng tài liệu lớn. Nhóm dưới 30 câu ở test chỉ báo cáo mô tả.
- **Tiến độ:** theo kế hoạch, cuối tuần 7 phải áp quy tắc mở rộng, cần C3, R, O trên dev và nhãn judge. Nếu chậm, ưu tiên judge → s\* → R, O → C3. Chạy thử C7 làm song song vì không phụ thuộc s\*.
- **Nhãn LLM trong dữ liệu train:** nếu GVHD không đồng ý, bỏ nguồn sách tin học. Phần trang dày chữ khi đó chỉ còn 800 câu SEA-Vision, với điều kiện duyệt xong.
- **Judge:** nếu không gắn lại được bản `llama.cpp` đã dùng cho B0, các nhánh mới sẽ được chấm bằng bản khác và báo cáo ghi rõ phiên bản.
- **Nhãn ViTextVQA có lỗi chính tả và dấu.** Khi chấm bỏ dấu (phân tích lỗi do dấu, chạy bằng `src.crop.analyze_sweep`), mỗi nhánh có 17–23/300 câu chỉ sai dấu; trong 10 câu đầu của B0, khoảng một nửa là đáp án chuẩn gõ sai còn model đọc đúng (ví dụ "quãng ngãi", "bên xe miền đông"). Lỗi này làm điểm tuyệt đối thấp hơn thực tế, cả với judge, nhưng áp lên các nhánh với số câu gần nhau nên so sánh giữa nhánh ít bị ảnh hưởng. Chưa soát lại nhãn, để làm sau; nếu soát thì người soát không xem câu trả lời của model, soát mọi câu hoặc mẫu ngẫu nhiên, chốt quy trình trước lượt test, và báo cáo cả điểm theo nhãn gốc. Trên VisR-Bench, lỗi chỉ do dấu chỉ 4–6/168 câu mỗi nhánh và chênh của C5 so với B1a gần như không đổi khi bỏ dấu.
- **Hạn mức GPU Kaggle** khoảng 30 giờ/tuần mỗi tài khoản. Khi thiếu, thành viên cùng nhóm đồ án chạy trên tài khoản Kaggle của chính họ, nên tổng GPU có thể gấp khoảng 4–6 lần. Để kết quả giữa các tài khoản so được với nhau: cùng phiên bản notebook và dataset (chia sẻ riêng tư cho thành viên), ghi phiên bản thư viện, GPU, seed vào file kết quả như hiện nay, và chạy lại vài câu B0 để kiểm trùng trước mỗi lượt mới.

## 12. Xin ý kiến GVHD

1. **So sánh chính C5 vs C4:** em đề xuất giữ nguyên như đã khai báo, báo cáo kết quả âm (nếu có) kèm phân tích nguyên nhân ở mục 7, và không chỉnh head hay τ. Thầy/cô có đồng ý không ạ?
2. **Chỉ số chính:** thầy/cô có đồng ý đổi từ EM sang LLM-judge như mục 5 không ạ?
3. **Dữ liệu train:** thầy/cô có đồng ý dùng nhãn LLM đã qua duyệt mẫu cho nguồn sách tin học không ạ? Nếu không, em bỏ nguồn này.
4. **RQ4:** với hỗn hợp mới, RQ4 đổi từ "LoRA train trên dữ liệu không phải tài liệu chuyển sang tài liệu đến mức nào" thành "train trên dữ liệu chỉ có một phần (khoảng 38%) là trang dày chữ". Thầy/cô có đồng ý không ạ?
5. **Đề xuất C9:** thầy/cô có cho phép thêm nhánh này, sau khi C6 và C7 có kết quả dev, không ạ? Bản đề xuất em gửi kèm.

## 13. Việc tiếp theo

**Điều chỉnh kế hoạch:** GPU không còn là ràng buộc chính nhờ thêm tài khoản Kaggle của thành viên nhóm (mục 11). Các việc độc lập chạy song song trên nhiều tài khoản: judge, R và O, C3 và B1b, chạy thử C7. Lượt train dài lưu checkpoint để chuyển phiên hoặc chuyển tài khoản. Thứ tự ưu tiên giữ nguyên, vì s\* vẫn phải chờ judge.

*Bảng 27. Việc tiếp theo, theo thứ tự*

| Việc | Sản phẩm |
|---|---|
| Chấm judge các kết quả mới (1.182 cặp câu hỏi và đáp án chưa có nhãn, khoảng 1–1,5 giờ Kaggle) | Nhãn judge của C4, C5, B1a trên dev |
| Chọn s\* theo quy tắc đã khai báo | Kích thước crop cho mọi nhánh crop |
| Chạy R, O ở s\*; thêm C3 và B1b (phóng to toàn ảnh) vào script và chạy | Kết quả dev đủ nhánh crop |
| Áp quy tắc mở rộng | Quyết định có chạy C8 hay không |
| Chạy thử C7 QLoRA trên tập nhỏ (VRAM, thời gian, lưu và nạp adapter); lưu checkpoint (adapter, optimizer, bước, trạng thái bộ sinh ngẫu nhiên) định kỳ để chạy tiếp được qua nhiều phiên Kaggle, và kiểm chạy tiếp cho kết quả như chạy liền | Cấu hình train, script chạy tiếp |
| Duyệt 679 câu SEA-Vision; kiểm 100 mẫu ChartTableViVQA; Codex chạy tiếp phần sách tin học | Danh sách train chung cho C6, C7 |

## Tài liệu tham khảo

[1] J. Zhang, M. Khayatkhoei, P. Chhikara, F. Ilievski, "MLLMs Know Where to Look: Training-free Perception of Small Visual Details with Multimodal LLMs," ICLR, 2025. https://arxiv.org/abs/2502.17422

[2] J. Xie, P. Pan, X. Zhang, "Head-Aware Visual Cropping: Enhancing Fine-Grained VQA with Attention-Guided Subimage," arXiv:2601.22483, 2026. https://arxiv.org/abs/2601.22483

[3] J. Chen, M. Li, J. Kil và cs., "VisR-Bench: An Empirical Study on Visual Retrieval-Augmented Generation for Multilingual Long Document Understanding," arXiv:2508.07493, 2025. https://arxiv.org/abs/2508.07493

[4] S. Bai, K. Chen, X. Liu và cs., "Qwen2.5-VL Technical Report," arXiv:2502.13923, 2025. https://arxiv.org/abs/2502.13923

[5] A. Singh, V. Natarajan, M. Shah và cs., "Towards VQA Models That Can Read," arXiv:1904.08920, 2019. https://arxiv.org/abs/1904.08920

[6] M. Mathew, D. Karatzas, C. V. Jawahar, "DocVQA: A Dataset for VQA on Document Images," arXiv:2007.00398, 2020. https://arxiv.org/abs/2007.00398

[7] Q. V. Nguyen, D. Q. Tran, H. Q. Pham và cs., "ViTextVQA: A Large-Scale Visual Question Answering Dataset and a Novel Multimodal Feature Fusion Method for Vietnamese Text Comprehension in Images," arXiv:2404.10652, 2024. https://arxiv.org/abs/2404.10652

[8] J. Tang, Q. Liu, Y. Ye và cs., "MTVQA: Benchmarking Multilingual Text-Centric Visual Question Answering," arXiv:2405.11985, 2024. https://arxiv.org/abs/2405.11985

[9] T.-T. Van-Dinh, H.-D. Tran, T.-B. Duong và cs., "ViInfographicVQA: A Benchmark for Single and Multi-image Visual Question Answering on Vietnamese Infographics," arXiv:2512.12424, 2025. https://arxiv.org/abs/2512.12424

[10] P. Yue, X. Zhao, J. Chen và cs., "SEA-Vision: A Multilingual Benchmark for Comprehensive Document and Scene Text Understanding in Southeast Asia," arXiv:2603.15409, 2026. https://arxiv.org/abs/2603.15409

[11] ChartTableViVQA. https://aclanthology.org/2026.aacl-long.5/

[12] Viet-ComputerScience-VQA (5CD-AI). https://huggingface.co/datasets/5CD-AI/Viet-ComputerScience-VQA

[13] llama.cpp. https://github.com/ggml-org/llama.cpp ; Qwen3.8-27B (`unsloth/Qwen3.8-27B-GGUF`) và Gemma 4 12B-it (`google/gemma-4-12B-it-qat-q4_0-gguf`) trên Hugging Face.

Ghi chú: mô tả HAVC dựa trên phần phương pháp của [2] (đã đọc toàn văn phần này). Số liệu lấy từ các file kết quả trong repo: `data/qa/`, `results/B0_base/`, `results/B1_preproc/`, `results/C4_havc_en/`, `results/C5_havc_vi/`, `results/judge/`. Các bảng sweep ở mục 6 và 7 tái lập bằng `python -X utf8 -m src.crop.analyze_sweep`; các bảng ở mục 6.8 tái lập bằng `python -X utf8 -m src.crop.dump_heads analyze` (cần file dump, không có trong repo); số κ, judge B0, chẩn đoán head ở báo cáo tuần 4 lấy từ báo cáo và file kết quả trước.

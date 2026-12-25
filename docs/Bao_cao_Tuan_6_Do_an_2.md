# BÁO CÁO TUẦN 6 ĐỒ ÁN 2

**Đề tài:** Vision-Language Model trong hỏi đáp tài liệu tiếng Việt
**Sinh viên:** Dương Văn Kiên
**MSSV:** 20233857
**GVHD:** Dr. Đỗ Thị Ngọc Diệp
**Thời gian:** 26/11/2026 – (đang cập nhật)
**Nội dung:** Chấm LLM-judge cho C4, C5, B1a trên dev; chọn kích thước crop s\*; phân tích lại theo judge; đối chứng R, O và quy tắc mở rộng; hướng hộp crop phủ hết dòng; chạy thử LoRA C7, C6; tiến độ dữ liệu train. Nối tiếp báo cáo tuần 5.

---

## 1. Tóm tắt

- **Đã chấm judge xong mọi kết quả dev của B1a, C4, C5** (1.182 cặp câu hỏi và câu trả lời mới, không câu nào thiếu phán quyết). Chấm lại 50 câu mẫu cho ra đúng 50/50 phán quyết cũ, nên số của các nhánh mới so được với B0.
- **s\* = 0,45**, chọn theo quy tắc khai báo trước (trung bình judge của C4 và C5 trên dev gộp 4 bộ). Đây là mức lớn nhất của lưới.
- **Theo judge, nhánh crop cao hơn B0 ở cả bốn bộ trên dev** (gộp 77,8 so với 71,0). So với B1a (cùng ngân sách token ảnh), chỉ ViTextVQA tách rõ; VisR-Bench đáp án ngắn cao hơn 4,7 điểm (22/14 câu) nhưng chưa tách được khỏi ngẫu nhiên; DocVQA bằng nhau.
- **C5 và C4 cho đúng/sai giống hệt nhau trên VisR-Bench đáp án ngắn ở s\*** (0 câu khác). So sánh chính C5 vs C4 trên test gần như chắc chắn là kết quả âm.
- **Một phần kết quả "đi ngược" ở báo cáo tuần 5 là do thước đo:** theo "chứa đáp án", C5 kém B1a ở đáp án có dấu; theo judge, C5 cao hơn B1a ở cả ba kích thước. Nhóm small_detail vẫn đi ngược.
- **Đối chứng R, O ở s\* (mục 7):**
  - Crop ngẫu nhiên cùng cỡ hộp C5 (R) không cao hơn B0 trên VisR-Bench đáp án ngắn (55,4 so với 58,3) và thấp hơn B1a (13/32 câu). C5 đúng mà R sai ở 34 câu, ngược lại 7 câu. Trên tài liệu tiếng Việt, phần hơn của nhánh crop đến từ vị trí hộp, không chỉ từ việc thêm một ảnh phóng to.
  - Crop theo khung bằng chứng chuẩn (O) chỉ đúng hơn C5 một câu (121 so với 120 trên 168). Với hộp cùng cỡ, khâu định vị của C5 đã gần trần.
- **Quy tắc mở rộng (scope 6.1): Δ_O = 5,4 điểm < 8, rơi vào tình huống 3.** Không thêm nhánh crop, không chạy C8; thời gian dành cho C6, C7 và phân tích lỗi. Quyết định ghi ở `results/extension_decision.json`.
- **Hướng hộp crop phủ hết chiều ngang dòng chữ (mục 8):** mô phỏng cho thấy hộp dạng dải ngang phủ bằng chứng tốt hơn hộp vuông cùng diện tích. Tuy vậy, theo quy tắc mở rộng và kết quả O, hướng này không thành nhánh của ĐA2; đề xuất chuyển sang phân tích phụ hoặc khóa luận.
- **Chạy thử LoRA (mục 9):** pipeline train C6, C7 chạy trọn trên T4 với 400 câu, 50 bước. Tắt adapter cho đáp án trùng B0 (5/5 câu); nạp lại adapter cho loss và đáp án trùng lúc vừa train; dừng ở bước 25 rồi chạy tiếp được. LoRA fp16 cần 13,1 GB VRAM, 6,5 s/mẫu; QLoRA 9,3 GB, 7,3 s/mẫu.
  - **Chốt LoRA fp16 cho C6, C7** (sửa quy tắc ghi trước lượt thử, lý do ở mục 9). Lý do chính: adapter QLoRA đem sang nền fp16 như B0 chỉ cho cùng đáp án với nền 4-bit ở 8/16 câu.
  - Thêm bước chuẩn hóa đáp án train: gỡ khoảng trắng trước dấu câu (đáp án ViTextVQA được tách token sẵn).
  - Ước tính train thật: khoảng 32 giờ GPU cho mỗi nhánh với 18.000 câu.

## 2. Chạy judge

**Thiết lập:** giữ nguyên judge đã chọn ngày 19/11 (Qwen3.8-27B, GGUF `UD-Q4_K_M`, prompt `j1`, nhiệt độ 0), chạy bằng `llama.cpp` trên Kaggle 2 × T4. Judge chỉ đọc câu hỏi, đáp án chuẩn và câu trả lời, không xem ảnh.

**Để số của lượt này so được với B0 (chấm ngày 19/11):**
- Notebook có chế độ "chấm tiếp": không chọn lại judge, không ghi đè quyết định ngày 19/11.
- `llama.cpp` được ghim đúng commit `b5dbca1` của lượt chọn judge; ghi thêm revision của file model (`4af51b3`).
- Kiểm tái lập: chấm lại 50 câu mẫu κ không dùng cache. Kết quả **50/50 trùng phán quyết cũ**, κ với nhãn người vẫn 0,92.
- Câu đã có trong cache (B0, và câu nhánh mới trả lời giống hệt B0) không chấm lại.

**Chi phí:** cả lượt khoảng 80 phút trên 2 × T4, gồm biên dịch `llama.cpp` khoảng 30–40 phút; chấm khoảng 1,95 giây/câu. VRAM đỉnh của lượt này không được ghi lại.

**Sự cố:** lượt đầu chết kernel khi đang biên dịch (khả năng do đổi cài đặt phiên hoặc thiếu RAM khi chạy 4 tiến trình `nvcc`). Đã giới hạn số tiến trình theo RAM trống và chạy lại ở chế độ nền (Save Version).

Thông tin lượt chạy ở `results/judge/judge_run_20261128.json`.

## 3. Chọn s\*

*Bảng 1. Trung bình judge đúng của C4 và C5 trên dev gộp 4 bộ (1.151 câu)*

| s | 0,20 | 0,30 | 0,45 |
|---|---|---|---|
| Trung bình C4, C5 (%) | 75,2 | 76,5 | **77,7** |

- s\* = 0,45 theo quy tắc ghi ở scope mục 6.2 (lệnh `python -m src.crop.run_dev select`, kết quả `results/crop_size_selection.json`).
- s\* nằm ở mức lớn nhất của lưới, nên có thể hộp lớn hơn còn cao hơn. Quy tắc không cho đổi lưới sau khi thấy số, nên giữ 0,45 và ghi đây là hạn chế.
- R, O và lượt chạy test của C4, C5 dùng s\* = 0,45.

## 4. Kết quả theo judge trên dev

*Bảng 2. Tỉ lệ đúng theo judge (%)*

| Nhánh | TextVQA | DocVQA | ViTextVQA | VisR-Bench (251) | VisR đáp án ngắn (168) | Gộp 4 bộ |
|---|---|---|---|---|---|---|
| B0 | 75,3 | 87,7 | 66,7 | 51,0 | 58,3 | 71,0 |
| B1a | 76,0 | 90,3 | 66,3 | 62,2 | 66,7 | 74,2 |
| C4, s = 0,20 | 78,0 | 89,3 | 71,0 | 60,2 | 70,2 | 75,2 |
| C4, s = 0,30 | 79,7 | 89,0 | 72,7 | 62,2 | 70,2 | 76,5 |
| C4, s = 0,45 | 79,7 | 90,3 | 74,0 | 64,5 | 71,4 | 77,7 |
| C5, s = 0,20 | 78,0 | 89,0 | 71,7 | 59,8 | 69,6 | 75,2 |
| C5, s = 0,30 | 79,7 | 89,3 | 72,3 | 62,5 | 70,2 | 76,5 |
| C5, s = 0,45 | 79,3 | 90,7 | 74,3 | 64,5 | 71,4 | 77,8 |

*Bảng 3. So từng câu ở s\* = 0,45: số câu nhánh đúng mà mốc sai / nhánh sai mà mốc đúng (p McNemar chính xác, chưa hiệu chỉnh đa so sánh)*

| So sánh | TextVQA | DocVQA | ViTextVQA | VisR đáp án ngắn | Gộp 4 bộ |
|---|---|---|---|---|---|
| C5 vs B0 | 20/8 (0,036) | 14/5 (0,064) | 32/9 (< 0,001) | 31/9 (0,001) | 114/36 (< 0,001) |
| C5 vs B1a | 19/9 (0,087) | 9/8 (1,0) | 33/9 (< 0,001) | 22/14 (0,243) | 89/48 (0,001) |
| C4 vs B1a | 19/8 (0,052) | 9/9 (1,0) | 34/11 (0,001) | 22/14 (0,243) | 90/50 (0,001) |
| B1a vs B0 | 2/0 (0,5) | 17/9 (0,169) | 5/6 (1,0) | 26/12 (0,034) | 70/33 (< 0,001) |

Đây là số trên dev, dùng để mô tả và chọn s\*; kiểm định chính thức chỉ làm trên test, một lần.

- **So với B0:** nhánh crop cao hơn ở cả bốn bộ, rõ nhất ở hai bộ tiếng Việt.
- **So với B1a:**
  - ViTextVQA tách rõ (33/9), nhưng ở bộ này chưa phân biệt được định vị với phóng to ảnh, vì ảnh ViTextVQA nhỏ nên B1a trùng B0 (cần B1b).
  - VisR đáp án ngắn cao hơn 4,7 điểm nhưng chưa tách được khỏi ngẫu nhiên (22/14).
  - DocVQA bằng nhau (9/8).
- **B1a so với B0:** trên VisR-Bench, chỉ thêm điểm ảnh cho cả trang đã cao hơn B0 8,4 điểm ở đáp án ngắn. Một phần lớn mức tăng của nhánh crop trên VisR-Bench đến từ việc thêm điểm ảnh.

## 5. C5 và C4

*Bảng 4. C5 so với C4 cùng kích thước: số câu C5 đúng mà C4 sai / C5 sai mà C4 đúng*

| s | TextVQA | DocVQA | ViTextVQA | VisR đáp án ngắn | Gộp 4 bộ |
|---|---|---|---|---|---|
| 0,20 | 0/0 | 1/2 | 2/0 | 2/3 | 6/6 |
| 0,30 | 1/1 | 1/0 | 2/3 | 1/1 | 6/5 |
| 0,45 | 2/3 | 1/0 | 2/1 | **0/0** | 5/4 |

- Ở s\*, trên VisR-Bench đáp án ngắn (nhóm của so sánh chính) không có câu nào hai nhánh khác nhau về đúng/sai.
- Như vậy dự báo ở báo cáo tuần 5 (mục 7) được xác nhận trên dev: so sánh chính C5 vs C4 nhiều khả năng không có ý nghĩa thống kê trên test. Đề xuất vẫn như cũ: giữ so sánh đã khai báo, chạy test một lần, báo cáo kết quả âm kèm phân tích nguyên nhân (head trùng 33/35, head đứng đầu chiếm khoảng 75% trọng số, chẩn đoán từng head ở báo cáo tuần 5 mục 6.8).

## 6. VisR-Bench đáp án ngắn theo nhóm, chấm lại bằng judge

*Bảng 5. Judge đúng theo nhóm (%), VisR đáp án ngắn*

| Nhóm | n | B0 | B1a | C5, s = 0,20 | C5, s = 0,30 | C5, s = 0,45 |
|---|---|---|---|---|---|---|
| Đáp án có dấu | 127 | 64,6 | 69,3 | 72,4 | 74,0 | 72,4 |
| Đáp án không dấu | 41 | 39,0 | 58,5 | 61,0 | 58,5 | 68,3 |
| Đích nhỏ | 53 | 43,4 | 52,8 | 58,5 | 54,7 | 58,5 |
| Đích vừa | 105 | 65,7 | 73,3 | 74,3 | 77,1 | 76,2 |
| Đích lớn | 10 | 60,0 | 70,0 | 80,0 | 80,0 | 90,0 |
| small_detail | 29 | 72,4 | 82,8 | 82,8 | 79,3 | 75,9 |
| table | 40 | 17,5 | 35,0 | 37,5 | 35,0 | 47,5 |
| text | 99 | 70,7 | 74,7 | 78,8 | 81,8 | 79,8 |

- **Đáp án có dấu đổi chiều so với báo cáo tuần 5.** Theo "chứa đáp án", C5 thấp hơn B1a ở cả ba kích thước (0,8–5,5 điểm). Theo judge, C5 cao hơn B1a ở cả ba (3,1–4,7 điểm). Lý do: đáp án có dấu dài trung vị 8 từ, luật "chứa đáp án" đòi cả chuỗi xuất hiện nguyên văn, nên câu trả lời diễn đạt lại hoặc viết tắt đều bị tính sai.
- **Đích nhỏ:** C5 cao hơn B1a 2–6 điểm.
- **small_detail vẫn đi ngược:** hộp càng lớn càng thấp, ở s\* thấp hơn B1a 6,9 điểm (2 câu trên 29).
- **Bảng (table):** C5 ở s\* cao hơn B1a 12,5 điểm, nhưng 34/40 câu thuộc một tài liệu, chưa suy rộng được.
- Các nhóm chia sau khi đã thấy số, nhiều nhóm ít câu; chỉ dùng để nêu giả thuyết.

*Bảng 6. Judge đúng theo vùng hộp C5 phủ bằng chứng (%), VisR đáp án ngắn*

| s | Hộp phủ | n | B0 | B1a | C5 |
|---|---|---|---|---|---|
| 0,20 | trọn | 27 | 48,1 | 63,0 | 74,1 |
| 0,20 | một phần | 100 | 73,0 | 80,0 | 81,0 |
| 0,20 | trượt | 41 | 29,3 | 36,6 | 39,0 |
| 0,45 | trọn | 105 | 63,8 | 69,5 | 80,0 |
| 0,45 | một phần | 48 | 58,3 | 72,9 | 66,7 |
| 0,45 | trượt | 15 | 20,0 | 26,7 | 26,7 |

- Các nhóm này khác nhau cả về độ khó (B0 cũng lên xuống theo nhóm), nên chỉ so C5 với B1a trong cùng nhóm.
- Hộp phủ trọn: C5 cao hơn B1a ở cả hai kích thước (11,1 và 10,5 điểm).
- Hộp phủ một phần: ở s = 0,20 C5 ngang B1a, ở s\* thấp hơn 6,2 điểm.
- Hộp trượt: C5 ngang B1a. Như vậy crop chỉ có ích khi hộp chứa được bằng chứng; nhánh O kiểm trực tiếp điều này (mục 7).

*Bảng 7. Judge và luật "chứa đáp án" trên VisR-Bench (251 câu)*

| Nhánh | Judge | Chứa đáp án | Judge đúng, không chứa | Chứa, judge sai |
|---|---|---|---|---|
| B0 | 51,0 | 40,6 | 31 | 5 |
| B1a | 62,2 | 47,8 | 39 | 3 |
| C5, s\* | 64,5 | 48,6 | 42 | 2 |

Trên hai bộ tiếng Việt, judge chấm đúng nhiều hơn hẳn luật "chứa đáp án" (ViTextVQA B0: 66,7 so với 50,7). Trên TextVQA thì ngược lại một chút (75,3 so với 78,3): judge loại các câu trả lời liệt kê nhiều ứng viên mà luật vẫn tính đúng.

## 7. Đối chứng R, O và quy tắc mở rộng

**Thiết lập (khai báo trước ở scope mục 6, 6.1):**
- **R:** hộp cùng chiều rộng, chiều cao với hộp C5 của từng câu ở s\* = 0,45, đặt ngẫu nhiên trong ảnh (seed theo mã câu hỏi). Chạy trên dev 4 bộ (1.151 câu).
- **O:** hợp các khung `evidence_bbox` (mọi câu dev đều ở `bbox_mode = "all"`), nới ra giữ tâm tới ít nhất cỡ hộp C5, dời vào trong trang. Chỉ VisR-Bench (251 câu), vì đây là bộ duy nhất có khung bằng chứng. O dùng nhãn nên chỉ là trần trên để phân tích, không phải phương pháp.
- Cả hai đưa ảnh vào model như C5 (ảnh gốc + vùng crop phóng tới `max_pixels`), cùng prompt p2, cùng judge. R, O chỉ khác C5 ở vị trí hộp. Dùng lại hộp C5 đã lưu ở lượt sweep, không chạy lại HAVC.

**Kiểm lượt chạy:**
- B0 tái lập 20/20 câu.
- R cùng cỡ hộp C5 ở cả 1.151 câu, không câu nào trùng vị trí; R phủ trọn bằng chứng ở 27/251 câu VisR.
- O phủ trọn bằng chứng ở 251/251 câu.
- Không có câu trả lời suy biến.
- Chi phí: R 6,1 s/câu, O 8,6 s/câu, VRAM đỉnh 10,58 GB (2 × T4).
- Judge chấm thêm 286 câu mới; câu trả lời trùng với câu đã chấm thì dùng lại cache. Kiểm tái lập 50 câu mẫu lại khớp 50/50 (`results/judge/judge_run_20261129.json`).

*Bảng 8. Tỉ lệ đúng theo judge ở s\* = 0,45 (%)*

| Nhánh | TextVQA | DocVQA | ViTextVQA | VisR-Bench (251) | VisR đáp án ngắn (168) | Gộp 4 bộ |
|---|---|---|---|---|---|---|
| B0 | 75,3 | 87,7 | 66,7 | 51,0 | 58,3 | 71,0 |
| B1a | 76,0 | 90,3 | 66,3 | 62,2 | 66,7 | 74,2 |
| C4, s\* | 79,7 | 90,3 | 74,0 | 64,5 | 71,4 | 77,7 |
| C5, s\* | 79,3 | 90,7 | 74,3 | 64,5 | 71,4 | 77,8 |
| **R** | 78,0 | 88,3 | 70,0 | 52,2 | **55,4** | 73,0 |
| **O** | – | – | – | 68,1 | **72,0** | – |

*Bảng 9. So từng câu: số câu nhánh đúng mà mốc sai / nhánh sai mà mốc đúng (p McNemar chính xác, chưa hiệu chỉnh đa so sánh)*

| So sánh | TextVQA | DocVQA | ViTextVQA | VisR đáp án ngắn | Gộp 4 bộ |
|---|---|---|---|---|---|
| C5 vs R | 16/12 (0,572) | 12/5 (0,143) | 27/14 (0,060) | 34/7 (< 0,001) | 98/43 (< 0,001) |
| C4 vs R | 17/12 (0,458) | 11/5 (0,210) | 28/16 (0,096) | 34/7 (< 0,001) | 99/45 (< 0,001) |
| R vs B0 | 17/9 (0,169) | 6/4 (0,754) | 19/9 (0,087) | 12/17 (0,458) | 65/42 (0,033) |
| R vs B1a | 16/10 (0,327) | 10/16 (0,327) | 21/10 (0,071) | 13/32 (0,007) | 67/81 (0,285) |
| O vs C5 | – | – | – | 12/11 (1,0) | – |
| O vs B1a | – | – | – | 24/15 (0,200) | – |
| O vs R | – | – | – | 33/5 (< 0,001) | – |

**R (vị trí hộp):**
- Trên VisR-Bench đáp án ngắn, R không cao hơn B0 (12/17) và thấp hơn B1a (13/32), trong khi C5 đúng hơn R ở 34 câu, kém ở 7 câu. Trên tài liệu tiếng Việt, một ảnh phóng to đặt sai chỗ không giúp gì, thậm chí làm kém đi so với chỉ tăng `max_pixels`. Phần hơn của nhánh crop đến từ vị trí hộp do attention chọn.
- Trên ảnh cảnh, R gần C5 hơn (TextVQA 78,0 so với 79,3; ViTextVQA 70,0 so với 74,3), và gộp 4 bộ R cao hơn B0 (65/42). Giả thuyết, chưa kiểm: ảnh cảnh nhỏ, hộp s = 0,45 chiếm phần lớn ảnh nên phóng chỗ nào cũng có lợi phần nào.
- Đây là so sánh phụ trên dev; chưa hiệu chỉnh Holm.

*Bảng 10. VisR đáp án ngắn theo vùng hộp C5 phủ bằng chứng ở s\*: judge đúng (%), và số câu O đúng mà C5 sai / O sai mà C5 đúng*

| Hộp C5 phủ | n | B0 | B1a | R | C5 | O | O vs C5 |
|---|---|---|---|---|---|---|---|
| trọn | 105 | 63,8 | 69,5 | 60,0 | 80,0 | 77,1 | 4/7 |
| một phần | 48 | 58,3 | 72,9 | 58,3 | 66,7 | 72,9 | 7/4 |
| trượt | 15 | 20,0 | 26,7 | 13,3 | 26,7 | 33,3 | 1/0 |

**O (trần của khâu định vị):**
- O đúng 121/168 câu, C5 đúng 120/168 (12/11 câu khác nhau). Với hộp cùng cỡ, đặt hộp đúng khung bằng chứng gần như không thêm gì so với hộp do attention chọn.
- O chỉ hơn ở những câu C5 đặt hộp hụt (phủ một phần hoặc trượt: 8/4). Ở nhóm C5 đã phủ trọn, O còn thấp hơn (4/7). Một nguyên nhân có thể: O đặt bằng chứng vào giữa hộp, C5 giữ thêm ngữ cảnh mà attention thấy cần; chưa kiểm.
- Ở 150 câu hộp O cùng cỡ hộp C5, hai nhánh bằng nhau (72,7, 8/8). 18 câu còn lại có khung bằng chứng lớn hơn hộp C5 nên hộp O lớn hơn và phóng ít hơn (O 66,7, C5 61,1).
- Những câu C5 vẫn sai phần lớn không do đặt hộp sai mà do khâu đọc. Rõ nhất là nhóm bảng (40 câu): C5 47,5, O 45,0, vẫn thấp hơn mọi nhóm khác. small_detail (29 câu): B1a 82,8, O 79,3, C5 75,9; ít câu, không phân biệt được.

**Quy tắc mở rộng (scope 6.1, khai báo 17/11, ngưỡng Y = 8, X = 4):**
- Δ_O = J(O) − J(B1a) = (121 − 112)/168 = **5,36 điểm < 8**.
- Δ_best ≥ (120 − 112)/168 = 4,76 điểm. C3 chưa chạy, nhưng chỉ có thể làm Δ_best lớn hơn; vì Δ_O < 8 nên quyết định không phụ thuộc Δ_best.
- → **Tình huống 3:** phóng to không phải nút thắt chính trên tài liệu tiếng Việt. Không thêm nhánh crop (không chạy C8). Thời gian dành cho C6, C7 và phân tích lỗi (lỗi do dấu, theo `question_type`). Ghi ở `results/extension_decision.json`.

## 8. Hướng đã cân nhắc: hộp crop phủ hết chiều ngang dòng chữ

**Ý tưởng.** Đáp án trên trang tài liệu thường nằm trên một hoặc vài dòng chữ chạy ngang. Hộp vuông dễ cắt mất đầu hoặc cuối dòng, nên câu trả lời của model thiếu một phần, judge chấm sai. Nếu kéo hộp ra hết chiều ngang (giữ vị trí theo chiều dọc do attention chọn), hộp sẽ chứa trọn các dòng đó.

Lưu ý: thước đo không sai ở các câu này. Câu trả lời thiếu là sai thật; hướng này nhằm cho model nhìn thấy trọn dòng chứa đáp án, không nhằm thay cách chấm.

*Bảng 11. Mô phỏng trên hộp C5 đã có, VisR đáp án ngắn (168 câu): phủ bằng chứng trung bình / tỉ lệ phủ trọn (%), và diện tích hộp trung vị (% trang)*

| s | Hộp vuông (C5) | Kéo hết chiều ngang, giữ chiều cao | Dải ngang cùng diện tích hộp vuông, cùng tâm |
|---|---|---|---|
| 0,20 | 42 / 16 (4%) | 80 / 68 (17%) | 27 / 8 (4%) |
| 0,30 | 59 / 29 (9%) | 83 / 73 (25%) | 39 / 24 (9%) |
| 0,45 | 80 / 62 (20%) | 90 / 84 (38%) | 66 / 51 (20%) |

- Kéo hết chiều ngang làm hộp lớn hơn nhiều, nên phải so ở diện tích tương đương. Hộp s = 0,20 kéo hết chiều ngang (17% trang) phủ trọn 68%, cao hơn hộp vuông s = 0,45 (20% trang, 62%). Tức là ở cùng cỡ diện tích, hộp dạng dải ngang phủ bằng chứng tốt hơn hộp vuông.
- Dải ngang mỏng đặt đúng tâm hộp vuông thì kém hơn: tâm hộp do attention chọn thường không nằm đúng trên dòng chứa đáp án. Chiều cao của dải là tham số quan trọng.
- Mô phỏng dùng khung bằng chứng để đo phủ, chỉ cho biết hình dạng hộp nào chứa được bằng chứng; chưa biết model có trả lời đúng hơn không.

**Điều kiện nếu làm thành nhánh:**
- Không được dùng đáp án hay khung bằng chứng để quyết định hình dạng hộp lúc suy luận (đó là nhánh O). Hộp dải ngang phải xác định chỉ từ ảnh và attention, áp cho mọi câu.
- Hướng này nảy ra sau khi đã thấy số dev, nên không thay C4, C5. Nó là một nhánh mới, phải khai báo trước trong scope: chiều cao dải (ví dụ bằng cạnh hộp s = 0,20), cách đặt theo chiều dọc (dải có tổng attention lớn nhất), ngân sách token ảnh như nhánh crop, và so sánh khai báo trước (dải ngang vs C5 ở s\*, trên VisR-Bench đáp án ngắn). Kết luận chỉ lấy từ test.
- Liên quan: Q-CueGraph, RAP, HiDe, EaGERS cũng thay đổi cách chọn vùng crop (mới đọc abstract, cần đọc kỹ trước khi khẳng định điểm khác).

**Sau khi có kết quả O (mục 7):**
- O không cao hơn C5 (121 so với 120 câu) và cao hơn B1a 5,4 điểm, dưới ngưỡng 8. Quy tắc 6.1 ở tình huống 3 ghi rõ không thêm nhánh crop, và nhánh thêm chỉ được phép ở tình huống 1. Thêm nhánh dải ngang lúc này là đổi quy tắc sau khi thấy số dev.
- O chỉ là trần cho hộp cùng kích thước và hình dạng với C5; dải ngang có hình khác nên không bị chặn chặt. Nhưng việc đặt hộp chính xác hơn gần như không thêm gì cho thấy khoảng trống của hướng này nhỏ.
- **Đề xuất:** không đưa dải ngang thành nhánh của ĐA2. Giữ mô phỏng ở Bảng 11 như một phân tích phụ; nếu muốn kiểm hình dạng hộp thì làm ở khóa luận, với so sánh khai báo trước.

## 9. Chạy thử LoRA C7 và C6

**Mục đích.** C6, C7 là hai nhánh duy nhất được train, mỗi lượt train thật dự kiến hơn một ngày GPU. Trước đó cần chắc: (1) chạy được trên T4 và mất bao lâu; (2) lưu, nạp lại adapter đúng, dừng giữa chừng rồi chạy tiếp được (một phiên Kaggle tối đa 12 giờ); (3) đường nạp model khi đánh giá giống hệt B0, để so C6/C7 với B0 công bằng; (4) chọn LoRA fp16 hay QLoRA (scope mục 8). Đây là việc tuần 6–7 trong kế hoạch (scope mục 11).

**Thiết lập** (`notebooks/lora_trial.ipynb`, code ở `src/lora/`):
- Dữ liệu chạy thử: 400 câu, gồm 200 câu ViTextVQA train và 200 câu ViInfographicVQA (single_train, image-span và multi-span). Đã kiểm không ảnh nào thuộc dev/test của thiết kế 2 × 2 hay tập test gốc. Chưa dùng trang Computer Science vì thành phần dữ liệu còn chờ thầy/cô đồng ý. Lượt chạy thử không khóa thành phần dữ liệu train (scope 7.2).
- 50 bước × 8 mẫu, seed 0; LoRA r = 16, α = 32, dropout 0,05; AdamW lr 2e-4, khởi động 5 bước rồi giảm tuyến tính. Các giá trị này chỉ để chạy thử, không phải siêu tham số đã chọn.
- LoRA gắn vào `q_proj`, `k_proj`, `v_proj`, `o_proj` của LLM: C7 cả 36 layer (144 module), C6 12 layer chứa head đã chẩn đoán (48 module; layer đọc từ file head của C5, không gõ tay).
- Cùng cài đặt với các nhánh khác: LLM fp16, vision tower fp32, eager attention, `max_pixels` = 1024·28·28, prompt p2. Không dùng `torch.autocast` vì autocast ép vision tower về fp16 và gây lại lỗi tràn số; thay vào đó tham số LoRA fp32 và GradScaler. Loss chỉ tính trên token đáp án.
- 16 câu VisR-Bench dev (đáp án ngắn, seed cố định) chỉ dùng kiểm pipeline, không dùng chọn siêu tham số.
- Trước khi chạy trên GPU đã kiểm trên CPU với model nhỏ khởi tạo ngẫu nhiên: che nhãn đúng, số module đúng, chạy tiếp từ checkpoint cho loss trùng từng chữ số với lượt chạy liền.

**Ba lượt trên Kaggle (2 × T4):**
- Lượt 1 hỏng lúc khởi động: thư viện `torchao` cũ có sẵn trên Kaggle xung đột với `peft`. Gỡ `torchao` (dự án không dùng).
- Lượt 2: LoRA fp16 chạy trọn, dừng ở bước 25 rồi khởi động lại tiến trình để chạy tiếp tới bước 50. QLoRA hỏng: tên module bỏ qua khi nén 4-bit ghi `"visual"`, nhưng transformers so khớp từ đầu tên nên không khớp `model.visual.…`, và vision tower bị nén nhầm (phép kiểm "vision phải fp32" trong code dừng lượt chạy). Sửa bằng tên đầy đủ.
- Lượt 3: QLoRA chạy trọn; C6 chạy 3 bước để kiểm gắn LoRA.

*Bảng 12. Lượt chạy thử C7: chi phí, độ ổn định và các phép kiểm*

| | LoRA fp16 | QLoRA (LLM 4-bit) |
|---|---|---|
| Tham số train | 7,37 triệu | 7,37 triệu |
| VRAM đỉnh allocated / reserved (GB) | 13,1 / 14,42 | 9,28 / 14,18 |
| Thời gian train 50 bước; giây/mẫu | 43,3 phút; 6,5 | 48,6 phút; 7,3 |
| Bước bị GradScaler bỏ | 3 (bước 2, 5, 25) | 3 (bước 2, 25, 31) |
| Loss trung bình bước 1–10 / 41–50 | 1,17 / 0,51 | 1,12 / 0,56 |
| Tắt adapter: đáp án trùng B0 | 5/5 | 5/5 |
| Nạp lại adapter (cùng nền lúc train): loss lệch; đáp án trùng | 0; 3/3 | 0; 3/3 |
| Chạy tiếp từ checkpoint: bước, lr, thứ tự mẫu nối liền | có (dừng ở 25) | không kiểm |
| Cùng adapter, nền fp16 so với nền 4-bit: đáp án giống | – | 8/16 |

- C6 (3 bước, QLoRA): gắn đúng 48 module ở layer 5, 7, 20, 22, 25–32; 2,46 triệu tham số train. Danh sách 44 head và sha256 file nguồn ghi trong cấu hình train.
- Loss ở đây là loss train trên 400 câu chạy thử; giảm chủ yếu vì model học dạng đáp án ngắn, không nói được gì về chất lượng.

**Quyết định LoRA fp16 hay QLoRA.**
- Quy tắc ghi trong notebook trước khi chạy: chọn LoRA fp16 nếu chạy hết 50 bước không hết VRAM, không quá 3 bước bị GradScaler bỏ (ngoài các bước đầu khi scale còn hạ), và VRAM reserved đỉnh chừa ít nhất 1 GB; ngược lại chọn QLoRA. LoRA fp16 qua hai điều kiện đầu nhưng chỉ chừa 0,58 GB reserved, nên theo chữ thì ra QLoRA.
- **Đã sửa quy tắc, chốt LoRA fp16** (ghi vào scope mục 8 và `results/C7_lora_full/lora_precision_decision.json`, trước lượt train đầu tiên và trước khi có kết quả đánh giá nào của C6/C7). Lý do:
  - tiêu chí reserved không phân biệt được hai cấu hình: QLoRA chỉ cần 9,28 GB nhưng reserved cũng lên 14,18 GB, vì bộ cấp phát của PyTorch giữ lại bộ nhớ khi ảnh có kích thước khác nhau. Tiêu chí này đặt sai ngay từ đầu;
  - scope mục 8 chỉ dùng QLoRA khi thiếu VRAM, mà LoRA fp16 chạy hết 50 bước không hết VRAM;
  - QLoRA làm train và suy luận lệch nền: C6/C7 phải đánh giá trên nền fp16 như B0, mà adapter QLoRA đổi sang nền fp16 chỉ giữ cùng đáp án ở 8/16 câu. Phép so này là kiểm nhất quán đã lên kế hoạch, không phải độ chính xác, nhưng có dùng đáp án dev nên ghi rõ.
- Giảm rủi ro hết VRAM: bật `expandable_segments` của PyTorch, lưu checkpoint mỗi 10 bước. Mẫu dài nhất trong các nguồn dự kiến khoảng 1.467 token (cận trên: 1.024 token ảnh cộng phần chữ; 15 câu ViInfographicVQA vượt mức 1.278 token đã chạy thử; MTVQA chưa tải nên chưa tính).

**Phát hiện về nhãn train và cách xử lý.** Adapter chạy thử trả lời theo đúng kiểu viết của nhãn ViTextVQA, ví dụ "201 phan dang luu , p . 1 , phu nhuan , hcm". Kiểm trên nhãn train (không dựa vào câu dev):

*Bảng 13. Kiểu viết của đáp án*

| | Toàn chữ thường | Có khoảng trắng quanh dấu câu |
|---|---|---|
| ViTextVQA train (35.159 câu) | 100% | 16,8% |
| ViInfographicVQA (image-span, multi-span) | 100% | 0,1% |
| VisR-Bench (đáp án chuẩn) | 40,6% | 1,1% |

- Khoảng trắng quanh dấu câu làm lệch EM/F1 dù nội dung đúng ("p . 1" chuẩn hóa thành "p 1", còn "P.1" thành "p.1"). Đã thêm vào quy tắc chuẩn hóa đáp án train (scope 7.2): gỡ khoảng trắng trước dấu câu và giữa chữ số với dấu câu ("27 / 03" → "27/03"), giữ " - " giữa các từ. Đổi 6.247/35.159 đáp án ViTextVQA; chỉ áp cho đáp án, câu hỏi giữ nguyên.
- Chữ thường không khôi phục được; EM/F1 và judge đều không phân biệt hoa/thường nên không ảnh hưởng điểm.
- Ghi nhận phụ: 1/16 đáp án của adapter fp16 lặp chữ số ("1000…0"). Hàm đếm đáp án suy biến hiện chỉ bắt chuỗi lặp một ký tự nên không đếm câu này; nếu đổi định nghĩa thì phải áp lại cho mọi nhánh.

**Chi phí dự kiến của lượt train thật.** Với 6,5 s/mẫu và khoảng 18.000 câu, mỗi nhánh mất khoảng 32 giờ GPU cho một lượt qua dữ liệu. Chạy C6 trên một T4 và C7 trên T4 còn lại cùng lúc thì hai nhánh xong sau khoảng 32 giờ thực (khoảng 3 phiên Kaggle 12 giờ, chạy tiếp bằng checkpoint).

## 10. Tiến độ khác

**Dữ liệu train C6, C7 (Codex, trang sách tin học):** dừng từ trưa 26/11 ở 361/4.050 trang (14/162 lô, lô 14 đang dở 11/25 trang); 553 câu, cộng 145 câu của mẫu là khoảng 12% mục tiêu 6.000 câu. 23% trang bị bỏ (chủ yếu trang toàn code hoặc tiếng nước ngoài). Đáp án có dấu 63%, so với 50% ở mẫu đã duyệt; chưa rõ nguyên nhân. Cần mở lại Codex với đúng prompt và model của mẫu.

**Chẩn đoán từng head:** đã có ở báo cáo tuần 5 (mục 6.8): cách chọn head không cho thấy là đòn bẩy rõ cho vị trí hộp.

**Kế hoạch GPU:** thành viên nhóm chạy trên tài khoản Kaggle của chính họ khi thiếu hạn mức; các lượt dài lưu checkpoint.

## 11. Hạn chế

- Mọi số trong báo cáo là trên dev (168–300 câu mỗi bộ), mô tả, chưa hiệu chỉnh đa so sánh.
- s\* ở biên của lưới.
- C3 (ViCrop) chưa chạy nên quy tắc mở rộng được áp khi thiếu C3; không đổi quyết định (mục 7) nhưng cần ghi rõ.
- O chỉ có trên VisR-Bench; ở 18 câu đáp án ngắn, hộp O lớn hơn hộp C5 nên so sánh O với C5 lẫn thêm khác biệt về độ phóng.
- Judge không xem ảnh và tin vào đáp án chuẩn; nhãn ViTextVQA có lỗi chính tả, dấu (báo cáo tuần 5, mục 11), làm điểm tuyệt đối thấp hơn thực tế ở mọi nhánh.
- Nhóm table của VisR-Bench gần như đến từ một tài liệu.
- VRAM đỉnh của lượt chấm judge không được ghi lại.
- Quy tắc chọn LoRA fp16 hay QLoRA đã sửa sau lượt chạy thử (mục 9); lý do và số liệu ghi đủ, nhưng đây là thay đổi so với quy tắc ghi trước.
- LoRA fp16 sát trần VRAM của T4 (allocated 13,1 GB); 15 câu train dài hơn mức đã chạy thử. Hết VRAM giữa lượt thì mất tối đa 10 bước.

## 12. Việc tiếp theo

R, O ở s\* đã chạy và chấm judge xong; quyết định mở rộng đã ghi (mục 7). Chạy thử LoRA xong; chốt LoRA fp16 (mục 9).

*Bảng 14. Việc tiếp theo, theo thứ tự*

| Việc | Sản phẩm |
|---|---|
| Chốt thành phần dữ liệu train C6, C7 (chờ thầy/cô); tải MTVQA; mở lại Codex phần sách tin học; duyệt 679 câu SEA-Vision | Danh sách train chung C6, C7, lấy bằng script, seed cố định |
| Viết notebook train thật: C6 và C7 song song trên 2 T4, checkpoint, chạy qua nhiều phiên | Hai adapter; cấu hình, VRAM, thời gian train |
| Viết và chạy B1b (phóng to toàn ảnh) | Tách phóng to khỏi định vị trên ViTextVQA |
| Thêm C3 vào script chạy chung | Đủ nhánh crop cho so sánh |
| Phân tích lỗi trên VisR-Bench: lỗi do dấu, theo `question_type` (nhất là nhóm bảng) | Theo tình huống 3 của quy tắc mở rộng |

**Xin ý kiến GVHD:**
1. Theo quy tắc mở rộng, em đề xuất không thêm nhánh hộp dải ngang vào ĐA2 (mục 8), chỉ giữ mô phỏng như phân tích phụ và để phần kiểm hình dạng hộp cho khóa luận. Thầy/cô có đồng ý không ạ?
2. Em đã chuyển C6, C7 từ QLoRA sang LoRA fp16 sau lượt chạy thử (mục 9, lý do chính là tránh lệch nền giữa train và suy luận). Thầy/cô có đồng ý với thay đổi này không ạ?
3. Thành phần dữ liệu train C6, C7 (scope 7.2, tạm chốt 24/11) vẫn chờ thầy/cô đồng ý trước lượt train đầu tiên.

---

Ghi chú: các bảng 2–7 tái lập bằng `python -X utf8 -m src.crop.analyze_sweep` (phần cuối, theo judge); bảng 1 từ `results/crop_size_selection.json`. Bảng 8–10 và các số Δ của quy tắc mở rộng in ở phần cuối cùng của lệnh trên (khi đã có `results/R_random_crop/`, `results/O_oracle_crop/`); quyết định ở `results/extension_decision.json`. Bảng 11 là mô phỏng trên hộp C5 đã lưu và khung bằng chứng của dev, cũng in bởi lệnh trên. Bảng 12 từ `results/C7_lora_full/trial/` (`trial_summary_20261130_*.json`, `train_log.jsonl` từng lượt) và `results/C6_lora_heads/trial/`; quyết định LoRA fp16 ở `results/C7_lora_full/lora_precision_decision.json`. Bảng 13 đếm trên nhãn train và đáp án chuẩn VisR-Bench.

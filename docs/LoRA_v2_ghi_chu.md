# Ghi chú chuẩn bị vòng LoRA v2 (từ phân tích lỗi C6/C7 v1 trên dev)

Ngày lập: 12/12/2026. Trạng thái: **ghi chú chuẩn bị, chưa chốt**. Khi chốt công thức v2 phải ghi vào scope (ngày, lý do,
thay đổi) trước lượt train đầu tiên của v2.

Nguyên tắc (thống nhất 12/12/2026): phân tích lỗi trên dev rồi cải thiện dần là hợp lệ. Giữ kết quả C6/C7 v1 trong báo
cáo để thể hiện quá trình. Test chỉ chạy một lần cho cấu hình cuối. Lặp nhiều vòng trên dev 1.151 câu dễ quá khớp dev,
nên dùng một tập validation riêng để lặp (xem mục 4), dev 2 × 2 dùng để chốt.

Số liệu tái lập bằng `python -m src.eval.lora_error_analysis` (bước 829, judge Qwen3.8-27B). C5 ở s* = 0,45.

## 1. Kết quả v1 trên dev (judge)

| | TextVQA | DocVQA | ViTextVQA | VisR-Bench-VI | Gộp |
|---|---|---|---|---|---|
| B0 | 0,753 | 0,877 | 0,667 | 0,510 | 0,710 |
| C5 (crop) | 0,793 | 0,907 | 0,743 | 0,645 | 0,778 |
| C6 bước 829 | 0,823 | 0,890 | 0,630 | 0,502 | 0,720 |
| C7 bước 829 | 0,833 | 0,887 | 0,647 | 0,522 | 0,731 |

- So với B0 (kiểm định dấu ghép cặp, chưa Holm): chỉ TextVQA tăng có ý nghĩa (C6 +27/−6, p = 0,0003; C7 +31/−7,
  p = 0,0001). Gộp 4 bộ: C6 p = 0,40, C7 p = 0,08.
- Ba mốc bước: trung bình C6, C7 = 0,7254 / 0,7238 / 0,7172 (829 / 1659 / 2489). Chênh 0,8 điểm, trong nhiễu
  (sai số chuẩn khoảng 1,3 điểm).

## 2. Các lỗi tìm thấy

### 2.1. Trả lời quá ngắn, thiếu ý (bằng chứng mạnh nhất)

VisR-Bench-VI theo dạng đáp án (judge / độ dài trung vị của đáp án):

| | short (168) | list (69) | long (14) |
|---|---|---|---|
| gold | 6 từ | 45 từ | 37 từ |
| B0 | 0,583 / 15 | 0,319 / 61, item_cover 0,685 | 0,571 / 53 |
| C5 | 0,714 / 13 | 0,449 / 68, item_cover 0,711 | 0,786 / 50 |
| C6 | 0,613 / 5 | **0,217** / 18, item_cover 0,544 | 0,571 / 30 |
| C7 | **0,637** / 5 | 0,261 / 20, item_cover 0,535 | 0,429 / 28,5 |

- LoRA tốt hơn B0 ở câu ngắn nhưng tụt ở câu liệt kê; tính gộp thì triệt tiêu nhau.
- Số câu "thiếu chữ" (đáp án là tập con thật sự của gold): ViTextVQA B0 3 → C6 16, C7 13; VisR B0 5 → C6 31, C7 28.
  Ví dụ: "phô mai trứng muối" → "phô mai"; "nét sài gòn" → "sài gòn"; C7 đọc đúng "Thuyết trình và tư vấn" nhưng bỏ
  mục "Cung cấp hồ sơ khí tượng".
- Nguyên nhân: phân bố nhãn train.
  - Computer Science (8.683/19.913 câu): quy tắc gán nhãn "tối đa 12 từ, một cụm liền nhau", không hỏi câu phải ghép
    nhiều vùng (`data/processed/codex_page_qa_cs_full/PROMPT_codex_page_qa.md` dòng 63, 69).
  - ViTextVQA train: trung vị 3 từ, 81% đáp án ≤ 5 từ.

### 2.2. Sai dấu do LLM sau LoRA (không phải vision, projector hay crop)

- C6/C7 không crop, cùng ảnh và `max_pixels` với B0; LoRA chỉ gắn q/k/v/o của LLM; vision và merger đóng băng.
- ViTextVQA: câu "chỉ sai dấu" B0 10, C6 19, C7 17. Trong 17 câu của C7, **11 câu B0 đọc đúng dấu**, tức thông tin dấu đã
  có trong đặc trưng ảnh, lỗi phát sinh khi LLM giải mã.
- Nhiều lỗi là thay bằng từ phổ biến hơn: "Hàng Dâu" → "hàng đầu", "Phục Sinh" → "phúc sinh", "Điện Biên Phủ" → "phú".
  Giả thuyết: LLM sau LoRA thiên về từ quen thuộc thay vì chép đúng từ trên ảnh. **Chưa kiểm chứng** (xem 4.1).
- Giả thuyết "đổi chữ IN HOA sang chữ thường gây sai dấu" **không được ủng hộ**: chỉ 1/11 câu B0 chép nguyên chữ in hoa.
- LoRA trả lời toàn chữ thường ở 297–299/300 câu ViTextVQA (B0: 31/300), do đáp án ViTextVQA, ViInfographicVQA trong train
  100% chữ thường.

### 2.3. Độ phân giải đầu vào (giới hạn chung, không riêng LoRA)

- B0 chỉ sai dấu 10 câu ViTextVQA → crop C5 sửa được 4; VisR 5 → 2. Một phần lỗi dấu do chữ quá nhỏ so với patch 14 px.
- Trang VisR rộng khoảng 1.550–3.300 px bị thu nhỏ mạnh với `max_pixels` = 802.816; trang train Computer Science rộng
  khoảng 700 px gần như giữ nguyên. B1a (tăng ngân sách pixel) đưa VisR từ 51,0 lên 62,2, nhiều hơn mọi tác động của LoRA.
- Không áp dụng cho ViTextVQA (ảnh khoảng 800 × 600, dưới `max_pixels`).

### 2.4. Vị trí gắn và tín hiệu loss

- LoRA trên attention của LLM chỉ đổi cách giải mã, không làm model "nhìn" rõ hơn. Loss chỉ tính trên token đáp án,
  nên tín hiệu về đọc đúng ký tự là gián tiếp.
- C6 (12 layer) và C7 (36 layer) chênh khoảng 1 điểm: vị trí layer theo head chẩn đoán ít ảnh hưởng (chưa kiểm định;
  không có đối chứng C6-R).

### 2.5. Lợi ích thật của LoRA v1

- Bớt từ chối và lan man của B0 (khoảng 8 câu ViTextVQA B0 trả lời "không có thông tin…", tả sai cảnh).
- Tốt ở TextVQA và câu ngắn VisR. Lợi ích chủ yếu là **định dạng**, không phải khả năng đọc: tỉ lệ "chứa gold bỏ dấu"
  ViTextVQA B0 0,650, C6 0,637, C7 0,640, C5 0,750.
- ViTextVQA dev cùng miền với 2.000 câu ViTextVQA train mà vẫn không tăng: lệch miền không giải thích hết.

### 2.6. Nhiễu nhãn gold

- Ít nhất 3/27 câu "B0 đúng → LoRA sai" ở ViTextVQA là lỗi gold ("quãng ngãi", "hồ chi minh", "punma"). Ghi khi báo cáo.

## 3. Thay đổi dự kiến cho v2

| Lỗi | Thay đổi | Ghi chú |
|---|---|---|
| Thiếu ý, quá ngắn | Thêm câu có đáp án liệt kê nhiều ý và đáp án dài; bỏ giới hạn 12 từ ở nhãn mới; giữ đủ cả cụm tên | Cần thống kê số câu list/dài có sẵn trong ViInfographicVQA, MTVQA, ViTextVQA |
| Ít ảnh cảnh, sai dấu ViTextVQA | Tăng phần ảnh cảnh: ViTextVQA train (35k câu, mới dùng 2.000), MTVQA-VI | Chỉ nguồn công khai có người viết/duyệt |
| Toàn chữ thường | Giữ hoa/thường gốc khi nguồn có (MTVQA, nhãn tự viết) | ViTextVQA gốc vốn viết thường |
| Độ phân giải trang | Train trang tài liệu với ngân sách pixel như B1a; cân nhắc LoRA thêm vào merger | Đổi thiết kế, phải khai báo |
| Lịch train | Khoảng 800–1.000 bước; cân nhắc lr thấp hơn | 829 bước ≈ 13 giờ mỗi nhánh trên T4 (song song C6, C7) |

## 4. Việc kiểm tra trước khi chốt v2

1. **Xác suất dạng có dấu đúng so với biến thể sai dấu** (teacher forcing, B0 và C7, các câu chỉ sai dấu): khẳng định lỗi
   dấu nằm ở LLM. Chỉ forward, khoảng vài chục phút T4.
2. **C7 + crop C5** (đang chạy, `notebooks/lora_crop_dev.ipynb`, phân tích bổ sung 2 của scope): crop và fine-tune có bổ
   sung cho nhau không.
3. **C7 với ngân sách pixel của B1a** trên VisR dev: adapter có bị độ phân giải che mất tác dụng không (tổ hợp mới, ghi là
   thăm dò).
4. **Tập validation riêng để lặp**: split dev chính thức của ViTextVQA (5.155 câu, không trùng ảnh với 2 × 2) và một phần
   trang tài liệu không dùng train; đo thêm CER/ANLS có dấu để tách khả năng đọc khỏi định dạng.

## 5. Kết quả C7 + crop C5 trên dev (13/12/2026; phân tích bổ sung 2 của scope)

C7 bước 829 đọc ảnh nguyên + cửa sổ crop C5 ở s* = 0,45 (`src/lora/run_lora_crop.py`). Model gốc + cùng ảnh ghép trùng C5
20/20 câu mỗi tiến trình. Judge Qwen3.8-27B, kiểm tái lập 50/50. Tương tác = (C7+crop − C7) − (C5 − B0); CI 95% paired
bootstrap theo câu (CI theo tài liệu cho VisR ghi trong ngoặc).

| Bộ / nhóm | n | B0 | C5 | C7 | C7+crop | Tương tác (CI 95%) | C7+crop − C5 (CI 95%) |
|---|---|---|---|---|---|---|---|
| **VisR short (số chính đã khai báo)** | 168 | 0,583 | 0,714 | 0,637 | 0,708 | −0,060 [−0,137; +0,012] ([−0,133; +0,039]) | −0,006 [−0,077; +0,065] |
| VisR list | 69 | 0,319 | 0,449 | 0,261 | 0,203 | −0,188 [−0,319; −0,058] | −0,246 [−0,362; −0,116] |
| VisR long | 14 | 0,571 | 0,786 | 0,429 | 0,286 | (n < 30, chỉ mô tả) | |
| VisR cả bộ | 251 | 0,510 | 0,645 | 0,522 | 0,546 | −0,112 [−0,175; −0,048] ([−0,171; −0,015]) | −0,100 [−0,163; −0,036] |
| ViTextVQA | 300 | 0,667 | 0,743 | 0,647 | 0,707 | −0,017 [−0,070; +0,037] | −0,037 [−0,083; +0,013] |
| TextVQA | 300 | 0,753 | 0,793 | 0,833 | 0,850 | −0,023 [−0,060; +0,013] | +0,057 [+0,017; +0,097], McNemar p = 0,009 |
| DocVQA | 300 | 0,877 | 0,907 | 0,887 | 0,923 | +0,007 [−0,017; +0,030] | +0,017 [−0,010; +0,043] |
| Gộp 4 bộ | 1.151 | 0,710 | 0,778 | 0,731 | 0,765 | | −0,012 [−0,036; +0,011], McNemar p = 0,33 |

Đọc kết quả:
- Số chính (VisR short): không thấy bổ sung. Crop giúp C7 (+7,1 điểm) ít hơn giúp B0 (+13,1); tương tác âm nhưng CI chứa 0.
  C7+crop ngang C5 (0,708 so với 0,714).
- Tiếng Anh: C7+crop là cấu hình tốt nhất (TextVQA 0,850, hơn C5 có ý nghĩa; DocVQA 0,923).
- Tiếng Việt: C7+crop kém C5; ở VisR list crop còn làm C7 tụt thêm (0,261 → 0,203). Lỗi trả lời quá ngắn của LoRA (mục 2.1)
  là nút thắt, crop không sửa được. Khớp với mục 3: v2 phải sửa phân bố độ dài đáp án trước.
- Dev, chưa Holm; đây là phân tích mô tả theo scope, không đưa vào nhóm kiểm định chính.

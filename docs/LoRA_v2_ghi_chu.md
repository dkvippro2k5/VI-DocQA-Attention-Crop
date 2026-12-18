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

## 6. Thống kê kho dữ liệu cho v2 (13/12/2026)

Tái lập: `python -m src.data_prep.v2_pool_stats` (ghi `data/processed/v2_pool_stats.json`). "≥ 13" = đáp án từ 13 từ
(vượt trần 12 từ của nhãn Computer Science); "liệt kê" = có ';', xuống dòng hoặc ≥ 2 dấu phẩy.

| Nhóm | n | Từ (trung vị / p90) | ≥ 13 từ | Liệt kê | Có chữ hoa |
|---|---|---|---|---|---|
| **Dev ViTextVQA** | 300 | 3 / 7 | 0,02 | 0,03 | 0,00 |
| **Dev VisR cả bộ** | 251 | 11 / 65 | **0,47** | **0,35** | 0,63 |
| Dev VisR list | 69 | 45 / 141 | 0,90 | 1,00 | 0,87 |
| Train v1 tất cả | 19.913 | 3 / 9 | 0,06 | 0,10 | 0,30 |
| v1 Computer Science | 8.683 | 3 / 6 | 0,00 | 0,01 | 0,43 |
| v1 ChartTable | 1.765 | 3 / 3 | 0,00 | 0,00 | 0,17 |
| Kho ViTextVQA train | 35.159 | 3 / 9 | 0,04 | 0,02 | 0,00 |
| Kho MTVQA-VI | 4.011 | 3 / 16 | 0,14 | 0,19 | 0,69 |
| Kho ViInfographic single/multi-span | 3.087 | 8 / 28 | 0,33 | 0,58 | 0,00 |
| Kho ViInfographic multi-image spans | 3.124 | 4 / 16 | 0,14 | 1,00 | 0,37 |

Nhận xét:
- **ViTextVQA dev cùng phân bố với ViTextVQA train** (ngắn, chữ thường). Ô này không lệch về độ dài; lỗi chính là đọc
  sai dấu và bị kéo ngắn thêm bởi phần dữ liệu cực ngắn khác (Computer Science, ChartTable). Chữ thường không phải lỗi ở
  ô này (gold 100% chữ thường).
- **VisR lệch rất xa train**: 47% đáp án ≥ 13 từ, 35% liệt kê; train v1 chỉ 6% và 10%. Không nguồn công khai có người
  viết/duyệt nào bù được: tốt nhất là ViInfographic multi-span (33% ≥ 13 từ, 3.087 câu, infographic, chữ thường) và MTVQA
  (14%, 4.011 câu, v1 đã dùng 2.299).
- **Thể loại VisR dev**: văn bản quy định, hướng dẫn kỹ thuật, thuế, khí tượng hàng không (8 tài liệu). Computer Science
  (sách tin học) khác thể loại. Không được nhắm theo đúng 8 tài liệu dev (quá khớp dev); chỉ nhắm theo thể loại.

## 7. Đính chính sau phản biện độc lập (13/12/2026)

Codex phản biện bản tóm tắt `docs/Hoi_AI_khac_LoRA_v2.md`, kèm script chỉ đọc dữ liệu repo. Claude chạy lại script
trên repo: kết quả khớp từng dòng với phụ lục của Codex. Các điểm đã kiểm và được chấp nhận:

- **Bước 829 mới thấy 1/3 epoch.** Bước 829 mới nạp 6.632 mẫu, có 12 bước bị GradScaler bỏ, nên còn 6.536 mẫu được cập nhật. Trong số đó có 652 câu ViTextVQA (506 ảnh), không phải 2.000. Chỉ 44 mẫu có dấu ";" và 41 mẫu ≥ 45 từ.
  - Câu "thêm 2.000 câu ViTextVQA không giúp" sai cho bước 829.
  - Ở bước 2489 (đã thấy đủ 2.000 câu), ViTextVQA vẫn thấp hơn B0 (0,667): C7 0,627, C6 0,617. Tuy vậy vẫn chưa có đối chứng bỏ riêng nguồn này, nên chưa kết luận được tác dụng của nó.
- **Kết luận "LoRA làm tăng lỗi dấu" (mục 2) bị rút lại.** Cách đếm cũ chỉ xét câu judge chấm sai.
  - Đếm độc lập với judge số câu chỉ chứa gold sau khi bỏ dấu: B0 23, C7 24.
  - Chuyển trạng thái đúng dấu ↔ sai dấu giữa B0 và C7 là 7 câu mỗi chiều.
  - Judge chấp nhận 13/23 câu loại này của B0 nhưng chỉ 7/24 của C7. Như vậy chênh lệch "10 → 17" chủ yếu đến từ phán quyết của judge, không phải từ việc đọc dấu.
- **Judge không nhất quán.** Có 4 cặp B0/C7 giống hệt nhau sau chuẩn hóa nhưng bị chấm khác nhau ("hồ chí minh", "bến xe miền đông", "puma", "vinmart+").
  - κ 0,92 chỉ đo trên 50 câu `short` VisR của B0 (scope đã ghi), chưa kiểm trên ViTextVQA và câu list.
  - Câu "judge khắt khe với dấu" trong bản tóm tắt là sai. Scope ghi judge cho qua lỗi dấu không nhất quán.
- **Độ phân giải ViTextVQA.** 97/300 ảnh vượt 802.816 px, nên câu "ảnh ~800 × 600 không bị ảnh hưởng" sai. Tuy vậy, nhóm ảnh lớn không kém hơn: B0 đúng 70/97, so với 130/203 ở nhóm còn lại. Với 71 câu B0 và C7 cùng sai, B1a không sửa câu nào, C5 sửa 18 câu.
- **Hình học crop ở VisR list.** 36/69 câu list có vùng bằng chứng lớn hơn khung crop C5, nên dù định vị hoàn hảo crop cũng không chứa trọn. O (crop theo gold) chỉ đúng 38/69.
  - 32/69 câu list thuộc một tài liệu (khí tượng hàng không, `04520097`). Cần báo cáo theo tài liệu.
  - Các p-value McNemar chưa tính cụm theo tài liệu.
- **Kho ViInfographic multi-span.** v1 đã dùng 2.188/3.087 câu, nên "thêm toàn bộ" chỉ thêm khoảng 900 câu.
- **Huấn luyện vision ở pixel B1a** sẽ vướng `assert ... not module.training` trong `src/vlm/qwen.py` (vision attention chia theo head khi N lớn) và `max_len` 1500 của `src/lora/train.py`.

Kết luận được giữ:
- LoRA học thiên hướng trả lời ngắn, thiếu ý. Bằng chứng: trung vị từ của câu list là 20; số câu có toàn bộ ý: C7 10/69, B0 18/69.
- Lợi ích của LoRA chủ yếu là định dạng.

Việc bổ sung vào mục 4, làm trước v2:
1. Duyệt mù các cặp ViTextVQA đổi đúng/sai giữa B0 và C7 (khoảng 64 cặp) trên ảnh, để đo lỗi của judge ở bộ này.
2. Teacher forcing: xác suất `<|im_end|>` sau từng ý gold của câu list, ở B0 và C7, để kiểm giả thuyết dừng sớm. Loss trung bình theo mẫu làm token kết thúc chiếm tỉ trọng lớn ở đáp án ngắn.
3. Log-prob đáp án đúng dấu và biến thể sai dấu, trên ảnh nguyên, crop và ảnh che vùng chữ.
4. C7 với ngân sách pixel B1a trên VisR.
5. Hệ số adapter 0,25 / 0,5 / 0,75 / 1 lúc inference, chỉ chọn trên tập validation riêng.

Thiết kế v2a theo số mẫu thực sự được học, không theo tổng kho. Ví dụ 900 bước × 8 = 7.200 mẫu: ViTextVQA 2.520, MTVQA 1.440,
ViInfographic multi-span 1.440, Computer Science 900, SEA 540, ChartTable 360. Lấy mẫu phân tầng theo nguồn và dạng đáp án.
Lưu ý: lịch learning rate 900 bước giảm về 0 khác với checkpoint 829 của v1.

## 8. Kết quả hai kiểm tra trước v2 (14/12/2026; `notebooks/lora_probe_dev.ipynb`)

**Teacher forcing** (`src/lora/teacher_force.py`, `results/lora_probe/tf_summary.json`): model đọc prompt p2 + đáp án gold,
ghi xác suất `<|im_end|>` trước mỗi token gold. VisR list, 65 câu có ít nhất một ranh giới ";":

| | B0 | C6 | C7 |
|---|---|---|---|
| p(dừng) ở ranh giới ý đầu tiên, trung vị | 0,0003 | 0,152 | 0,120 |
| p(dừng) lớn nhất trên các ranh giới, trung vị | 0,004 | 0,368 | 0,405 |
| Tỉ lệ câu mà giải mã tham lam dừng ở một ranh giới ";" | 7,7% | 47,7% | 46,2% |
| p(dừng) ở cuối thật của gold, trung vị | 0,16 | 0,97 | 0,95 |
| NLL trung bình / token gold | 0,661 | 0,609 | 0,621 |

- **Xác nhận giả thuyết dừng sớm.** Khi phần trước đã viết đúng gold, adapter vẫn muốn kết thúc sau một ý ở gần một nửa số câu list.
- B0 thì ngược lại: hiếm khi dừng, kể cả ở cuối thật (0,16). Điều này khớp với việc B0 trả lời dài dòng.
- NLL trên nội dung gold của C7 không tệ hơn B0 (0,62 so với 0,66). LoRA không làm model kém "đọc" nội dung list; lỗi nằm ở **quyết định dừng**.
- Khớp với hành vi thật: ở 30 câu teacher forcing dự đoán dừng sớm, đáp án thật của C7 có trung vị 14 từ và chỉ 1 câu chứa đủ ý. Ở 35 câu còn lại: 43 từ, 9 câu đủ ý.
- Ở ViTextVQA và VisR short, C7 dừng sớm ở ranh giới từ trong 9–13% câu, B0 khoảng 3–4%. Đây là nguồn của lỗi thiếu chữ ("phô mai trứng muối" → "phô mai").
- Hệ quả cho v2: cần dữ liệu list/đáp án dài trong tỉ lệ đủ lớn. Có thể thêm trọng số loss theo token, thay cho loss trung bình theo mẫu, để `<|im_end|>` của đáp án ngắn không chiếm ưu thế. Thay đổi này phải khai báo trước.

**C7 + B1a** (`src/lora/run_lora_b1a.py`):
- Kiểm tra: model gốc + processor B1a trùng B1a 12/12 câu. 7,9 s/câu ở VisR, VRAM đỉnh 9,1 GB, 0 đáp án suy biến.
- Chỉ số "chứa gold" sơ bộ, chưa chấm judge:

| | VisR | ViTextVQA |
|---|---|---|
| B0 | 0,406 | 0,507 |
| B1a | 0,478 | 0,513 |
| C7 | 0,382 | 0,513 |
| C7 + B1a | 0,434 | 0,537 |

Judge (Qwen3.8-27B, chạy 13/12 UTC, kiểm tái lập 50/50, `results/judge/judge_run_20261214_b1a.json`):

| VisR | n | B0 | B1a | C5 | C7 | C7 + crop | C7 + B1a |
|---|---|---|---|---|---|---|---|
| Tất cả | 251 | 0,510 | 0,622 | 0,645 | 0,522 | 0,546 | 0,566 |
| short | 168 | 0,583 | 0,667 | 0,714 | 0,637 | 0,708 | 0,690 |
| list | 69 | 0,319 | 0,493 | 0,449 | 0,261 | 0,203 | 0,275 |
| long | 14 | 0,571 | 0,714 | 0,786 | 0,429 | 0,286 | 0,500 |

ViTextVQA: C7 + B1a 0,663, gần như bằng C7 (0,647), B0 (0,667) và B1a (0,663).

So sánh ghép cặp (McNemar chính xác, thăm dò, chưa Holm, chưa tính cụm tài liệu):
- **VisR tất cả:** C7 + B1a so với C7: +28/−17, p = 0,14. So với C5: +23/−43, p = 0,02.
- **VisR short:** C7 + B1a so với B0: +33/−15, p = 0,01. So với C5: p = 0,64.
- **Tương tác** (C7 + B1a − C7) − (B1a − B0), bootstrap 95%:
  - VisR tất cả: −0,068 [−0,143; +0,004].
  - VisR short: −0,030 [−0,113; +0,054].
  - VisR list: −0,159 [−0,319; 0,000].

Đọc kết quả:
- Ở câu short, thêm pixel giúp C7 gần như ngang B0: +0,053 so với +0,084.
- Ở câu list, thêm pixel giúp B0 +0,174 nhưng C7 chỉ +0,014. Đọc rõ hơn không cứu được câu list khi adapter dừng sau ý đầu. Điều này khớp với teacher forcing: nút thắt của C7 ở câu list là quyết định dừng, không phải độ phân giải.
- Chưa cấu hình LoRA nào vượt C5 ở hai bộ tiếng Việt.

## 9. Kiểm định theo tài liệu cho v2 tuần 1 (17/12/2026; `src/lora/v2_cluster_stats.py`)

Phân tích độ nhạy theo đề xuất của Codex, chỉ trên dev, không dùng để chọn. Kết quả đầy đủ ở `results/stats/lora_v2_cluster.json`.

Ở dev, chỉ VisR-VI có cụm: 251 câu trong 8 tài liệu, trong đó `04520097` chiếm 103 câu. ViTextVQA mỗi câu một ảnh, nên kiểm định theo câu đã đúng.

Với 8 tài liệu, bootstrap theo tài liệu không đáng tin, nên báo cáo thêm hai thứ:
- kiểm định đảo dấu chính xác theo tài liệu. Tài liệu hòa không góp gì, nên với 5 tài liệu khác 0 thì p nhỏ nhất có thể là 0,0625. Kiểm định này gần như không có lực;
- kết quả khi bỏ lần lượt từng tài liệu.

| So sánh | VisR Δ | CI95 theo tài liệu | p đảo dấu | Tài liệu lên/xuống/hòa | Bỏ từng tài liệu (min…max) | TB tiếng Việt Δ (CI95 phân tầng) |
|---|---|---|---|---|---|---|
| D333 − C7 v1 | +0,064 | [0,000; 0,094] | 0,19 | 5/2/1 | +0,047…+0,073 | +0,042 [+0,007; +0,067] |
| D333 − B0 | +0,076 | [0,048; 0,094] | 0,0625 (mức nhỏ nhất có thể) | 5/0/3 | +0,070…+0,080 | +0,038 [+0,010; +0,064] |
| C7 v1 − B0 | +0,012 | [−0,013; 0,060] | 0,67 | 4/3/1 | 0,000…+0,027 | −0,004 [−0,033; +0,031] |
| DT1000 − C7 v1 | +0,052 | [0,006; 0,080] | 0,19 | 4/1/3 | +0,041…+0,064 | +0,029 [0,000; +0,053] |
| D667, D1000, DT333, DT667 − C7 v1 | +0,024…+0,044 | đều chứa 0 | ≥ 0,31 | | | CI đều chứa 0 |

Đọc kết quả:
- **D333 so với B0 ở VisR là kết quả vững nhất.** Không tài liệu nào giảm, và bỏ bất kỳ tài liệu nào thì Δ vẫn ở +0,070…+0,080. Mức tăng này không do riêng tài liệu `04520097`.
- **D333 so với C7 v1 yếu hơn.** CI theo tài liệu chạm 0 (p bootstrap 0,051). Bỏ `04520097` thì Δ còn +0,047. Có 2 tài liệu nhỏ giảm 1 câu.
- **ViTextVQA không đổi ở mọi so sánh** (D333 − B0: 0,000, CI [−0,05; +0,05]). Toàn bộ mức tăng của tiêu chí tiếng Việt đến từ VisR.
- **D333 nổi bật so với các mốc v2 còn lại.** 4 trong 5 mốc kia có CI chứa 0 khi so với v1. Điều này khớp với nhận định chọn mốc cao nhất trong 6 mốc trên dev cho con số lạc quan.
- **Lực của dev có giới hạn.** Kiểm định đảo dấu không đạt mức 0,05 ở bất kỳ so sánh nào, vì dev VisR chỉ có 8 tài liệu. Test VisR có 11 tài liệu, nên vẫn hạn chế. Báo cáo cuối cần ghi kiểm định theo câu (McNemar) cùng với phân tích theo tài liệu.

## 10. Teacher forcing trên adapter v2 (18/12/2026; chỉ chẩn đoán, scope 8.1 bước 5)

Chạy trên Kaggle GPU 1, song song với train C6, cho 6 adapter C7 v2 và C6 v2 ở bước 333 và 667. B0 và v1 lấy từ lượt 13/12. Đường suy luận và đáp án gold như mục 8. Kết quả đầy đủ ở `results/lora_probe/tf_summary.json`; log ở `results/lora_probe/logs/tf_run_v2.log`.

**VisR list (65 câu có ranh giới ý ";"):**

| Adapter | p_end ở ranh giới ý đầu (trung vị) | Tỉ lệ greedy dừng sớm | p_end ở cuối thật | NLL/token | Judge list |
|---|---|---|---|---|---|
| B0 | 0,0003 | 7,7% | 0,16 | 0,661 | 0,319 |
| C7 v1 bước 829 | 0,120 | 46,2% | 0,95 | 0,621 | 0,261 |
| C6 v1 bước 829 | 0,152 | 47,7% | 0,97 | 0,609 | |
| C7 v2 D 333 | 0,0075 | 24,6% | 0,97 | 0,568 | 0,377 |
| C7 v2 D 667 | 0,0081 | 29,2% | 0,98 | 0,551 | |
| C7 v2 D 1000 | 0,0158 | 30,8% | 0,98 | 0,552 | |
| C7 v2 DT 333 | 0,0073 | 24,6% | 0,98 | 0,555 | |
| C7 v2 DT 667 | 0,0066 | 30,8% | 0,99 | 0,537 | |
| C7 v2 DT 1000 | 0,0121 | 27,7% | 0,97 | 0,528 | 0,377 |
| C6 v2 D 333 | 0,0142 | 29,2% | 0,95 | 0,591 | |
| C6 v2 D 667 | 0,0032 | 27,7% | 0,97 | 0,568 | |

Đọc kết quả:
- **Dữ liệu v2 giảm dừng sớm nhưng chưa hết.** Ở ranh giới ý đầu, p_end giảm khoảng 10–20 lần so với v1. Tỉ lệ greedy dừng sớm giảm từ khoảng 46% xuống 25–31%. Mức này vẫn cao hơn B0 (7,7%).
- **Loss theo token (DT) không giảm dừng sớm hơn D**: ở bước 333 cả hai đều 24,6%. Giả thuyết "token kết thúc chiếm tỉ trọng lớn trong loss theo mẫu" không được ủng hộ. Phần giảm dừng sớm đến từ dữ liệu (nhiều đáp án dài), không đến từ cách tính loss.
- **Dừng sớm khớp với điểm VisR list.** v1 dừng sớm 46% và đạt 0,261; v2 dừng sớm 25–31% và đạt 0,377. Phần lớn mức tăng ở VisR list nhiều khả năng là sửa lỗi định dạng (trả lời đủ ý), không phải đọc tốt hơn.
  - Tuy vậy, VisR `short` cũng tăng nhẹ (C7 v1 0,637 → D333 0,667), nên không quy được toàn bộ mức tăng cho định dạng.
- **Giữa các mốc v2:** NLL trên gold giảm dần tới bước 1.000, nhưng judge tiếng Việt lại cao nhất ở bước 333. Dừng sớm cũng thấp nhất ở 333 (24,6%, so với 29–31%), nhưng chênh 3–4 câu trên 65 câu nên không đủ để giải thích.
- **ViTextVQA:** dừng sớm ở ranh giới từ thấp ở mọi adapter (5,5–9,8%; B0 3,1%). NLL giảm mạnh so với B0 (2,00 → 0,66–0,77), phần lớn do kiểu chữ (gold viết thường). Judge không tăng, nên lỗi ở ViTextVQA không nằm ở chuyện dừng sớm.
- **C6 v2 có cùng hành vi với C7 v2.**

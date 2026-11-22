# Việc cho Codex: đề xuất câu hỏi trên trang tài liệu tiếng Việt (SEA-Vision, pilot C9)

Thư mục làm việc (gọi là WORK): `data/processed/codex_seavision_c9/` trong repo `d:\ĐÒ_ÁN_2`.

## 1. Bối cảnh (đọc để hiểu, không cần làm gì)

Đồ án nghiên cứu cách mô hình thị giác–ngôn ngữ (Qwen2.5-VL-3B) **nhìn đúng vùng chứa đáp án** trên trang tài liệu tiếng Việt dày chữ.
Dữ liệu bạn tạo sẽ dùng để dạy mô hình hướng attention vào vùng bằng chứng. Vì vậy mỗi câu hỏi phải:
- có **một** vùng bằng chứng rõ ràng trên trang;
- buộc người đọc phải **dùng nghĩa của câu hỏi** để chọn đúng vùng giữa nhiều vùng trông giống nhau, chứ không chỉ dò chữ trùng.

Mọi câu bạn đề xuất sẽ được người duyệt từng câu (giữ / sửa / bỏ). Đề xuất cẩn thận để người duyệt ít phải sửa.

## 2. Phạm vi được phép (bắt buộc)

- **Chỉ đọc:** `WORK/pages/*.jsonl`, `WORK/images/*`, `WORK/duplicates.json`, file này, và `src/data_prep/seavision_c9.py` (để hiểu lệnh kiểm).
- **Chỉ ghi:** `WORK/proposals/batch_XXX.jsonl`, `WORK/NOTES_codex.md`, `WORK/scratch/` (ảnh crop tạm để phóng to), `WORK/check_report.json` (do lệnh kiểm tự ghi).
- Không sửa, xóa hay tạo file nào khác trong repo. Không chạy `git`. Không cài gói. Không gọi mạng hay API bên ngoài.
- Được chạy Python để crop/phóng to ảnh (PIL đã có sẵn) và chạy lệnh kiểm ở mục 7.

## 3. Đầu vào

`WORK/pages/batch_000.jsonl` … `batch_027.jsonl`, mỗi lô 50 trang (tổng 1.351 trang). Mỗi dòng là một trang:

```json
{"page_key": "pdf_1st__Google_VN_<mã>_3", "image": "images/pdf_1st__Google_VN_<mã>_3.jpg", "image_size": [W, H],
 "document_id": "Google_VN_<mã>", "data_source": "academic_literature", "layout": "double_column",
 "sensitive_keywords": ["chính trị"],
 "items": [
   {"id": 0, "kind": "line", "block": "text_block", "bbox": [x0, y0, x1, y1], "text": "..."},
   {"id": 7, "kind": "table", "bbox": [x0, y0, x1, y1], "html": "<table>...</table>"},
   {"id": 9, "kind": "figure", "bbox": [x0, y0, x1, y1]}
 ]}
```

- `bbox` tính theo pixel của **ảnh gốc** trong `WORK/images/` (gốc tọa độ ở góc trên trái).
- `items` kiểu `line` là từng dòng chữ. **Chữ trong `text` lấy máy móc từ lớp chữ PDF nên có lỗi**: khoảng trắng chèn giữa âm tiết ("nh ững", "tuy ệt đ ẹp"), "ƣ" thay cho "ư", khối bị cắt sai, chữ hoa lớn chiếm nhiều dòng. Chỉ dùng `text` để định vị; **luôn đối chiếu với ảnh**.
- Bảng **không có tọa độ từng ô**, chỉ có tọa độ cả bảng và HTML.
- `sensitive_keywords` là gợi ý dò từ khóa, không phải kết luận (xem mục 5).

## 4. Việc phải làm với mỗi trang

0. **Trang trùng (thêm 20/11/2026):** nếu `page_key` nằm trong `skip_as_duplicate` của `WORK/duplicates.json`, đây là bản trùng (hoặc gần trùng) của một trang đứng trước. Không mở ảnh; ghi ngay dòng `{"page_key": "...", "status": "skip", "skip_reason": "duplicate", "sensitive": {"flag": false, "category": "none", "note": ""}, "note": "trùng <page_key đại diện>"}` rồi sang trang kế tiếp. Không sửa các dòng đã ghi ở lô trước cho trang trùng; lệnh duyệt tự bỏ qua chúng.
1. Mở ảnh và xem cả trang. Chữ nhỏ thì crop/phóng to vùng đó bằng Python vào `WORK/scratch/` để đọc cho chắc.
2. Chọn **một** chi tiết làm đáp án, viết **một** câu hỏi tiếng Việt theo các tiêu chí dưới đây.
3. Xác minh trên ảnh: đáp án nhìn thấy rõ, đúng từng chữ và từng dấu, và là đáp án duy nhất của câu hỏi trên trang.
4. Ghi ngay một dòng JSON vào `WORK/proposals/batch_XXX.jsonl` (cùng số lô với file đầu vào), theo mục 6, trước khi sang trang kế tiếp.

### Tiêu chí câu hỏi

- **Trả lời được chỉ từ trang này**, không cần kiến thức ngoài. Chỉ một đáp án đúng trên trang.
- **Đáp án ngắn**: tối đa 12 từ, chép nguyên văn một cụm có trên trang (số liệu, tên riêng, ngày tháng, thuật ngữ, đơn vị, một mục trong danh sách, giá trị một ô bảng). Không lấy cả câu dài hay cả đoạn làm đáp án.
- **Ưu tiên chi tiết khó định vị**:
  - nằm trong thân văn bản hoặc trong bảng, không phải tiêu đề lớn;
  - có các vùng trông giống nhau gây nhầm (một số giữa nhiều số, một hàng giữa nhiều hàng, một tên giữa danh sách tên);
  - chữ nhỏ.
- **Ưu tiên đáp án có dấu tiếng Việt** khi trang cho phép (dấu là đối tượng nghiên cứu), nhưng không bắt buộc.
- **Câu hỏi bảng:** nếu trang có bảng, chọn câu hỏi về một ô bảng ở khoảng một nửa số trang có bảng. Câu hỏi phải nêu đủ hàng và cột để xác định duy nhất một ô.
- **Diễn đạt lại, không chép:** không chép từ 6 từ liên tiếp trở lên của dòng bằng chứng vào câu hỏi, trừ tên riêng hoặc thuật ngữ bắt buộc. Lệnh kiểm đếm số từ chép liên tiếp; từ 8 từ trở lên sẽ bị trả lại.
- **Không để câu hỏi dò được bằng cụm từ đặc trưng (thêm 22/11/2026):** tránh rải lại nhiều cụm của dòng bằng chứng vào câu hỏi, kể cả khi mỗi cụm ngắn. Ví dụ dòng "Xây dựng trường đạt chuẩn quốc gia: xây dựng mới 03 trường chuẩn quốc gia (MN Trà Tân, …)": câu "Chỉ tiêu đặt mục tiêu xây dựng mới bao nhiêu trường đạt chuẩn quốc gia?" là quá sát; nên hỏi theo nghĩa, ví dụ "Theo chỉ tiêu năm học 2024–2025, có bao nhiêu trường mầm non sẽ được nâng lên chuẩn quốc gia?". Lệnh kiểm tính `_overlap` (tỉ lệ cặp âm tiết liền nhau của câu hỏi có trong dòng bằng chứng) và liệt kê câu ≥ 0,3 ở `lexical_overlap_pages`; viết lại các câu của lô bạn nằm trong danh sách đó.
- **Không hỏi:**
  - có/không;
  - đếm số lần trên cả trang, hoặc tính toán;
  - số trang, header/footer, logo, tiêu đề chính của trang;
  - câu cần ghép thông tin từ nhiều vùng tách rời;
  - câu mà đáp án xuất hiện ở nhiều chỗ trên trang, trừ khi câu hỏi chỉ rõ chỗ nào.
- Đa dạng hóa: đừng lặp một khuôn câu ("Theo văn bản, … là gì?") cho mọi trang.

### Đáp án

- Chép **theo chữ nhìn thấy trên ảnh**, kể cả dấu, viết hoa/thường, định dạng số ("1.250", "3,75"). Unicode dạng NFC.
- Sửa các lỗi của lớp chữ PDF: bỏ khoảng trắng chèn giữa âm tiết, "ƣ" thành "ư", nối chữ bị cắt khối. Ghi `answer_text_layer`:
  - `"exact"`: chữ trong `text` khớp đáp án (bỏ qua khoảng trắng);
  - `"fixed"`: phải sửa lỗi lớp chữ mới khớp;
  - `"absent"`: đáp án không có trong `text` (ví dụ ô bảng, chữ trong hình).

### Bằng chứng

- `evidence_item_ids`: id của **mọi dòng chứa đáp án** (thường 1 dòng, tối đa 3 dòng liền nhau khi đáp án bị ngắt dòng).
- **Câu hỏi bảng hoặc hình:** `evidence_item_ids` = [id của bảng/hình], và **bắt buộc** điền `evidence_bbox` = [x0, y0, x1, y1] theo pixel ảnh gốc, bao sát **chỉ ô (hoặc vùng chữ) chứa đáp án**, không gồm tiêu đề hàng/cột. Xác định tọa độ bằng cách crop thử vùng đó bằng Python và kiểm lại ảnh crop.
- `context_item_ids`: id các dòng tiêu đề hàng/cột hay đề mục cần để chọn đúng ô hoặc đúng dòng (có thể rỗng). Chỉ để phân tích, không phải bằng chứng.
- Câu hỏi về dòng chữ bình thường thì `evidence_bbox` để `null` (khung sẽ lấy từ `bbox` của các dòng).

### Khi nào bỏ qua trang (`"status": "skip"`)

- `unreadable_image`: ảnh hỏng font, mờ, chữ không đọc được.
- `text_mismatch`: chữ trên ảnh không khớp với `items` tới mức không định vị được.
- `sensitive`: nội dung nhạy cảm, xem mục 5.
- `no_good_question`: trang gần như không có chữ đáng hỏi (bìa, mục lục trống, toàn hình).
- `duplicate`: chỉ dùng cho trang nằm trong `skip_as_duplicate` (bước 0). Nếu thấy hai trang trông trùng mà không có trong danh sách, vẫn làm bình thường và ghi vào `NOTES_codex.md`.
- `other`: ghi rõ lý do trong `note`.

## 5. Nội dung nhạy cảm

Người dùng loại tài liệu có nội dung **chính trị** hoặc **tôn giáo**.
- **Bỏ qua** (`skip`, `skip_reason = "sensitive"`):
  - tài liệu tuyên truyền, lý luận chính trị, nghị quyết đảng, bài về lãnh đạo hay hệ tư tưởng;
  - bản tin, giáo lý hay nghi lễ của tổ chức tôn giáo.
- **Không tính là nhạy cảm:**
  - văn bản hành chính hay pháp luật thông thường;
  - giáo trình hay đề thi các môn thông thường;
  - du lịch có nhắc đến chùa, nhà thờ như một điểm tham quan;
  - báo cáo kinh tế có nhắc cơ quan nhà nước.
- **Phân vân:** vẫn đề xuất câu hỏi (`status = "ok"`) nhưng đặt `sensitive.flag = true` kèm `note` ngắn để người duyệt quyết định.
- `sensitive_keywords` chỉ là gợi ý; quyết định theo nội dung thật của trang.

## 6. Định dạng đầu ra (một dòng JSON mỗi trang)

```json
{"page_key": "pdf_1st__Google_VN_<mã>_3", "status": "ok",
 "question": "Hiệu suất chiết của cao lá vối ủ khi dùng ethanol là bao nhiêu phần trăm?",
 "answer": "4,1",
 "evidence_item_ids": [7], "evidence_bbox": [812, 1430, 868, 1462], "context_item_ids": [5],
 "evidence_type": "table", "answer_text_layer": "absent",
 "distractor_note": "bảng có 4 giá trị hiệu suất cạnh nhau",
 "sensitive": {"flag": false, "category": "none", "note": ""},
 "confidence": "high", "note": ""}
```

```json
{"page_key": "pdf_1st__Google_VN_<mã>_8", "status": "skip", "skip_reason": "unreadable_image",
 "sensitive": {"flag": false, "category": "none", "note": ""}, "note": "ảnh hỏng font ở toàn bộ thân trang"}
```

- `evidence_type`: `"text"`, `"table"` hoặc `"figure"`.
- `sensitive.category`: `"none"`, `"politics"` hoặc `"religion"`.
- `confidence`: `"high"`, `"medium"` hoặc `"low"`. Dùng `"low"` khi bạn không chắc đáp án duy nhất hay đọc đúng dấu.
- Mỗi trang đúng một dòng, theo thứ tự trong lô; `page_key` chép đúng từ đầu vào.

## 7. Thứ tự làm, tự kiểm và tiếp tục khi bị ngắt

- Làm lần lượt `batch_000` → `batch_027`.
- Bắt đầu một lô: nếu file đề xuất của lô đã có, đọc các `page_key` đã ghi và chỉ làm các trang còn thiếu, ghi nối tiếp vào cuối file. Không ghi đè dòng đã có.
- Xong mỗi lô, chạy lệnh kiểm từ gốc repo:
  ```
  python -X utf8 -m src.data_prep.seavision_c9 check
  ```
  Sửa mọi lỗi trong `errors_first` thuộc lô của bạn. Với câu có `_copied_words` ≥ 8, viết lại câu hỏi. Có thể sửa đúng dòng đó trong file đề xuất của chính bạn.
- Ghi vào cuối `WORK/NOTES_codex.md` sau mỗi lô: số trang ok/skip theo lý do, các vấn đề lặp lại, các trang bạn không chắc.
- Nếu sắp hết hạn mức hay bị dừng: hoàn tất trang đang làm, ghi dòng của nó, rồi dừng. Lần sau đọc lại file này và tiếp tục theo quy tắc trên.

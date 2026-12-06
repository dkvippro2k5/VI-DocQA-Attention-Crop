# Việc cho Antigravity: viết câu hỏi trên trang sách tiếng Việt

Thư mục làm việc (gọi là WORK) là thư mục bạn đang mở (mặc định `D:\agy_work\page_qa_cs_agy`). Mọi đường dẫn dưới đây tính từ WORK.

## 1. Bối cảnh (đọc để hiểu, không cần làm gì)

Đồ án nghiên cứu mô hình thị giác–ngôn ngữ (Qwen2.5-VL-3B) đọc trang tài liệu tiếng Việt dày chữ. Câu hỏi bạn viết có thể dùng để huấn luyện mô hình đọc đúng chi tiết trên trang, với đáp án ngắn.

Một người sẽ duyệt **toàn bộ** câu của mẫu này. Một câu đạt khi đủ ba điều:
- trả lời được chỉ từ trang này;
- đáp án là duy nhất trên trang;
- đáp án đúng và khớp **từng chữ, từng dấu** với ảnh.

Từ 95% số câu đạt trở lên thì bộ dữ liệu mới được dùng. Vì vậy thà viết một câu chắc chắn còn hơn hai câu mà một câu đáng ngờ, và thà bỏ trang còn hơn viết câu gượng ép.

## 2. Phạm vi được phép (bắt buộc)

- **Chỉ đọc:** `WORK/batches/*.jsonl`, `WORK/images/*`, file này (`PROMPT_agy_page_qa.md`), và `WORK/check_proposals.py` (để hiểu lệnh kiểm).
- **Chỉ ghi:** `WORK/proposals/batch_XXX.jsonl`, `WORK/NOTES_agy.md`, `WORK/scratch/` (ảnh crop tạm; tên file bắt đầu bằng `page_key`, ví dụ `scratch/cs_1949_0.png`).
- Không đọc hay ghi gì ngoài WORK. Không sửa file này, `check_proposals.py`, `batches/`, `images/`, `pages.jsonl`, `agy_run.json`. Không chạy `git`. Không cài gói. Không gọi mạng hay API bên ngoài, không dùng trình duyệt.
- Được chạy Python để crop hoặc phóng to ảnh (PIL; nếu Python không có PIL thì dừng và báo người dùng, không tự cài) và chạy lệnh kiểm ở mục 7.
- **Tự xem ảnh để viết câu hỏi.** Không viết script sinh câu hỏi hàng loạt, không dùng OCR thay cho việc đọc ảnh. Nếu bạn không xem được ảnh trực tiếp thì dừng và báo người dùng.

## 3. Đầu vào

Mỗi file `WORK/batches/batch_XXX.jsonl` có 25 trang, mỗi dòng một trang:

```json
{"page_key": "cs_1949", "image": "images/cs_1949.jpg", "image_size": [700, 990],
 "document_id": "Cơ sở dữ liệu quan hệ và công nghệ phân tích - thiết kế", "page": 142}
```

Ảnh rộng khoảng 700 px, một số là bản scan mờ hoặc lệch. Không có lớp chữ kèm theo: mọi chữ phải đọc từ ảnh.

## 4. Việc phải làm với mỗi trang

1. Mở ảnh và xem cả trang. **Phóng to (2–3 lần) vùng chứa đáp án** vào `WORK/scratch/` để đọc chắc từng dấu.
2. Viết **tối đa 2 câu hỏi**, mỗi câu một đáp án. Hai câu phải hỏi hai chỗ khác nhau trên trang. Chỉ có một câu tốt thì viết một câu.
3. Xác minh từng câu trên ảnh theo ba điều ở mục 1.
4. Ghi ngay một dòng JSON cho trang đó (mục 6), rồi mới sang trang kế tiếp.

### Câu hỏi

- **Trả lời được chỉ từ trang này**, không cần kiến thức ngoài, không cần trang trước hay sau. Chỉ một đáp án đúng trên trang.
- **Hỏi chi tiết cụ thể:** số liệu, tên riêng, thuật ngữ, ngày tháng, đơn vị, tên lệnh, một mục trong danh sách, giá trị một ô bảng, chữ trong hình minh họa.
- **Ưu tiên chi tiết khó định vị:**
  - nằm trong thân trang hoặc trong bảng, không phải tiêu đề lớn;
  - có các vùng trông giống nhau (một mục giữa nhiều mục, một số giữa nhiều số);
  - chữ nhỏ.
- **Ưu tiên đáp án có dấu tiếng Việt.** Trang cho phép thì ít nhất một trong hai câu có đáp án chứa dấu. Đáp án là lệnh, số hay tên tiếng Anh vẫn được.
- **Câu hỏi về bảng** phải nêu đủ hàng và cột để xác định duy nhất một ô.
- **Diễn đạt lại theo nghĩa, không chép:**
  - Không chép từ 6 từ liên tiếp trở lên của dòng bằng chứng, trừ tên riêng hoặc thuật ngữ bắt buộc. Lệnh kiểm báo lỗi từ 8 từ.
  - Không rải nhiều cụm đặc trưng của dòng bằng chứng vào câu hỏi để có thể dò chữ mà ra. Ví dụ dòng "Phương pháp “ao”: Một cuộc khảo sát tổng quát sơ khởi sẽ cho phép nhận diện những tiểu hệ tương đối độc lập với nhau": câu "Phương pháp nào là một cuộc khảo sát tổng quát sơ khởi cho phép nhận diện những tiểu hệ tương đối độc lập?" là quá sát. Nên hỏi "Cách chia hệ thống nào bắt đầu bằng việc xem xét toàn cảnh rồi mới tách ra từng phần?".
- **Không hỏi:**
  - có/không;
  - tại sao, như thế nào, so sánh, tóm tắt, ý nghĩa, nội dung chính;
  - đếm hoặc tính toán;
  - số trang, đầu trang, chân trang, logo, tiêu đề chính của trang;
  - kết quả chạy chương trình khi trang không in ra kết quả đó;
  - câu phải ghép nhiều vùng tách rời;
  - câu mà đáp án xuất hiện ở nhiều chỗ, trừ khi câu hỏi chỉ rõ chỗ nào.
- Đa dạng cách hỏi. Đừng lặp một khuôn ("Theo trang sách, … là gì?").

### Đáp án

- **Tối đa 12 từ**, là một cụm liền nhau chép nguyên văn từ ảnh. Lấy cụm ngắn nhất đủ trả lời, không lấy cả câu.
- Chép đúng chữ, dấu thanh, viết hoa/thường, định dạng số. Không sửa lỗi chính tả của sách. Unicode dạng NFC.
- Cụm bị ngắt dòng thì nối lại bằng một dấu cách. Âm tiết hoặc từ bị ngắt bằng gạch nối cuối dòng thì bỏ gạch nối.
- **Không chắc một chữ hay một dấu** sau khi đã phóng to thì chọn chi tiết khác.

### Dòng bằng chứng

`evidence_quote`: chép dòng chữ (hoặc ô bảng kèm tiêu đề hàng và cột) chứa đáp án, đúng như ảnh, tối đa khoảng 40 từ. Phải chứa nguyên văn đáp án.

### Khi nào bỏ trang (`"status": "skip"`)

- `unreadable_image`: ảnh mờ, hỏng, chữ không đọc chắc được.
- `mostly_code_or_foreign`: phần chữ tiếng Việt dưới khoảng một phần ba trang. Ví dụ: trang toàn mã nguồn, danh sách khóa registry, hoặc tiếng Anh.
- `sensitive`: xem mục 5.
- `no_good_question`: bìa, trang gần trống, mục lục, danh mục tài liệu tham khảo, trang chỉ có hình, hoặc không tìm được câu đủ tiêu chí.
- `other`: ghi rõ lý do trong `note`.

## 5. Nội dung nhạy cảm

Người dùng loại nội dung **chính trị** hoặc **tôn giáo**.
- **Bỏ trang** (`skip_reason = "sensitive"`): tuyên truyền, lý luận chính trị, nghị quyết đảng, bài về lãnh đạo hay hệ tư tưởng, quốc phòng – an ninh, tranh chấp lãnh thổ; giáo lý, kinh sách, nghi lễ tôn giáo.
- **Không tính là nhạy cảm:** văn bản hành chính hay pháp luật thông thường; giáo trình các môn thông thường; du lịch có nhắc đến chùa, nhà thờ; báo cáo kinh tế có nhắc cơ quan nhà nước; an toàn thông tin trong sách tin học.
- **Phân vân:** vẫn viết câu hỏi (`status = "ok"`), đặt `sensitive.flag = true` kèm `note` ngắn để người duyệt quyết định.

## 6. Định dạng đầu ra (một dòng JSON mỗi trang)

```json
{"page_key": "cs_1949", "status": "ok",
 "questions": [
   {"question": "Cách chia hệ thống nào bắt đầu bằng việc xem xét toàn cảnh rồi mới tách ra từng phần?",
    "answer": "Phương pháp “ao”",
    "evidence_quote": "+ Phương pháp “ao”: Một cuộc khảo sát tổng quát sơ khởi sẽ cho phép nhận diện những tiểu hệ tương đối độc lập với nhau.",
    "evidence_type": "text", "confidence": "high", "note": ""}
 ],
 "sensitive": {"flag": false, "category": "none", "note": ""}, "note": ""}
```

```json
{"page_key": "cs_4854", "status": "skip", "skip_reason": "mostly_code_or_foreign",
 "sensitive": {"flag": false, "category": "none", "note": ""}, "note": "trang chỉ có khóa registry"}
```

- `evidence_type`: `"text"`, `"table"` hoặc `"figure"`.
- `sensitive.category`: `"none"`, `"politics"` hoặc `"religion"`.
- `confidence`: `"high"`, `"medium"` hoặc `"low"`.
- Mỗi trang đúng một dòng, theo thứ tự trong lô, ghi vào file cùng tên lô. `page_key` chép đúng từ đầu vào.

## 7. Thứ tự làm, tự kiểm và tiếp tục khi bị ngắt

- Chỉ làm các lô mà lệnh giao việc nêu, theo đúng thứ tự trong lệnh. Nếu file đề xuất của lô đã có, đọc các `page_key` đã ghi và chỉ làm các trang còn thiếu, ghi nối tiếp vào cuối file.
- Xong mỗi lô, chạy lệnh kiểm trong WORK:
  ```
  python -X utf8 check_proposals.py
  ```
  Sửa hết dòng `LỖI`. Câu nằm trong `rewrite_overlap` thì viết lại câu hỏi nếu diễn đạt khác được mà vẫn rõ nghĩa. Được sửa đúng dòng đó trong file đề xuất của bạn.
- Ghi vào `WORK/NOTES_agy.md`:
  - **đầu mỗi phiên làm việc** một dòng: ngày, tên model đúng như Antigravity hiện, chế độ (nếu có), lô bắt đầu. Nếu giữa phiên Antigravity đổi model (ví dụ hết hạn mức), hoàn tất trang đang làm, ghi một dòng báo đổi model rồi dừng;
  - sau mỗi lô: số trang ok/skip theo lý do, vấn đề lặp lại, các câu bạn không chắc.
- Sắp hết hạn mức hay bị dừng: hoàn tất trang đang làm, ghi dòng của nó, rồi dừng. Lần sau đọc lại file này và làm tiếp.

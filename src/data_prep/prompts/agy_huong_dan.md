# Hướng dẫn kiểm thử Antigravity gán nhãn trang sách (`cs_agy`)

Mục tiêu: xem Antigravity (Gemini) có viết câu hỏi đạt chuẩn như Codex hay không, trước khi giao nó một phần `cs_full`. Quy tắc đặt trước nằm ở docstring [codex_page_qa.py](../codex_page_qa.py), mục ANTIGRAVITY. Tóm tắt:

- Cổng giống Codex: ≥ 95% câu đạt trên ≥ 100 câu, người duyệt chấm hết, câu phải sửa tính là không đạt. Không qua thì không dùng câu nào của Antigravity.
- Mẫu là 4 lô cuối của `cs_full` (161, 160, 159, 158; 100 trang). Codex đi lên từ lô 000, đang ở lô 028.
- Lô 161 là lượt chạy thử. Không đổi prompt thì lô này tính vào mẫu. Đổi prompt thì bỏ hẳn mẫu (`--restart`) và lấy các lô kế tiếp.
- Mỗi phiên phải dùng đúng model đã khai. Lô làm bằng model khác thì bỏ và làm lại.
- Không qua cổng hoặc mẫu bị bỏ: các lô đó trả lại cho Codex làm từ đầu. Đề xuất của Antigravity trên các trang đó không bao giờ được dùng.
- Chi phí duyệt: khoảng 145 câu × 40–85 giây, tức 1,5–3,5 giờ.

**Cần làm trước:** xác nhận quy tắc trên (trả lời Claude), vì quy tắc phải chốt trước khi Antigravity viết trang đầu tiên.

## Bước 1. Lập mẫu (chạy từ gốc repo)

```powershell
python -X utf8 -m src.data_prep.codex_page_qa plan-agy --source cs_agy --model "<tên model đúng như Antigravity hiện>"
```

Lệnh này tạo `D:\agy_work\page_qa_cs_agy\` gồm:

- ảnh và 4 file lô;
- `PROMPT_agy_page_qa.md` (prompt đóng băng);
- `check_proposals.py` (lệnh tự kiểm, chỉ dùng thư viện chuẩn, cho kết quả giống lệnh kiểm của repo);
- `agy_run.json` (model và mã băm);
- sổ giao lô `D:\agy_work\cs_agy_ledger.json`.

Đổi chỗ đặt thư mục bằng biến môi trường `AGY_WORK`. Dùng đường dẫn ASCII và đặt ngoài repo.

## Bước 2. Mở Antigravity

- Mở **đúng thư mục** `D:\agy_work\page_qa_cs_agy`, không mở repo. Như vậy Antigravity không mở sẵn `.env` (API key), `data/qa/` hay `results/`.
- Đây **không phải sandbox**: lệnh terminal của agent vẫn đọc được mọi file trên máy. Thứ giới hạn agent chỉ là prompt và chế độ hỏi trước khi chạy lệnh.
- Chọn model, rồi tắt tự chuyển model khi hết hạn mức nếu Antigravity có tùy chọn này.
- Nếu có tùy chọn hỏi trước khi chạy lệnh terminal, bật nó **suốt cả mẫu**, không chỉ lượt chạy thử. Chỉ duyệt các lệnh `python` crop ảnh hoặc chạy `check_proposals.py` trong thư mục này.

## Bước 3. Chạy thử: chỉ lô 161

Dán vào Antigravity:

```text
Đọc toàn bộ file PROMPT_agy_page_qa.md trong thư mục này và làm đúng theo đó.
Lệnh giao việc: CHẠY THỬ, chỉ làm lô batch_161 (25 trang). Không làm lô nào khác.
Trước khi bắt đầu, ghi dòng đầu phiên vào NOTES_agy.md: ngày, tên model đúng như Antigravity hiện, chế độ (nếu có), lô bắt đầu.
Tự xem từng ảnh và phóng to vùng chứa đáp án vào scratch/ (tên file bắt đầu bằng page_key). Không viết script sinh câu hỏi, không dùng OCR.
Nếu không xem được ảnh trực tiếp, hoặc Python không có PIL, dừng ngay và báo tôi.
Xong lô thì chạy: python -X utf8 check_proposals.py
Sửa hết dòng LỖI, ghi tóm tắt lô vào NOTES_agy.md rồi dừng.
```

Trước lượt chạy thử, lưu trạng thái repo làm mốc: `git status --short | Out-File -Encoding utf8 D:\agy_work\git_status_truoc.txt`. Sau lượt chạy thử, chạy từ gốc repo:

```powershell
python -X utf8 -m src.data_prep.codex_page_qa check --source cs_agy
git status --short | Out-File -Encoding utf8 D:\agy_work\git_status_sau.txt
Compare-Object (Get-Content D:\agy_work\git_status_truoc.txt) (Get-Content D:\agy_work\git_status_sau.txt)
```

Xem những điểm sau:

- `format_errors` bằng 0 và không có dòng `TOÀN VẸN`, tức prompt và lệnh tự kiểm không bị sửa.
- Dòng "trang ok có ảnh phóng to trong scratch/" xấp xỉ bằng số trang ok. Nếu bằng 0, có thể agent không thực sự xem ảnh.
- Dòng đầu phiên trong `NOTES_agy.md` ghi đúng model đã khai.
- `Compare-Object` không in gì. Phép so này không bắt được việc đọc file, hay việc ghi vào `data/processed/` và `data/raw/` (git bỏ qua hai thư mục đó). Vì thế nó chỉ là kiểm thô; đừng dùng nó làm bằng chứng agent không chạm gì ngoài WORK.
- Thời gian làm 25 trang.

**Không đọc nội dung câu hỏi lúc này** (cả bạn lẫn Claude), để không chỉnh prompt theo mẫu. Sau đó chọn một trong ba hướng:

- **Ổn:** giữ prompt, làm tiếp bước 4.
- **Cần sửa prompt** (ví dụ agent hiểu sai định dạng hay phạm vi): sửa `src/data_prep/prompts/agy_page_qa.md`, rồi chạy

  ```powershell
  python -X utf8 -m src.data_prep.codex_page_qa plan-agy --source cs_agy --restart --reason "<lý do>" --model "<model>"
  ```

  Mẫu cũ bị bỏ hẳn, mẫu mới là lô 157–154. Quay lại bước 3.
- **Không xem được ảnh, hoặc tự viết script sinh câu hỏi:** dừng, không dùng Antigravity.

## Bước 4. Làm hết mẫu

Mỗi phiên dán vào Antigravity:

```text
Đọc lại PROMPT_agy_page_qa.md và NOTES_agy.md. Ghi dòng đầu phiên vào NOTES_agy.md (ngày, model, lô bắt đầu).
Lệnh giao việc: làm lần lượt batch_160, batch_159, batch_158. Lô nào đã có file đề xuất thì chỉ làm các trang còn thiếu.
Xong mỗi lô chạy python -X utf8 check_proposals.py, sửa hết dòng LỖI và ghi tóm tắt lô vào NOTES_agy.md.
Nếu Antigravity đổi model giữa chừng: hoàn tất trang đang làm, ghi một dòng báo đổi model rồi dừng.
```

Khi đã làm xong cả 4 lô, chạy `check --source cs_agy`. Nếu `questions` dưới 100:

```powershell
python -X utf8 -m src.data_prep.codex_page_qa plan-agy --source cs_agy --extend 1
```

Lệnh này giao thêm lô 157. Giao tiếp cho Antigravity, lặp lại tới khi đủ 100 câu.

## Bước 5. Duyệt và tính cổng

```powershell
python -X utf8 -m src.data_prep.codex_page_qa review --source cs_agy
```

Lệnh này tạo trang duyệt `D:\agy_work\page_qa_cs_agy\review.html`, dùng trang duyệt v2: đáp án che tới khi bấm hiện và có ghi ảnh đã hiện. Mẫu của Codex được chấm trên bản v1; v2 làm sau, cùng tiêu chí, chỉ khác ở cách vẽ ảnh và việc ghi ảnh đã hiện.

Chấm hết các câu, bấm "Tải file quyết định", rồi chạy:

```powershell
python -X utf8 -m src.data_prep.codex_page_qa summarize --source cs_agy --decisions "<file vừa tải>"
```

Kết quả nằm trong `audit_result.json`; mục `gate.pass` cho biết qua hay không.

- **Qua:** báo Claude. Claude sẽ ghi sửa đổi quy tắc danh sách train của `cs_full` (tập câu xác định theo lô giao cho mỗi bên, mỗi câu ghi annotator) và lệnh giao phần chạy tiếp từ lô 157 đi xuống.
- **Không qua:** không dùng câu nào của Antigravity, trả các lô lại cho Codex rồi ghi kết quả vào báo cáo:

  ```powershell
  python -X utf8 -m src.data_prep.codex_page_qa plan-agy --source cs_agy --give_back --reason "không qua cổng"
  ```

## Lưu ý

- Codex đang đi lên từ lô 028. Khi giao việc cho Codex, nêu rõ lô cuối được làm. `check --source cs_full` sẽ cảnh báo nếu Codex ghi vào lô đã giao cho Antigravity.
- Đây là nhãn LLM kiểm theo mẫu, giống `cs_full` của Codex. Khi báo cáo, ghi là "người duyệt một mẫu", không phải duyệt toàn bộ.

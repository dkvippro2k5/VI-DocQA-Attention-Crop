# Xin ý kiến về dữ liệu train C6/C7 (Đồ án 2)

Em chào thầy/cô,

Em xin ý kiến về một thay đổi dữ liệu train cho hai nhánh LoRA (C6, C7). Em chưa train nhánh nào và chưa có kết quả nào của hai nhánh này.

**Lý do.** Danh sách cũ (ViInfographicVQA, ViTextVQA, MTVQA) gần như không có trang tài liệu dày chữ như VisR-Bench tiếng Việt. Em chưa tìm được bộ hỏi đáp tiếng Việt công khai nào trên trang dày chữ có nhãn người.

**Hỗn hợp tạm chốt, khoảng 18.000 câu, C6 và C7 dùng chung:**

| Nguồn | Câu | Nhãn |
|---|---|---|
| Trang sách tin học (chỉ lấy ảnh của Viet-ComputerScience-VQA) | 6.000 | LLM (Codex) viết, người duyệt một mẫu |
| Trang tài liệu SEA-Vision | 800 | LLM đề xuất, người duyệt từng câu |
| ViInfographicVQA | 5.000 | LLM sinh, người duyệt (bộ công khai) |
| ChartTableViVQA, chỉ câu đọc một con số có sẵn | 1.900 | LLM sinh, người duyệt (bộ công khai) |
| MTVQA tiếng Việt | 2.300 | Người gán |
| ViTextVQA | 2.000 | Người gán |

**Điểm cần thầy/cô quyết: nguồn thứ nhất có nhãn LLM chỉ được duyệt một mẫu.** Em đặt ngưỡng trước khi LLM viết câu hỏi: ít nhất 95% câu đạt, trên ít nhất 100 câu. Kết quả: 145/145 câu đạt trên 77 trang, trong đó 1 câu đúng nhưng hỏi chưa tốt, không đưa vào train. Em chấm mẫu này trên một trang duyệt chưa ghi lại ảnh đã hiện, nên có thêm một lượt kiểm chéo bằng LLM khác trên đúng ảnh. Lượt đó thấy đáp án đều khớp ảnh và nghi ngờ 1 câu.

**Ảnh hưởng tới RQ4.** Câu hỏi đổi từ "LoRA train trên dữ liệu không phải tài liệu chuyển sang tài liệu đến mức nào" thành "train trên dữ liệu chỉ có một phần là trang dày chữ (khoảng 38%)". Giới hạn em sẽ ghi trong báo cáo:
- nguồn sách tin học chỉ có 31 cuốn, và chữ trong ảnh lớn hơn chữ trên trang VisR khi vào mô hình;
- thiết kế không tách được riêng phần đóng góp của trang dày chữ.

**Quy tắc khóa.** Chỉ thêm nguồn trước lượt train đầu tiên, qua cùng các bước kiểm. Sau khi có kết quả dev của C6/C7 thì không đổi dữ liệu nữa.

**Em xin ý kiến ba điểm:**
1. Thầy/cô có đồng ý dùng nhãn LLM đã qua duyệt mẫu cho nguồn sách tin học không ạ? Nếu không, em bỏ nguồn này và chỉ giữ 800 câu SEA-Vision làm phần trang dày chữ.
2. Thầy/cô có đồng ý với RQ4 viết lại như trên không ạ?
3. Nếu các câu SEA-Vision nằm trong dữ liệu train chung, nhánh C9 trong đề xuất giám sát attention sẽ so sánh được với C6 trên cùng dữ liệu, không cần train thêm một lượt C6. Thầy/cô thấy hướng này ổn không ạ?

Em cảm ơn thầy/cô.

Dương Kiên

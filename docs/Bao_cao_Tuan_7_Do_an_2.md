# BÁO CÁO TUẦN 7 ĐỒ ÁN 2

**Đề tài:** Vision-Language Model trong hỏi đáp tài liệu tiếng Việt
**Sinh viên:** Dương Văn Kiên
**MSSV:** 20233857
**GVHD:** Dr. Đỗ Thị Ngọc Diệp
**Thời gian:** 05/12/2026 – 24/12/2026
**Nội dung:** Train và đánh giá hai nhánh LoRA (C6, C7) trên dev; phân tích vì sao LoRA không tăng ở tiếng Việt; vòng train thứ hai (v2); chạy nhánh C3 (ViCrop); kiểm độ tin cậy của judge và nhãn. Nối tiếp báo cáo tuần 6 (dừng ở lượt chạy thử LoRA).

---

## 1. Tóm tắt

- **Đã train xong C6 và C7, hai vòng.** Vòng 1 (v1) dùng 19.913 câu, vòng 2 (v2) dùng 8.000 câu chọn lại. Tổng khoảng 123 giờ GPU T4.
- **Vòng 1 chỉ tăng rõ ở TextVQA** (C7 83,3 so với B0 75,3); một phần mức tăng này có thể do cách judge chấm (mục 8). Hai bộ tiếng Việt không tăng: ViTextVQA 64,7 so với 66,7; VisR-Bench 52,2 so với 51,0.
- **Một nguyên nhân đã xác định ở câu liệt kê của VisR-Bench: LoRA v1 trả lời quá ngắn.** Model muốn dừng trước khi liệt kê đủ ở khoảng 46% số câu (model gốc 8%), phù hợp với việc dữ liệu train gần như toàn đáp án ngắn. ViTextVQA cũng có câu bị cụt (C7 v1 12 câu, model gốc 2 câu) nhưng chỉ giải thích được một phần kết quả ở bộ đó.
- **Vòng 2 cao hơn ở VisR-Bench nhưng bằng chứng còn yếu.** C7 v2 đạt 59,0 (C7 v1 52,2, B0 51,0); dev chỉ có 8 tài liệu và khi tính theo tài liệu thì chưa có ý nghĩa thống kê (mục 5). ViTextVQA chỉ bằng B0. C6 v2 không hơn C6 v1 một cách rõ ràng.
- **Crop vẫn cao hơn LoRA ở tiếng Việt.** C5 so với C7 v2: ViTextVQA 74,3 và 66,7 (p = 0,004); VisR-Bench 64,5 và 59,0 (p = 0,120, chưa có ý nghĩa thống kê).
- **C3 (ViCrop) ngang HAVC ở tiếng Anh nhưng kém rõ ở tiếng Việt** (VisR-Bench 55,8 so với C5 64,5). Hộp crop của C3 trên VisR-Bench chỉ phủ trung bình 39% vùng chứa đáp án (C5 73%).
- **TextVQA tăng chủ yếu nhờ cách trả lời:** 18/31 câu C7 v1 sửa được là câu mà B0 đã đọc ra đáp án nhưng liệt kê kèm phương án khác.
- **Thử ghép crop và LoRA (chọn một trong hai câu trả lời) cho kết quả âm:** không hơn C5 ở tiếng Việt, nên không đưa vào test (mục 9).
- **Tập test chưa chạy.** Mọi số dưới đây là trên dev, dùng để mô tả và chọn cấu hình.

## 2. Dữ liệu và cách train

**Dữ liệu v1** (thành phần thầy/cô đã đồng ý ngày 05/12): 19.913 câu, C6 và C7 dùng chung một danh sách, cùng thứ tự.

*Bảng 1. Số câu train theo nguồn*

| Nguồn | v1 | v2 | Nhãn |
|---|---|---|---|
| Trang sách tin học (Viet-ComputerScience-VQA, chỉ lấy ảnh) | 8.683 | 1.350 | LLM viết, duyệt mẫu: Codex 145/145, Antigravity 168/168 |
| ViInfographicVQA | 4.574 | 1.852 | LLM sinh, người duyệt (bộ công khai) |
| MTVQA tiếng Việt | 2.299 | 1.134 | Người gán |
| ViTextVQA | 2.000 | 2.764 | Người gán |
| ChartTableViVQA (chỉ câu đọc số có sẵn) | 1.765 | 450 | LLM sinh, người duyệt; kiểm lại 100/100 |
| SEA-Vision | 592 | 450 | LLM đề xuất, người duyệt mẫu 99/100 (xem ghi chú dưới bảng) |
| **Tổng** | **19.913** | **8.000** | |

- Mọi ảnh train được so với ảnh dev và test của cả 4 bộ; ảnh giống hoặc gần giống bị loại. Bước này phát hiện tập train công khai của ViTextVQA có một số ảnh trùng với tập test gốc dưới mã khác.
- Phần sách tin học nhiều hơn mức 6.000 câu trong thư xin ý kiến. Em mở rộng ngày 07/12, trước lượt train đầu tiên, với cùng nguồn, cùng prompt và cùng các LLM gán nhãn đã qua duyệt mẫu.
- **SEA-Vision khác với thư xin ý kiến:** thư ghi 800 câu, người duyệt từng câu. Thực tế dùng 592 câu và chỉ duyệt mẫu 100 câu (99 đạt), đổi ngày 05/12, trước lượt train đầu tiên. Em báo lại để thầy/cô biết.

**Cách train:** LoRA r = 16, α = 32, lr 2e-4, 8 mẫu mỗi bước, prompt và `max_pixels` như B0. C7 gắn vào 36 layer (7,37 triệu tham số), C6 vào 12 layer chứa head đã chẩn đoán (2,46 triệu). Siêu tham số cố định từ trước, không dò.

*Bảng 2. Chi phí train (mỗi lượt một T4)*

| Lượt | Số bước | Thời gian (giờ) | VRAM đỉnh (GB) | Bước bị bỏ do tràn số |
|---|---|---|---|---|
| C7 v1 | 2.489 | 39,6 | 13,1 | 12 |
| C6 v1 | 2.489 | 39,2 | 13,0 | 2 |
| C7 v2, công thức D | 1.000 | 14,7 | 13,1 | 9 |
| C7 v2, công thức DT | 1.000 | 15,1 | 13,1 | 3 |
| C6 v2, công thức D | 1.000 | 14,3 | 13,0 | 1 |

**Kiểm tra lượt chạy:** trước khi gắn adapter, model cho đáp án trùng B0 ở mọi câu kiểm; nạp lại adapter cho loss giống hệt lúc vừa train xong; không mẫu nào bị bỏ vì quá dài. Vì vậy em không thấy dấu hiệu kết quả thấp đến từ lỗi cài đặt.

## 3. Kết quả trên dev

*Bảng 3. Tỉ lệ đúng theo judge (%). LoRA v1 ở bước 829, v2 ở công thức D bước 333; các nhánh crop ở s = 0,45*

| Nhánh | TextVQA | DocVQA | ViTextVQA | VisR-Bench (251) | VisR đáp án ngắn (168) | Gộp 4 bộ |
|---|---|---|---|---|---|---|
| B0 (model gốc) | 75,3 | 87,7 | 66,7 | 51,0 | 58,3 | 71,0 |
| B1a (gấp đôi điểm ảnh) | 76,0 | 90,3 | 66,3 | 62,2 | 66,7 | 74,2 |
| R (crop ngẫu nhiên) | 78,0 | 88,3 | 70,0 | 52,2 | 55,4 | 73,0 |
| **C3** (ViCrop) | 79,3 | 90,3 | 69,3 | 55,8 | 60,7 | 74,5 |
| C4 (HAVC, chẩn đoán tiếng Anh) | 79,7 | 90,3 | 74,0 | 64,5 | 71,4 | 77,7 |
| C5 (HAVC, chẩn đoán tiếng Việt) | 79,3 | 90,7 | **74,3** | **64,5** | **71,4** | **77,8** |
| **C6 v1** | 82,3 | 89,0 | 63,0 | 50,6 | 61,3 | 72,1 |
| **C7 v1** | **83,3** | 88,7 | 64,7 | 52,2 | 63,7 | 73,1 |
| **C6 v2** | 81,7 | 87,7 | 62,0 | 53,8 | 60,1 | 72,0 |
| **C7 v2** | 82,3 | 89,3 | 66,7 | 59,0 | 66,7 | 75,0 |

*Bảng 4. So từng câu: số câu nhánh trước đúng mà nhánh sau sai / ngược lại (p McNemar chính xác, chưa hiệu chỉnh đa so sánh)*

| So sánh | TextVQA | DocVQA | ViTextVQA | VisR-Bench | Gộp 4 bộ |
|---|---|---|---|---|---|
| C6 v1 vs B0 | 27/6 (< 0,001) | 10/6 (0,454) | 23/34 (0,185) | 30/31 (1,0) | 90/77 (0,353) |
| C7 v1 vs B0 | 31/7 (< 0,001) | 10/7 (0,629) | 29/35 (0,532) | 30/27 (0,791) | 100/76 (0,083) |
| C6 v2 vs B0 | 29/10 (0,003) | 6/6 (1,0) | 22/36 (0,087) | 33/26 (0,435) | 90/78 (0,396) |
| C7 v2 vs B0 | 27/6 (< 0,001) | 11/6 (0,332) | 28/28 (1,0) | 42/22 (0,017) | 108/62 (0,001) |
| C7 v2 vs C7 v1 | 4/7 (0,549) | 5/3 (0,727) | 21/15 (0,405) | 32/15 (0,019) | 62/40 (0,037) |
| C6 v2 vs C6 v1 | 4/6 (0,754) | 1/5 (0,219) | 13/16 (0,711) | 21/13 (0,229) | 39/40 (1,0) |
| C7 v2 vs C6 v2 | 5/3 (0,727) | 6/1 (0,125) | 19/5 (0,007) | 23/10 (0,035) | 53/19 (< 0,001) |
| C7 v2 vs C5 | 27/18 (0,233) | 9/13 (0,523) | 18/41 (0,004) | 28/42 (0,120) | 82/114 (0,027) |

- **LoRA so với model gốc:** tăng ở TextVQA trong cả hai vòng. Ở tiếng Việt, C7 v2 trên VisR-Bench là trường hợp duy nhất có p < 0,05 (chưa hiệu chỉnh).
- **C6 so với C7:** ở v1 hai nhánh gần nhau (gộp 25/37 câu, p = 0,162); ở v2 C7 cao hơn C6. Trên dev chưa có bằng chứng rằng gắn LoRA vào đúng các layer chứa head đã chẩn đoán tốt hơn gắn vào mọi layer. C6 ít tham số hơn 3 lần, và chưa có đối chứng 12 layer ngẫu nhiên, nên chưa tách được "ít tham số" với "chọn sai layer".
- **C7 v2 so với B1a:** ở hai bộ tiếng Việt, train LoRA chưa hơn việc chỉ tăng số điểm ảnh đầu vào (ViTextVQA 28/27 câu; VisR-Bench 31/39, p = 0,403). Ở TextVQA thì C7 v2 cao hơn (26/7, p = 0,001).
- **Chọn số bước:** v1 lưu adapter ở bước 829, 1.659, 2.489; trung bình C6 và C7 là 72,5 / 72,4 / 71,7, nên chọn 829 theo quy tắc đặt trước. Train lâu hơn không tốt hơn.

## 4. Vì sao LoRA v1 không tăng ở tiếng Việt

### 4.1. Trả lời quá ngắn

*Bảng 5. VisR-Bench theo dạng đáp án: judge đúng (%) và số từ trung vị của câu trả lời*

| | Đáp án ngắn (168) | Đáp án liệt kê (69) |
|---|---|---|
| Đáp án chuẩn | 6 từ | 45 từ |
| B0 | 58,3 / 15 từ | 31,9 / 61 từ |
| C6 v1 | 61,3 / 5 từ | 23,2 / 18 từ |
| C7 v1 | 63,7 / 5 từ | 26,1 / 20 từ |
| C6 v2 | 60,1 / 5 từ | 34,8 / 36 từ |
| C7 v2 | 66,7 / 5,5 từ | 39,1 / 41 từ |
| C5 | 71,4 / 13 từ | 44,9 / 68 từ |

LoRA v1 cao hơn B0 về số ở câu ngắn (chưa có ý nghĩa thống kê: C7 p = 0,188, C6 p = 0,511) nhưng thấp hơn ở câu liệt kê; tính chung thì hai phần bù nhau.

**Kiểm trực tiếp giả thuyết "dừng sớm".** Em đưa đáp án chuẩn vào model từng chữ một và đo xem ở ranh giới giữa các ý, model có muốn kết thúc trước khi hết đáp án không, trên 65 câu liệt kê của VisR-Bench:

- model gốc muốn dừng sớm ở ít nhất một ranh giới trong 7,7% số câu; C7 v1 ở 46,2%; C6 v1 ở 47,7%;
- xác suất LoRA gán cho nội dung đáp án không kém model gốc, nên lỗi nằm ở quyết định dừng, không phải ở việc đọc chữ.

**Nguồn gốc nhiều khả năng là dữ liệu train:** đáp án từ 13 từ trở lên chỉ chiếm 6% câu train v1, trong khi ở VisR-Bench dev là 46%.

### 4.2. Kết hợp LoRA với crop hoặc với ảnh nhiều điểm hơn

*Bảng 6. C7 v1 kết hợp với can thiệp ở đầu vào: judge đúng (%)*

| | TextVQA | DocVQA | ViTextVQA | VisR ngắn | VisR liệt kê |
|---|---|---|---|---|---|
| C7 v1 | 83,3 | 88,7 | 64,7 | 63,7 | 26,1 |
| C7 v1 + crop của C5 | **85,0** | **92,3** | 70,7 | 70,8 | 20,3 |
| C7 v1 + điểm ảnh của B1a | – | – | 66,3 | 69,0 | 27,5 |
| C5 (để so) | 79,3 | 90,7 | **74,3** | **71,4** | **44,9** |

- Ở tiếng Anh, LoRA cộng crop là cấu hình cao nhất. Ở tiếng Việt, nó không hơn C5.
- Ở câu liệt kê, cả crop lẫn thêm điểm ảnh đều không cứu được LoRA v1. Điều này khớp với kết luận ở 4.1: nhìn rõ hơn không giúp được khi model dừng trước lúc liệt kê đủ.

### 4.3. LoRA có làm tăng lỗi dấu không: chưa kết luận được

Lúc đầu em kết luận là có, dựa trên các câu judge chấm sai. Cách đếm đó không ổn vì judge lúc tha lúc không tha lỗi dấu, nên em đếm lại không qua judge: trong các câu chứa đáp án khi bỏ dấu, bao nhiêu câu không còn chứa khi giữ dấu.

*Bảng 7. Câu chỉ sai ở dấu / câu đúng chữ khi bỏ dấu (chỉ tính đáp án có dấu)*

| | B0 | C5 | C6 v1 | C7 v1 | C6 v2 | C7 v2 |
|---|---|---|---|---|---|---|
| ViTextVQA | 21/128 (16,4%) | 22/147 (15,0%) | 29/123 (23,6%) | 24/120 (20,0%) | 26/116 (22,4%) | 24/130 (18,5%) |
| VisR-Bench | 9/99 (9,1%) | 12/111 (10,8%) | 11/89 (12,4%) | 12/89 (13,5%) | 12/94 (12,8%) | 17/105 (16,2%) |

Cả bốn lượt LoRA đều cao hơn B0 về số ở cả hai bộ, nhưng chênh lệch chỉ vài câu và chưa kiểm định. Em rút kết luận ban đầu, đồng thời chưa thể nói LoRA không ảnh hưởng tới dấu.

## 5. Vòng LoRA thứ hai (v2)

**Đây là sửa đổi có chủ ý.** Thư xin ý kiến về dữ liệu có ghi "sau khi có kết quả dev của C6/C7 thì không đổi dữ liệu nữa". Sau khi phân tích lỗi v1, em đã đổi, có khai báo trong scope (mục 8.1, ngày 14/12) trước lượt train v2 đầu tiên. Kết quả v1 vẫn giữ và báo cáo đầy đủ.

**Thay đổi:**
- Dựng lại danh sách 8.000 câu từ chính các nguồn đã duyệt, không gán nhãn mới. Đáp án từ 13 từ trở lên tăng từ 6% lên 33%.
- **Hệ quả với RQ4:** phần trang dày chữ (sách tin học và SEA-Vision) giảm từ 47% ở v1 xuống 22% ở v2, trong khi RQ4 trong thư ghi khoảng 38%.
- Thử hai cách tính loss trên C7: **D** (trung bình theo mẫu, như v1) và **DT** (trung bình theo từng token, để đáp án ngắn không lấn át).
- Chọn theo trung bình hai bộ tiếng Việt, với điều kiện tiếng Anh không giảm quá 2 điểm.

*Bảng 8. Chọn công thức và số bước trên C7 (judge đúng, %)*

| | ViTextVQA | VisR-Bench | Trung bình tiếng Việt | Trung bình tiếng Anh |
|---|---|---|---|---|
| C7 v1 (bước 829) | 64,7 | 52,2 | 58,4 | 86,0 |
| **D, bước 333** | **66,7** | **59,0** | **62,8** | 85,8 |
| D, bước 667 | 65,7 | 57,0 | 61,3 | 85,8 |
| D, bước 1.000 | 65,3 | 55,0 | 60,2 | 86,2 |
| DT, bước 333 | 64,3 | 55,4 | 59,9 | 86,3 |
| DT, bước 667 | 65,0 | 56,6 | 60,8 | 86,0 |
| DT, bước 1.000 | 65,3 | 57,8 | 61,6 | 85,8 |

![Hình 1](img/bao_cao_tuan_7_hinh1.png)

*Hình 1. VisR-Bench theo dạng đáp án. v2 lấy lại phần LoRA v1 đánh mất ở câu liệt kê, nhưng vẫn dưới C5.*

- **Dừng sớm giảm một nửa:** từ 46,2% xuống 24,6% ở C7 v2, vẫn cao hơn model gốc (7,7%).
- **Đổi cách tính loss không giảm thêm dừng sớm:** D và DT cùng ở 24,6% tại bước 333. Dữ liệu mới giải thích được phần này, vì D ở bước 1.000 (8.000 mẫu, nhiều hơn 6.632 mẫu của v1) vẫn chỉ 30,8% so với 46,2%.
- **Mức tăng điểm VisR-Bench thì chưa tách được nguyên nhân:** bước 333 mới qua 2.664 mẫu, và điểm giảm dần còn 55,0 ở bước 1.000. Dữ liệu mới và việc train ngắn hơn đều có thể góp phần.
- **Mức tăng nằm ở VisR-Bench;** ViTextVQA không hơn B0. Phép McNemar ở Bảng 4 coi các câu là độc lập, trong khi dev VisR-Bench chỉ có 8 tài liệu. Tính theo tài liệu:
  - C7 v2 so với B0: 5 tài liệu tăng, 3 không đổi, 0 giảm; p = 0,0625 (mức nhỏ nhất phép kiểm này có thể cho ở đây);
  - C7 v2 so với C7 v1: 5 tăng, 2 giảm, 1 không đổi; chênh 6,8 điểm, khoảng tin cậy 95% từ 0,0 đến 9,8; p = 0,1875.
- **C6 v2** train với đúng công thức đã chọn: VisR-Bench 53,8 (v1 50,6), ViTextVQA 62,0 (v1 63,0, B0 66,7). Kết quả âm này được giữ trong báo cáo.
- **Chọn cho test:** trung bình C6 và C7 trên hai bộ tiếng Việt là 60,4 ở v2 và 57,6 ở v1, nên theo quy tắc dùng v2 cho cả hai nhánh.

## 6. Nhánh C3 (ViCrop)

C3 còn thiếu từ tuần 6. Em đối chiếu với code gốc của tác giả trước khi chạy: C3 dùng layer 22 và hàm lấy hộp đúng như bản gốc, cách đưa ảnh và prompt như C4, C5. Kích thước crop được chọn trên cùng lưới, ra s = 0,45 (gộp 72,6 / 73,2 / 74,5 ở s = 0,20 / 0,30 / 0,45).

*Bảng 9. C3 so với HAVC (C5)*

| | TextVQA | DocVQA | ViTextVQA | VisR-Bench |
|---|---|---|---|---|
| C5 đúng, C3 sai / ngược lại (p) | 12/12 (1,0) | 6/5 (1,0) | 30/15 (0,036) | 38/16 (0,004) |
| Độ giống nhau của hai bản đồ attention (Spearman, trung vị) | 0,46 | 0,18 | 0,09 | 0,02 |

- **Hộp của C3 trên VisR-Bench phủ trung bình 39% vùng chứa đáp án,** gần crop ngẫu nhiên (30%) hơn là C5 (73%). C3 cũng thấp hơn B1a (20/36 câu, p = 0,044).
- Cùng một đoạn code cho kết quả ngang HAVC ở tiếng Anh, nên em nghiêng về giới hạn của phương pháp hơn là lỗi cài đặt. Thiết kế hiện tại chưa tách được ảnh hưởng của tiếng Việt với ảnh hưởng của trang dày chữ.

![Hình 2](img/bao_cao_tuan_7_hinh2.png)

*Hình 2. Bản đồ attention (đỏ), hộp crop (xanh dương) và vùng chứa đáp án (xanh lá, nét đứt; chỉ VisR-Bench có). Hai câu được chọn bằng luật: câu có độ giống nhau giữa hai bản đồ gần trung vị của bộ nhất. Câu hỏi và câu trả lời: TextVQA "what player number is this football player?" (đáp án chuẩn "19"): C3 và C5 đều trả lời "19" ✓. VisR-Bench "Giá trị gió được sử dụng cho những bản tin nào?" (đáp án chuẩn "bản tin phục vụ tàu bay cất hạ cánh; bản tin METAR, SPECI"): C3 trả lời "Giá trị gió được sử dụng cho những bản tin sau: Bản tin METAR; Bản tin SPECI" ✗, C5 trả lời "Giá trị gió được sử dụng cho những bản tin sau: METAR; SPECI" ✗. Trên trang tài liệu, bản đồ của C3 rải khắp trang và hộp đặt sai chỗ. Ở câu VisR-Bench, cả hai đều thiếu ý "bản tin phục vụ tàu bay cất hạ cánh".*

![Hình 3](img/bao_cao_tuan_7_hinh3.png)

*Hình 3. Cùng cách vẽ và cách chọn câu như Hình 2, cho hai bộ còn lại. Câu hỏi và câu trả lời: DocVQA "What is the date of the Congressional record mentioned?" (đáp án chuẩn "June 7, 2016"): C3 và C5 đều trả lời "June 7, 2016" ✓. ViTextVQA "bộ ngoại giao này của nước nào ?" (đáp án chuẩn "chxhcn việt nam"): C3 trả lời "Bộ Ngoại giao Việt Nam" ✓, C5 trả lời "Bộ Ngoại giao nước CHXHCN Việt Nam" ✓. DocVQA: hai bản đồ cùng nhấn vào "June 7, 2016" ở thân bài và chú thích. ViTextVQA: bản đồ C3 rải khắp ảnh, bản đồ C5 tập trung ở dòng chữ "BỘ NGOẠI GIAO", nhưng cả hai nhánh vẫn đúng.*

**Quy tắc mở rộng (báo cáo tuần 6, mục 7):** có C3 thì Δ_best = 4,76 điểm, đúng bằng cận dưới đã ghi. Quyết định không thêm nhánh crop giữ nguyên.

**Sai khác phát hiện khi đối chiếu:** hàm lấy hộp của C4, C5 là bản em tự cài trước đó, khác bản gốc ở vài chi tiết. Trên bản đồ đã lưu, hai hàm cho hộp gần trùng nhau (độ trùng trung vị 0,93–1,00), nhưng 7–12% số câu lệch nhiều. C4 và C5 dùng chung một hàm nên so sánh chính không bị ảnh hưởng; báo cáo cuối sẽ nêu điểm này.

## 7. Dữ liệu fine-tune có phải nguyên nhân, và vì sao tiếng Anh tăng

Thầy/cô yêu cầu phần này phải trực quan. Em làm một trang web xem từng câu hỏi dev: ảnh, vùng đáp án, hộp crop và câu trả lời của mọi nhánh, có bộ lọc theo loại lỗi (`results/analysis/case_atlas/index.html`, chạy trên máy, em sẽ trình bày trực tiếp). Ba câu hỏi được trả lời bằng số đếm trên toàn bộ dev:

*Bảng 10. Ba giả thuyết*

| Giả thuyết | Kết quả | Đánh giá |
|---|---|---|
| Dữ liệu train không khớp là nguyên nhân chính | Hai trong ba điều kiện đạt. Điều kiện còn lại không đạt: ViTextVQA, cùng loại với một phần dữ liệu train, phải tăng ít nhất 3 điểm so với B0 nhưng tăng 0,0 | Không đạt tiêu chí đã khai báo; dữ liệu có ảnh hưởng nhưng không giải thích hết |
| Tiếng Anh tăng vì LoRA dạy cách trả lời | TextVQA: 18/31 câu C7 v1 sửa được là câu B0 đã nêu đáp án kèm phương án khác. Khớp chính xác tăng từ 62,7 lên 79,3, còn "có chứa đáp án" chỉ từ 78,3 lên 81,7 | Được ủng hộ |
| Lỗi còn lại là do đọc và định vị | Hai bộ tiếng Việt: 54/153 câu cả B0 và C7 v2 đều sai được sửa bởi ít nhất một trong B1a, C5 hoặc crop đúng vùng đáp án | Được ủng hộ một phần |

- **"Tiếng Anh tốt lên" chỉ đúng với TextVQA.** DocVQA gần như không đổi (C7 v2 11/6 câu, p = 0,332).
- **LoRA bắt chước cách viết của nhãn train:** ở ViTextVQA, câu trả lời toàn chữ thường tăng từ 3% (B0) lên 91% (C7 v2); nhãn ViTextVQA trong tập train cũng 93% chữ thường.
- Ở giả thuyết thứ ba, crop ngẫu nhiên cũng sửa được 19/153 câu, nên một phần của con số 54 là do chỉ cần thử thêm một lần đọc khác.
- Các tiêu chí này viết khi đã biết một số kết quả tổng, nên chỉ có giá trị mô tả.

### 7.1. Mẫu định tính: thế mạnh và điểm yếu của từng nhánh

Em trích 50 câu dev theo 10 kiểu đúng/sai, chọn ngẫu nhiên có seed, kèm ảnh, hộp crop và câu trả lời của từng nhánh trong [phụ lục](Bao_cao_Tuan_7_Phu_luc_mau.md). Bảng dưới tóm tắt; số liệu lấy trên toàn dev, các mẫu chỉ để minh họa.

*Bảng 11. Thế mạnh và điểm yếu quan sát được*

| Cách can thiệp | Mạnh (số liệu toàn dev) | Yếu (số liệu toàn dev) | Thấy trong các mẫu đã xem |
|---|---|---|---|
| Thêm điểm ảnh (B1a) | VisR-Bench 62,2 so với 51,0 | ViTextVQA 66,3 so với 66,7; TextVQA chỉ hơn 0,7 điểm (ảnh nhỏ) | Tra đúng dòng bảng, phân biệt một chữ cái (13, 15) |
| Crop HAVC (C4, C5) | Cao nhất ở ViTextVQA (74,3) và VisR-Bench (64,5). So với model gốc: C5 sửa 114 câu, làm hỏng 36 | Cần thêm một lượt lấy attention | Đọc được chữ, logo nhỏ (13, 50). Lấy nhầm mục liền kề, sai một chữ viết tay (31, 32) |
| Crop ViCrop (C3) | Ngang C5 ở TextVQA và DocVQA | VisR-Bench 55,8; hộp chỉ phủ 39% vùng đáp án | Cắt mất tiêu đề hoặc chữ số (35, 36); đôi khi khoanh đúng khi C5 không (40) |
| LoRA (C7 v2) | TextVQA 82,3 so với 75,3, phần lớn nhờ cách trả lời. So với model gốc: sửa 108 câu | Làm hỏng 62 câu; ViTextVQA không hơn model gốc; dừng sớm ở câu liệt kê | Chọn đúng câu chữ cần lấy (22, 23). Trả lời cụt, bỏ ý, mất chữ số (25, 27, 28); có mẫu sai dấu (24), chưa kết luận được trên toàn dev |
| Mọi nhánh đều sai | – | 122 câu | Chữ viết tay, chữ rất nhỏ cần đúng dấu, tra ô trong bảng dày (6, 7, 9) |

Điểm đáng chú ý: model nhận cả ảnh gốc lẫn crop, nên hộp crop đặt sai chỗ không nhất thiết làm sai (mẫu 1, 4).

![Mẫu 36](img/mau_tuan_7/36.jpg)

*Hình 4. Mẫu 36. Hộp C3 (cam) cắt mất chữ số 1 nên trả lời "20K"; hộp C5 (xanh) giữ đủ "120K".*

![Mẫu 28](img/mau_tuan_7/28.jpg)

*Hình 5. Mẫu 28. Model gốc và các nhánh crop đọc đủ tên sách; cả ba nhánh LoRA dừng ở "lãnh đạo kiệt xuất".*

## 8. Độ tin cậy của judge và nhãn

- **Judge tái lập được nhưng không hoàn toàn nhất quán.** Mỗi lượt chấm lại 50 câu mẫu đều trùng 50/50. Tuy vậy, trong 688 nhóm câu trả lời chỉ khác nhau ở chữ hoa/thường, đánh số hoặc dấu câu, có 32 nhóm (4,7%) bị chấm khác nhau. LoRA đổi chữ hoa/thường và độ dài một cách có hệ thống, nên nhiễu này ảnh hưởng tới so sánh LoRA với B0.
- **Ảnh hưởng lớn nhất ở TextVQA.** Trong 33 câu C7 v2 và B0 bị chấm khác nhau, 17 câu có hai câu trả lời chỉ khác cách viết, hoặc câu này nằm trong câu kia và cùng chứa (hay cùng không chứa) đáp án; 14/17 câu nghiêng về C7 v2. Bỏ các câu này, mức tăng giảm từ 7,0 xuống 3,5 điểm. Đây là cách lọc rộng, cần người xem lại từng câu.
- **Phát hiện một đáp án chuẩn sai dấu:** "phân vùng" phải là "phần vùng" theo ảnh gốc. Đã sửa nhãn (câu thuộc dev), ghi log và chấm judge lại (24/12). 9 phán quyết đổi từ sai thành đúng, đều của adapter LoRA. Mọi nhánh đều viết đúng "phần vùng", nhưng với nhãn sai dấu judge cho qua ở model gốc, các nhánh crop và một số adapter (trong đó có C7 v1 bước 829) mà không cho qua ở 9 adapter kia. Đây là một ví dụ judge không nhất quán; một câu hỏi không đủ để kết luận judge thiên lệch với LoRA. Các bảng trong báo cáo dùng phán quyết mới; hai lựa chọn cấu hình (s = 0,45 cho C3, LoRA v2 cho test) không đổi.
- **Chấm mù để kiểm judge:** trang chấm đã sẵn sàng (83 mục), chưa chấm. Phần dự kiến kiểm các câu C4 và C5 bị chấm ngược nhau không có câu nào, vì judge chấm hai nhánh giống hệt nhau ở cả 168 câu đáp án ngắn. Em thay bằng 30 cặp B0 với C5 và B0 với C7 v2, đã ghi vào scope trước khi chấm.
- **So sánh chính C5 vs C4:** vẫn dự kiến ra kết quả âm trên test, vì bản đồ attention của hai nhánh gần như trùng nhau (Spearman 0,99–1,00).

## 9. Nhánh ghép crop và LoRA: kết quả âm

C5 và C7 v2 đúng ở những câu khác nhau: trên VisR-Bench, 42 câu chỉ C5 đúng và 28 câu chỉ C7 v2 đúng; trên ViTextVQA là 41 và 18. Nếu lần nào cũng chọn được câu đúng thì đạt 75,7 ở VisR-Bench và 80,3 ở ViTextVQA. Đây là trần lý thuyết.

Em khai báo trước một cách chọn không dùng đáp án (nhánh H): model gốc chấm xác suất hai câu trả lời, lấy câu có xác suất trung bình mỗi token cao hơn. Tiêu chí đưa vào test: trên dev hơn C5 ít nhất 2 điểm ở trung bình hai bộ tiếng Việt.

*Bảng 12. Nhánh ghép trên dev (judge đúng, %)*

| | TextVQA | DocVQA | ViTextVQA | VisR-Bench |
|---|---|---|---|---|
| C5 | 79,3 | 90,7 | 74,3 | 64,5 |
| C7 v2 | 82,3 | 89,3 | 66,7 | 59,0 |
| **H (ghép)** | 79,3 | 88,7 | 72,0 | 64,9 |
| Trần lý thuyết | 88,3 | 93,7 | 80,3 | 75,7 |
| H chọn C7 v2 (số câu / số câu hai đáp án khác nhau) | 20/250 | 26/63 | 13/280 | 22/227 |
| Chọn đúng khi chỉ một câu trả lời đúng | 18/45 | 7/22 | 34/59 | 43/70 |

- **Không đạt tiêu chí:** trung bình tiếng Việt H thấp hơn C5 0,97 điểm. H không được đưa vào test.
- **H còn kém hơn việc không ghép:** gộp bốn bộ, khi chỉ một trong hai câu đúng thì H chọn đúng 102/196 câu, còn luôn lấy C5 thì đúng 114/196.
- **Kiểm định H so với C5** (McNemar chính xác, chưa hiệu chỉnh; số câu chỉ H đúng / chỉ C5 đúng): ViTextVQA 0/7 (p = 0,016), VisR-Bench 5/4 (p = 1,0), gộp 12/24 (p = 0,065).
- **Nó thiên hẳn về C5.** Có thể vì C5 là câu do chính model gốc sinh ra, còn LoRA viết chữ thường và ngắn hơn; giới hạn này em đã ghi khi khai báo.
- Em không đổi quy tắc chọn sau khi thấy kết quả. Trần lý thuyết chưa tách được phần bù trừ thật giữa hai cách với nhiễu (judge, khác cách viết, may rủi khi có thêm một lần đọc). Nếu làm tiếp với một cách chọn khác, em để lại cho khóa luận.

## 10. Hạn chế

- Mọi số là trên dev, chưa hiệu chỉnh đa so sánh. Công thức, số bước và việc chọn v2 đều dựa trên chính dev này, nên điểm dev của C7 v2 lạc quan hơn thực tế.
- Tỉ lệ đáp án dài trong v2 được chọn sau khi xem thống kê độ dài đáp án của dev.
- VisR-Bench dev chỉ có 8 tài liệu, một tài liệu chiếm 103/251 câu.
- Siêu tham số LoRA (r, α, lr) không được dò; chưa có đối chứng 12 layer ngẫu nhiên cho C6.
- Phần lớn dữ liệu train không phải trang tài liệu hành chính; phần sách tin học là nhãn LLM chỉ được duyệt mẫu.
- C4, C5 và C3 dùng hai hàm lấy hộp khác nhau (mục 6). Với C3, em chưa có kết quả kiểm tái lập B0 của phiên chạy trong gói tải về.

## 11. Việc tiếp theo

*Bảng 13. Việc tiếp theo, theo thứ tự*

| Việc | Sản phẩm |
|---|---|
| Chấm mù 83 mục | Mức đồng ý giữa người và judge |
| Chạy Vintern-1B (đã có trong scope) và Vintern-3B-beta làm mốc tham chiếu: kiểm ảnh train của Vintern có trùng dev/test không, chốt cấu hình trên dev và khai báo trước khi chạy test | Điểm Vintern với cùng câu hỏi, prompt và judge; không nằm trong so sánh chính |
| Rà nhãn test, chỉ nhìn ảnh và nhãn, không nhìn câu trả lời của model | Nhãn test đã rà |
| Chốt và khai báo cấu hình cuối; chạy test một lần cho mọi nhánh; kiểm định | Bảng kết quả chính thức |
| Viết báo cáo đồ án | Báo cáo ĐA2 |

**Xin ý kiến GVHD:**
1. Em đã đổi dữ liệu train sau khi thấy kết quả dev của vòng 1 (mục 5), khác với cam kết trong thư xin ý kiến; phần trang dày chữ vì thế còn 22% thay vì khoảng 38% như RQ4 đã ghi. Em báo cáo cả hai vòng và chỉ kết luận trên test. Thầy/cô có đồng ý với cách làm này và với việc sửa con số trong RQ4 không ạ?
2. Em đã chạy thử nhánh ghép crop và LoRA trên dev như một phân tích phụ, ngoài các nhánh đã duyệt (mục 9). Kết quả âm nên không đưa vào test; em báo để thầy/cô biết.
3. Em đề xuất dừng thêm thí nghiệm cải thiện điểm trong ĐA2 để tập trung chạy test và viết báo cáo. Thầy/cô thấy có hợp lý không ạ?

---

Ghi chú: phụ lục và Hình 4–5 dựng bằng `python -X utf8 -m src.eval.sample_gallery`. Số chọn C7 v2, số chọn đúng ở Bảng 12 và quyết định về nhánh ghép từ `results/H_hybrid/dev_decision.json`. Bảng 3–7, 9, 11, các dòng điểm của Bảng 12, số nhóm judge không nhất quán và Hình 1–3 tái lập bằng `python -X utf8 -m src.eval.week7_report_stats`. Bảng 1–2 từ `train_config.json` của từng lượt train. Bảng 8 từ `results/lora_v2_selection.json` và scope mục 8.1. Số đo dừng sớm từ `results/lora_probe/tf_summary.json`; phân tích theo tài liệu từ `results/stats/lora_v2_cluster.json`; Bảng 10 từ `results/analysis/case_atlas/summary.json`. Diễn giải chi tiết của hai vòng LoRA ở `docs/LoRA_v2_ghi_chu.md`.

<!-- attention-gallery -->

## Phụ lục hình: bản đồ attention của C3 và C5 trên 72 câu

Mỗi thẻ gồm câu hỏi, đáp án chuẩn, hai bản đồ attention (đỏ), hộp crop (xanh dương), vùng chứa đáp án (xanh lá, nét đứt; chỉ VisR-Bench có) và câu trả lời của từng nhánh. Thanh xanh là judge chấm đúng, đỏ là sai.

Mỗi bộ 18 câu dev (A01–A24 là đợt 1, từ A25 là đợt 2), tỉ lệ 6 chỉ C5 đúng, 6 chỉ C3 đúng, 3 cả hai đúng, 3 cả hai sai; riêng DocVQA đã hết câu hai nhánh khác nhau chưa dùng nên có 2 chỉ C5 đúng, 2 chỉ C3 đúng, 3 cả hai đúng, 11 cả hai sai. Chọn ngẫu nhiên có seed. **Tỉ lệ giữa các kiểu là cố định khi chọn, không phản ánh tỉ lệ trên toàn dev** (Bảng 9). Câu trả lời dài được rút gọn bằng dấu …; judge chấm trên câu đầy đủ. Câu có ảnh chứa thông tin cá nhân hoặc nội dung nhạy cảm được thay bằng câu kế tiếp.

| Mẫu | Bộ | Câu hỏi | C3 | C5 |
|---|---|---|---|---|
| [A01](#a01) | TextVQA | who makes the green jerseys? | ❌ | ✅ |
| [A02](#a02) | TextVQA | how much is the food? | ❌ | ✅ |
| [A03](#a03) | TextVQA | what color is the text pie? | ✅ | ❌ |
| [A04](#a04) | TextVQA | what does alltop stand for? | ✅ | ❌ |
| [A05](#a05) | TextVQA | what is the gold coin worth? | ✅ | ✅ |
| [A06](#a06) | TextVQA | this on e man statue? | ❌ | ❌ |
| [A07](#a07) | DocVQA | Which heart association's logo is given? | ❌ | ✅ |
| [A08](#a08) | DocVQA | Who is the chairman of the committee for the period 1956-57? | ❌ | ✅ |
| [A09](#a09) | DocVQA | What is the issue at the top of the pyramid? | ✅ | ❌ |
| [A10](#a10) | DocVQA | How many schools were represented by one student each? | ✅ | ❌ |
| [A11](#a11) | DocVQA | What percentage of deaths of indians in 1951-53 period were caused by heart diseases? | ✅ | ✅ |
| [A12](#a12) | DocVQA | What is the title of the document ? | ❌ | ❌ |
| [A13](#a13) | ViTextVQA | mọi người đang đứng ở bàn nào ? | ❌ | ✅ |
| [A14](#a14) | ViTextVQA | tấm bảng góc trên bên trái là của nơi nào ? | ❌ | ✅ |
| [A15](#a15) | ViTextVQA | gian hàng phía trước bên phải bán các sản phẩm gì ? | ✅ | ❌ |
| [A16](#a16) | ViTextVQA | bịch bánh này là bịch bánh gì ? | ✅ | ❌ |
| [A17](#a17) | ViTextVQA | cuốn sách này do nhà xuất bản nào xuất bản ? | ✅ | ✅ |
| [A18](#a18) | ViTextVQA | theo bức hình ngày lễ gì đang diễn ra ? | ❌ | ❌ |
| [A19](#a19) | VisR-Bench | Chương trình khuyến mại 'XUAN EN TAI LOC EN - 100% CAO TRUNG NGAY' được thực hiện vào th… | ❌ | ✅ |
| [A20](#a20) | VisR-Bench | Lợi ích của máy dập gọn nhẹ là gì? | ❌ | ✅ |
| [A21](#a21) | VisR-Bench | Phụ huynh làm gì để nắm tình hình của học sinh tại trường? | ✅ | ❌ |
| [A22](#a22) | VisR-Bench | Quy định nào thay thế Thông tư 204/2015/TT-BTC? | ✅ | ❌ |
| [A23](#a23) | VisR-Bench | Điều 24 đề cập đến việc cung cấp gì? | ✅ | ✅ |
| [A24](#a24) | VisR-Bench | Những loại pin nào nên dùng cho khóa? | ❌ | ❌ |
| [A25](#a25) | TextVQA | what is the number on the last player in blue? | ❌ | ✅ |
| [A26](#a26) | TextVQA | do these people play for hwt? | ❌ | ✅ |
| [A27](#a27) | TextVQA | what tv is sponsor there? | ❌ | ✅ |
| [A28](#a28) | TextVQA | what is the number at the top of the phone? | ❌ | ✅ |
| [A29](#a29) | TextVQA | what words are on the rim of the seal / emblem? | ✅ | ❌ |
| [A30](#a30) | TextVQA | whose name is shown? | ✅ | ❌ |
| [A31](#a31) | TextVQA | what is the brand? | ✅ | ❌ |
| [A32](#a32) | TextVQA | who are the blue jays playing? | ✅ | ❌ |
| [A33](#a33) | TextVQA | what brand is this computer monitor? | ✅ | ✅ |
| [A34](#a34) | TextVQA | who does this page seem to be about? | ✅ | ✅ |
| [A35](#a35) | TextVQA | what is the sign being advertised? | ❌ | ❌ |
| [A36](#a36) | TextVQA | who is the author of all these books? | ❌ | ❌ |
| [A37](#a37) | DocVQA | What is the title given in the document? | ✅ | ✅ |
| [A38](#a38) | DocVQA | What ist he PAGEID mentioned at the top? | ✅ | ✅ |
| [A39](#a39) | DocVQA | How many points are there in the notice? | ❌ | ❌ |
| [A40](#a40) | DocVQA | When is the Summary Of the Week? | ❌ | ❌ |
| [A41](#a41) | DocVQA | what is the sub-title given at the top left of the document? | ❌ | ❌ |
| [A42](#a42) | DocVQA | What is the percentage of Bilateral edema of male children between 15-19 years? | ❌ | ❌ |
| [A43](#a43) | DocVQA | Among the cost estimated for personnel what is the highest amount? | ❌ | ❌ |
| [A44](#a44) | DocVQA | What is the name of the city stamped on the newsletter? | ❌ | ❌ |
| [A45](#a45) | DocVQA | What does the third bar from the left represent? | ❌ | ❌ |
| [A46](#a46) | DocVQA | Is the promotion overlay a coupon or a name generation piece? | ❌ | ❌ |
| [A47](#a47) | DocVQA | Who is the admin assistant? | ❌ | ❌ |
| [A48](#a48) | DocVQA | What is the date on the ‘form’? | ❌ | ❌ |
| [A49](#a49) | ViTextVQA | lương mai là địa điểm nào ? | ❌ | ✅ |
| [A50](#a50) | ViTextVQA | tấm băng rôn trong ảnh sử dụng cho dịp gì ? | ❌ | ✅ |
| [A51](#a51) | ViTextVQA | triển lãm quốc tế được tổ chức tại đâu ? | ❌ | ✅ |
| [A52](#a52) | ViTextVQA | số điện thoại của cửa hàng trong ảnh là gì ? | ❌ | ✅ |
| [A53](#a53) | ViTextVQA | bơ sáp đến từ đâu ? | ✅ | ❌ |
| [A54](#a54) | ViTextVQA | trạm xăng dầu thuộc công ty nào ? | ✅ | ❌ |
| [A55](#a55) | ViTextVQA | cửa hàng bên trái tên là gì ? | ✅ | ❌ |
| [A56](#a56) | ViTextVQA | đây là đâu ? | ✅ | ❌ |
| [A57](#a57) | ViTextVQA | bức ảnh có nguồn từ đâu ? | ✅ | ✅ |
| [A58](#a58) | ViTextVQA | các điều phối bán hàng được tuyển phải có nghiệp vụ gì ? | ✅ | ✅ |
| [A59](#a59) | ViTextVQA | bức hình được lấy từ nguồn báo nào ? | ❌ | ❌ |
| [A60](#a60) | ViTextVQA | số nhà này là bao nhiêu ? | ❌ | ❌ |
| [A61](#a61) | VisR-Bench | Điều kiện để áp dụng thuế suất nhập khẩu ưu đãi đặc biệt theo Hiệp định UKVFTA là gì? | ❌ | ✅ |
| [A62](#a62) | VisR-Bench | Những tổ chức nào phải tham gia họp định kỳ với CSCCDV khi tượng? | ❌ | ✅ |
| [A63](#a63) | VisR-Bench | So giai nhat gồm phần thưởng nào? | ❌ | ✅ |
| [A64](#a64) | VisR-Bench | Khi nào CSCCDV phải lập bản tin dự báo bổ sung (TAF AMD)? | ❌ | ✅ |
| [A65](#a65) | VisR-Bench | Những yếu tố khí tượng nào cần được đo lường liên tục tại cảng hàng không quốc tế? | ✅ | ❌ |
| [A66](#a66) | VisR-Bench | Hệ thống CSCCDV khí tượng hàng không dân dụng Việt Nam bao gồm những gì? | ✅ | ❌ |
| [A67](#a67) | VisR-Bench | Các phương thức cung cấp dịch vụ khí tượng tại cảng hàng không quốc tế gồm những gì? | ✅ | ❌ |
| [A68](#a68) | VisR-Bench | Ban tin canh bao gio dut tang thap duoc lap nhu the nao? | ✅ | ❌ |
| [A69](#a69) | VisR-Bench | Thời điểm nào xác định thu nhập để tính thuế TNDN? | ✅ | ✅ |
| [A70](#a70) | VisR-Bench | CSCCDV cần tổ chức theo dõi liên tục điều kiện thời tiết ở đâu? | ✅ | ✅ |
| [A71](#a71) | VisR-Bench | Điều gì tạo nên sự khác biệt trong trường hợp dập thành truyền với may ép đạp 2500 tấn? | ❌ | ❌ |
| [A72](#a72) | VisR-Bench | Quầy tư vấn hỗ trợ gì cho trẻ em có yếu tố nước ngoài? | ❌ | ❌ |

### TextVQA

<a id="a01"></a>

![A01: Chỉ C5 đúng](img/attn_tuan_7/A01.jpg)

<sub>qid: textvqa_38647</sub>

<a id="a02"></a>

![A02: Chỉ C5 đúng](img/attn_tuan_7/A02.jpg)

<sub>qid: textvqa_36893</sub>

<a id="a03"></a>

![A03: Chỉ C3 đúng](img/attn_tuan_7/A03.jpg)

<sub>qid: textvqa_38041</sub>

<a id="a04"></a>

![A04: Chỉ C3 đúng](img/attn_tuan_7/A04.jpg)

<sub>qid: textvqa_39294</sub>

<a id="a05"></a>

![A05: Cả hai đúng](img/attn_tuan_7/A05.jpg)

<sub>qid: textvqa_34648</sub>

<a id="a06"></a>

![A06: Cả hai sai](img/attn_tuan_7/A06.jpg)

<sub>qid: textvqa_38554</sub>

### DocVQA

<a id="a07"></a>

![A07: Chỉ C5 đúng](img/attn_tuan_7/A07.jpg)

<sub>qid: docvqa_64927</sub>

<a id="a08"></a>

![A08: Chỉ C5 đúng](img/attn_tuan_7/A08.jpg)

<sub>qid: docvqa_61756</sub>

<a id="a09"></a>

![A09: Chỉ C3 đúng](img/attn_tuan_7/A09.jpg)

<sub>qid: docvqa_4461</sub>

<a id="a10"></a>

![A10: Chỉ C3 đúng](img/attn_tuan_7/A10.jpg)

<sub>qid: docvqa_25387</sub>

<a id="a11"></a>

![A11: Cả hai đúng](img/attn_tuan_7/A11.jpg)

<sub>qid: docvqa_64931</sub>

<a id="a12"></a>

![A12: Cả hai sai](img/attn_tuan_7/A12.jpg)

<sub>qid: docvqa_18733</sub>

### ViTextVQA

<a id="a13"></a>

![A13: Chỉ C5 đúng](img/attn_tuan_7/A13.jpg)

<sub>qid: vitextvqa_19929</sub>

<a id="a14"></a>

![A14: Chỉ C5 đúng](img/attn_tuan_7/A14.jpg)

<sub>qid: vitextvqa_23663</sub>

<a id="a15"></a>

![A15: Chỉ C3 đúng](img/attn_tuan_7/A15.jpg)

<sub>qid: vitextvqa_788</sub>

<a id="a16"></a>

![A16: Chỉ C3 đúng](img/attn_tuan_7/A16.jpg)

<sub>qid: vitextvqa_18220</sub>

<a id="a17"></a>

![A17: Cả hai đúng](img/attn_tuan_7/A17.jpg)

<sub>qid: vitextvqa_24877</sub>

<a id="a18"></a>

![A18: Cả hai sai](img/attn_tuan_7/A18.jpg)

<sub>qid: vitextvqa_25755</sub>

### VisR-Bench

<a id="a19"></a>

![A19: Chỉ C5 đúng](img/attn_tuan_7/A19.jpg)

<sub>qid: 939060208f76fb5bda354d5a46b7980e_p2_v6</sub>

<a id="a20"></a>

![A20: Chỉ C5 đúng](img/attn_tuan_7/A20.jpg)

<sub>qid: 4d7e1420bcc5167e36ef372aa8f2c813_p2_v6</sub>

<a id="a21"></a>

![A21: Chỉ C3 đúng](img/attn_tuan_7/A21.jpg)

<sub>qid: 0148f888c390bc3f904b558a736105a1_p11_v15</sub>

<a id="a22"></a>

![A22: Chỉ C3 đúng](img/attn_tuan_7/A22.jpg)

<sub>qid: 45ce2a7723986470bb8bebf85fe4e7cb_p9_v28</sub>

<a id="a23"></a>

![A23: Cả hai đúng](img/attn_tuan_7/A23.jpg)

<sub>qid: 04520097db669156861e11f50b026e22_p18_v55</sub>

<a id="a24"></a>

![A24: Cả hai sai](img/attn_tuan_7/A24.jpg)

<sub>qid: 1225fe01034696face7a22142703a29c_p3_v11</sub>

### TextVQA (đợt 2)

<a id="a25"></a>

![A25: Chỉ C5 đúng](img/attn_tuan_7/A25.jpg)

<sub>qid: textvqa_37883</sub>

<a id="a26"></a>

![A26: Chỉ C5 đúng](img/attn_tuan_7/A26.jpg)

<sub>qid: textvqa_36123</sub>

<a id="a27"></a>

![A27: Chỉ C5 đúng](img/attn_tuan_7/A27.jpg)

<sub>qid: textvqa_39379</sub>

<a id="a28"></a>

![A28: Chỉ C5 đúng](img/attn_tuan_7/A28.jpg)

<sub>qid: textvqa_35927</sub>

<a id="a29"></a>

![A29: Chỉ C3 đúng](img/attn_tuan_7/A29.jpg)

<sub>qid: textvqa_34808</sub>

<a id="a30"></a>

![A30: Chỉ C3 đúng](img/attn_tuan_7/A30.jpg)

<sub>qid: textvqa_37435</sub>

<a id="a31"></a>

![A31: Chỉ C3 đúng](img/attn_tuan_7/A31.jpg)

<sub>qid: textvqa_38826</sub>

<a id="a32"></a>

![A32: Chỉ C3 đúng](img/attn_tuan_7/A32.jpg)

<sub>qid: textvqa_36821</sub>

<a id="a33"></a>

![A33: Cả hai đúng](img/attn_tuan_7/A33.jpg)

<sub>qid: textvqa_38074</sub>

<a id="a34"></a>

![A34: Cả hai đúng](img/attn_tuan_7/A34.jpg)

<sub>qid: textvqa_36715</sub>

<a id="a35"></a>

![A35: Cả hai sai](img/attn_tuan_7/A35.jpg)

<sub>qid: textvqa_39455</sub>

<a id="a36"></a>

![A36: Cả hai sai](img/attn_tuan_7/A36.jpg)

<sub>qid: textvqa_36839</sub>

### DocVQA (đợt 2)

<a id="a37"></a>

![A37: Cả hai đúng](img/attn_tuan_7/A37.jpg)

<sub>qid: docvqa_60447</sub>

<a id="a38"></a>

![A38: Cả hai đúng](img/attn_tuan_7/A38.jpg)

<sub>qid: docvqa_1982</sub>

<a id="a39"></a>

![A39: Cả hai sai](img/attn_tuan_7/A39.jpg)

<sub>qid: docvqa_59627</sub>

<a id="a40"></a>

![A40: Cả hai sai](img/attn_tuan_7/A40.jpg)

<sub>qid: docvqa_30236</sub>

<a id="a41"></a>

![A41: Cả hai sai](img/attn_tuan_7/A41.jpg)

<sub>qid: docvqa_64989</sub>

<a id="a42"></a>

![A42: Cả hai sai](img/attn_tuan_7/A42.jpg)

<sub>qid: docvqa_36309</sub>

<a id="a43"></a>

![A43: Cả hai sai](img/attn_tuan_7/A43.jpg)

<sub>qid: docvqa_47973</sub>

<a id="a44"></a>

![A44: Cả hai sai](img/attn_tuan_7/A44.jpg)

<sub>qid: docvqa_59480</sub>

<a id="a45"></a>

![A45: Cả hai sai](img/attn_tuan_7/A45.jpg)

<sub>qid: docvqa_56366</sub>

<a id="a46"></a>

![A46: Cả hai sai](img/attn_tuan_7/A46.jpg)

<sub>qid: docvqa_53842</sub>

<a id="a47"></a>

![A47: Cả hai sai](img/attn_tuan_7/A47.jpg)

<sub>qid: docvqa_64167</sub>

<a id="a48"></a>

![A48: Cả hai sai](img/attn_tuan_7/A48.jpg)

<sub>qid: docvqa_51601</sub>

### ViTextVQA (đợt 2)

<a id="a49"></a>

![A49: Chỉ C5 đúng](img/attn_tuan_7/A49.jpg)

<sub>qid: vitextvqa_9121</sub>

<a id="a50"></a>

![A50: Chỉ C5 đúng](img/attn_tuan_7/A50.jpg)

<sub>qid: vitextvqa_30570</sub>

<a id="a51"></a>

![A51: Chỉ C5 đúng](img/attn_tuan_7/A51.jpg)

<sub>qid: vitextvqa_45700</sub>

<a id="a52"></a>

![A52: Chỉ C5 đúng](img/attn_tuan_7/A52.jpg)

<sub>qid: vitextvqa_38519</sub>

<a id="a53"></a>

![A53: Chỉ C3 đúng](img/attn_tuan_7/A53.jpg)

<sub>qid: vitextvqa_39721</sub>

<a id="a54"></a>

![A54: Chỉ C3 đúng](img/attn_tuan_7/A54.jpg)

<sub>qid: vitextvqa_42303</sub>

<a id="a55"></a>

![A55: Chỉ C3 đúng](img/attn_tuan_7/A55.jpg)

<sub>qid: vitextvqa_28645</sub>

<a id="a56"></a>

![A56: Chỉ C3 đúng](img/attn_tuan_7/A56.jpg)

<sub>qid: vitextvqa_23030</sub>

<a id="a57"></a>

![A57: Cả hai đúng](img/attn_tuan_7/A57.jpg)

<sub>qid: vitextvqa_44976</sub>

<a id="a58"></a>

![A58: Cả hai đúng](img/attn_tuan_7/A58.jpg)

<sub>qid: vitextvqa_41190</sub>

<a id="a59"></a>

![A59: Cả hai sai](img/attn_tuan_7/A59.jpg)

<sub>qid: vitextvqa_40316</sub>

<a id="a60"></a>

![A60: Cả hai sai](img/attn_tuan_7/A60.jpg)

<sub>qid: vitextvqa_21608</sub>

### VisR-Bench (đợt 2)

<a id="a61"></a>

![A61: Chỉ C5 đúng](img/attn_tuan_7/A61.jpg)

<sub>qid: 45ce2a7723986470bb8bebf85fe4e7cb_p6_v18</sub>

<a id="a62"></a>

![A62: Chỉ C5 đúng](img/attn_tuan_7/A62.jpg)

<sub>qid: 04520097db669156861e11f50b026e22_p24_v72</sub>

<a id="a63"></a>

![A63: Chỉ C5 đúng](img/attn_tuan_7/A63.jpg)

<sub>qid: 939060208f76fb5bda354d5a46b7980e_p7_v21</sub>

<a id="a64"></a>

![A64: Chỉ C5 đúng](img/attn_tuan_7/A64.jpg)

<sub>qid: 04520097db669156861e11f50b026e22_p11_v35</sub>

<a id="a65"></a>

![A65: Chỉ C3 đúng](img/attn_tuan_7/A65.jpg)

<sub>qid: 04520097db669156861e11f50b026e22_p25_v74</sub>

<a id="a66"></a>

![A66: Chỉ C3 đúng](img/attn_tuan_7/A66.jpg)

<sub>qid: 04520097db669156861e11f50b026e22_p34_v99</sub>

<a id="a67"></a>

![A67: Chỉ C3 đúng](img/attn_tuan_7/A67.jpg)

<sub>qid: 04520097db669156861e11f50b026e22_p19_v57</sub>

<a id="a68"></a>

![A68: Chỉ C3 đúng](img/attn_tuan_7/A68.jpg)

<sub>qid: 04520097db669156861e11f50b026e22_p13_v39</sub>

<a id="a69"></a>

![A69: Cả hai đúng](img/attn_tuan_7/A69.jpg)

<sub>qid: 45ce2a7723986470bb8bebf85fe4e7cb_p4_v13</sub>

<a id="a70"></a>

![A70: Cả hai đúng](img/attn_tuan_7/A70.jpg)

<sub>qid: 04520097db669156861e11f50b026e22_p35_v101</sub>

<a id="a71"></a>

![A71: Cả hai sai](img/attn_tuan_7/A71.jpg)

<sub>qid: 4d7e1420bcc5167e36ef372aa8f2c813_p1_v5</sub>

<a id="a72"></a>

![A72: Cả hai sai](img/attn_tuan_7/A72.jpg)

<sub>qid: 0148f888c390bc3f904b558a736105a1_p13_v19</sub>

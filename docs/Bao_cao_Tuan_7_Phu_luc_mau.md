# Phụ lục báo cáo tuần 7: 50 mẫu dev so câu trả lời giữa các thí nghiệm

## Đánh giá rút ra

Số liệu trên dev (chưa chạy test), % judge chấm đúng; số trong ngoặc là mẫu minh họa ở dưới.

### Điểm mạnh và điểm yếu của từng phương pháp

| Phương pháp | Điểm mạnh | Điểm yếu |
|---|---|---|
| **B1a** (gấp đôi điểm ảnh) | VisR-Bench 62,2 so với 51,0 của model gốc; tra đúng dòng bảng, phân biệt một chữ cái (13, 15) | Không giúp ViTextVQA (66,3 so với 66,7); TextVQA chỉ hơn 0,7 điểm |
| **R** (crop ngẫu nhiên, đối chứng) | TextVQA và ViTextVQA vẫn hơn model gốc (78,0; 70,0): chỉ thêm một lần đọc đã có lợi | Gần như không giúp VisR-Bench (52,2); hộp chỉ phủ 30% vùng đáp án |
| **C3** (ViCrop) | Ngang HAVC ở TextVQA (79,3) và DocVQA (90,3) | Kém ở tiếng Việt (ViTextVQA 69,3; VisR-Bench 55,8); hộp phủ 39% vùng đáp án, hay cắt mất tiêu đề, chữ số (35, 36) |
| **C4, C5** (HAVC) | Cao nhất ở ViTextVQA (74,3) và VisR-Bench (64,5); C5 sửa 114 câu, làm hỏng 36; đọc được chữ, logo nhỏ (13, 50) | Cần thêm một lượt lấy attention; yếu ở chữ viết tay (32), lấy nhầm mục liền kề (31); chẩn đoán bằng tiếng Việt (C5) không hơn tiếng Anh (C4) |
| **C6 v1** (LoRA 12 layer) | TextVQA 82,3 so với 75,3; ít tham số hơn C7 ba lần | ViTextVQA 63,0 và VisR-Bench 50,6, không hơn model gốc (66,7; 51,0); câu liệt kê 23,2 so với 31,9, dừng sớm ở 48% số câu; gộp bốn bộ sửa 90 câu, làm hỏng 77 |
| **C6 v2** | TextVQA 81,7 so với 75,3; VisR-Bench 53,8, hơn v1 (50,6); ít tham số hơn C7 ba lần | ViTextVQA 62,0, thấp hơn model gốc (66,7); thấp hơn C7 v2 (19 so với 53 câu) |
| **C7 v1** (LoRA 36 layer) | TextVQA cao nhất (83,3), phần lớn nhờ cách trả lời | Trả lời quá ngắn: câu liệt kê 26,1 so với 31,9; dừng sớm ở 46% số câu |
| **C7 v2** | VisR-Bench 59,0 so với 51,0; sửa 108 câu, làm hỏng 62 | ViTextVQA chỉ bằng model gốc; vẫn dừng sớm ở 25% số câu liệt kê; cụt, bỏ ý, mất chữ số (25, 27, 28); thấp hơn C5 ở tiếng Việt |
| **H** (ghép C5 và C7 v2) | VisR-Bench 64,9, ngang C5 | ViTextVQA 72,0, thấp hơn C5 (74,3); gần như luôn chọn câu của C5 |

### Nhận xét chung

- **Phần lớn câu không phụ thuộc cách can thiệp:** trong 1.151 câu dev, 642 câu mọi nhánh đúng và 122 câu mọi nhánh sai.
- **Câu khó chung:** chữ viết tay, chữ rất nhỏ cần đúng dấu, tra ô trong bảng dày (mẫu 6, 7, 9).
- **Vòng 2 hơn vòng 1:** C7 có 62 câu chỉ v2 đúng, 40 câu chỉ v1 đúng.
- **Crop và LoRA đúng ở những câu khác nhau,** nhưng cách ghép đã thử (H) không hơn C5.
- **Judge và nhãn còn nhiễu:** 4,7% nhóm câu trả lời gần giống nhau bị chấm khác; một số mẫu cần xem lại (08, 12, 16, 30, 33, 46).

**Cách đọc.** Ảnh bên trái là cả trang (hoặc cả ảnh): khung **cam** là crop của C3, khung **xanh dương** là crop của C5, khung **xanh lá nét đứt** là vùng chứa đáp án (chỉ VisR-Bench có). Ảnh bên phải là phóng to vùng đáp án (VisR-Bench) hoặc vùng crop của C5 (ba bộ còn lại). ✓/✗ là phán quyết của judge. C4 gần như trùng C5 nên không liệt kê riêng.

**Cách chọn.** Mẫu được lấy theo 10 kiểu đúng/sai, chọn ngẫu nhiên có seed trong từng kiểu, xoay vòng qua 4 bộ. Đã loại trước: câu đang nằm trong bộ chấm mù, câu vừa sửa nhãn, và cặp câu trả lời thực chất giống nhau nhưng bị judge chấm khác. Một câu có ảnh mang nội dung chính trị nhạy cảm được thay bằng câu kế tiếp. **50 mẫu này để minh họa, không đại diện cho tỉ lệ**: hãy xem số câu của từng kiểu trên toàn dev (1.151 câu) ở bảng dưới. Các kiểu chồng lên nhau nên tổng không bằng 1.151.

| Kiểu | Mẫu ở đây | Trên toàn dev | TextVQA | DocVQA | ViTextVQA | VisR-Bench |
|---|---|---|---|---|---|---|
| Mọi nhánh đều đúng | 4 | 642 | 201 | 241 | 136 | 64 |
| Mọi nhánh đều sai | 5 | 122 | 26 | 11 | 41 | 44 |
| Crop (C5) đúng, LoRA (C7 v2) và model gốc sai | 7 | 63 | 13 | 9 | 16 | 25 |
| LoRA (C7 v2) đúng, crop (C5) và model gốc sai | 7 | 57 | 20 | 6 | 12 | 19 |
| Model gốc đúng, LoRA (C7 v2) làm sai | 6 | 62 | 6 | 6 | 28 | 22 |
| Model gốc đúng, crop (C5) làm sai | 5 | 36 | 8 | 5 | 9 | 14 |
| HAVC (C5) đúng, ViCrop (C3) sai | 5 | 86 | 12 | 6 | 30 | 38 |
| ViCrop (C3) đúng, HAVC (C5) sai | 3 | 48 | 12 | 5 | 15 | 16 |
| LoRA vòng 2 đúng, vòng 1 sai | 4 | 62 | 4 | 5 | 21 | 32 |
| C6 v2 và C7 v2 cho kết quả khác nhau | 4 | 72 | 8 | 7 | 24 | 33 |

## Mọi nhánh đều đúng (4 trong 642 câu)

### Mẫu 01 · TextVQA

![Mẫu 01](img/mau_tuan_7/01.jpg)

**Câu hỏi:** what page number is on the left?  
**Đáp án chuẩn:** 70

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | 70 |
| B1a (nhiều điểm ảnh) | ✓ | 70 |
| R (crop ngẫu nhiên) | ✓ | 70 |
| C3 (ViCrop) | ✓ | 70 |
| C5 (HAVC) | ✓ | 70 |
| C6 v2 (LoRA 12 layer) | ✓ | 70 |
| C7 v1 (LoRA) | ✓ | 70 |
| C7 v2 (LoRA) | ✓ | 70 |

**Nhận xét:** Số trang nhỏ ở góc dưới nhưng mọi nhánh đều đọc được. Hộp C3 nằm ở trang bên phải, không chứa đáp án, mà C3 vẫn đúng vì model còn nhận ảnh gốc.

<sub>qid: textvqa_38724</sub>

### Mẫu 02 · DocVQA

![Mẫu 02](img/mau_tuan_7/02.jpg)

**Câu hỏi:** What is the name of the hotel?  
**Đáp án chuẩn:** Hotel St. Regis ; Hotel St. Regis.

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Hotel St-Regis |
| B1a (nhiều điểm ảnh) | ✓ | Hotel St-Regis |
| R (crop ngẫu nhiên) | ✓ | Hotel St-Regis |
| C3 (ViCrop) | ✓ | Hotel St-Regis |
| C5 (HAVC) | ✓ | Hotel St-Regis |
| C6 v2 (LoRA 12 layer) | ✓ | Hotel St-Regis |
| C7 v1 (LoRA) | ✓ | Hotel St-Regis |
| C7 v2 (LoRA) | ✓ | Hotel St-Regis |

**Nhận xét:** Tên khách sạn in to: bài dễ, không can thiệp nào cần thiết.

<sub>qid: docvqa_64589</sub>

### Mẫu 03 · ViTextVQA

![Mẫu 03](img/mau_tuan_7/03.jpg)

**Câu hỏi:** dòng chữ màu cam trong ảnh là gì ?  
**Đáp án chuẩn:** sunday in hoi an

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Sunday in Hoi An |
| B1a (nhiều điểm ảnh) | ✓ | Sunday in Hoi An |
| R (crop ngẫu nhiên) | ✓ | Sunday in Hoi An |
| C3 (ViCrop) | ✓ | Sunday in Hoi An |
| C5 (HAVC) | ✓ | Sunday in Hoi An |
| C6 v2 (LoRA 12 layer) | ✓ | sunday in hoi an |
| C7 v1 (LoRA) | ✓ | sunday in hoi an |
| C7 v2 (LoRA) | ✓ | sunday in hoi an |

**Nhận xét:** Chữ to, mọi nhánh đúng. Khác biệt duy nhất: ba nhánh LoRA viết toàn chữ thường theo kiểu nhãn train.

<sub>qid: vitextvqa_34666</sub>

### Mẫu 04 · VisR-Bench

![Mẫu 04](img/mau_tuan_7/04.jpg)

**Câu hỏi:** Những thông tin khí tượng bổ sung gồm những gì?  
**Đáp án chuẩn:** Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; Bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; Thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; Khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; Các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; Bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; Thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; Khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; Các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay. |
| B1a (nhiều điểm ảnh) | ✓ | Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; Bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; Thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; Khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; Các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay. |
| R (crop ngẫu nhiên) | ✓ | Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; Bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; Thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; Khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; Các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay. |
| C3 (ViCrop) | ✓ | Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; Bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; Thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; Khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; Các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay. |
| C5 (HAVC) | ✓ | Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; Bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; Thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; Khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; Các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay. |
| C6 v2 (LoRA 12 layer) | ✓ | Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; Bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; Thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; Khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; Các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay |
| C7 v1 (LoRA) | ✓ | Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; Bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; Thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; Khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; Các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay |
| C7 v2 (LoRA) | ✓ | Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay |
| O (crop đúng vùng đáp án) | ✓ | Bản tin thời tiết METAR, SPECI cho cảng hàng không, sân bay dự định đến; Bản tin dự báo thời tiết TAF, TAF AMD, hoặc dự báo TREND cho cảng hàng không, sân bay đến; Thông báo SIGMET, tin tức về xoáy thuận nhiệt đới, tro bụi núi lửa; Khuyến cáo về khả năng tàu bay gặp thời tiết nguy hiểm trong khu vực cất cánh lấy độ cao như nhiễu động sóng núi, mây liên kết, giông, mưa rào, mưa đá, gió mạnh, gió giật, lốc; Các tin tức về hiện tượng thời tiết nguy hiểm trên đường bay. |

*Đo được:* hộp phủ vùng đáp án: C3 86%, C5 28%, crop ngẫu nhiên 82%; số từ trả lời: đáp án chuẩn 100, B0 100, C7 v1 100, C7 v2 100.

**Nhận xét:** Đáp án liệt kê 100 từ, chữ rõ: LoRA chép đủ, không bị cụt. Hộp C5 chỉ phủ 28% vùng đáp án mà vẫn đúng.

<sub>qid: 04520097db669156861e11f50b026e22_p21_v64</sub>

## Mọi nhánh đều sai (5 trong 122 câu)

### Mẫu 05 · VisR-Bench

![Mẫu 05](img/mau_tuan_7/05.jpg)

**Câu hỏi:** Hệ thống thông tin nội mạng nào cần được thiết lập cho thông tin khí tượng?  
**Đáp án chuẩn:** Thiết lập hệ thống thông tin nối mạng để truy cập các tin tức khí tượng trực quan như ảnh ra đa, ảnh mây vệ tinh khí tượng, bản đồ gió và nhiệt độ trên cao; các tin tức thời tiết trong khu vực và nơi khác có liên quan.

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | 1. Trạm thông tin AFTN thuộc CSCCDV thông tin, dẫn đường, giám sát có trách nhiệm bảo đảm kỹ thuật cho công ghép nối quốc tế, đường truyền và thiết bị khai thác; / 2. CSCCDV khí tượng tại cảng hàng không quốc tế, CSCCDV cảnh báo thời tiết trong vùng trời Việt Nam và phần vùng thông báo bay trên biển quốc tế do Việt Nam quản lý có địa chỉ AFTN đầu cuối độc lập và chịu trách nhiệm bảo đảm kỹ thuật cho thiết bị khai thác đầu cuối. |
| B1a (nhiều điểm ảnh) | ✗ | 1. Phương tiện thông tin liên lạc trao đổi số liệu OPMET quốc tế là mạng AFTN. / 2. Trạm thông tin AFTN thuộc CSCCDV thông tin, dẫn đường, giám sát có trách nhiệm bảo đảm kỹ thuật cho công ghép nối quốc tế, đường truyền và thiết bị khai thác. |
| R (crop ngẫu nhiên) | ✗ | 1. Trạm thông tin AFTN thuộc CSCCDV thông tin, dẫn đường, giám sát có trách nhiệm bảo đảm kỹ thuật cho công ghép nối quốc tế, đường truyền và thiết bị khai thác; / 2. CSCCDV khí tượng tại cảng hàng không quốc tế, CSCCDV cảnh báo thời tiết trong vùng trời Việt Nam và phần vùng thông báo bay trên biển quốc tế do Việt Nam quản lý có địa chỉ AFTN đầu cuối độc lập và chịu trách nhiệm bảo đảm kỹ thuật cho thiết bị khai thác đầu cuối. |
| C3 (ViCrop) | ✗ | 1. Trạm thông tin AFTN thuộc CSCCDV thông tin, dẫn đường, giám sát có trách nhiệm bảo đảm kỹ thuật cho công ghép nối quốc tế, đường truyền và thiết bị khai thác; / 2. CSCCDV khí tượng tại cảng hàng không quốc tế, CSCCDV cảnh báo thời tiết trong vùng trời Việt Nam và phần vùng thông báo bay trên biển quốc tế do Việt Nam quản lý có địa chỉ AFTN đầu cuối độc lập và chịu trách nhiệm bảo đảm kỹ thuật cho thiết bị khai thác đầu cuối. |
| C5 (HAVC) | ✗ | Điều 39. Đảm bảo phương tiện thông tin liên lạc để thuyết trình, tư vấn và cung cấp hồ sơ khí tượng. |
| C6 v2 (LoRA 12 layer) | ✗ | hệ thống thông tin nối mạng |
| C7 v1 (LoRA) | ✗ | hệ thống thông tin nối mạng |
| C7 v2 (LoRA) | ✗ | hệ thống thông tin nối mạng |
| O (crop đúng vùng đáp án) | ✗ | Điều 39. Đảm bảo phương tiện thông tin liên lạc để thuyết trình, tư vấn và cung cấp hồ sơ khí tượng |

*Đo được:* hộp phủ vùng đáp án: C3 11%, C5 100%, crop ngẫu nhiên 66%; số từ trả lời: đáp án chuẩn 50, B0 91, C7 v1 6, C7 v2 6.

**Nhận xét:** Câu hỏi khó hiểu. LoRA trả lời cụt 6 từ, chỉ lặp lại cụm trong câu hỏi. Các nhánh còn lại lấy nhầm đoạn bên cạnh. C5 và O phủ đúng vùng nhưng trả lời bằng tiêu đề Điều 39 ngay dưới đó.

<sub>qid: 04520097db669156861e11f50b026e22_p28_v82</sub>

### Mẫu 06 · ViTextVQA

![Mẫu 06](img/mau_tuan_7/06.jpg)

**Câu hỏi:** khẩu hiệu của vtcnews là gì ?  
**Đáp án chuẩn:** hơi thở cuộc sống

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Hội thảo cuộc sống |
| B1a (nhiều điểm ảnh) | ✗ | Hội thảo cuộc sống |
| R (crop ngẫu nhiên) | ✗ | Hải thao cuộc sống |
| C3 (ViCrop) | ✗ | Hội thọ cuộc sống |
| C5 (HAVC) | ✗ | Hội thọ cuộc sống |
| C6 v2 (LoRA 12 layer) | ✗ | hội thê cuộc sống |
| C7 v1 (LoRA) | ✗ | hội thọ cuộc sống |
| C7 v2 (LoRA) | ✗ | hội thọ cuộc sống |

*Đo được:* chỉ sai ở dấu, bị chấm sai: C3, C5, C7 v1, C7 v2.

**Nhận xét:** Khẩu hiệu rất nhỏ ở góc ảnh. Nhiều nhánh đọc gần đúng mặt chữ nhưng sai dấu ("hội thọ" thay vì "hơi thở"). Thêm điểm ảnh và crop đều chưa đủ.

<sub>qid: vitextvqa_46545</sub>

### Mẫu 07 · DocVQA

![Mẫu 07](img/mau_tuan_7/07.jpg)

**Câu hỏi:** To whom is it addressed?  
**Đáp án chuẩn:** Dr. & Mrs. William J. Darby

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Dr. & Mrs. William J. Darley |
| B1a (nhiều điểm ảnh) | ✗ | Dr. & Mrs. William J. Darley |
| R (crop ngẫu nhiên) | ✗ | Dr. & Mrs. William J. Darley |
| C3 (ViCrop) | ✗ | Dr. & Mrs. William J. Darley |
| C5 (HAVC) | ✗ | Dr. & Mrs. William J. Darley |
| C6 v2 (LoRA 12 layer) | ✗ | Dr. & Mrs. William J. Darley |
| C7 v1 (LoRA) | ✗ | Dr. & Mrs. William J. Darley |
| C7 v2 (LoRA) | ✗ | Dr. & Mrs. William J. Darley |

**Nhận xét:** Chữ viết tay: mọi nhánh cùng đọc "Darley". Cả hai hộp crop đều cắt mất họ người nhận, nên crop không giúp được.

<sub>qid: docvqa_59942</sub>

### Mẫu 08 · TextVQA

![Mẫu 08](img/mau_tuan_7/08.jpg)

**Câu hỏi:** what does his shirt say above number?  
**Đáp án chuẩn:** peachtree

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Reachtree Road Race |
| B1a (nhiều điểm ảnh) | ✗ | Reachtree Road Race |
| R (crop ngẫu nhiên) | ✗ | Reachtree Road Race |
| C3 (ViCrop) | ✗ | Reachtree Road Race |
| C5 (HAVC) | ✗ | Peachtree Road Race |
| C6 v2 (LoRA 12 layer) | ✗ | reachtree road race |
| C7 v1 (LoRA) | ✗ | reachtree road race |
| C7 v2 (LoRA) | ✗ | reachtree road race |

**Nhận xét:** Chỉ C5 đọc đúng chữ P ("Peachtree"). **Nghi judge chấm sai C5:** câu trả lời chứa đáp án chuẩn. Ba nhánh LoRA giữ nguyên lỗi "reachtree" của model gốc.

<sub>qid: textvqa_39282</sub>

### Mẫu 09 · VisR-Bench

![Mẫu 09](img/mau_tuan_7/09.jpg)

**Câu hỏi:** Khách hàng ở địa chỉ '42/20 KHU PHO DONG CHIEU, BinhDuong' đã trúng bao nhiêu giải?  
**Đáp án chuẩn:** 4

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | 18 |
| B1a (nhiều điểm ảnh) | ✗ | 1 giải |
| R (crop ngẫu nhiên) | ✗ | 1 |
| C3 (ViCrop) | ✗ | 1 |
| C5 (HAVC) | ✗ | 0 |
| C6 v2 (LoRA 12 layer) | ✗ | 1 |
| C7 v1 (LoRA) | ✗ | 1 giải 2 vé trúng |
| C7 v2 (LoRA) | ✗ | 1 |
| O (crop đúng vùng đáp án) | ✗ | 1 |

*Đo được:* hộp phủ vùng đáp án: C3 68%, C5 0%, crop ngẫu nhiên 0%; số từ trả lời: đáp án chuẩn 1, B0 1, C7 v1 5, C7 v2 1.

**Nhận xét:** Tra ô trong bảng dày: phải nối đúng hàng theo địa chỉ với cột tổng. Mọi nhánh sai, kể cả O được cắt đúng ô. Có thể khó ở việc nối hàng với cột hơn là ở độ phân giải.

<sub>qid: 939060208f76fb5bda354d5a46b7980e_p6_v20</sub>

## Crop (C5) đúng, LoRA (C7 v2) và model gốc sai (7 trong 63 câu)

### Mẫu 10 · TextVQA

![Mẫu 10](img/mau_tuan_7/10.jpg)

**Câu hỏi:** what color is listed on the mug?  
**Đáp án chuẩn:** black

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Columbian; espessato |
| B1a (nhiều điểm ảnh) | ✗ | Columbian; espessato |
| R (crop ngẫu nhiên) | ✗ | Columbian |
| C3 (ViCrop) | ✗ | Columbian; espessato |
| C5 (HAVC) | ✓ | black |
| C6 v2 (LoRA 12 layer) | ✗ | columbian |
| C7 v1 (LoRA) | ✗ | columbian |
| C7 v2 (LoRA) | ✗ | columbian |

**Nhận xét:** Model gốc hiểu "màu" thành tên loại cà phê ("Columbian"). Chỉ C5 trả lời "black". LoRA giữ đáp án của model gốc, chỉ đổi sang chữ thường.

<sub>qid: textvqa_38367</sub>

### Mẫu 11 · VisR-Bench

![Mẫu 11](img/mau_tuan_7/11.jpg)

**Câu hỏi:** Chương trình giáo dục của Destination Canada chú trọng vào việc phát triển kỹ năng gì?  
**Đáp án chuẩn:** kỹ năng đàm thoại; kỹ năng viết tiếng Anh

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Kỹ năng tiếng Anh, kỹ năng làm việc nhóm, kỹ năng giao tiếp và kỹ năng quản lý thời gian. |
| B1a (nhiều điểm ảnh) | ✗ | Kỹ năng tiếng Anh và kỹ năng viết tiếng Anh thông qua những buổi học chính thức cũng như những cơ hội lưu một cách thoải mái. |
| R (crop ngẫu nhiên) | ✓ | Kỹ năng đàm thoại và kỹ năng viết tiếng Anh. |
| C3 (ViCrop) | ✓ | Kỹ năng đàm thoại và kỹ năng viết tiếng Anh. |
| C5 (HAVC) | ✓ | Kỹ năng đàm thoại và kỹ năng viết tiếng Anh thông qua những buổi học chính thức cũng như những cơ hội giao lưu một cách thoải mái. |
| C6 v2 (LoRA 12 layer) | ✗ | tiếng Anh |
| C7 v1 (LoRA) | ✓ | kỹ năng đàm thoại và kỹ năng viết tiếng Anh thông qua những buổi học chính thức cũng như những cơ hội giao lưu trực tuyến |
| C7 v2 (LoRA) | ✗ | kỹ năng tiếng Anh |
| O (crop đúng vùng đáp án) | ✓ | Kỹ năng đàm thoại và kỹ năng viết tiếng Anh thông qua những buổi học chính thức cũng như những cơ hội giao lưu một cách thoải mái. |

*Đo được:* hộp phủ vùng đáp án: C3 100%, C5 100%, crop ngẫu nhiên 100%; số từ trả lời: đáp án chuẩn 9, B0 20, C7 v1 26, C7 v2 4.

**Nhận xét:** B0 tự bịa một loạt kỹ năng chung chung. C3, C5 đúng, nhưng crop ngẫu nhiên cũng đúng, nên mẫu này không cho thấy attention chọn đúng chỗ. C6, C7 vòng 2 trả lời cụt.

<sub>qid: 5b4061b063061b24b157354229099206_p1_v4</sub>

### Mẫu 12 · ViTextVQA

![Mẫu 12](img/mau_tuan_7/12.jpg)

**Câu hỏi:** cửa hàng màu tím bên trái có tên là gì ?  
**Đáp án chuẩn:** yalin art shop

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | 雅琳木雕店 |
| B1a (nhiều điểm ảnh) | ✗ | 雅琳木雕店 |
| R (crop ngẫu nhiên) | ✗ | 雅琳木雕店 |
| C3 (ViCrop) | ✗ | 雅琳木雕店 |
| C5 (HAVC) | ✓ | Yalin Art Shop |
| C6 v2 (LoRA 12 layer) | ✗ | 雅琳木雕店 |
| C7 v1 (LoRA) | ✗ | 雅琳木雕店 |
| C7 v2 (LoRA) | ✗ | 雅琳木雕店 |

**Nhận xét:** Biển có hai dòng tiếng Trung và tiếng Anh. Chỉ C5 đọc dòng tiếng Anh. **Nên xem lại nhãn:** tên tiếng Trung trên cùng biển cũng là tên cửa hàng.

<sub>qid: vitextvqa_38552</sub>

### Mẫu 13 · DocVQA

![Mẫu 13](img/mau_tuan_7/13.jpg)

**Câu hỏi:** What is the name of the person who has completed the response code request?  
**Đáp án chuẩn:** Joyce Bagby

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Joyce Begby |
| B1a (nhiều điểm ảnh) | ✓ | Joyce Bagby |
| R (crop ngẫu nhiên) | ✗ | Joyce Begby |
| C3 (ViCrop) | ✗ | Joyce Begby |
| C5 (HAVC) | ✓ | Joyce Bagby |
| C6 v2 (LoRA 12 layer) | ✗ | Joyce Begby |
| C7 v1 (LoRA) | ✗ | Joyce Begby |
| C7 v2 (LoRA) | ✗ | Joyce Begby |

**Nhận xét:** Khác nhau đúng một chữ cái (Bagby và Begby). Chỉ B1a và C5 đúng, gợi ý đây là lỗi thiếu điểm ảnh. LoRA không sửa được.

<sub>qid: docvqa_6962</sub>

### Mẫu 14 · TextVQA

![Mẫu 14](img/mau_tuan_7/14.jpg)

**Câu hỏi:** what is written above the clock?  
**Đáp án chuẩn:** fish bros ; lish bros

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | EISH BROS |
| B1a (nhiều điểm ảnh) | ✗ | EISH BROS |
| R (crop ngẫu nhiên) | ✗ | LEISH BROS |
| C3 (ViCrop) | ✗ | EISH BROS |
| C5 (HAVC) | ✓ | LISH BROS |
| C6 v2 (LoRA 12 layer) | ✗ | leish bros |
| C7 v1 (LoRA) | ✗ | leish bros |
| C7 v2 (LoRA) | ✗ | leish bros |

**Nhận xét:** Chữ trên biển bị tróc sơn. C5 đọc "LISH" và được tính đúng vì nhãn chấp nhận "lish bros"; thực tế không nhánh nào đọc ra "FISH".

<sub>qid: textvqa_39586</sub>

### Mẫu 15 · VisR-Bench

![Mẫu 15](img/mau_tuan_7/15.jpg)

**Câu hỏi:** Địa chỉ của NT DUONG CHAU là gì?  
**Đáp án chuẩn:** 93/1 TRAN THAI TONG, P.15 HCM-TanBinh

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | NT DUONG CHAU là 88 DƯƠNG SỐ 4, P. 16, HCM-Govap. |
| B1a (nhiều điểm ảnh) | ✓ | 93/1 TRAN THAI TONG, P.15 HCM-TanBinh |
| R (crop ngẫu nhiên) | ✗ | NT DUONG CHAU |
| C3 (ViCrop) | ✗ | NT DUONG CHAU, P. 15 HCM-Tan Binh |
| C5 (HAVC) | ✓ | 93/1 TRAN THAI TONG, P.15 HCM-TanBinh |
| C6 v2 (LoRA 12 layer) | ✗ | 891 TRẦN THÀI TÔNG, P. 15, HCM-City-District10 |
| C7 v1 (LoRA) | ✗ | 15, HCM-Govap |
| C7 v2 (LoRA) | ✗ | 89 DƯƠNG SỐ 4, P. 16, HCM-Govap |
| O (crop đúng vùng đáp án) | ✓ | 93/1 TRAN THAI TONG, P. 15 HCM-TanBinh |

*Đo được:* hộp phủ vùng đáp án: C3 65%, C5 100%, crop ngẫu nhiên 0%; số từ trả lời: đáp án chuẩn 6, B0 11, C7 v1 2, C7 v2 7.

**Nhận xét:** Tra đúng dòng trong bảng địa chỉ: B1a, C5, O đúng; B0 và LoRA lấy nhầm dòng bên cạnh hoặc ghép sai. Đây là thế mạnh rõ của việc thêm điểm ảnh ở bảng dày.

<sub>qid: 939060208f76fb5bda354d5a46b7980e_p16_v49</sub>

### Mẫu 16 · ViTextVQA

![Mẫu 16](img/mau_tuan_7/16.jpg)

**Câu hỏi:** căn nhà cổ trong hình là bảo tàng gì ?  
**Đáp án chuẩn:** văn hóa dân gian hội an

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Bảo tàng Văn hóa dân gian Huế |
| B1a (nhiều điểm ảnh) | ✓ | Bảo tàng Văn hóa Dân gian Hội An |
| R (crop ngẫu nhiên) | ✓ | Bảo Tàng Văn Hóa Dân Gian Hội An |
| C3 (ViCrop) | ✓ | Bảo Tàng Văn Hóa Dân Gian Hội An |
| C5 (HAVC) | ✓ | Bảo Tàng Văn Hóa Dân Gian Hội An |
| C6 v2 (LoRA 12 layer) | ✗ | văn hóa dân gian hủi an |
| C7 v1 (LoRA) | ✓ | văn hóa dân gian hoi an |
| C7 v2 (LoRA) | ✗ | văn hóa dân gian hủi an |

*Đo được:* khác dấu nhưng vẫn được chấm đúng: C7 v1.

**Nhận xét:** Model gốc đoán "Huế" thay vì "Hội An". Thêm điểm ảnh hoặc crop (kể cả crop ngẫu nhiên) đều đúng. C6, C7 vòng 2 viết "hủi an", sai cả chữ lẫn dấu. **Judge không nhất quán:** C7 vòng 1 viết "hoi an" (mất dấu) vẫn được chấm đúng.

<sub>qid: vitextvqa_16108</sub>

## LoRA (C7 v2) đúng, crop (C5) và model gốc sai (7 trong 57 câu)

### Mẫu 17 · ViTextVQA

![Mẫu 17](img/mau_tuan_7/17.jpg)

**Câu hỏi:** ở siêu thị này có bán trái cây như thế nào ?  
**Đáp án chuẩn:** tăng đề kháng sức khỏe

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Trái cây được bày bán trong khu vực "Fruits & Vegetables" của siêu thị. |
| B1a (nhiều điểm ảnh) | ✗ | Trái cây được bày bán trong khu vực "Fruits & Vegetables" của siêu thị. |
| R (crop ngẫu nhiên) | ✗ | Trái cây được bày bán trong các khu vực riêng biệt với bảng giá và thông tin chi tiết về loại trái cây, giá cả, khuyến mãi. |
| C3 (ViCrop) | ✗ | Trái cây được bày bán trong siêu thị này bao gồm: - Trái cây tươi: như táo, cam, dưa hấu, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b回, dưa b |
| C5 (HAVC) | ✗ | Trái cây được bày bán trong các khu vực riêng biệt với các bảng thông tin về loại trái cây, giá cả và khuyến mãi. |
| C6 v2 (LoRA 12 layer) | ✗ | fruits & vegetables |
| C7 v1 (LoRA) | ✗ | trái cây tươi giá tốt |
| C7 v2 (LoRA) | ✓ | trái cây tăng sức đề kháng |

**Nhận xét:** LoRA vòng 2 lấy đúng dòng chữ trên biển quảng cáo; model gốc mô tả chung chung. C3 rơi vào vòng lặp ("dưa b…" liên tục). Câu hỏi mơ hồ.

<sub>qid: vitextvqa_12862</sub>

### Mẫu 18 · VisR-Bench

![Mẫu 18](img/mau_tuan_7/18.jpg)

**Câu hỏi:** Những thông tin nào được bao gồm trong bảng số liệu khí hậu hàng không?  
**Đáp án chuẩn:** Giá trị trung bình, cực đại, cực tiểu của các yếu tố khí tượng; Tần suất xuất hiện các hiện tượng thời tiết nguy hiểm đến hoạt động bay tại cảng hàng không, sân bay; Tần suất xuất hiện các giá trị xác định của một hay kết hợp hai hay nhiều yếu tố khí tượng; bảng khí hậu hàng không cảng hàng không, sân bay bao gồm các tin tức về gió mặt đất, mặt biển, tầm nhìn ngang, tầm nhìn đường cất hạ cánh, lượng, loại, độ cao chân mây, nhiệt độ không khí, nhiệt độ điểm sương, khí áp, các hiện tượng thời tiết, vị trí và thời gian xuất hiện của từng hiện tượng; bảng số liệu khí hậu hàng không bao gồm những thông tin cần thiết để thuận tiện cho việc tổng kết khí hậu

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | - Tần suất xuất hiện tầm nhìn ngang khí tượng/tầm nhìn đường cất hạ cánh và/hoặc độ cao của lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất của tầm nhìn dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất độ cao lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất xuất hiện đồng thời hướng và tốc độ gió trong khoảng giá trị quy định; / - Tần suất nhiệt độ bề mặt trong khoảng giá trị đã xác định là 5°C tại thời gian được chỉ rõ. |
| B1a (nhiều điểm ảnh) | ✗ | - Bảng số liệu và bảng tổng kết khí hậu của cảng hàng không, sân bay Việt Nam, đường bay, trong vùng trời Việt Nam và phần vùng thông báo bay trên biển quốc tế do Việt Nam quản lý; / - Tần suất xuất hiện tầm nhìn ngang và/hoặc độ cao của lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất xuất hiện đồng thời hướng và tốc độ gió trong khoảng giá trị quy định; / - Tần suất nhiệt độ bề mặt trong khoảng giá trị đã xác định là 5°C tại thời gian được chỉ rõ. |
| R (crop ngẫu nhiên) | ✗ | - Tần suất xuất hiện tầm nhìn ngang khí tượng/tầm nhìn đường cất hạ cánh và/hoặc độ cao của lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất của tầm nhìn dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất độ cao lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất xuất hiện đồng thời hướng và tốc độ gió trong khoảng giá trị quy định; / - Tần suất nhiệt độ bề mặt trong khoảng giá trị đã xác định là 5°C tại thời gian được chỉ rõ. |
| C3 (ViCrop) | ✗ | - Tần suất xuất hiện tầm nhìn ngang khí tượng/tầm nhìn đường cất hạ cánh và/hoặc độ cao của lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất của tầm nhìn dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất độ cao lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất xuất hiện đồng thời hướng và tốc độ gió trong khoảng giá trị quy định; / - Tần suất nhiệt độ bề mặt trong khoảng giá trị đã xác định là 5°C tại thời gian được chỉ rõ. |
| C5 (HAVC) | ✗ | - Tần suất xuất hiện tầm nhìn ngang khí tượng/tầm nhìn đường cất hạ cánh và/hoặc độ cao của lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất của tầm nhìn dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất độ cao lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất xuất hiện đồng thời hướng và tốc độ gió trong khoảng giá trị quy định; / - Tần suất nhiệt độ bề mặt trong khoảng giá trị đã xác định là 5°C tại thời gian được chỉ rõ. |
| C6 v2 (LoRA 12 layer) | ✓ | Giá trị trung bình, cực đại, cực tiểu của các yếu tố khí tượng; tần suất xuất hiện các hiện tượng thời tiết nguy hiểm đến hoạt động bay tại cảng hàng không, sân bay; tần suất xuất hiện các giá trị xác định của một hay kết hợp hai hay nhiều yếu tố khí tượng; bảng khí hậu hàng không cảng hàng không, sân bay bao gồm các tin tức về gió mặt đất, mặt biển, tầm nhìn ngang, tầm nhìn đường cắt hạ cánh, lượng, loại, độ cao chân mây, nhiệt độ không khí, nhiệt độ điểm sương, khí áp, các hiện tượng thời tiết, vị trí và thời gian xuất hiện của từng hiện tượng; bảng số liệu khí hậu hàng không bao gồm những thông tin cần thiết để thuận tiện cho việc tổng kết khí hậu |
| C7 v1 (LoRA) | ✗ | tần suất xuất hiện tầm nhìn ngang khí tượng/làm nhìn đường cất hạ cánh và/hoặc độ cao của lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; tần suất của tầm nhìn dưới giá trị quy định tại thời gian được chỉ rõ; tần suất độ cao lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; tần suất xuất hiện đồng thời hướng và tốc độ gió trong khoảng giá trị quy định; tần suất nhiệt độ bề mặt trong khoảng giá trị đã xác định là 5°C tại thời gian được chỉ rõ |
| C7 v2 (LoRA) | ✓ | Giá trị trung bình, cực đại, cực tiểu của các yếu tố khí tượng; tần suất xuất hiện các hiện tượng thời tiết nguy hiểm đến hoạt động bay tại cảng hàng không, sân bay; tần suất xuất hiện các giá trị xác định của một hay kết hợp hai hay nhiều yếu tố khí tượng; bảng khí hậu hàng không cảng hàng không, sân bay bao gồm các tin tức về gió mặt đất, mặt biển, tầm nhìn ngang, tầm nhìn đường cắt hạ cánh, lượng, loại, độ cao chân mây, nhiệt độ không khí, nhiệt độ điểm sương, khí áp, các hiện tượng thời tiết, vị trí và thời gian xuất hiện của từng hiện tượng; bảng số liệu khí hậu hàng không bao gồm những thông tin cần thiết để thuận tiện cho việc tổng kết khí hậu |
| O (crop đúng vùng đáp án) | ✗ | - Tần suất xuất hiện tầm nhìn ngang khí tượng/tầm nhìn đường cất hạ cánh và/hoặc độ cao của lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất của tầm nhìn dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất độ cao lớp mây thấp nhất có lượng mây BKN hoặc OVC ở mức dưới giá trị quy định tại thời gian được chỉ rõ; / - Tần suất xuất hiện đồng thời hướng và tốc độ gió trong khoảng giá trị quy định; / - Tần suất nhiệt độ bề mặt trong khoảng giá trị đã xác định là 5°C tại thời gian được chỉ rõ. |

*Đo được:* hộp phủ vùng đáp án: C3 4%, C5 22%, crop ngẫu nhiên 21%; số từ trả lời: đáp án chuẩn 141, B0 127, C7 v1 122, C7 v2 141; khác dấu nhưng vẫn được chấm đúng: C6 v2, C7 v2.

**Nhận xét:** Trang có hai danh sách gần giống nhau, đáp án nằm ở hai chỗ xa nhau. Chỉ C6, C7 vòng 2 chọn đúng danh sách; cả hai hộp crop gần như trượt vùng đáp án.

<sub>qid: 04520097db669156861e11f50b026e22_p16_v49</sub>

### Mẫu 19 · TextVQA

![Mẫu 19](img/mau_tuan_7/19.jpg)

**Câu hỏi:** what key has letters in a blue box?  
**Đáp án chuẩn:** fn

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | F12 |
| B1a (nhiều điểm ảnh) | ✗ | F12 |
| R (crop ngẫu nhiên) | ✗ | F12 |
| C3 (ViCrop) | ✗ | F10 |
| C5 (HAVC) | ✗ | F10 |
| C6 v2 (LoRA 12 layer) | ✓ | fn |
| C7 v1 (LoRA) | ✓ | fn |
| C7 v2 (LoRA) | ✓ | fn |

**Nhận xét:** C5 cắt trúng phím FN nhưng vẫn trả lời "F10" (các phím F có biểu tượng màu xanh). Ba nhánh LoRA trả lời đúng "fn".

<sub>qid: textvqa_37422</sub>

### Mẫu 20 · DocVQA

![Mẫu 20](img/mau_tuan_7/20.jpg)

**Câu hỏi:** Is this a pre-sleeved promotion?  
**Đáp án chuẩn:** No

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Yes |
| B1a (nhiều điểm ảnh) | ✗ | Yes |
| R (crop ngẫu nhiên) | ✗ | Yes |
| C3 (ViCrop) | ✗ | Yes |
| C5 (HAVC) | ✗ | Yes |
| C6 v2 (LoRA 12 layer) | ✗ | Yes |
| C7 v1 (LoRA) | ✓ | No |
| C7 v2 (LoRA) | ✓ | No |

**Nhận xét:** Ô đánh dấu Yes/No: model gốc và crop nói "Yes", C7 nói "No". Câu hai lựa chọn, một mẫu không cho biết LoRA đọc đúng ô hay đổi thói quen trả lời.

<sub>qid: docvqa_53099</sub>

### Mẫu 21 · ViTextVQA

![Mẫu 21](img/mau_tuan_7/21.jpg)

**Câu hỏi:** tấm hình này nói đến gì ?  
**Đáp án chuẩn:** tìm việc

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Tài liệu này nói đến việc thanh toán bằng thẻ tín dụng hoặc thẻ ghi nợ. |
| B1a (nhiều điểm ảnh) | ✗ | Tài liệu này nói đến việc làm việc trong lĩnh vực bán hàng hoặc phục vụ khách hàng tại một cửa hàng hoặc quán ăn. |
| R (crop ngẫu nhiên) | ✗ | Tài liệu này nói đến việc thanh toán bằng thẻ tín dụng hoặc thẻ ghi nợ. |
| C3 (ViCrop) | ✗ | Chứng minh thư, thẻ tín dụng, thẻ ghi nợ, thẻ thanh toán, thẻ ATM, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội địa, thẻ tín dụng quốc tế, thẻ tín dụng nội đị […còn nữa] |
| C5 (HAVC) | ✗ | Tài liệu này nói đến việc thanh toán bằng thẻ tín dụng hoặc thẻ ghi nợ. |
| C6 v2 (LoRA 12 layer) | ✓ | 365 tìm việc |
| C7 v1 (LoRA) | ✓ | 365 tìm việc |
| C7 v2 (LoRA) | ✓ | 365 tìm việc |

**Nhận xét:** Câu trả lời là logo "365 Tìm việc" mờ ở góc. Ba nhánh LoRA lấy đúng chữ đó; model gốc và các nhánh crop tả cảnh thanh toán. Có thể LoRA đã quen trả lời bằng chữ in trên ảnh. C3 rơi vào vòng lặp.

<sub>qid: vitextvqa_13261</sub>

### Mẫu 22 · VisR-Bench

![Mẫu 22](img/mau_tuan_7/22.jpg)

**Câu hỏi:** Doanh nghiệp cần làm gì để tham gia cung cấp dịch vụ khí tượng?  
**Đáp án chuẩn:** gửi đến Cục Hàng không Việt Nam hồ sơ đề nghị cấp Giấy phép khai thác CSCCDV khí tượng

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | 1. Có tổ chức bộ máy cung cấp dịch vụ khí tượng phù hợp; / 2. Có đủ hệ thống kỹ thuật, trang bị, thiết bị khí tượng, phương tiện thông tin liên lạc; có giấy phép khai thác; / 3. Nhân viên khí tượng đủ về số lượng và có giấy phép nhân viên hàng không phù hợp; / 4. Có đủ tài liệu hướng dẫn khai thác. |
| B1a (nhiều điểm ảnh) | ✗ | 1. Đơn đề nghị cấp Giấy phép khai thác CSCCDV khí tượng bao gồm các thông tin: tên, địa chỉ doanh nghiệp tham gia cung cấp dịch vụ khí tượng đề nghị cấp; tên, địa chỉ của CSCCDV khí tượng; mục đích, phạm vi, phương thức cung cấp dịch vụ khí tượng; / 2. Báo cáo về tổ chức bộ máy, cơ sở hạ tầng, hệ thống kỹ thuật, trang bị, thiết bị; / 3. Danh sách nhân viên khí tượng, hệ thống kỹ thuật, thiết bị được cấp giấy phép; / 4. Hệ thống tài liệu hướng dẫn khai thác; / 5. Biên lai hoặc giấy tờ xác nhận việc nộp lệ phí. |
| R (crop ngẫu nhiên) | ✗ | 1. Có tổ chức bộ máy cung cấp dịch vụ khí tượng phù hợp; / 2. Có đủ hệ thống kỹ thuật, trang bị, thiết bị khí tượng, phương tiện thông tin liên lạc; có giấy phép khai thác; / 3. Nhân viên khí tượng đủ về số lượng và có giấy phép nhân viên hàng không phù hợp; / 4. Có đủ tài liệu hướng dẫn khai thác. |
| C3 (ViCrop) | ✗ | 1. Có tổ chức bộ máy cung cấp dịch vụ khí tượng phù hợp; / 2. Có đủ hệ thống kỹ thuật, trang bị, thiết bị khí tượng, phương tiện thông tin liên lạc; có giấy phép khai thác; / 3. Nhân viên khí tượng đủ về số lượng và có giấy phép nhân viên hàng không phù hợp; / 4. Có đủ tài liệu hướng dẫn khai thác. |
| C5 (HAVC) | ✗ | Để tham gia cung cấp dịch vụ khí tượng, doanh nghiệp cần làm theo các bước sau: / 1. Đơn đề nghị cấp Giấy phép khai thác CSCCDV khí tượng bao gồm: / - Tên, địa chỉ doanh nghiệp tham gia cung cấp dịch vụ khí tượng đề nghị cấp; / - Tên, địa chỉ của CSCCDV khí tượng; / - Mục đích, phạm vi, phương thức cung cấp dịch vụ khí tượng; / - Báo cáo về tổ chức bộ máy, cơ sở hạ tầng, hệ thống kỹ thuật, trang bị, thiết bị; / - Danh sách nhân viên khí tượng, hệ thống kỹ thuật, thiết bị được cấp giấy phép; / - Hệ thống tài liệu hướng dẫn khai thác; / - Biên lai hoặc giấy tờ xác nhận việc nộp lệ phí. / 2. Trong thời hạn 30 ngày kể từ ngày nhận đủ hồ sơ, Cục Hàng không Việt Nam thẩm định hồ sơ, kiểm tra thực tế tại cơ sở và quyết định việc cấp Giấy phép khai thác CSCCDV khí tượng. Trong trường hợp từ chối đơn đề nghị thì phải thông báo bằng văn bản cho người đề nghị. |
| C6 v2 (LoRA 12 layer) | ✓ | 3. Doanh nghiệp tham gia cung cấp dịch vụ khí tượng phải gửi đến Cục Hàng không Việt Nam hồ sơ đề nghị cấp Giấy phép khai thác CSCCDV khí tượng, bao gồm các tài liệu sau đây: |
| C7 v1 (LoRA) | ✓ | gửi đến Cục Hàng không Việt Nam hồ sơ đề nghị cấp Giấy phép khai thác CSCCDV khí tượng |
| C7 v2 (LoRA) | ✓ | Doanh nghiệp tham gia cung cấp dịch vụ khí tượng phải gửi đến Cục Hàng không Việt Nam hồ sơ đề nghị cấp Giấy phép khai thác CSCCDV khí tượng, bao gồm các tài liệu sau đây: |
| O (crop đúng vùng đáp án) | ✗ | Đoàn đề nghị cấp Giấy phép khai thác CSCCDV khí tượng bao gồm các thông tin: tên, địa chỉ doanh nghiệp tham gia cung cấp dịch vụ khí tượng đề nghị cấp; tên, địa chỉ của CSCCDV khí tượng; mục đích, phạm vi, phương thức cung cấp dịch vụ khí tượng; báo cáo về tổ chức bộ máy, cơ sở hạ tầng, hệ thống kỹ thuật, trang bị, thiết bị; danh sách nhân viên khí tượng, hệ thống kỹ thuật, thiết bị được cấp giấy phép; hệ thống tài liệu hướng dẫn khai thác; biên lai hoặc giấy tờ xác nhận việc nộp lệ phí. |

*Đo được:* hộp phủ vùng đáp án: C3 0%, C5 16%, crop ngẫu nhiên 0%; số từ trả lời: đáp án chuẩn 19, B0 66, C7 v1 19, C7 v2 37.

**Nhận xét:** Model gốc, R và C3 liệt kê điều kiện cấp phép (nhầm mục). LoRA chỉ đúng câu "gửi hồ sơ đề nghị cấp Giấy phép". Cả hai hộp crop đều trượt.

<sub>qid: 04520097db669156861e11f50b026e22_p31_v91</sub>

### Mẫu 23 · TextVQA

![Mẫu 23](img/mau_tuan_7/23.jpg)

**Câu hỏi:** its a xerox machine?  
**Đáp án chuẩn:** no

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Razer Blade |
| B1a (nhiều điểm ảnh) | ✗ | Razer Blade |
| R (crop ngẫu nhiên) | ✗ | Razer Blade |
| C3 (ViCrop) | ✗ | Razer Blade; Razer Blade |
| C5 (HAVC) | ✗ | Razer Blade; Razer Blade |
| C6 v2 (LoRA 12 layer) | ✓ | no |
| C7 v1 (LoRA) | ✓ | no |
| C7 v2 (LoRA) | ✓ | no |

**Nhận xét:** Model gốc trả lời "Razer Blade" (ngầm hiểu là không phải máy Xerox) và bị chấm sai. LoRA trả lời "no". Đây là khác biệt về cách trả lời, không phải về khả năng đọc.

<sub>qid: textvqa_38136</sub>

## Model gốc đúng, LoRA (C7 v2) làm sai (6 trong 62 câu)

### Mẫu 24 · ViTextVQA

![Mẫu 24](img/mau_tuan_7/24.jpg)

**Câu hỏi:** cửa hàng đầm đăng ký tên kinh doanh là gì ?  
**Đáp án chuẩn:** chảnh

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | ĐẦM CHẢNH |
| B1a (nhiều điểm ảnh) | ✓ | ĐẦM CHẢNH |
| R (crop ngẫu nhiên) | ✓ | ĐẦM CHẢNH |
| C3 (ViCrop) | ✓ | ĐẦM CHẢNH |
| C5 (HAVC) | ✓ | ĐẦM CHẢNH |
| C6 v2 (LoRA 12 layer) | ✓ | đầm chảnh |
| C7 v1 (LoRA) | ✓ | đầm chảnh |
| C7 v2 (LoRA) | ✗ | đầm chánh |

*Đo được:* chỉ sai ở dấu, bị chấm sai: C7 v2.

**Nhận xét:** C7 v2 sai dấu: viết "chánh" thay vì "chảnh" trên biển chữ to, trong khi model gốc đúng.

<sub>qid: vitextvqa_49138</sub>

### Mẫu 25 · TextVQA

![Mẫu 25](img/mau_tuan_7/25.jpg)

**Câu hỏi:** what numbers are written on the green sign?  
**Đáp án chuẩn:** 322

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | 322 |
| B1a (nhiều điểm ảnh) | ✓ | 322 |
| R (crop ngẫu nhiên) | ✗ | 32 |
| C3 (ViCrop) | ✓ | 322 |
| C5 (HAVC) | ✓ | 322 |
| C6 v2 (LoRA 12 layer) | ✗ | 32 |
| C7 v1 (LoRA) | ✗ | 32 |
| C7 v2 (LoRA) | ✗ | 32 |

**Nhận xét:** Số viết dọc "322": cả ba nhánh LoRA đọc thành "32", mất một chữ số. Crop ngẫu nhiên cũng mắc lỗi này.

<sub>qid: textvqa_35385</sub>

### Mẫu 26 · DocVQA

![Mẫu 26](img/mau_tuan_7/26.jpg)

**Câu hỏi:** What is written at the top left end of the ‘form’?  
**Đáp án chuẩn:** Sample # ; sample #

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Sample # |
| B1a (nhiều điểm ảnh) | ✓ | Sample # |
| R (crop ngẫu nhiên) | ✗ | REQUEST FORM |
| C3 (ViCrop) | ✗ | REQUEST FORM |
| C5 (HAVC) | ✗ | REQUEST FORM |
| C6 v2 (LoRA 12 layer) | ✗ | REQUEST FORM |
| C7 v1 (LoRA) | ✓ | Sample # |
| C7 v2 (LoRA) | ✗ | REQUEST FORM |

**Nhận xét:** Hỏi chữ ở góc trên bên trái. B0, B1a và C7 vòng 1 đúng; vòng 2 và cả ba loại crop trả lời tiêu đề giữa trang.

<sub>qid: docvqa_49120</sub>

### Mẫu 27 · VisR-Bench

![Mẫu 27](img/mau_tuan_7/27.jpg)

**Câu hỏi:** Những tài liệu nào cần thiết để gia hạn giấy phép lao động cho người lao động nước ngoài?  
**Đáp án chuẩn:** (1) Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLI Phụ lục I ban hành kèm theo Nghị định 152/2020/NĐ-CP; (2) 02 ảnh mầu (kích thước 4cm x 6cm, phông nền trắng, mặt nhìn thẳng, đầu để trần, không đeo kính màu), ảnh chụp không quá 06 tháng tính đến ngày nộp hồ sơ; (3) Giấy phép lao động còn thời hạn đã được cấp; (4) Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, trừ những trường hợp không phải xác định nhu cầu sử dụng người lao động nước ngoài; (5) Bản sao chứng thực hộ chiếu còn giá trị theo quy định của pháp luật; (6) Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng; (7) Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người sử dụng lao động theo nội dung giấy phép lao động đã được cấp

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | - Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLI Phụ lục 1 ban hành kèm theo Nghị định 152/2020/NĐ-CP; / - 02 ảnh mẫu (kích thước 4cm x 6cm, phông nền trắng, mặt nhìn thẳng, đầu đẽ Trần, không đeo kính màu), ảnh chụp không quá 06 tháng tính đến ngày nộp hồ sơ; / - Giấy phép lao động còn thời hạn đã được cấp; / - Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, trừ những trường hợp không phải xác định nhu cầu sử dụng người lao động nước ngoài; / - Bản sao chứng thực hộ chiếu còn giá trị theo quy định của pháp luật; / - Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng; / - Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người Sử dụng lao động theo nội dung giấy phép lao động đã được cấp; / - Giấy tờ quy định tại các  […còn nữa] |
| B1a (nhiều điểm ảnh) | ✓ | - Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLI Phụ lục I ban hành kèm theo Nghị định 152/2020/NĐ-CP; / - 02 ảnh mẫu (kích thước 4cm x 6cm, phông nền trắng, mặt nhìn thẳng, đầu đề trần, không đeo kính màu), ảnh chụp không quá 06 tháng tính đến ngày nộp hồ sơ; / - Giấy phép lao động còn thời hạn đã được cấp; / - Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, trừ những trường hợp không phải xác định nhu cầu sử dụng người lao động nước ngoài; / - Bản sao chứng thực hộ chiếu còn giá trị theo quy định của pháp luật; / - Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng; / - Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người Sử dụng lao động theo nội dung giấy phép lao động đã được cấp; / - Giấy tờ quy định tại các  […còn nữa] |
| R (crop ngẫu nhiên) | ✓ | - Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLI Phụ lục 1 ban hành kèm theo Nghị định 152/2020/NĐ-CP; / - 02 ảnh mẫu (kích thước 4cm x 6cm, phông nền trắng, mặt nhìn thẳng, đầu đê Trần, không đeo kính màu), ảnh chụp không quá 06 tháng tính đến ngày nộp hồ sơ; / - Giấy phép lao động còn thời hạn đã được cấp; / - Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, trừ những trường hợp không phải xác định nhu cầu sử dụng người lao động nước ngoài; / - Bản sao chứng thực hộ chiếu còn giá trị theo quy định của pháp luật; / - Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng; / - Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người Sử dụng lao động theo nội dung giấy phép lao động đã được cấp; / - Giấy tờ quy định tại các  […còn nữa] |
| C3 (ViCrop) | ✓ | - Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLI Phụ lục 1 ban hành kèm theo Nghị định 152/2020/NĐ-CP; / - 02 ảnh màu (kích thước 4cm x 6cm, phông nền trắng, mặt nhìn thẳng, đầu đẽ Trần, không đeo kính màu), ảnh chụp không quá 06 tháng tính đến ngày nộp hồ sơ; / - Giấy phép lao động còn thời hạn đã được cấp; / - Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, trừ những trường hợp không phải xác định nhu cầu sử dụng người lao động nước ngoài; / - Bản sao chứng thực hộ chiếu còn giá trị theo quy định của pháp luật; / - Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng; / - Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người sử dụng lao động theo nội dung giấy phép lao động đã được cấp; / - Giấy tờ quy định tại các  […còn nữa] |
| C5 (HAVC) | ✓ | - Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLI Phụ lục 1 ban hành kèm theo Nghị định 152/2020/NĐ-CP; / - 02 ảnh mẫu (kích thước 4cm x 6cm, phông nền trắng, mặt nhìn thẳng, đầu đẽ Trần, không đeo kính màu), ảnh chụp không quá 06 tháng tính đến ngày nộp hồ sơ; / - Giấy phép lao động còn thời hạn đã được cấp; / - Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, trừ những trường hợp không phải xác định nhu cầu sử dụng người lao động nước ngoài; / - Bản sao chứng thực hộ chiếu còn giá trị theo quy định của pháp luật; / - Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng; / - Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người Sử dụng lao động theo nội dung giấy phép lao động đã được cấp; |
| C6 v2 (LoRA 12 layer) | ✓ | Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLI Phụ lục 1 ban hành kèm theo Nghị định 152/2020/NĐ-CP; 02 ảnh mẫu (kích thước 4cm x 6cm, phông nền trắng, mặt nhìn thẳng, đầu đê Trần, không đeo kính màu), ảnh chụp không quá 06 tháng tính đến ngày nộp hồ sơ; Giấy phép lao động còn thời hạn đã được cấp; Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, trừ những trường hợp không phải xác định nhu cầu sử dụng người lao động nước ngoài; Bản sao chứng thực hộ chiếu còn giá trị theo quy định của pháp luật; Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng; Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người Sử dụng lao động theo nội dung giấy phép lao động đã được cấp; Giấy tờ quy định tại các điểm (3), (4), (6) và (7) nếu  […còn nữa] |
| C7 v1 (LoRA) | ✗ | Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLJ Phụ lục 1 ban hành kèm theo Nghị định 152/2020/NĐ-CP; Giấy phép lao động còn thời hạn đã được cấp; Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, trừ những trường hợp không phải xác định nhu cầu sử dụng người lao động nước ngoài; Bản sao chứng thực hộ chiếu còn giá trị theo quy định của pháp luật; Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng; Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người Sử dụng lao động theo nội dung giấy phép lao động đã được cấp |
| C7 v2 (LoRA) | ✗ | Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLI Phụ lục 1 ban hành kèm theo Nghị định 152/2020/NĐ-CP, Giấy phép lao động còn thời hạn đã được cấp, Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng, Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người Sử dụng lao động theo nội dung giấy phép lao động đã được cấp |
| O (crop đúng vùng đáp án) | ✓ | - Văn bản đề nghị cấp lại giấy phép lao động theo mẫu số 11/PLI Phụ lục I ban hành kèm theo Nghị định 152/2020/NĐ-CP; / - 02 ảnh mẫu (kích thước 4cm x 6cm, phông nền trắng, mặt nhìn thẳng, đầu đề Trần, không đeo kính màu), ảnh chụp không quá 06 tháng tính đến ngày nộp hồ sơ; / - Giấy phép lao động còn thời hạn đã được cấp; / - Văn bản chấp thuận nhu cầu sử dụng người lao động nước ngoài, trừ những trường hợp không phải xác định nhu cầu sử dụng người lao động nước ngoài; / - Bản sao chứng thực hộ chiếu còn giá trị theo quy định của pháp luật; / - Giấy chứng nhận sức khỏe hoặc giấy khám sức khỏe do cơ quan, tổ chức y tế có thẩm quyền cấp của nước ngoài hoặc của Việt Nam cấp có giá trị trong thời hạn 12 tháng; / - Một trong các giấy tờ chứng minh người lao động nước ngoài tiếp tục làm việc cho người sử dụng lao động theo nội dung giấy phép lao động đã được cấp; / - Giấy tờ quy định tại các  […còn nữa] |

*Đo được:* hộp phủ vùng đáp án: C3 58%, C5 45%, crop ngẫu nhiên 7%; số từ trả lời: đáp án chuẩn 188, B0 240, C7 v1 148, C7 v2 116.

**Nhận xét:** Danh sách 7 mục: model gốc và các nhánh crop chép đủ. C7 cả hai vòng bỏ sót mục (từ mục 1 nhảy sang mục 3). LoRA ngắn gọn thành ra thiếu ý.

<sub>qid: 45ce2a7723986470bb8bebf85fe4e7cb_p10_v30</sub>

### Mẫu 28 · ViTextVQA

![Mẫu 28](img/mau_tuan_7/28.jpg)

**Câu hỏi:** đây là cuốn sách gì ?  
**Đáp án chuẩn:** lãnh đạo kiệt xuất trước hết là đồng đội tốt nhất

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Lãnh đạo kiệt xuất trước hết là đồng đội tốt nhất. |
| B1a (nhiều điểm ảnh) | ✓ | Lãnh đạo kiệt xuất trước hết là đồng đội tốt nhất. |
| R (crop ngẫu nhiên) | ✓ | Lãnh đạo kiệt xuất trước hết là đồng đội tốt nhất. |
| C3 (ViCrop) | ✓ | Lãnh đạo kiệt xuất trước hết là đồng đội tốt nhất. |
| C5 (HAVC) | ✓ | Lãnh đạo kiệt xuất trước hết là đồng đội tốt nhất. |
| C6 v2 (LoRA 12 layer) | ✗ | lãnh đạo kiệt xuất |
| C7 v1 (LoRA) | ✗ | lãnh đạo kiệt xuất |
| C7 v2 (LoRA) | ✗ | lãnh đạo kiệt xuất |

**Nhận xét:** Tên sách dài: ba nhánh LoRA dừng ở "lãnh đạo kiệt xuất". Lỗi trả lời cụt xuất hiện cả ở ViTextVQA, không chỉ ở câu liệt kê của VisR-Bench.

<sub>qid: vitextvqa_39855</sub>

### Mẫu 29 · TextVQA

![Mẫu 29](img/mau_tuan_7/29.jpg)

**Câu hỏi:** is this a series?  
**Đáp án chuẩn:** yes

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Yes |
| B1a (nhiều điểm ảnh) | ✓ | Yes |
| R (crop ngẫu nhiên) | ✗ | Foreign Agents Series |
| C3 (ViCrop) | ✗ | SEMIOTEXT(E) FOREIGN AGENTS SERIES |
| C5 (HAVC) | ✗ | Foreign Agents Series |
| C6 v2 (LoRA 12 layer) | ✗ | foreign agents |
| C7 v1 (LoRA) | ✓ | yes |
| C7 v2 (LoRA) | ✗ | foreign agents series |

**Nhận xét:** Câu Yes/No. C3, C5 và R trả lời bằng tên bộ sách (ngầm là có) và bị chấm sai. Judge ở đây chấm theo dạng câu trả lời.

<sub>qid: textvqa_38125</sub>

## Model gốc đúng, crop (C5) làm sai (5 trong 36 câu)

### Mẫu 30 · ViTextVQA

![Mẫu 30](img/mau_tuan_7/30.jpg)

**Câu hỏi:** hồi xưa gấu nâu nói gấu trắng là gì ?  
**Đáp án chuẩn:** e là trời ban cho a

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Gấu nâu nói với gấu trắng rằng "e là trời ban cho a". |
| B1a (nhiều điểm ảnh) | ✓ | Gấu nâu nói với gấu trắng rằng "e là trời ban cho a". |
| R (crop ngẫu nhiên) | ✓ | Gấu nâu nói với gấu trắng rằng "e là trời ban cho a". |
| C3 (ViCrop) | ✗ | a ích kí, độc tài kì bọ lại còn hay ba hoa mới tháng trọ còn nói "e là trời ban cho a" thì giờ vẫn vậy... ah uh... trời ban cục nợ... |
| C5 (HAVC) | ✗ | a ích kỉ, độc tài kì bo, lại còn hay ba hoa mới tháng trc còn nói "e là trời ban cho a" |
| C6 v2 (LoRA 12 layer) | ✗ | trời ban cục nọ |
| C7 v1 (LoRA) | ✗ | trời ban cục nợ |
| C7 v2 (LoRA) | ✓ | trời ban cho a |

**Nhận xét:** Truyện tranh nhiều bong bóng thoại. C3, C5 chép cả bong bóng (có chứa đáp án) và bị chấm sai; **nên xem lại phán quyết của C5**. C7 vòng 2 chọn đúng câu, vòng 1 lấy nhầm "cục nợ".

<sub>qid: vitextvqa_1771</sub>

### Mẫu 31 · VisR-Bench

![Mẫu 31](img/mau_tuan_7/31.jpg)

**Câu hỏi:** Điều kiện khí tượng cung cấp cho tìm kiếm cứu nạn bao gồm những gì?  
**Đáp án chuẩn:** Các hiện tượng thời tiết nguy hiểm trên đường bay; Dạng và lượng mây, độ cao đỉnh và chân mây; Tầm nhìn và các hiện tượng thời tiết làm giảm tầm nhìn; Gió bề mặt và gió trên cao; Trạng thái mặt đất như bị úng lụt; Nhiệt độ và trạng thái mặt nước biển; Số liệu khí áp quy về mực nước biển trung bình

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Các điều kiện khí tượng cung cấp cho CSCCDV tìm kiếm, cứu nạn bao gồm: / a) Các hiện tượng thời tiết nguy hiểm trên đường bay; / b) Dạng và lượng mây, độ cao đỉnh và chân mây; / c) Tầm nhìn và các hiện tượng thời tiết làm giảm tầm nhìn; / d) Gió bề mặt và gió trên cao; / e) Trạng thái mặt đất như bị úng lụt; / f) Nhiệt độ và trạng thái mặt nước biển; / g) Số liệu khí áp quy về mực nước biển trung bình. |
| B1a (nhiều điểm ảnh) | ✗ | Các điều kiện khí tượng cung cấp cho tìm kiếm cứu nạn bao gồm: / a) Các hiện tượng thời tiết nguy hiểm trên đường bay; / b) Dạng và lượng mây, độ cao đỉnh và chân mây; / c) Tầm nhìn và các hiện tượng thời tiết làm giảm tầm nhìn; / d) Gió bề mặt và gió trên cao; / e) Nhiệt độ và trạng thái mặt nước biển; / f) Số liệu khí áp quy về mục nước biển trung bình. |
| R (crop ngẫu nhiên) | ✗ | c) Các tin tức khí tượng khác theo yêu cầu riêng của CSCCDV tìm kiếm, cứu nạn. |
| C3 (ViCrop) | ✗ | c) Các tin tức khí tượng khác theo yêu cầu riêng của CSCCDV tìm kiếm, cứu nạn. / b) Dạng và lượng mây, độ cao đỉnh và chân mây; / c) Tầm nhìn và các hiện tượng thời tiết làm giảm tầm nhìn; / d) Gió bề mặt và gió trên cao; / d) Trạng thái mặt đất như bị úng lụt; / e) Nhiệt độ và trạng thái mặt nước biển; / g) Số liệu khí áp quy về mực nước biển trung bình. |
| C5 (HAVC) | ✗ | c) Các tin tức khí tượng khác theo yêu cầu riêng của CSCCDV tìm kiếm, cứu nạn. / d) Các hiện tượng thời tiết nguy hiểm trên đường bay; / b) Dạng và lượng mây, độ cao đỉnh và chân mây; / c) Tầm nhìn và các hiện tượng thời tiết làm giảm tầm nhìn; / d) Gió bề mặt và gió trên cao; / d) Trạng thái mặt đất như bị úng lụt; / e) Nhiệt độ và trạng thái mặt nước biển; / g) Số liệu khí áp quy về mực nước biển trung bình. |
| C6 v2 (LoRA 12 layer) | ✗ | các thông tin về: a) Các hiện tượng thời tiết nguy hiểm trên đường bay; b) Dạng và lượng mây, độ cao đỉnh và chân mây; c) Tầm nhìn và các hiện tượng thời tiết làm giảm tầm nhìn; d) gió bề mặt và gió trên cao; e) Nhiệt độ và trạng thái mặt nước biển; g) Số liệu khí áp quy về mực nước biển trung bình |
| C7 v1 (LoRA) | ✓ | Các hiện tượng thời tiết nguy hiểm trên đường bay; Dạng và lượng mây, độ cao đỉnh và chân mây; Tầm nhìn và các hiện tượng thời tiết làm giảm tầm nhìn; gió bề mặt và gió trên cao; Trạng thái mặt đất như bị úng lụt; Nhiệt độ và trạng thái mặt nước biển; Số liệu khí áp quy về mực nước biển trung bình |
| C7 v2 (LoRA) | ✓ | Các hiện tượng thời tiết nguy hiểm trên đường bay; Dạng và lượng mây, độ cao đỉnh và chân mây; Tầm nhìn và các hiện tượng thời tiết làm giảm tầm nhìn; gió bề mặt và gió trên cao; trạng thái mặt đất như bị úng lụt; nhiệt độ và trạng thái mặt nước biển; số liệu khí áp quy về mực nước biển trung bình |
| O (crop đúng vùng đáp án) | ✓ | Các điều kiện khí tượng cung cấp cho CSCCDV tìm kiếm, cứu nạn bao gồm: / a) Các hiện tượng thời tiết nguy hiểm trên đường bay; / b) Dạng và lượng mây, độ cao đỉnh và chân mây; / c) Tầm nhìn và các hiện tượng thời tiết làm giảm tầm nhìn; / d) Gió bề mặt và gió trên cao; / e) Trạng thái mặt đất như bị úng lụt; / f) Nhiệt độ và trạng thái mặt nước biển; / g) Số liệu khí áp quy về mục nước biển trung bình. |

*Đo được:* hộp phủ vùng đáp án: C3 87%, C5 28%, crop ngẫu nhiên 11%; số từ trả lời: đáp án chuẩn 66, B0 88, C7 v1 66, C7 v2 66.

**Nhận xét:** C3, C5 (và crop ngẫu nhiên) mở đầu bằng mục c) của danh sách ngay phía trước; C3 còn bỏ mất mục a). Mục đó nằm trong hộp C5 nhưng không nằm trong hộp C3, nên chưa rõ nguyên nhân. B1a và C6 vòng 2 bỏ mục "Trạng thái mặt đất". Model gốc và C7 đủ.

<sub>qid: 04520097db669156861e11f50b026e22_p22_v68</sub>

### Mẫu 32 · TextVQA

![Mẫu 32](img/mau_tuan_7/32.jpg)

**Câu hỏi:** when was this bottled?  
**Đáp án chuẩn:** 08/24/13 ; 08/24/2013

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | 08/24/13 |
| B1a (nhiều điểm ảnh) | ✓ | 08/24/13 |
| R (crop ngẫu nhiên) | ✓ | 08/24/13 |
| C3 (ViCrop) | ✓ | 08/24/13 |
| C5 (HAVC) | ✗ | 08/24/17 |
| C6 v2 (LoRA 12 layer) | ✓ | 08/24/13 |
| C7 v1 (LoRA) | ✓ | 08/24/13 |
| C7 v2 (LoRA) | ✓ | 08/24/13 |

**Nhận xét:** Ngày viết tay "08/24/13": chỉ C5 đọc thành "17". Phóng to chữ viết tay không phải lúc nào cũng tốt hơn.

<sub>qid: textvqa_35387</sub>

### Mẫu 33 · DocVQA

![Mẫu 33](img/mau_tuan_7/33.jpg)

**Câu hỏi:** What is written on the pack?  
**Đáp án chuẩn:** eclipse

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | ECLIPSE |
| B1a (nhiều điểm ảnh) | ✗ | 20 CLASS; A CIGARETTE; AS A CIGARETTE |
| R (crop ngẫu nhiên) | ✓ | ECLIPSE |
| C3 (ViCrop) | ✓ | ECLIPSE |
| C5 (HAVC) | ✗ | 20 CLASSIC CIGARETTES; 196 A CIGARETTES |
| C6 v2 (LoRA 12 layer) | ✗ | 20 CLASS ADULTS 100% A.CIGARETTES |
| C7 v1 (LoRA) | ✗ | 20 CLASS A CIGARETTES |
| C7 v2 (LoRA) | ✗ | 20 CLASS A CIGARETTES |

**Nhận xét:** Hỏi chữ trên bao thuốc: B0 trả lời nhãn hiệu "ECLIPSE"; B1a, C5 và LoRA đọc dải chữ nhỏ "20 Class A Cigarettes". **Câu hỏi mơ hồ**, cả hai đều in trên bao.

<sub>qid: docvqa_4369</sub>

### Mẫu 34 · ViTextVQA

![Mẫu 34](img/mau_tuan_7/34.jpg)

**Câu hỏi:** tấm ảnh này được chụp ở đâu ?  
**Đáp án chuẩn:** hội chợ đặc sản

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Hội chợ Đặc sản. |
| B1a (nhiều điểm ảnh) | ✓ | Hội chợ Đặc sản. |
| R (crop ngẫu nhiên) | ✓ | Hội chợ Đặc sản. |
| C3 (ViCrop) | ✓ | Hội chợ Đặc sản. |
| C5 (HAVC) | ✗ | HỘI CHỢ ĐC SÀN |
| C6 v2 (LoRA 12 layer) | ✗ | hội chợ |
| C7 v1 (LoRA) | ✗ | hội chợ dc sản |
| C7 v2 (LoRA) | ✗ | hội chợ |

**Nhận xét:** C5 đọc "ĐC SÀN" khi hộp crop chạy ngang chữ "ĐẶC SẢN". Chữ này còn bị một thanh tre che một phần và C7 vòng 1 cũng đọc "dc sản" từ ảnh gốc, nên chưa thể quy cho đường cắt. C6, C7 vòng 2 trả lời cụt "hội chợ".

<sub>qid: vitextvqa_38878</sub>

## HAVC (C5) đúng, ViCrop (C3) sai (5 trong 86 câu)

### Mẫu 35 · DocVQA

![Mẫu 35](img/mau_tuan_7/35.jpg)

**Câu hỏi:** What is the ‘heading’?  
**Đáp án chuẩn:** BUSINESS ANALYSIS CONCLUSIONS ; business analysis conclusions

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | BUSINESS ANALYSIS CONCLUSIONS |
| B1a (nhiều điểm ảnh) | ✓ | BUSINESS ANALYSIS CONCLUSIONS |
| R (crop ngẫu nhiên) | ✗ | National Performance |
| C3 (ViCrop) | ✗ | National Performance; Geographic Performance; Demographic Performance |
| C5 (HAVC) | ✓ | BUSINESS ANALYSIS CONCLUSIONS |
| C6 v2 (LoRA 12 layer) | ✓ | Business Analysis Conclusions |
| C7 v1 (LoRA) | ✓ | Business Analysis Conclusions |
| C7 v2 (LoRA) | ✓ | BUSINESS ANALYSIS CONCLUSIONS |

**Nhận xét:** Hộp C3 bỏ mất tiêu đề trang nên model đọc các đề mục con. C5 giữ được tiêu đề.

<sub>qid: docvqa_58367</sub>

### Mẫu 36 · ViTextVQA

![Mẫu 36](img/mau_tuan_7/36.jpg)

**Câu hỏi:** các chiếc khăn người đàn ông đang bán có giá là bao nhiêu ?  
**Đáp án chuẩn:** 120k

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | 120K |
| B1a (nhiều điểm ảnh) | ✓ | 120K |
| R (crop ngẫu nhiên) | ✓ | 120K |
| C3 (ViCrop) | ✗ | 20K |
| C5 (HAVC) | ✓ | 120K |
| C6 v2 (LoRA 12 layer) | ✓ | 120k |
| C7 v1 (LoRA) | ✓ | 120k |
| C7 v2 (LoRA) | ✓ | 120k |

**Nhận xét:** Hộp C3 cắt mất chữ số 1 của "120K", ra "20K". Lỗi do đường cắt, không phải do đọc.

<sub>qid: vitextvqa_5613</sub>

### Mẫu 37 · VisR-Bench

![Mẫu 37](img/mau_tuan_7/37.jpg)

**Câu hỏi:** Người trúng thưởng giải đặc biệt nhận được gì?  
**Đáp án chuẩn:** 05 chỉ vàng 9999

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Để trả lời câu hỏi này, chúng ta cần tìm thông tin về giải thưởng đặc biệt trong tài liệu. Tuy nhiên, tài liệu này không cung cấp thông tin chi tiết về giải thưởng đặc biệt. Do đó, tôi không thể cung cấp thông tin chính xác về giải thưởng đặc biệt mà người trúng nhận được. |
| B1a (nhiều điểm ảnh) | ✗ | Để trả lời câu hỏi "Người trúng thưởng giải đặc biệt nhận được gì?", chúng ta cần xem xét các thông tin trong tài liệu. Tuy nhiên, tài liệu này không cung cấp thông tin cụ thể về giải thưởng đặc biệt. Do đó, không thể trả lời câu hỏi này dựa trên thông tin trong tài liệu hiện tại. |
| R (crop ngẫu nhiên) | ✗ | Để trả lời câu hỏi này, chúng ta cần tìm thông tin về giải đặc biệt trong tài liệu. Tuy nhiên, trong bảng dữ liệu cung cấp, không có thông tin cụ thể về giải đặc biệt. Do đó, không thể trả lời câu hỏi này dựa trên thông tin trong tài liệu. |
| C3 (ViCrop) | ✗ | Để trả lời câu hỏi "Người trúng thưởng giải đặc biệt nhận được gì?", chúng ta cần xem xét các thông tin trong tài liệu. Tuy nhiên, tài liệu này không cung cấp thông tin chi tiết về giải thưởng cụ thể cho giải đặc biệt. Do đó, không thể đưa ra câu trả lời chính xác dựa trên thông tin có sẵn trong tài liệu. |
| C5 (HAVC) | ✓ | Để trả lời câu hỏi "Người trúng thưởng giải đặc biệt nhận được gì?", ta cần tìm thông tin trong tài liệu về giải thưởng đặc biệt. Từ tài liệu, ta có thể thấy rằng: / - Giải thưởng đặc biệt là 05 chỉ vàng 9999. / - Người trúng thưởng giải đặc biệt sẽ nhận được 05 chỉ vàng 9999. / Vậy người trúng thưởng giải đặc biệt sẽ nhận được 05 chỉ vàng 9999. |
| C6 v2 (LoRA 12 layer) | ✗ | 100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 |
| C7 v1 (LoRA) | ✗ | 500 triệu đồng |
| C7 v2 (LoRA) | ✗ | 100 triệu đồng |
| O (crop đúng vùng đáp án) | ✗ | Địa chỉ khách hàng / Số giải đặc biệt (05 chi vàng 9999) đã trúng / Số giải nhất (02 chi vàng) đã trúng / Số giải thưởng KK1 (Omega3) đã trúng / Số giải thưởng KK2 (Growsur 100ml) đã trúng / Số giải thưởng KK3 (Growsure B30) đã trúng / Số giải thưởng KK4 (Skinny Milk) đã trúng / Số giải thưởng KK5 (Rock'n'roll) đã trúng / Tổng giải thưởng / 128 TRAN HUNG DAO, P. CAM PHO Quang Nam / 23 NGUYEN THIEN THUAT, ThThueHue-Hue / SO 40 LƯNG NGOC QUYEN, TO 11HN / 8/39 hem 93, KMT8 KP, heip le, P. hien ninh, tay ninh / P421, chung cu Hung Phu lo A, P. Hung Phu, Q. Cai Rang, TPCT / 119 PHO BA TRIEU, P. LIEN BAO VinhPhuc / 85 MAU THAN, P. XUAN KHANH CanTho / 3/2A AP 3, XA XUAN THOI THUONG, H. HOC MON HCM / SO 278 AP TRUONG THANH A XA TRUONG LONG PHU SocTrang / SO 35D CT6 A1, P. VAN MY, NGO QUYEN Hphong / - 27 Tan Huong, p. Tan quy, Tan Phu, HCM / 473 TRAN HUNG DAO |

*Đo được:* hộp phủ vùng đáp án: C3 100%, C5 100%, crop ngẫu nhiên 0%; số từ trả lời: đáp án chuẩn 4, B0 58, C7 v1 3, C7 v2 3.

**Nhận xét:** Đáp án nằm trong tiêu đề cột. Chỉ C5 đúng. Model gốc nói tài liệu không có thông tin; C7 bịa "500 triệu", "100 triệu đồng"; C6 vòng 2 rơi vào chuỗi số 0 lặp.

<sub>qid: 939060208f76fb5bda354d5a46b7980e_p3_v9</sub>

### Mẫu 38 · TextVQA

![Mẫu 38](img/mau_tuan_7/38.jpg)

**Câu hỏi:** what is the name of the black book to the far right?  
**Đáp án chuẩn:** kung fu master ; kung-fu master ; kungfu master

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Private Eye |
| B1a (nhiều điểm ảnh) | ✗ | Private Eye |
| R (crop ngẫu nhiên) | ✗ | Private Eye |
| C3 (ViCrop) | ✗ | Private Eye |
| C5 (HAVC) | ✓ | KUNG-FU MASTER |
| C6 v2 (LoRA 12 layer) | ✗ | private eye |
| C7 v1 (LoRA) | ✓ | kung-fu master |
| C7 v2 (LoRA) | ✗ | private eye |

**Nhận xét:** Cuốn ngoài cùng bên phải: hộp C5 cùng cỡ nhưng lệch sang phải so với C3, nên còn đủ chữ "KUNG-FU MASTER". C7 vòng 1 đúng, vòng 2 sai.

<sub>qid: textvqa_35597</sub>

### Mẫu 39 · DocVQA

![Mẫu 39](img/mau_tuan_7/39.jpg)

**Câu hỏi:** Which is having lowest Circulation under 'Key Experimental/Research Journals' ?  
**Đáp án chuẩn:** Journal of Laboratory and Clinical Medicine

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Journal of Laboratory and Clinical Medicine |
| B1a (nhiều điểm ảnh) | ✓ | Journal of Laboratory and Clinical Medicine |
| R (crop ngẫu nhiên) | ✓ | Journal of Laboratory and Clinical Medicine |
| C3 (ViCrop) | ✗ | Journal of Experimental Medicine |
| C5 (HAVC) | ✓ | Journal of Laboratory and Clinical Medicine |
| C6 v2 (LoRA 12 layer) | ✗ | Journal of Experimental Medicine |
| C7 v1 (LoRA) | ✗ | Journal of Experimental Medicine |
| C7 v2 (LoRA) | ✗ | Journal of Experimental Medicine |

**Nhận xét:** Câu so sánh số (3.500 hay 3.900). Hộp C3 chỉ chứa cột số, không có tên tạp chí. LoRA cũng chọn nhầm tạp chí.

<sub>qid: docvqa_46783</sub>

## ViCrop (C3) đúng, HAVC (C5) sai (3 trong 48 câu)

### Mẫu 40 · TextVQA

![Mẫu 40](img/mau_tuan_7/40.jpg)

**Câu hỏi:** what is the title of the red burgundy book?  
**Đáp án chuẩn:** candida ; pygmalion

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | The Invisible Man |
| B1a (nhiều điểm ảnh) | ✗ | The Invisible Man |
| R (crop ngẫu nhiên) | ✗ | The Count of Monte Cristo |
| C3 (ViCrop) | ✓ | CANDIDA |
| C5 (HAVC) | ✗ | Invisible Man |
| C6 v2 (LoRA 12 layer) | ✗ | invisible man |
| C7 v1 (LoRA) | ✗ | invisible man |
| C7 v2 (LoRA) | ✗ | invisible man |

**Nhận xét:** Hộp C3 cắt bớt cuốn "Invisible Man" (cũng màu đỏ sẫm) nên model đọc đúng cuốn "Candida". Cùng cơ chế với mẫu 38, theo chiều ngược lại.

<sub>qid: textvqa_39317</sub>

### Mẫu 41 · DocVQA

![Mẫu 41](img/mau_tuan_7/41.jpg)

**Câu hỏi:** What is the name of Group Manager Marketing Operation?  
**Đáp án chuẩn:** Darla Conrad ; darla conrad

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Darla Conrad |
| B1a (nhiều điểm ảnh) | ✓ | Darla Conrad |
| R (crop ngẫu nhiên) | ✓ | Darla Conrad |
| C3 (ViCrop) | ✓ | Darla Conrad |
| C5 (HAVC) | ✗ | Dana Conrad |
| C6 v2 (LoRA 12 layer) | ✓ | Darla Conrad |
| C7 v1 (LoRA) | ✓ | Darla Conrad |
| C7 v2 (LoRA) | ✓ | Darla Conrad |

**Nhận xét:** Chữ viết tay "Darla Conrad": chỉ C5 đọc thành "Dana". Sai một chữ.

<sub>qid: docvqa_42225</sub>

### Mẫu 42 · VisR-Bench

![Mẫu 42](img/mau_tuan_7/42.jpg)

**Câu hỏi:** Các khoản tài trợ doanh nghiệp nào được tính vào chi phí được trừ khi xác định thu nhập chịu thuế thu nhập doanh nghiệp?  
**Đáp án chuẩn:** khoản tài trợ cho giáo dục, y tế, nghiên cứu khoa học, khắc phục hậu quả thiên tai, làm nhà đại đoàn kết, nhà tình nghĩa, nhà cho các đối tượng chính sách theo quy định của pháp luật; khoản tài trợ theo chương trình của Nhà nước dành cho các địa phương thuộc địa bàn có điều kiện kinh tế - xã hội đặc biệt khó khăn (nếu đáp ứng điều kiện đúng đối tượng và có đủ hồ sơ theo quy định)

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Theo Công văn số 17151/CTHN-TTHT ngày 20/5/2021 của Cục thuế Hà Nội, các khoản tài trợ doanh nghiệp được tính vào chi phí được trừ khi xác định thu nhập chịu thuế thu nhập doanh nghiệp bao gồm: / - Trưởng hợp Công ty A trước khi được cấp giấy phép thành lập có quyền cho Công ty B chi hộ các khoản chi phí liên quan đến tiền lương, BHXH bất buộc, công đoàn phí, thuế TNCN và các chi phí mua bản khác thì các hóa đơn, chứng từ mang tên tổ chức được quyền được coi là chứng từ hợp lý, hợp lệ để hạch toán vào chi phí hợp lý được trừ của Công ty khi xác định thu nhập chịu thuế TNDN nếu đáp ứng các điều kiện quy định tại Thông tư 96/2015/TT-BTC. |
| B1a (nhiều điểm ảnh) | ✓ | Khoản tài trợ cho giáo dục, y tế, nghiên cứu khoa học, khắc phục hậu quả thiên tai, làm nhà đại đoàn kết, nhà tình nghĩa, nhà cho các đối tượng chính sách theo quy định của pháp luật, khoản tài trợ theo chương trình của Nhà nước dành cho các địa phương thuộc địa bàn có điều kiện kinh tế - xã hội đặc biệt khó khăn nếu đáp ứng điều kiện đúng đối tượng và có đủ hồ sơ theo quy định. |
| R (crop ngẫu nhiên) | ✗ | Khoản tài trợ theo chương trình của Nhà nước dành cho các địa phương có điều kiện kinh tế - xã hội đặc biệt khó khăn nếu đáp ứng điều kiện hồ sơ theo quy định Do đó, việc Cục thuế thành phố A đề xuất cho phép các doanh nghiệp được hạch toán khoản chi phí đóng góp xây dựng tuyến đề biến vào chi phí đầu tư xây dựng dự án khi xác định thu nhập chịu thuế thu nhập doanh nghiệp là không có cơ sở để xem xét giải quyết. |
| C3 (ViCrop) | ✓ | Theo Công văn số 19/5/2021 của TCT, Doanh nghiệp chỉ được tính vào chi phí được trừ khi xác định thu nhập chịu thuế thu nhập doanh nghiệp đối với khoản tài trợ cho giáo dục, y tế, nghiên cứu khoa học, khắc phục hậu quả thiên tai, làm nhà đại đoàn kết, nhà tình nghĩa, nhà cho các đối tượng chính sách theo quy định của pháp luật, khoản tài trợ theo chương trình của Nhà nước dành cho các địa phương thuộc địa bàn có điều kiện kinh tế - xã hội đặc biệt khó khăn nếu đáp ứng điều kiện đúng đối tượng và có đủ hồ sơ theo quy định. |
| C5 (HAVC) | ✗ | Theo Công văn số 1607/TCT-CS ngày 19/5/2021 của TCT, Doanh nghiệp chỉ được tính vào chi phí được trừ khi xác định thu nhập chịu thuế thu nhập doanh nghiệp đối với các khoản tài trợ doanh nghiệp như sau: trường hợp Công ty A trước khi được cấp giấy phép thành lập có uy quyền cho Công ty B chi hộ các khoản chi phí liên quan đến tiền lương, BHXH bất buộc, công đoàn phí, thuế TNCN và các chi phí mua bản khác thì các hóa đơn, chứng từ mang tên tổ chức được uy quyền được coi là chứng từ hợp lý, hợp lệ để hạch toán vào chi phí hợp lý được trừ của Công ty khi xác định thu nhập chịu thuế TNDN nếu đáp ứng các điều kiện quy định tại Thông tư 96/2015/TT-BTC. |
| C6 v2 (LoRA 12 layer) | ✓ | tài trợ cho giáo dục, y tế, nghiên cứu khoa học, khắc phục hậu quả thiên tai, nhà đại đoàn kết, nhà tình nghĩa, nhà cho các đối tượng chính sách theo quy định của pháp luật, khoản tài trợ theo chương trình của Nhà Nước dành cho các địa phương thuộc địa bàn có điều kiện kinh tế + xã hội đặc biệt khó khăn |
| C7 v1 (LoRA) | ✗ | tài trợ cho giáo dục, y tế, nghiên cứu khoa học, khắc phục hậu quả thiên tai |
| C7 v2 (LoRA) | ✓ | giáo dục, y tế, nghiên cứu khoa học, khắc phục hậu quả thiên tai, nhà đại đoàn kết, nhà tình nghĩa, nhà cho các đối tượng chính sách theo quy định của pháp luật, khoản tài trợ theo chương trình của Nhà nước dành cho các địa phương thuộc địa bàn có điều kiện kinh tế - xã hội đặc biệt khó khăn |
| O (crop đúng vùng đáp án) | ✓ | Theo Công văn số 1607/TCT-CS ngày 19/5/2021 của TCT, Doanh nghiệp chỉ được tính vào chi phí được trừ khi xác định thu nhập chịu thuế thu nhập doanh nghiệp đối với khoản tài trợ cho giáo dục, y tế, nghiên cứu khoa học, khắc phục hậu quả thiên tai, làm nhà đại đoàn kết, nhà tình nghĩa, nhà cho các đối tượng chính sách theo quy định của pháp luật, khoản tài trợ theo chương trình của Nhà nước dành cho các địa phương thuộc địa bàn có điều kiện kinh tế - xã hội đặc biệt khó khăn nếu đáp ứng điều kiện đúng đối tượng và có đủ hồ sơ theo quy định Do đó, việc Cục thuế thành phố A đề xuất cho phép các doanh nghiệp được hạch toán khoản chi phí đóng góp xây dựng tuyến để biên vào chi phí đầu tư xây dựng dự án khi xác định thu nhập chịu thuế thu nhập doanh nghiệp là không có cơ sở để xem xét giải quyết. |

*Đo được:* hộp phủ vùng đáp án: C3 57%, C5 0%, crop ngẫu nhiên 38%; số từ trả lời: đáp án chuẩn 84, B0 138, C7 v1 17, C7 v2 63.

**Nhận xét:** Hộp C5 không phủ vùng đáp án (0%), C3 phủ 57% và đúng. C7 vòng 1 dừng sau 4 ý; vòng 2 liệt kê đủ.

<sub>qid: 45ce2a7723986470bb8bebf85fe4e7cb_p3_v10</sub>

## LoRA vòng 2 đúng, vòng 1 sai (4 trong 62 câu)

### Mẫu 43 · TextVQA

![Mẫu 43](img/mau_tuan_7/43.jpg)

**Câu hỏi:** what brand of beer is in the glass?  
**Đáp án chuẩn:** ottakringer

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Ottakringer |
| B1a (nhiều điểm ảnh) | ✓ | Ottakringer |
| R (crop ngẫu nhiên) | ✓ | Ottakringer |
| C3 (ViCrop) | ✓ | Ottakringer |
| C5 (HAVC) | ✓ | Ottakringer |
| C6 v2 (LoRA 12 layer) | ✓ | ottakringer |
| C7 v1 (LoRA) | ✗ | oetlkringer |
| C7 v2 (LoRA) | ✓ | ottakringer |

**Nhận xét:** C7 vòng 1 viết sai chính tả "oetlkringer" dù chữ rất rõ. Vòng 2 sửa được.

<sub>qid: textvqa_36895</sub>

### Mẫu 44 · VisR-Bench

![Mẫu 44](img/mau_tuan_7/44.jpg)

**Câu hỏi:** Những quy định nào học sinh không được mang đến trường?  
**Đáp án chuẩn:** Số tiền không cần thiết, đồ ăn không cần thiết, đồ chơi, đồ trang sức...

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | - Số tiền không cần thiết, đồ ăn không cần thiết, đồ chơi, đồ trang sức... |
| B1a (nhiều điểm ảnh) | ✓ | - Số tiền không cần thiết, / - đồ ăn không cần thiết, / - đồ chơi, / - đồ trang sức... |
| R (crop ngẫu nhiên) | ✗ | Đồ chơi, đồ trang sức, đồ ăn không cần thiết, đồ chơi, đồ trang sức... |
| C3 (ViCrop) | ✓ | - Số tiền không cần thiết, đồ ăn không cần thiết, đồ chơi, đồ trang sức... |
| C5 (HAVC) | ✓ | - Số tiền không cần thiết, đồ ăn không cần thiết, đồ chơi, đồ trang sức... |
| C6 v2 (LoRA 12 layer) | ✗ | đồ ăn không cần thiết, đồ chơi, đồ trang sức… |
| C7 v1 (LoRA) | ✗ | đồ ăn không cần thiết, đồ chơi, đồ trang sức... |
| C7 v2 (LoRA) | ✓ | Số tiền không cần thiết, đồ ăn không cần thiết, đồ chơi, đồ trang sức… |
| O (crop đúng vùng đáp án) | ✓ | - Số tiền không cần thiết, đồ ăn không cần thiết, đồ chơi, đồ trang sức... |

*Đo được:* hộp phủ vùng đáp án: C3 100%, C5 23%, crop ngẫu nhiên 92%; số từ trả lời: đáp án chuẩn 15, B0 16, C7 v1 10, C7 v2 15.

**Nhận xét:** Danh sách 4 ý: C7 vòng 1 và C6 vòng 2 bỏ ý đầu; C7 vòng 2 đủ.

<sub>qid: 0148f888c390bc3f904b558a736105a1_p9_v12</sub>

### Mẫu 45 · DocVQA

![Mẫu 45](img/mau_tuan_7/45.jpg)

**Câu hỏi:** What is the authorization number?  
**Đáp án chuẩn:** 5000166133

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | 5000166133 |
| B1a (nhiều điểm ảnh) | ✓ | 5000166133 |
| R (crop ngẫu nhiên) | ✓ | 5000166133 |
| C3 (ViCrop) | ✓ | 5000166133 |
| C5 (HAVC) | ✓ | 5000166133 |
| C6 v2 (LoRA 12 layer) | ✓ | 5000166133 |
| C7 v1 (LoRA) | ✗ | 5000165133 |
| C7 v2 (LoRA) | ✓ | 5000166133 |

**Nhận xét:** Dãy 10 chữ số: C7 vòng 1 sai đúng một chữ số (165133 thay vì 166133). Vòng 2 đúng.

<sub>qid: docvqa_7022</sub>

### Mẫu 46 · ViTextVQA

![Mẫu 46](img/mau_tuan_7/46.jpg)

**Câu hỏi:** tên của tiệm quạt là gì ?  
**Đáp án chuẩn:** thọ quạt cổ

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | Thợ Quạt Cổ Chuyên |
| B1a (nhiều điểm ảnh) | ✗ | Marelli Quạt Cổ 4 Cánh Gỗ |
| R (crop ngẫu nhiên) | ✓ | Tho QUẠT CỔ Chuyên SƯU TÂM PHỤC CHẾ |
| C3 (ViCrop) | ✗ | Thọ Quạt Cổ Chuyên |
| C5 (HAVC) | ✗ | Thợ Quạt Cổ Chuyên |
| C6 v2 (LoRA 12 layer) | ✓ | thọ quạt cổ |
| C7 v1 (LoRA) | ✗ | tho quạt cổ |
| C7 v2 (LoRA) | ✓ | thọ quạt cổ |

*Đo được:* chỉ sai ở dấu, bị chấm sai: B0, C5, C7 v1; khác dấu nhưng vẫn được chấm đúng: R.

**Nhận xét:** Phân biệt "Thọ" và "Thợ". C6, C7 vòng 2 đúng. **Judge không nhất quán:** C3 ("Thọ Quạt Cổ Chuyên") bị chấm sai, còn R ("Tho Quạt Cổ…", thiếu dấu) được chấm đúng.

<sub>qid: vitextvqa_669</sub>

## C6 v2 và C7 v2 cho kết quả khác nhau (4 trong 72 câu)

### Mẫu 47 · VisR-Bench

![Mẫu 47](img/mau_tuan_7/47.jpg)

**Câu hỏi:** Cẩm nang này được biên soạn dựa trên ý kiến đóng góp của những ai?  
**Đáp án chuẩn:** các đoàn thể nhân dân thành phố; Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | Cẩm nang này được biên soạn dựa trên ý kiến đóng góp của các đoàn thể nhân dân thành phố; Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai. |
| B1a (nhiều điểm ảnh) | ✓ | Cẩm nang này được biên soạn dựa trên ý kiến đóng góp của các đoàn thể nhân dân thành phố; Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai. |
| R (crop ngẫu nhiên) | ✓ | Cẩm nang này được biên soạn dựa trên ý kiến đóng góp của các đoàn thể nhân dân thành phố; Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai. |
| C3 (ViCrop) | ✓ | Cẩm nang này được biên soạn dựa trên ý kiến đóng góp của các đoàn thể nhân dân thành phố; Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai. |
| C5 (HAVC) | ✓ | Cẩm nang này được biên soạn dựa trên ý kiến đóng góp của các đoàn thể nhân dân thành phố; Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai. |
| C6 v2 (LoRA 12 layer) | ✓ | các đoàn thể nhân dân thành phố; Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai |
| C7 v1 (LoRA) | ✓ | các đoàn thể nhân dân thành phố; Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai |
| C7 v2 (LoRA) | ✗ | Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai |
| O (crop đúng vùng đáp án) | ✓ | Cẩm nang này được biên soạn dựa trên ý kiến đóng góp của các đoàn thể nhân dân thành phố; Sở Giáo Dục thành phố Sendai; ý kiến đóng góp của Trường Đại học Sư Phạm Miyagi; ý kiến đóng góp từ các thầy cô giáo của các trường tiểu học có lớp học quốc tế tại Sendai. |

*Đo được:* hộp phủ vùng đáp án: C3 67%, C5 71%, crop ngẫu nhiên 12%; số từ trả lời: đáp án chuẩn 45, B0 58, C7 v1 45, C7 v2 38.

**Nhận xét:** C7 vòng 2 bỏ mất ý đầu ("các đoàn thể nhân dân thành phố") trong khi mọi nhánh khác đủ.

<sub>qid: 0148f888c390bc3f904b558a736105a1_p1_v1</sub>

### Mẫu 48 · TextVQA

![Mẫu 48](img/mau_tuan_7/48.jpg)

**Câu hỏi:** where is the erase button?  
**Đáp án chuẩn:** bottom right ; bottom right corner

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | New; i; Erase |
| B1a (nhiều điểm ảnh) | ✗ | New; i; Erase |
| R (crop ngẫu nhiên) | ✗ | New; i; Erase |
| C3 (ViCrop) | ✗ | Erase |
| C5 (HAVC) | ✗ | New; i; Erase |
| C6 v2 (LoRA 12 layer) | ✗ | new; i; erase |
| C7 v1 (LoRA) | ✓ | bottom right |
| C7 v2 (LoRA) | ✓ | bottom right |

**Nhận xét:** Hỏi vị trí nút. Model gốc và crop trả lời bằng nhãn các nút; chỉ C7 trả lời "bottom right". C6 vòng 2 không đổi được.

<sub>qid: textvqa_34995</sub>

### Mẫu 49 · ViTextVQA

![Mẫu 49](img/mau_tuan_7/49.jpg)

**Câu hỏi:** nhà ăn nhất tâm mở cửa những ngày nào ?  
**Đáp án chuẩn:** từ thứ 2 - thứ 6

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✓ | - Phục vụ duyên chay / - Phục vụ bà con lao động / - Phục vụ học sinh, sinh viên / 11h00 đến 13h00 / Thời Gian / Từ thứ 2 đến thứ 6 / Nhà ăn không đồng / Món ăn thay đổi hàng ngày, đa dạng và hấp dẫn |
| B1a (nhiều điểm ảnh) | ✓ | - Phục vụ duyên chay / - Phục vụ bà con lao động / - Phục vụ học sinh, sinh viên / 11h00 đến 13h00 / Thời Gian / Từ thứ 2 đến thứ 6 / Nhà ăn không đồng / Món ăn thay đổi hàng ngày, đa dạng và hấp dẫn |
| R (crop ngẫu nhiên) | ✓ | - Phục vụ duyên chay / - Phục vụ bà con lao động / - Phục vụ học sinh, sinh viên / 11h00 đến 13h00 / Thời Gian / Từ thứ 2 đến thứ 6 / Nhà ăn không đồng / Món ăn thay đổi hàng ngày, đa dạng và hấp dẫn |
| C3 (ViCrop) | ✓ | - Phục vụ duyên chay / - Phục vụ bà con lao động / - Phục vụ học sinh, sinh viên / 11h00 đến 13h00 / Từ thứ 2 đến thứ 6 |
| C5 (HAVC) | ✓ | Nhà ăn Nhất Tâm mở cửa từ thứ 2 đến thứ 6, phục vụ duyên chay, phục vụ bà con lao động và phục vụ học sinh, sinh viên từ 11h00 đến 13h00. |
| C6 v2 (LoRA 12 layer) | ✗ | 11h00 đến 13h00 |
| C7 v1 (LoRA) | ✓ | từ thứ 2 đến thứ 6 |
| C7 v2 (LoRA) | ✓ | từ thứ 2 đến thứ 6 |

**Nhận xét:** C6 vòng 2 trả lời giờ mở cửa thay vì ngày. Câu trả lời ngắn khiến lỗi chọn nhầm dòng không còn gì để bù.

<sub>qid: vitextvqa_20852</sub>

### Mẫu 50 · DocVQA

![Mẫu 50](img/mau_tuan_7/50.jpg)

**Câu hỏi:** What is the name of the company mentioned in logo?  
**Đáp án chuẩn:** Golden Tobacco Limited ; golden tobacco limited

| Nhánh | | Câu trả lời |
|---|---|---|
| B0 (gốc) | ✗ | GOLDEN ZONE FINANCE LIMITED |
| B1a (nhiều điểm ảnh) | ✗ | GOLDEN TOBACCO CO. LIMITED |
| R (crop ngẫu nhiên) | ✗ | GOLDEN ZONE FINANCE LIMITED |
| C3 (ViCrop) | ✗ | GOLDEN ZONE TRADING & MANUFACTURING COMPANY LIMITED |
| C5 (HAVC) | ✓ | GT GOLDEN TOBACCO LIMITED |
| C6 v2 (LoRA 12 layer) | ✗ | golden |
| C7 v1 (LoRA) | ✗ | Golden Gold PLC |
| C7 v2 (LoRA) | ✓ | Golden Tobacco Limited |

**Nhận xét:** Tên công ty nằm trong logo tròn rất nhỏ. Model gốc, R, C3 và C7 vòng 1 bịa tên khác; C5 và C7 vòng 2 đọc đúng.

<sub>qid: docvqa_57122</sub>

## Các câu nên xem lại nhãn, câu hỏi hoặc phán quyết

Danh sách này chưa làm thay đổi nhãn, điểm số hay cách chọn mẫu.

- **Mẫu 08.** Chỉ C5 đọc đúng chữ P ("Peachtree"). **Nghi judge chấm sai C5:** câu trả lời chứa đáp án chuẩn. Ba nhánh LoRA giữ nguyên lỗi "reachtree" của model gốc.
- **Mẫu 12.** Biển có hai dòng tiếng Trung và tiếng Anh. Chỉ C5 đọc dòng tiếng Anh. **Nên xem lại nhãn:** tên tiếng Trung trên cùng biển cũng là tên cửa hàng.
- **Mẫu 16.** Model gốc đoán "Huế" thay vì "Hội An". Thêm điểm ảnh hoặc crop (kể cả crop ngẫu nhiên) đều đúng. C6, C7 vòng 2 viết "hủi an", sai cả chữ lẫn dấu. **Judge không nhất quán:** C7 vòng 1 viết "hoi an" (mất dấu) vẫn được chấm đúng.
- **Mẫu 30.** Truyện tranh nhiều bong bóng thoại. C3, C5 chép cả bong bóng (có chứa đáp án) và bị chấm sai; **nên xem lại phán quyết của C5**. C7 vòng 2 chọn đúng câu, vòng 1 lấy nhầm "cục nợ".
- **Mẫu 33.** Hỏi chữ trên bao thuốc: B0 trả lời nhãn hiệu "ECLIPSE"; B1a, C5 và LoRA đọc dải chữ nhỏ "20 Class A Cigarettes". **Câu hỏi mơ hồ**, cả hai đều in trên bao.
- **Mẫu 46.** Phân biệt "Thọ" và "Thợ". C6, C7 vòng 2 đúng. **Judge không nhất quán:** C3 ("Thọ Quạt Cổ Chuyên") bị chấm sai, còn R ("Tho Quạt Cổ…", thiếu dấu) được chấm đúng.

# Nhờ phản biện: vì sao LoRA không cải thiện VLM trên dữ liệu tiếng Việt, và nên cải thiện thế nào

Tôi đang làm đồ án về VLM đọc ảnh có chữ tiếng Việt. Tôi cần một góc nhìn độc lập: hãy phản biện các phân tích dưới
đây, chỉ ra chỗ suy luận yếu hoặc sai, và đề xuất cách cải thiện. Mọi số liệu dưới đây là trên tập **dev**; tập test
chỉ chạy một lần ở cuối nên không có số test.

## 1. Thiết lập

- Model: **Qwen2.5-VL-3B-Instruct**, LLM fp16, vision tower fp32, GPU T4 16 GB. Giữ model 3B (không muốn đổi sang model
  lớn hơn; mục tiêu là hiểu và cải thiện phương pháp, không phải thắng bằng model mạnh hơn).
- Đánh giá 2 × 2 (Anh/Việt × ảnh cảnh/tài liệu), dev 1.151 câu:
  - TextVQA (EN, ảnh cảnh) 300; DocVQA (EN, tài liệu) 300;
  - ViTextVQA (VI, ảnh cảnh, lấy từ split test chính thức của ViTextVQA) 300;
  - VisR-Bench tiếng Việt (VI, trang tài liệu dày chữ) 251 câu từ 8 tài liệu; nhãn do người duyệt tay toàn bộ; dạng
    đáp án: short 168, list 69 (liệt kê nhiều ý, ngăn bằng ";"), long 14.
- Cùng một prompt cho mọi nhánh: "Trả lời câu hỏi dựa vào tài liệu. Chép nguyên văn từ tài liệu, ngắn nhất mà vẫn đủ ý.
  Nếu câu hỏi yêu cầu nhiều ý … nêu đủ mọi ý, … ngăn cách bằng dấu chấm phẩy. Chỉ ghi đáp án, không giải thích."
  (bản tiếng Anh dịch sát cho TextVQA/DocVQA). Greedy, tối đa 384 token.
- Chấm bằng LLM judge (Qwen3.8-27B chạy local, κ với nhãn người 0,92; chấm lại 50 câu mẫu khớp 50/50). Judge khắt khe
  với dấu tiếng Việt (sai một dấu là sai).

Các nhánh:
- **B0**: model gốc, ảnh nguyên.
- **C4 / C5**: crop không cần train theo HAVC (chọn head attention định vị chữ bằng tác vụ chẩn đoán; C4 chẩn đoán bằng
  chữ tiếng Anh, C5 bằng chữ tiếng Việt có dấu), đưa model [ảnh nguyên, vùng crop phóng to].
- **B1a**: đối chứng tăng ngân sách pixel ảnh nguyên.
- **C6 / C7**: LoRA. C6 gắn q/k/v/o của 12 layer LLM chứa head đã chẩn đoán (2,46M tham số); C7 gắn q/k/v/o của cả
  36 layer LLM (7,37M). Vision tower và merger (projector) **đóng băng**. r = 16, α = 32, dropout 0,05, AdamW lr 2e-4,
  warmup 50, giảm tuyến tính, batch hiệu dụng 8, 1 epoch = 2.489 bước, fp16 + GradScaler. Loss chỉ tính trên token đáp
  án. Siêu tham số là mặc định phổ biến, không tune. Lưu adapter ở bước 829 / 1659 / 2489; chọn bước 829 theo quy tắc
  đặt trước (trung bình C6, C7 trên dev: 0,7254 / 0,7238 / 0,7172).

Dữ liệu train LoRA v1 (19.913 câu, chỉ tiếng Việt):

| Nguồn | Số câu | Loại ảnh | Nhãn |
|---|---|---|---|
| Sách Computer Science (31 cuốn, trang rộng ~700 px) | 8.683 | trang tài liệu | LLM viết, người duyệt mẫu ≥ 95%; quy tắc: đáp án ≤ 12 từ, một cụm liền nhau, không hỏi câu phải ghép nhiều vùng |
| ViInfographicVQA (image-span, multi-span) | 4.574 | infographic | người viết |
| MTVQA-VI | 2.299 | ảnh cảnh / tài liệu | người viết |
| ViTextVQA train | 2.000 | ảnh cảnh | người viết |
| ChartTableViVQA | 1.765 | biểu đồ / bảng | đã kiểm mẫu |
| SEA-Vision | 592 | trang tài liệu | đã kiểm mẫu |

## 2. Kết quả dev (độ chính xác theo judge)

| Nhánh | TextVQA | DocVQA | ViTextVQA | VisR-VI | Gộp |
|---|---|---|---|---|---|
| B0 | 0,753 | 0,877 | 0,667 | 0,510 | 0,710 |
| B1a (thêm pixel) | 0,760 | 0,903 | 0,663 | 0,622 | 0,742 |
| C4 (crop) | 0,797 | 0,903 | 0,740 | 0,645 | 0,777 |
| C5 (crop) | 0,793 | 0,907 | 0,743 | 0,645 | 0,778 |
| C6 bước 829 | 0,823 | 0,890 | 0,630 | 0,502 | 0,720 |
| C7 bước 829 | 0,833 | 0,887 | 0,647 | 0,522 | 0,731 |
| C7 + cửa sổ crop C5 | 0,850 | 0,923 | 0,707 | 0,546 | 0,765 |

- So với B0 (kiểm định dấu ghép cặp): LoRA chỉ tăng có ý nghĩa ở TextVQA (C7 +31/−7 câu, p ≈ 0,0001). Gộp 4 bộ C7 p = 0,08,
  C6 p = 0,40. Hai bộ tiếng Việt không tăng, ViTextVQA còn giảm nhẹ.
- VisR theo dạng đáp án:

| | short (168) | list (69) | long (14) |
|---|---|---|---|
| B0 | 0,583 | 0,319 (item_cover 0,685) | 0,571 |
| C5 | 0,714 | 0,449 (0,711) | 0,786 |
| C7 | 0,637 | 0,261 (0,535) | 0,429 |
| C7 + crop C5 | 0,708 | 0,203 | 0,286 |

- C7 + crop: tương tác (C7+crop − C7) − (C5 − B0) ở VisR short = −0,060, CI 95% [−0,137; +0,012] → không thấy crop và
  LoRA bổ sung cho nhau ở tiếng Việt; ở tiếng Anh C7+crop là cấu hình tốt nhất.

## 3. Phân tích lỗi đã làm

**(a) LoRA trả lời quá ngắn.** Độ dài trung vị câu list của VisR: gold 45 từ, B0 61, C7 20. Số câu "đáp án là tập con
thật sự của gold": ViTextVQA B0 3 → C7 13; VisR B0 5 → C7 28. Ví dụ "phô mai trứng muối" → "phô mai"; gold "Thuyết trình
và tư vấn; Cung cấp hồ sơ khí tượng" → C7 chỉ trả lời "Thuyết trình và tư vấn". LoRA tốt hơn ở câu short nhưng tụt ở
câu list, gộp lại thành không đổi.

**(b) LoRA sai dấu nhiều hơn.** ViTextVQA, số câu "bỏ dấu thì khớp gold, có dấu thì không": B0 10, C6 19, C7 17. Trong 17
câu của C7, 11 câu B0 đọc đúng dấu. Vì C7 không crop, cùng ảnh, vision và merger đóng băng, tôi kết luận lỗi dấu do
LoRA tạo thêm nằm ở phía LLM (cách giải mã), không phải ở vision. Nhiều lỗi là đổi sang từ phổ biến hơn: "Hàng Dâu" →
"hàng đầu", "Phục Sinh" → "phúc sinh", "Điện Biên Phủ" → "phú". Giả thuyết "đổi chữ IN HOA sang chữ thường gây sai
dấu" không được ủng hộ (chỉ 1/11 câu B0 chép chữ in hoa). LoRA trả lời toàn chữ thường (299/300) vì đáp án ViTextVQA,
ViInfographic trong train đều chữ thường; gold ViTextVQA cũng 100% chữ thường nên đây không phải lỗi ở bộ này.

**(c) Lợi ích của LoRA chủ yếu là định dạng.** B0 hay từ chối ("không có thông tin trong tài liệu") hoặc lan man; LoRA
trả lời thẳng. Với thước đo "đáp án có chứa gold (bỏ dấu)", vốn không phạt dài dòng: ViTextVQA B0 0,650, C7 0,640,
C5 0,750 → LoRA không đọc được nhiều hơn, crop thì có.

**(d) Lỗi chung của B0 và C7 ở ViTextVQA (71/300 câu cả hai đều sai).** Xem 40 câu: phần lớn là đọc sai ký tự/chữ số
("0998 80 86 87" → "0898…", "kenh14.vn" → "keo14v.nh"), nhìn nhầm vùng chữ trong ảnh có nhiều biển (hỏi số điện thoại
cửa hàng → đọc số khác), câu hỏi chỉ vị trí ("bên phải", "góc trên bên trái"), và một phần gold mơ hồ hoặc sai chính tả
("quãng ngãi", "punma", "hồ chi minh"). Crop C5 sửa được khoảng 40% lỗi chỉ sai dấu của B0.

**(e) Độ phân giải.** Trang VisR rộng ~1.550–3.300 px bị thu nhỏ mạnh với max_pixels = 802.816; trang train Computer
Science rộng ~700 px gần như không bị thu nhỏ. B1a (chỉ thêm pixel) tăng VisR 51,0 → 62,2, nhiều hơn mọi tác động của
LoRA. Ảnh ViTextVQA ~800 × 600 nên không bị ảnh hưởng.

## 4. Thống kê phân bố đáp án (dev so với kho train)

| Nhóm | n | Số từ (trung vị / p90) | ≥ 13 từ | Liệt kê |
|---|---|---|---|---|
| Dev ViTextVQA | 300 | 3 / 7 | 2% | 3% |
| Dev VisR | 251 | 11 / 65 | 47% | 35% |
| Train v1 tất cả | 19.913 | 3 / 9 | 6% | 10% |
| v1 Computer Science | 8.683 | 3 / 6 | 0% | 1% |
| v1 ChartTable | 1.765 | 3 / 3 | 0% | 0% |
| Kho ViTextVQA train (còn ~33k chưa dùng) | 35.159 | 3 / 9 | 4% | 2% |
| Kho MTVQA-VI | 4.011 | 3 / 16 | 14% | 19% |
| Kho ViInfographic multi-span | 3.087 | 8 / 28 | 33% | 58% |

- ViTextVQA dev cùng phân bố với ViTextVQA train, vậy mà thêm 2.000 câu ViTextVQA không giúp (B0 không train trên câu nào
  đạt 0,667; C7 0,647).
- VisR lệch xa train về độ dài và dạng liệt kê; không nguồn công khai có người viết/duyệt nào bù được.
- Thể loại 8 tài liệu VisR dev: quy định dịch vụ khí tượng hàng không (103 câu), báo cáo khuyến mãi doanh nghiệp, hồ sơ
  công ty và tạp chí kế toán-thuế, cẩm nang hướng dẫn, ba hướng dẫn sử dụng sản phẩm, tờ giới thiệu trại hè. Tức là tài
  liệu doanh nghiệp, hướng dẫn, cẩm nang; không chỉ văn bản pháp luật. Dữ liệu train Computer Science là sách tin học.

## 5. Kết luận tạm của tôi

1. Lỗi do LoRA tạo thêm (trả lời ngắn, sai dấu) nằm ở phía LLM, do adapter học theo phân bố nhãn train (ngắn), không
   phải vì LLM gốc kém (LLM gốc trả lời đúng các câu đó).
2. Lỗi chung của mọi nhánh ở tiếng Việt chủ yếu là phần nhìn (chữ nhỏ, nhiều vùng chữ, định vị), cái mà LoRA chỉ gắn
   vào LLM không sửa được; crop sửa được một phần.
3. VisR lệch miền nặng về dạng đáp án (dài, liệt kê), độ phân giải thật và thể loại tài liệu.

## 6. Kế hoạch v2 đang cân nhắc

- **v2a (không cần nhãn mới):** tăng ViTextVQA lên ~8–10k câu; thêm toàn bộ ViInfographic multi-span và MTVQA-VI; giảm
  Computer Science và ChartTable (đáp án ≤ 3 từ); ghép sao cho phân bố độ dài gần dev theo từng ô; thử gắn LoRA thêm vào
  merger. Khoảng 800–1.000 bước (~13 giờ T4).
- **v2b (nhãn mới):** lấy ~20–30 tài liệu tiếng Việt công khai đa thể loại (hướng dẫn sử dụng, tờ giới thiệu, hồ sơ công
  ty, cẩm nang, báo cáo, một phần quy định kỹ thuật), render 150–200 dpi; LLM viết câu hỏi buộc trả lời liệt kê / đoạn
  dài / ô bảng, chép nguyên văn, không giới hạn 12 từ; duyệt 100 mẫu, ngưỡng ≥ 95% đặt trước. Không dùng 19 tài liệu dev/test
  của VisR; không nhắm theo nội dung 8 tài liệu dev, chỉ theo thể loại và hình thức.
- **Có thể thêm:** tác vụ phụ "chép nguyên văn chữ trong một vùng" (tín hiệu loss trực tiếp cho việc đọc dấu), có thể
  dùng ảnh chữ Việt tổng hợp; lọc nhiễu nhãn ViTextVQA train; phép kiểm xác suất (teacher forcing) dạng đúng vs biến
  thể sai dấu ở B0 và C7 để khẳng định lỗi dấu nằm ở LLM.
- Lặp trên một tập validation riêng (split dev chính thức của ViTextVQA, trang tài liệu không dùng train); dev 2 × 2 chỉ
  để chốt; test chạy một lần.

## 7. Ràng buộc

- Không đổi model (giữ Qwen2.5-VL-3B). GPU chính là T4 16 GB (Kaggle ~30 giờ/tuần); có thể xin GPU lớn hơn nếu thật cần.
- Dữ liệu train: bộ công khai có người viết hoặc người duyệt; nhãn LLM phải qua cổng duyệt mẫu đặt trước.
- Không train trên tài liệu/ảnh dev, test; không chọn cấu hình dựa trên test.
- Phải giữ cùng prompt và cùng cách chấm cho mọi nhánh (đổi thì chạy lại tất cả).

## 8. Câu hỏi muốn hỏi

1. Các kết luận ở mục 5 có chỗ nào suy luận yếu hoặc sai? Có cách giải thích nào khác cho việc thêm 2.000 câu ViTextVQA
   cùng miền mà không cải thiện ViTextVQA?
2. Với ràng buộc ở mục 7, cách nào có khả năng cải thiện nhiều nhất trên **hai bộ tiếng Việt**, đặc biệt câu list của
   VisR và lỗi đọc chữ/dấu ở ViTextVQA? Xếp hạng theo tác động kỳ vọng và chi phí.
3. Kế hoạch v2a/v2b có lỗ hổng gì? Nên thay đổi một yếu tố mỗi vòng hay gộp nhiều thay đổi?
4. Gắn LoRA vào merger hoặc vision tower có đáng thử trên T4 không, và cần lưu ý gì (độ ổn định fp16, bộ nhớ)?
5. Làm sao tạo dữ liệu tài liệu tiếng Việt cùng miền VisR (đáp án dài, liệt kê) mà không quá khớp dev và không rò rỉ
   test? Thể loại/hình thức nào nên ưu tiên?
6. Có phép đo hay thí nghiệm rẻ nào giúp tách lỗi "nhìn" (vision/độ phân giải/định vị) khỏi lỗi "giải mã" (LLM) rõ hơn
   không?

Yêu cầu khi trả lời: nói rõ chỗ nào là suy luận, chỗ nào là kiến thức đã kiểm chứng. Nếu nhắc tới paper hay phương pháp
cụ thể, ghi tên đầy đủ để tôi tự tra; không bịa số liệu.

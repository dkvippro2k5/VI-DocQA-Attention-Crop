# Đề xuất bổ sung nhánh C9: LoRA có giám sát attention bằng khung bằng chứng

**Đồ án 2** · Dương Kiên · 19/11/2026 (sửa cùng ngày: cổng pilot, thứ tự sau C6/C7) · Bản đề xuất xin ý kiến GVHD, chưa đưa vào scope

**Điều kiện tiên quyết:** C9 chỉ bắt đầu khi đủ cả hai điều kiện. (1) C6 và C7 đã train xong, nạp lại được adapter và có kết quả trên dev. (2) Nhánh O cho thấy còn dư địa định vị trên VisR-Bench dev. Nếu quy tắc mở rộng ở scope mục 6.1 kích hoạt C8, thì C8 được ưu tiên trước C9, vì C8 kiểm khả năng định vị mà không cần thêm dữ liệu train.

## 1. Tóm tắt

Đề xuất thêm một nhánh huấn luyện **C9**:
- **Cấu hình:** giống hệt C6 (LoRA trên 12 layer chứa head đã chẩn đoán, cùng dữ liệu, cùng số bước, cùng siêu tham số), chỉ cộng thêm một số hạng phạt khi attention của các head đã chẩn đoán nằm ngoài khung bằng chứng của đáp án.
- **Đối chứng C9-R:** dùng cùng số hạng phạt, nhưng khung được dời tới vị trí ngẫu nhiên trên trang.

Thay đổi này chạm vào hai quy định đang có trong scope:
1. Mục 5 ghi "chỉ C6, C7 được huấn luyện".
2. Dữ liệu train phải được bổ sung khung bằng chứng do người duyệt.

Vì vậy em xin ý kiến thầy/cô trước khi ghi vào scope. Đề xuất kèm một **cổng dừng sau pilot** (mục 6), để không làm chậm phần chính (C3–C5, C6/C7) nếu hướng này không có tín hiệu.

## 2. Động cơ

- **Kết quả B0 (chấm bằng LLM-judge, κ = 0,92 với người):** model gốc trả lời đúng 58,3% câu đáp án ngắn trên trang tài liệu tiếng Việt (VisR-Bench-VI dev), so với 87,7% trên DocVQA. Nhóm câu hỏi về bảng chỉ đạt 17,5%.
- **Giả thuyết đang kiểm ở C3–C5:** trên trang dày chữ, mật độ chữ gần như đều nên bản đồ attention dàn trải. Khi đó crop dựa trên attention (ViCrop, HAVC) khó khoanh trúng vùng bằng chứng. Nhánh O (crop theo khung chuẩn) và tỉ lệ crop trúng khung sẽ cho biết giả thuyết này đúng tới đâu.
- **Lý do cho C9:** nếu giả thuyết đúng, can thiệp ở inference không sửa được nguyên nhân, vì head vẫn không biết nhìn vào đâu. C9 dạy trực tiếp các head đã chẩn đoán tập trung vào vùng chứa đáp án. Như vậy nó nối được ba phần của đề tài: chẩn đoán head (C4/C5), crop, và LoRA trên các layer chọn theo chẩn đoán (C6). Khác C6, giám sát ở C9 tác động lên đúng các head đã chẩn đoán, không chỉ lên layer chứa chúng.

## 3. Kết quả khảo sát dữ liệu có khung bằng chứng (bước 0)

Khảo sát ngày 19/11/2026; với từng nguồn, mức đã đọc được ghi rõ ở cột "Nguồn đã kiểm".

| Bộ | Ngôn ngữ, miền | Khung bằng chứng | Câu hỏi/đáp án | Dùng được cho C9? | Nguồn đã kiểm |
|---|---|---|---|---|---|
| ViTextVQA train (35.159 câu) | Việt, ảnh cảnh | **Không có** | Người gán | Chỉ làm dữ liệu không khung | File dữ liệu đã tải |
| ViInfographicVQA single train (12.521 câu, 1.787 ảnh) | Việt, infographic | **Không có** | Gemini sinh, người duyệt (scope 7.2) | **Có, sau khi gán khung:** 3.253 câu `image-span` (đáp án chép từ ảnh) | File dữ liệu, dataset card |
| MTVQA (VI: 4.011 câu train, 1.139 ảnh) | Việt, ảnh chứa chữ | **Không có** (chỉ có `image`, `id`, `qa_pairs`) | Người bản ngữ gán | Chỉ làm dữ liệu không khung; giấy phép CC BY-NC 4.0 | Dataset card trên Hugging Face |
| V-Doc (TranNhiem, 64.516 trang) | Việt, tài liệu | Không có | Qwen3.5 sinh đáp án và chuỗi suy luận | **Không:** nhãn LLM chưa duyệt, không có khung | README và bản preview đã tải |
| SEA-Vision (CVPR 2026), phần tiếng Việt | Việt; parsing: 1.678 trang tài liệu; TEC-VQA: 854 câu trên 225 ảnh, nhiều ảnh chụp màn hình và ảnh cảnh | **Không có** khung cho câu hỏi. File QA chỉ có ngôn ngữ, mã ảnh, câu hỏi/đáp án tiếng Trung và câu hỏi/đáp án cuối. Phần parsing có tọa độ và chữ theo khối/dòng (`layout_dets`, `poly`, `text`, `html`) | Qwen3-VL đề xuất câu hỏi tiếng Anh, dịch sang tiếng Trung để trả lời, rồi dịch ngược sang tiếng Việt; chuyên gia kiểm | **Phần VQA: không dùng.** Đáp án tiếng Việt là bản dịch ngược, không chép nguyên văn từ ảnh (ví dụ câu hỏi nhắc nhãn "Nhắc nhở" mà đáp án là "nhắc lại"). **Phần parsing: dùng được làm nguồn trang cho C9 nếu người viết câu hỏi** (kiểm ngày 20/11/2026, mục 3.1). Repo HF `xingranzhao/SEA-Vision` (commit `49cd8bd`) chưa có dataset card, chưa ghi giấy phép (bài báo dự kiến CC BY-NC 4.0) | `all_qa_data.jsonl` (7.496 dòng); toàn bộ `ground_truth.json` và ảnh trang tiếng Việt (`notebooks/seavision_check.ipynb`); người xem 20 trang mẫu |
| ReceiptVQA (60.000+ câu, 9.000+ hóa đơn) | Việt, hóa đơn | Tóm tắt không nói tới khung | Người gán | Chưa rõ; chưa thấy nơi tải | Tóm tắt arXiv 2502.19202 |
| BBox-DocVQA | Anh, bài báo khoa học | Có. Bộ đánh giá: **1.623 câu do người vẽ khung** (2 người gán độc lập, người thứ ba phân xử khi IoU < 0,9). Bộ train: 30K câu, khung do SAM3 đề xuất | Bộ train: LLM sinh, chỉ kiểm mẫu 500 câu (91,8% đạt) | Bộ train vi phạm quy định về nhãn LLM; 1.623 câu người gán là bộ đánh giá, có thể dùng cho thí nghiệm phụ tiếng Anh | Phần phương pháp, bản HTML arXiv 2511.15090 |
| DocAttriBench (296K câu) | Tài liệu, gộp từ nhiều bộ DocVQA | Có, **gán tự động** (đo độ tăng perplexity khi che từng phần tử bố cục) | Lấy từ các bộ gốc | Khung không do người duyệt | Tóm tắt arXiv 2609.20574 |
| VisR-Bench-VI (831 câu, khung do mình gán) | Việt, tài liệu | Có, người duyệt | Người duyệt | **Không:** toàn bộ đã nằm trong dev/test | — |

### 3.1. Kiểm phần parsing tiếng Việt của SEA-Vision (20/11/2026)

- **Quy mô:** 1.678 trang có `language = vi` (khớp bài báo), thuộc 9 loại tài liệu, mỗi loại 168–200 trang: sách, báo, tạp chí, bài báo khoa học, báo cáo nghiên cứu, đề thi, sách giáo khoa màu, ghi chú, slide. Trung vị 60 dòng/trang (10% thưa nhất dưới 29, 10% dày nhất trên 165 dòng).
- **Tọa độ:** 100% dòng có tọa độ hợp lệ; 94,3% dòng có chữ.
- **Nguồn gốc chữ:** chữ của nhãn lấy từ lớp chữ có sẵn trong PDF, không do người gõ. Các lỗi gặp:
  - bảng mã cũ đọc nhầm (VNI: "Caây tay cuøi" thay cho "Cây tay cùi");
  - font ánh xạ sai ("ƣ" thay cho "ư");
  - khoảng trắng chèn giữa âm tiết ("nh ững", "tuy ệt đ ẹp");
  - khối bị cắt sai;
  - chữ hoa lớn chiếm nhiều dòng (drop cap).
- **Người xem 20 trang mẫu:** 18/20 trang chữ nhãn phần lớn đúng, chỉ lỗi vài cụm. 2/20 trang lỗi nặng. Một trong hai trang lỗi nặng có ảnh trang bị hỏng font, nên chữ nhìn thấy trên ảnh không khớp với nhãn.
- **Lọc tự động:** tỉ lệ "mảnh âm tiết không có nguyên âm" (như "nh", "th" đứng riêng) bắt đúng cả 2 trang lỗi nặng (0,21 và 0,13; trang tốt hầu hết dưới 0,03). Giữ trang thỏa đủ bốn điều kiện thì còn **1.351 trang**:
  - tỉ lệ đó ≤ 0,05;
  - không có ký tự bảng mã cũ;
  - ≤ 30% dòng trống;
  - ≥ 15 dòng.
- **Trang trùng trong SEA-Vision (phát hiện 20/11/2026):**
  - Cùng một trang xuất hiện dưới nhiều mã `Google_VN_<hash>` khác nhau, có trang lặp 18 lần. Lý do có thể là cùng một PDF được tải từ nhiều URL.
  - Gộp trang có ảnh trùng byte hoặc lớp chữ gần trùng (Jaccard 5-gram ≥ 0,8, ngưỡng đặt trước) thì 1.351 trang còn **1.198 trang khác nhau**; 1.325 mã tài liệu gộp còn 1.172 cụm.
  - Chia pilot_train / pilot_holdout theo cụm tài liệu, không theo mã trong tên file.
  - Hạn chế: hai trang *khác nhau* của cùng một PDF bị tải trùng thì không phát hiện được.
- **Trùng với VisR-Bench:** dò 529 đáp án dài của VisR trong chữ của SEA, chỉ khớp các cụm chung chung, nên không trùng tài liệu.
- **Hệ quả cho cách gán:**
  - Chữ nhãn chỉ dùng để điền sẵn đáp án; người viết câu hỏi phải nhìn ảnh để xác nhận hoặc sửa đáp án.
  - Trang có ảnh không đọc được thì bỏ qua.
  - Khung bằng chứng lấy từ tọa độ dòng.
  - Câu hỏi do người viết, nên đúng quy định "nhãn do người viết hoặc người duyệt".

**Kết luận:**
- Không có bộ tiếng Việt công khai nào có sẵn câu hỏi kèm khung bằng chứng do người gán dùng được để train. Phần parsing của SEA-Vision cung cấp trang tài liệu tiếng Việt cùng miền kèm tọa độ dòng, nhưng câu hỏi phải do người viết.
- Nguồn khả thi nhất là **câu `image-span` của ViInfographicVQA**, bổ sung khung theo quy trình đã dùng cho VisR-Bench:
  1. đề xuất tự động (OCR rồi khớp chuỗi đáp án);
  2. người duyệt từng câu trên trang duyệt (chấp nhận, sửa hoặc bỏ).
- Quy trình này giữ nguyên câu hỏi và đáp án của bộ gốc, chỉ thêm khung do người duyệt, nên đúng quy định "nhãn do người viết hoặc người duyệt".
- **Đã loại** dữ liệu sinh theo luật trên ảnh chữ tự dựng (ví dụ "đọc dòng thứ 3"), dù khung có sẵn miễn phí. Lý do: scope đã quyết định không dùng câu hỏi sinh theo luật hay sinh bằng LLM để train.

## 4. Phương pháp

**Hàm mất mát:**

```
L = L_đáp_án + λ · L_att
L_att = − log Σ_{patch ∈ khung} ā(patch)
```

- **ā** là attention trung bình trên các head đã chẩn đoán ở C5. Nó được tính từ **token cuối của câu hỏi** (vị trí sinh token đáp án đầu tiên) tới các token ảnh, rồi chuẩn hóa trên các token ảnh.
  - Chọn vị trí này vì ViCrop và HAVC lấy tín hiệu crop từ đúng vị trí đó. Nhờ vậy, attention được dạy cũng chính là attention dùng để crop.
- **L_att chỉ tính trên câu có khung.** Câu không khung chỉ có L_đáp_án. Ở C6, C7, C9 và C9-R, tập dữ liệu và số bước giống hệt nhau.
- **Cách tính hiệu quả:** không bật eager attention cho cả 36 layer.
  - Hook vào các layer có head được giám sát để lấy query và key (sau mRoPE), rồi tính lại softmax chỉ cho một hàng (token cuối câu hỏi) và chỉ cho các head được giám sát.
  - Chi phí bộ nhớ chỉ cỡ (số head × số token ảnh). Các layer còn lại vẫn dùng SDPA.
- **λ:** chọn trên dev trong {0,25; 0,5; 1,0}. C9-R dùng λ của C9.

**Công trình gần nhất:**
- *Esmaeilkhani và Latecki, arXiv 2511.12738.* Em đọc phần phương pháp và kết quả qua bản HTML, chưa đọc kỹ toàn văn.
  - Cách làm: thêm loss KL giữa attention từ token đáp án cuối tới token ảnh và bản đồ dựng từ khung/điểm chuẩn; LoRA trên Qwen2.5-VL-7B và LLaVA-1.5-7B.
  - Kết quả: tăng 6–20 điểm trên các tác vụ hình học tổng hợp và chỉ điểm, nhưng chỉ tăng 0,6–0,8 điểm trên RefCOCO. **Họ không thử trên VQA giàu chữ.**
  - Ablation của họ: giám sát mọi layer (70,2%) tốt hơn giám sát 5 head chọn sẵn (64,8%). Đây là rủi ro trực tiếp cho thiết kế nhắm head của C9 (mục 7).

**Phân biệt với công trình đã có:** đề tài giám sát đúng các head do chẩn đoán chữ tiếng Việt chọn ra, trên dữ liệu VQA giàu chữ, và đánh giá khả năng chuyển sang trang tài liệu dày chữ.

## 5. Thiết kế thí nghiệm và các phép đo

| Nhánh | Gắn LoRA | Loss | Khung |
|---|---|---|---|
| C6 (đã có) | Layer có head đã chẩn đoán | L_đáp_án | — |
| C7 (đã có) | 36 layer | L_đáp_án | — |
| **C9** | Như C6 | L_đáp_án + λ·L_att trên head đã chẩn đoán | Khung chuẩn |
| **C9-R** | Như C6 | Như C9 | Khung dời ngẫu nhiên, cùng kích thước |

- **C9-R** là đối chứng bắt buộc. Shrestha, Kafle và Kanan (ACL 2020, "A Negative Case Analysis of Visual Grounding Methods for VQA"; em mới đọc tóm tắt) cho thấy mức tăng của các phương pháp giám sát vùng nhìn trong VQA chủ yếu đến từ hiệu ứng điều chuẩn: giám sát bằng vùng ngẫu nhiên cũng cho mức tăng tương tự. Nếu C9 không hơn C9-R thì không thể nói "nhìn đúng chỗ giúp đọc tốt hơn".
- **So sánh (thêm vào nhóm so sánh phụ, hiệu chỉnh Holm):** C9 vs C6 (tác dụng của giám sát attention), C9 vs C9-R (tác dụng của vị trí khung). Chỉ số: tỉ lệ đúng theo judge, nhóm `short` của VisR-Bench-VI; McNemar.
- **Phép đo cơ chế** (VisR-Bench có khung chuẩn): tỉ lệ attention của các head đã chẩn đoán rơi vào khung bằng chứng, và tỉ lệ crop HAVC trúng khung, đo cho B0, C6, C9, C9-R. Kết quả mạnh nhất là phép đo cơ chế và độ chính xác cùng tăng ở C9 mà không tăng ở C9-R.
- **Phân tích thăm dò (không kiểm định):** dùng attention của C9 làm tín hiệu crop.
- So sánh chính của đồ án (C5 vs C4) giữ nguyên.

## 6. Dữ liệu, tài nguyên và cổng dừng

**Dữ liệu có khung (ước tính, đo lại sau pilot):**
- Pilot: 500 câu `image-span` (khoảng 400 câu train, 100 câu giữ riêng để đo, chia theo ảnh).
- Nếu qua cổng dừng: mở rộng lên khoảng 2.000 câu.
- Công duyệt ước tính khoảng 1 ngày cho mỗi 500–600 câu, theo tốc độ duyệt VisR-Bench, tức khoảng 4 ngày công cho 2.000 câu. Việc duyệt làm song song với lúc GPU chạy các nhánh crop.

**GPU (ước tính, sẽ đo bằng lượt chạy thử):**
- Thiết lập train: T4, fp16 với trọng số LoRA ở fp32 và loss scaling, gradient checkpointing, batch 1 với tích lũy gradient, `max_pixels` khoảng 512–768·28·28.
- Mỗi lượt train đầy đủ khoảng 5–8 giờ, lưu checkpoint định kỳ để chạy tiếp qua nhiều phiên Kaggle/Colab.
- Tổng phần thêm (pilot 3 lượt ngắn C6/C9/C9-R, chọn λ 3 lượt rút gọn, C9 và C9-R mỗi nhánh 1 lượt đầy đủ): khoảng 28–38 giờ GPU trong tuần 8–9. Phần pilot riêng khoảng 4–6 giờ.
- Chạy được bằng Kaggle (khoảng 30 giờ/tuần) cộng Colab, nhưng phải giữ đủ khoảng 40–50 giờ cho lượt test ở tuần 11.

**Chọn mẫu gần miền trước khi gán khung (khai báo trước):**
- **Lý do:** trên infographic, đáp án thường nổi bật nhờ cỡ chữ, màu hoặc vị trí. Trên trang tài liệu, đáp án có thể là một con số giữa nhiều ô gần giống nhau, phải dựa vào câu hỏi mới chọn được. Nếu train trên ảnh "dễ", C9 có thể chỉ học dồn attention vào vùng nổi bật.
- **Nguồn ưu tiên (cập nhật 20/11/2026):** 1.351 trang tiếng Việt đã lọc của SEA-Vision, còn 1.198 trang sau khi bỏ trùng (mục 3.1).
  - Cùng miền với VisR-Bench, có tọa độ dòng.
  - Người viết câu hỏi trên trang, đáp án điền sẵn từ chữ nhãn rồi người xác nhận theo ảnh.
  - Chia train/holdout của pilot theo cụm tài liệu sau khi bỏ trùng (mục 3.1), không theo mã trong tên file vì cùng một trang có thể mang nhiều mã.
  - Câu hỏi do Codex đề xuất (một câu mỗi trang, xem ảnh), người duyệt từng câu: giữ, sửa (cả câu hỏi, đáp án lẫn khung) hoặc bỏ. Đến 22/11/2026 Codex đã làm 819/1.351 trang.
- **Sàng lọc các nguồn dự phòng:** xem 30–50 ảnh từ mỗi nguồn trước khi gán:
  - câu `image-span` của ViInfographicVQA;
  - ảnh dạng tài liệu trong phần train MTVQA tiếng Việt (CC BY-NC 4.0, dùng cho học thuật);
  - nếu cần thêm câu hỏi bảng: ChartTableViVQA (GPT-4o sinh, người Việt duyệt; giấy phép cần kiểm).
- **Tiêu chí ưu tiên:** trang dày chữ; chữ đích nhỏ sau khi Qwen thu ảnh; đáp án nằm trong thân văn bản hoặc trong bảng; trên trang có các vùng chữ tương tự dễ gây nhầm.
- **Ngưỡng của tiêu chí** lấy từ phân bố nhãn của VisR-Bench dev (độ phân giải hiệu dụng, diện tích đích, loại bằng chứng, tính bằng cùng code `split_visr.py`), không dùng kết quả model.
- **Quy ước khung giống VisR-Bench:**
  - Khung chỉ bao vùng chứa đáp án. Với câu hỏi bảng là ô đáp án; trên VisR, khung của câu bảng có diện tích trung vị 0,32% trang, so với 1,41% ở câu văn bản.
  - Tiêu đề hàng/cột cần để chọn đúng ô được ghi vào một trường riêng (`context_bbox`), chỉ dùng để phân tích, không đưa vào loss.
  - Lý do: phép đo cơ chế trên VisR dev tính theo khung đáp án. Train bằng khung lớn hơn (kèm tiêu đề) sẽ làm lệch phép đo đó.
- Số mẫu MTVQA thực sự phù hợp chỉ biết sau khi xem ảnh. Không đủ 500 câu gần miền thì giảm cỡ pilot, không nới tiêu chí.

**Pilot (khai báo trước):**
- **Ba nhánh rút gọn:** C6-pilot, C9-pilot và C9-R-pilot, cùng dữ liệu, cùng số bước.
- **Dữ liệu:** 500 câu có khung lấy từ các câu SEA-Vision đã duyệt, chia train/holdout **theo cụm tài liệu** (khoảng 400/100 câu), không tài liệu nào nằm ở cả hai phần.
- **Khung sai của C9-R:** cùng kích thước với khung thật, đặt ở vùng có mật độ chữ tương tự, và không đè lên khung bằng chứng thật.
- SEA-Vision chưa có dataset card và giấy phép (commit 49cd8bd). Dữ liệu chỉ dùng cho nghiên cứu, không phân phối lại ảnh; hỏi tác giả về giấy phép trước khi công bố bộ câu hỏi. Nếu dùng nguồn dự phòng (ViInfographicVQA, MTVQA) thì kiểm điều khoản của nguồn đó trước khi gán khung.

**Cổng dừng hai bước:**
1. **Trên 100 câu holdout:** tỉ lệ attention trong khung của C9-pilot phải cao hơn **cả** C6-pilot và C9-R-pilot. Báo cáo cả mức tăng tuyệt đối lẫn tương đối, vì tăng 1,5 lần có thể đến từ một mức nền rất thấp. Ngưỡng: tăng tuyệt đối ít nhất 10 điểm % so với C6-pilot. Đồng thời, tỉ lệ đúng theo judge của C9-pilot không thấp hơn C6-pilot quá 5 điểm.
2. **Trên VisR-Bench dev (168 câu `short`, 8 tài liệu)**, chỉ xét khi bước 1 đạt. Mỗi nhánh pilot sinh cửa sổ crop từ attention của các head đã chẩn đoán; **model đọc cố định là B0**, chỉ cửa sổ crop thay đổi. Phải đạt đủ ba điều kiện:
   - (a) Tỉ lệ crop trúng khung bằng chứng của C9-pilot cao hơn cả C6-pilot lẫn C9-R-pilot.
   - (b) Tỉ lệ đúng theo judge của B0 đọc với cửa sổ C9-pilot cao hơn khi đọc với cửa sổ C6-pilot và với cửa sổ C9-R-pilot, **mỗi hiệu ít nhất 3 điểm %**.
   - (c) Mức tăng ở (b) so với C6-pilot không âm ở đa số tài liệu dev có từ 5 câu `short` trở lên, để mức tăng không đến từ vài câu của một tài liệu.
   - Ngưỡng 3 điểm % xấp xỉ một sai số chuẩn của hiệu ghép cặp trên 168 câu. Đây là mức tín hiệu đủ để bỏ thêm công gán khung, không phải kiểm định. Ngưỡng chốt trước khi chạy pilot.
- **Chỉ khi qua cả hai bước** mới mở rộng gán khung lên khoảng 2.000 câu.
- **Không đạt:**
  - Dừng C9, báo cáo như một kết quả âm kèm số liệu pilot, và chuyển hướng này sang khóa luận. C6, C7 không bị ảnh hưởng.
  - Nếu attention và độ trúng crop tăng mà tỉ lệ đúng đi ngang, báo cáo như một kết quả về cơ chế.
  - Nếu C9 tiến bộ trên holdout SEA-Vision mà VisR dev đi ngang, khả năng là khác biệt giữa hai bộ trang (SEA lấy từ PDF tải trên mạng, VisR là tài liệu nhiều trang) hoặc giữa cách đặt câu hỏi của Codex và của VisR. Không gán thêm cùng loại trước khi xem lỗi trên VisR dev.

## 7. Rủi ro

| Rủi ro | Ảnh hưởng | Cách xử lý |
|---|---|---|
| Lệch miền: khung học trên trang SEA-Vision (hoặc infographic nếu phải dùng nguồn dự phòng), đánh giá trên VisR | C9 không chuyển sang VisR | Đo tỉ lệ attention trong khung trên VisR-Bench dev ngay sau pilot; báo cáo cả khi âm |
| Học vùng nổi bật thay vì dùng câu hỏi: trên infographic đáp án thường nổi về cỡ chữ, màu, vị trí | Attention dồn vào vùng nổi bật, không phân biệt được các ô giống nhau trên trang tài liệu | Chọn mẫu gần miền trước khi gán (trang dày chữ, có vùng gây nhầm); cổng dừng bước 2 đo trên VisR dev |
| Giám sát vài head kém hơn giám sát mọi layer (ablation của 2511.12738) | C9 yếu vì thiết kế nhắm head | Ghi nhận như một phát hiện; nếu còn tài nguyên, thêm C9-all (giám sát mọi layer) như phân tích phụ, không kiểm định |
| Mức tăng chỉ do điều chuẩn | Kết luận sai về cơ chế | Đối chứng C9-R |
| fp16 trên T4 bị NaN khi train | Mất lượt chạy | LoRA giữ ở fp32, loss scaling, lưu checkpoint thường xuyên |
| Công duyệt khung vượt dự kiến | Trễ tuần 8–9 | Cổng dừng; giới hạn 2.000 câu; chỉ lấy câu có một vùng đáp án rõ ràng |
| Độ nhạy của test | MDE khoảng 4,5–6,4 điểm với 387 câu `short` | Báo cáo khoảng tin cậy; kết quả âm vẫn báo cáo |

## 8. Thay đổi tiến độ

| Tuần | Kế hoạch hiện tại | Thêm cho C9 |
|---|---|---|
| 6–7 | B1, C3–C5, R, O trên dev; chạy thử C7 | Xin ý kiến; dựng đề xuất khung tự động và trang duyệt; duyệt 500 câu pilot (việc của người, không tốn GPU) |
| 8 | Train C7, C6; chọn siêu tham số trên dev | Khi C6/C7 đã chạy được và O cho thấy dư địa: pilot C6, C9, C9-R rút gọn; **cổng dừng** |
| 9 | (tiếp) C6, C7; C8 nếu kích hoạt | Nếu qua cổng: duyệt thêm tới khoảng 2.000 câu; chọn λ; train C9, C9-R |
| 10 | Chốt cấu hình mọi nhánh | C9 chưa có kết quả dev đầy đủ thì không đưa vào test; báo cáo pilot như phân tích thăm dò |
| 11 | Test một lần | Thêm C9, C9-R vào lượt test nếu đã chốt ở tuần 10 |

Với thứ tự này, C9 đầy đủ rất sát hạn tuần 10. Khả năng thực tế là ĐA2 dừng ở pilot kèm quyết định của cổng dừng, còn bản đầy đủ chuyển sang khóa luận.

## 9. Điều em xin ý kiến

1. Có đồng ý thêm C9 và C9-R vào ĐA2 ở mức pilot có điều kiện (sau C6/C7, kèm cổng dừng ở mục 6) không ạ? Nếu đồng ý, em sẽ sửa scope mục 5 và 6 trước khi có kết quả dev của C3–C5.
2. Có chấp nhận nguồn câu hỏi và khung là "Codex đề xuất + người duyệt từng câu" trên trang tài liệu SEA-Vision không ạ? (Nguồn dự phòng: ViInfographicVQA, MTVQA.)
3. **Đối chứng đúng dữ liệu cho bản C9 đầy đủ (sửa 24/11/2026).** Nếu thầy/cô đồng ý đưa các câu SEA-Vision đã duyệt (`pilot_train`) vào dữ liệu train chung của C6/C7 (scope mục 7.2), C9 train đúng trên dữ liệu của C6 và chỉ khác loss, nên không cần thêm lượt C6 nào. Phần `pilot_holdout` vẫn nằm ngoài dữ liệu train. Nếu không đồng ý, em giữ phương án (a) thêm một lượt C6 trên dữ liệu công khai + SEA (khoảng 5–8 giờ GPU) hoặc (b) chỉ kết luận ở mức pilot. Thầy/cô thấy thế nào ạ?
4. Có nên thêm thí nghiệm phụ tiếng Anh trên 1.623 câu người gán của BBox-DocVQA (đo tỉ lệ attention trong khung, không train) không, hay để sang khóa luận?

## Tài liệu tham khảo

- R. Shrestha, K. Kafle, C. Kanan. *A Negative Case Analysis of Visual Grounding Methods for VQA.* ACL 2020, tr. 8172–8181. arXiv:2004.05704. (Đọc tóm tắt.)
- P. Esmaeilkhani, L. J. Latecki. *Direct Visual Grounding by Directing Attention of Visual Tokens.* arXiv:2511.12738. (Đọc phần phương pháp và kết quả qua bản HTML.)
- W. Yu và cộng sự. *BBox DocVQA: A Large Scale Bounding Box Grounded Dataset for Enhancing Reasoning in Document Visual Question Answer.* arXiv:2511.15090. (Đọc phần xây dựng dữ liệu qua bản HTML.)
- L. De Grandis và cộng sự. *DocAttriBench: Benchmarking Answer Grounding in Document Visual Question Answering.* arXiv:2609.20574. (Đọc tóm tắt.)
- *MTVQA: Benchmarking Multilingual Text-Centric Visual Question Answering.* arXiv:2405.11985; dataset card `ByteDance/MTVQA`. (Đọc tóm tắt và dataset card.)
- ReceiptVQA, trong *LiGT: Layout-infused Generative Transformer for Visual Question Answering on Vietnamese Receipts.* arXiv:2502.19202. (Đọc tóm tắt.)

Danh sách tác giả đầy đủ và BibTeX sẽ lấy từ arXiv/Semantic Scholar khi đưa vào [Related_work_References.md](Related_work_References.md).

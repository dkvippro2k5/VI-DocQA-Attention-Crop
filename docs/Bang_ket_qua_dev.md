# Bảng kết quả trên dev, tách theo loại thay đổi

File sinh bằng `python -X utf8 -m src.eval.results_table`, không sửa tay.

Tập dev: 1151 câu (TextVQA 300, DocVQA 300, ViTextVQA 300, VisR-Bench 251). Số trong bảng là tỉ lệ đúng (%) do LLM-judge chấm với cùng câu hỏi và cùng prompt. TextVQA và DocVQA là tiếng Anh; ViTextVQA và VisR-Bench là tiếng Việt. Đây là số trên dev, đã dùng để chọn cấu hình, chưa phải kết quả cuối.

*Sửa / hỏng*: số câu B0 sai mà nhánh này đúng / số câu B0 đúng mà nhánh này sai.

## Nhóm 1. Không train, chỉ đổi ảnh đưa vào model

Trọng số của model giữ nguyên. Các nhánh crop đều đưa ảnh gốc kèm một vùng cắt phóng to; chúng khác nhau ở cách chọn vùng cắt.

| Nhánh | Thay đổi về kỹ thuật | TextVQA | DocVQA | ViTextVQA | VisR-Bench | Gộp | Sửa / hỏng |
|---|---|---|---|---|---|---|---|
| **B0** | Mốc: model gốc Qwen2.5-VL-3B, một ảnh nguyên | 75,3 | 87,7 | 66,7 | 51,0 | 71,0 | – |
| **B1a** | Tăng gấp đôi số điểm ảnh tối đa, không cắt | 76,0 | 90,3 | 66,3 | 62,2 | 74,2 | 70 / 33 |
| **R** | Vùng cắt ngẫu nhiên, cùng kích thước với C5 (đối chứng) | 78,0 | 88,3 | 70,0 | 52,2 | 73,0 | 65 / 42 |
| **C3** | Vùng cắt theo attention của cả layer 22 (ViCrop) | 79,3 | 90,3 | 69,3 | 55,8 | 74,5 | 73 / 33 |
| **C4** | Vùng cắt theo attention của các head chọn bằng chữ tiếng Anh (HAVC) | 79,7 | 90,3 | 74,0 | 64,5 | 77,7 | 113 / 36 |
| **C5** | Như C4, chỉ đổi ảnh chọn head sang chữ tiếng Việt có dấu | 79,3 | 90,7 | 74,3 | 64,5 | 77,8 | 114 / 36 |

## Nhóm 2. Train LoRA, bộ dữ liệu v1

Một ảnh nguyên như B0. Dữ liệu v1: 19.913 câu, phần lớn đáp án ngắn. Hai nhánh cùng dữ liệu, chỉ khác chỗ gắn LoRA.

| Nhánh | Thay đổi về kỹ thuật | TextVQA | DocVQA | ViTextVQA | VisR-Bench | Gộp | Sửa / hỏng |
|---|---|---|---|---|---|---|---|
| **C6 v1** | LoRA ở 12 layer chứa head đã chẩn đoán | 82,3 | 89,0 | 63,0 | 50,6 | 72,1 | 90 / 77 |
| **C7 v1** | LoRA ở cả 36 layer | 83,3 | 88,7 | 64,7 | 52,2 | 73,1 | 100 / 76 |

## Nhóm 3. Train LoRA, bộ dữ liệu v2

**Kỹ thuật LoRA giống hệt nhóm 2** (chỗ gắn, rank 16, learning rate, hàm loss). Chỉ đổi dữ liệu và lịch train: 8.000 câu, khoảng 1/3 là đáp án dài hoặc nhiều ý; lịch 1.000 bước, dùng bước 333 (v1: lịch 2.489 bước, dùng bước 829).

| Nhánh | Thay đổi về kỹ thuật | TextVQA | DocVQA | ViTextVQA | VisR-Bench | Gộp | Sửa / hỏng |
|---|---|---|---|---|---|---|---|
| **C6 v2** | Như C6 v1, đổi dữ liệu và lịch train | 81,7 | 87,7 | 62,0 | 53,8 | 72,0 | 90 / 78 |
| **C7 v2** | Như C7 v1, đổi dữ liệu và lịch train | 82,3 | 89,3 | 66,7 | 59,0 | 75,0 | 108 / 62 |

## Nhóm 4. Kết hợp hai cách

Dùng lại các thành phần ở trên, không train thêm.

| Nhánh | Thay đổi về kỹ thuật | TextVQA | DocVQA | ViTextVQA | VisR-Bench | Gộp | Sửa / hỏng |
|---|---|---|---|---|---|---|---|
| **C7 v1 + C5** | C7 v1 đọc ảnh nguyên kèm vùng cắt của C5 | 85,0 | 92,3 | 70,7 | 54,6 | 76,5 | 148 / 84 |
| **C7 v1 + B1a** | C7 v1 đọc ảnh có gấp đôi điểm ảnh (chỉ chạy hai bộ tiếng Việt) | – | – | 66,3 | 56,6 | – | – |
| **H** | Chọn giữa câu trả lời của C5 và C7 v2 theo độ tin cậy của model gốc | 79,3 | 88,7 | 72,0 | 64,9 | 76,7 | 96 / 30 |

## So từng cặp: hai nhánh khác nhau ở điểm nào

Mỗi ô: số câu nhánh trước đúng mà nhánh sau sai / ngược lại (p McNemar chính xác, chưa hiệu chỉnh cho nhiều phép so sánh).

| Cặp | Điểm khác nhau | Tiếng Anh (600 câu) | Tiếng Việt (551 câu) |
|---|---|---|---|
| C5 và C4 | Ngôn ngữ của ảnh dùng để chọn head | 3 / 3 (1,000) | 2 / 1 (1,000) |
| C4 và C3 | Cách lấy bản đồ attention và hàm lấy hộp | 17 / 16 (1,000) | 69 / 33 (< 0,001) |
| C5 và R | Vị trí vùng cắt | 28 / 17 (0,135) | 70 / 26 (< 0,001) |
| C5 và B1a | Thêm điểm ảnh vào một vùng (C5) hay cả ảnh (B1a) | 28 / 17 (0,135) | 61 / 31 (0,002) |
| C7 v1 và C6 v1 | Số layer gắn LoRA (36 so với 12), dữ liệu v1 | 11 / 9 (0,824) | 25 / 16 (0,211) |
| C7 v2 và C6 v2 | Số layer gắn LoRA (36 so với 12), dữ liệu v2 | 11 / 4 (0,118) | 42 / 15 (< 0,001) |
| C6 v2 và C6 v1 | Dữ liệu và lịch train; kỹ thuật giữ nguyên | 5 / 11 (0,210) | 34 / 29 (0,615) |
| C7 v2 và C7 v1 | Dữ liệu và lịch train; kỹ thuật giữ nguyên | 9 / 10 (1,000) | 53 / 30 (0,015) |
| C5 và C7 v2 | Crop không train so với train LoRA | 31 / 36 (0,625) | 83 / 46 (0,001) |

## Nhóm 5. Mốc tham chiếu: model công khai

Không phải phương pháp của đồ án. Cùng câu hỏi và judge. *same*: cùng số điểm ảnh tối đa với B0, cùng prompt, giải mã greedy; *author*: theo model card của tác giả và chỉ đưa câu hỏi, không kèm câu chỉ dẫn. Các model này có thể đã thấy ảnh ViTextVQA khi train, nên nhìn vào cột VisR-Bench (scope mục 6.4).

| Model | Chế độ | Vai trò | TextVQA | DocVQA | ViTextVQA | VisR-Bench | Gộp | Số từ (trung vị) |
|---|---|---|---|---|---|---|---|---|
| vintern-1b | same | tinh chỉnh tiếng Việt | 50,3 | 65,0 | 64,7 | 34,3 | 54,4 | 5 |
| vintern-3b | same | tinh chỉnh tiếng Việt (ghép Qwen2.5-3B với InternViT, không có bản gốc) | 64,0 | 71,7 | 75,0 | 38,6 | 63,3 | 3 |
| internvl-1b | same | bản gốc của vintern-1b | 55,3 | 73,0 | 38,7 | 6,8 | 45,0 | 4 |
| erax-2b | same | tinh chỉnh tiếng Việt | 62,0 | 73,3 | 42,3 | 37,8 | 54,6 | 16 |
| qwen2vl-2b | same | bản gốc của erax-2b | 74,3 | 76,7 | 39,3 | 17,9 | 53,5 | 4 |
| vintern-1b | author | tinh chỉnh tiếng Việt | 70,3 | 73,7 | 74,7 | 49,8 | 67,9 | 10 |
| vintern-3b | author | tinh chỉnh tiếng Việt (ghép Qwen2.5-3B với InternViT, không có bản gốc) | 70,7 | 76,7 | 76,7 | 54,2 | 70,2 | 10 |
| erax-2b | author | tinh chỉnh tiếng Việt | – | 74,7 | 64,7 | 40,6 | – | 11 |
| internvl-1b | author | bản gốc của vintern-1b | 72,0 | 79,0 | 50,7 | 11,6 | 55,1 | 12 |
| qwen2vl-2b | author | bản gốc của erax-2b | 76,3 | 87,0 | 38,0 | 21,9 | 57,3 | 15 |
| erax-7b | same | tinh chỉnh tiếng Việt, lớn hơn model của đồ án | 82,7 | 90,3 | 74,0 | 57,8 | 77,0 | 6 |
| qwen2vl-7b | same | bản gốc của erax-7b | 85,7 | 92,7 | 65,7 | 42,2 | 72,8 | 3 |
| erax-7b | author | tinh chỉnh tiếng Việt, lớn hơn model của đồ án | 84,3 | 87,7 | 74,3 | 64,5 | 78,3 | 10 |
| qwen2vl-7b | author | bản gốc của erax-7b | 85,7 | 92,7 | 58,3 | 47,0 | 71,9 | 13 |

Mức tăng so với chính bản gốc (điểm %), đặt cạnh các nhánh của đồ án:

| So sánh | TextVQA | DocVQA | ViTextVQA | VisR-Bench |
|---|---|---|---|---|
| vintern-1b − internvl-1b (same) | -5,0 | -8,0 | +26,0 | +27,5 |
| erax-2b − qwen2vl-2b (same) | -12,3 | -3,3 | +3,0 | +19,9 |
| vintern-1b − internvl-1b (author) | -1,7 | -5,3 | +24,0 | +38,2 |
| erax-2b − qwen2vl-2b (author) | – | -12,3 | +26,7 | +18,7 |
| erax-7b − qwen2vl-7b (same) | -3,0 | -2,3 | +8,3 | +15,5 |
| erax-7b − qwen2vl-7b (author) | -1,3 | -5,0 | +16,0 | +17,5 |
| C5 − B0 | +4,0 | +3,0 | +7,7 | +13,5 |
| C7 v2 − B0 | +7,0 | +1,7 | +0,0 | +8,0 |

Kiểm judge trên cách trả lời của các model này: Gemma 4 12B chấm lại cùng 50 câu VisR-Bench đáp án ngắn. Số câu hai judge đồng ý: B0 49/50; vintern-1b/same 47/50; vintern-3b/same 47/50; erax-2b/same 43/50; vintern-1b/author 47/50; vintern-3b/author 49/50; erax-2b/author 48/50; erax-7b/same 49/50; erax-7b/author 48/50.

Chưa chấm đủ bốn bộ: erax-2b/author (đã có DocVQA, ViTextVQA, VisR-Bench).

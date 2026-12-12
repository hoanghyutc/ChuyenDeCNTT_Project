# Tìm kiếm ảnh bằng ngôn ngữ tự nhiên (CLIP + FAISS + BLIP-ITM)

Hệ thống truy xuất ảnh đa ngôn ngữ (Tiếng Việt / Tiếng Anh) hỗ trợ tìm kiếm theo **văn bản**, **ảnh mẫu**, hoặc **kết hợp ảnh + văn bản (Hybrid)** trên bộ dữ liệu 2.007 ảnh thuộc 10 chủ đề, tích hợp giao diện web **Gradio**.

---

## 1. Cấu trúc tệp & thư mục

- [Natural_Image_Search_Project1_Ver3_KQ_Comments.ipynb](Natural_Image_Search_Project1_Ver3_KQ_Comments.ipynb): Notebook chính chạy toàn bộ pipeline (kiểm tra dữ liệu, tạo embedding/index, hiệu chỉnh OOD, đánh giá VAL/TEST, đo latency, phân tích lỗi và khởi chạy Gradio).
- `ChuyenDeCNTT/data/`: Tập ảnh gốc gồm 10 thư mục chủ đề (`Clothing`: 168, `Flower`: 200, `Food`: 260, `Fruit`: 237, `Furniture`: 204, `Landscape`: 260, `Meterial`→`Material`: 129, `Sports`→`Sport`: 144, `Techdevices`→`TechDevice`: 200, `Vehicles`: 205).
- `ChuyenDeCNTT/artifacts/`:
  - `metadata/`: `images_metadata.csv`, `dataset_validation.json`.
  - `embeddings/`: `clip_image_embeddings.npy` (`2007 × 512`, float32, L2-normalized), `vector_ids.json`, `embedding_manifest.json`.
  - `faiss/`: `clip_index_flat_ip.faiss` (`IndexFlatIP`), `vector_ids.json`, `index_manifest.json`.
  - `cache/`: `blip_itm_scores.sqlite` (30.228 bản ghi điểm BLIP đã cache, đồng bộ từ SQLite cục bộ lên Drive).
- `ChuyenDeCNTT/outputs/`:
  - `evaluation/`: Kết quả đánh giá VAL/TEST (`val_summary.csv`, `test_summary.csv`, `*_per_query.csv`), `ood_*.csv`/`ood_thresholds.json`, `latency_benchmark.csv`, `storage_report.json`, `error_analysis_*.csv`, `queries.csv`, `manual_queries.csv`, `user_query_evaluations.csv`.
  - `figures/`: Biểu đồ phân bố chủ đề, ablation trọng số/prompt và contact sheet Top-1 (`test_queries_top1_contact_sheet.jpg`).
  - `reports/`: Bảng tổng hợp báo cáo (`runtime_summary.json`, `*_for_report.csv`).
  - `traces/`: `query_traces.jsonl` (77 trace truy vấn thực tế).

---

## 2. Luồng xử lý tổng quát

### A. Luồng Offline (Chuẩn bị dữ liệu & Chỉ mục)
1. **Kiểm tra dữ liệu**: Quét 10 thư mục, chuẩn hóa tên chủ đề, kiểm tra đọc ảnh RGB/EXIF, tính MD5 đối chiếu `images_metadata.csv` (giữ ảnh trùng có cờ `is_exact_duplicate`).
2. **Mã hóa ảnh**: Dùng `openai/clip-vit-base-patch32` tạo vector `512` chiều (chuẩn hóa L2, `float32`) theo batch; kiểm tra manifest + SHA-256 trước khi tái sử dụng cache.
3. **Lập chỉ mục FAISS**: Đưa toàn bộ vector ảnh vào `faiss.IndexFlatIP` (khớp 1-1 thứ tự `image_id`).

### B. Luồng Online (Truy xuất & Tái xếp hạng)
1. **Tiền xử lý truy vấn**:
   - Nhận `query_text`, `query_image` hoặc cả hai.
   - Tự động nhận diện ngôn ngữ (`detect_language`: `vi` / `en`). Với `text_encoder='clip'` hoặc bước chấm BLIP, tiếng Việt được dịch sang tiếng Anh qua `Helsinki-NLP/opus-mt-vi-en`; với `Multilingual CLIP`, tiếng Việt được giữ nguyên để mã hóa trực tiếp.
   - Áp dụng **Prompt Template** (`P1`, `P2`, `P3`).
2. **Mã hóa truy vấn**:
   - Tạo `text_vec` (`512-d`) và/hoặc `image_vec` (`512-d`), chuẩn hóa L2.
   - Nếu **Hybrid** (ảnh + chữ): trộn $v_{\text{hybrid}} = \text{norm}(\alpha \cdot v_{\text{text}} + (1 - \alpha) \cdot v_{\text{image}})$.
3. **Cổng lọc OOD (Out-of-Domain Gate)**:
   - Tính max cosine similarity của riêng `text_vec` trên toàn kho (hoặc trong các category đã lọc). Nếu `< ood_threshold`, từ chối truy vấn bằng `OutOfDomainQueryError` và ghi trace.
4. **Truy xuất thô (FAISS Stage 1)**:
   - Tìm Top-$N$ ứng viên gần nhất theo Inner Product (hỗ trợ lọc theo `categories`).
5. **Tái xếp hạng BLIP-ITM & Hard-negative (Stage 2, tùy chọn)**:
   - Chấm xác suất khớp ảnh–văn bản $P(\text{match}) = \text{softmax}(\text{itm\_score})[:, 1]$ bằng `Salesforce/blip-itm-base-coco` (ưu tiên đọc từ SQLite cache).
   - Nếu có `hard_negative_texts` (tối đa 3 câu), tính `margin = blip_score - max(neg_scores)` rồi trộn với điểm dương theo `hard_negative_strength`.
   - Chuẩn hóa Min-Max (`clip_norm`, `blip_norm`) và tính điểm cuối: `final_score = w_clip * clip_norm + w_blip * blip_norm`.
6. **Trả kết quả & Logging**: Trả Top-$K$ ($5$ hoặc $10$) kèm điểm thành phần, độ trễ từng bước, `trace_id` và giao diện **Gradio** (tab Tìm kiếm & tab Đóng góp truy vấn mới).

---

## 3. Các khái niệm chính

| Khái niệm | Mô tả ngắn gọn |
|---|---|
| **CLIP Bi-encoder** | `openai/clip-vit-base-patch32` chiếu ảnh và văn bản (tối đa 77 token) vào chung không gian vector 512 chiều để tìm kiếm nhanh. |
| **Multilingual CLIP** | `sentence-transformers/clip-ViT-B-32-multilingual-v1` (512 chiều) mã hóa trực tiếp truy vấn tiếng Việt mà không cần qua bước dịch máy. |
| **Opus-MT (`vi→en`)** | `Helsinki-NLP/opus-mt-vi-en` dịch truy vấn tiếng Việt sang tiếng Anh cho CLIP chuẩn và BLIP-ITM (có LRU cache tối đa 4.096 câu). |
| **FAISS `IndexFlatIP`** | Chỉ mục tìm kiếm vector chính xác dựa trên tích vô hướng; do vector đã L2-normalize nên Inner Product chính là **Cosine Similarity**. |
| **BLIP-ITM Reranker** | `Salesforce/blip-itm-base-coco` (Cross-encoder) đánh giá sâu sự tương thích chi tiết giữa từng ảnh ứng viên Top-$N$ và câu mô tả. |
| **Prompt Templates** | `P1 - Direct` (`{query}`), `P2 - Photo of` (`A photo of {query}`), `P3 - Image depicting` (`An image depicting {query}`) — có phiên bản tiếng Việt tương ứng cho Multilingual CLIP. |
| **OOD Gate** | Bộ lọc từ chối truy vấn ngoài miền dữ liệu dựa trên ngưỡng cosine similarity hiệu chỉnh trên tập VAL (tách biệt theo từng encoder & prompt). |
| **Hard-negative Reranking** | Giảm điểm các ảnh khớp với mô tả gây nhầm lẫn (tối đa 3 câu âm tính) thông qua `margin = blip_pos - max(blip_neg)`. |
| **Hybrid Retrieval** | Kết hợp đồng thời vector văn bản và vector ảnh theo trọng số $\alpha_{\text{text}}$ để tìm ảnh tương tự có điều chỉnh ngữ nghĩa. |
| **Metrics đánh giá** | `Recall@1/5`, `Precision@5`, `Hit@1/5`, `MRR@10`, `Candidate Recall@50` (cho xếp hạng); `Balanced Accuracy`, `AUROC`, `ID Acceptance`, `OOD Rejection`, `F1` (cho OOD). |

---

## 4. Các thông số hệ thống & Kết quả thực nghiệm

### Thông số cấu hình & Tài nguyên (`CFG`, `storage_report.json`)
- **Môi trường chạy**: GPU `Tesla T4` (`cuda:0`, `FP16 = True`), Python `3.13.18`, PyTorch `2.14.1+cu130`.
- **Dữ liệu**: `2,007` ảnh, `10` chủ đề (`16` file trùng MD5 có gắn cờ, `1` ảnh gốc non-RGB đã chuyển RGB, `1` ảnh nhỏ `< 100px`, `0` ảnh lỗi).
- **Tham số chính**: `dim = 512`, `image_batch_size = 32`, `blip_batch_size = 8`, `top_n = 50`, `default_top_k = 5`, `alpha_text = 0.7`, `hard_negative_max_texts = 3`, `hard_negative_strength = 0.35`, `blip_cache_max_rows = 300,000` (hiện có `30,228` dòng).
- **Bộ nhớ & Lưu trữ**: FAISS index `3.92 MiB` (`4,110,381` bytes), Embeddings `3.92 MiB`, Process RSS `3,099.50 MiB`, GPU Peak Allocated `1,585.23 MiB`.

### Tập truy vấn đánh giá
- **Retrieval (`queries.csv`)**: `221` truy vấn (`VAL = 130`, `TEST = 91`), gồm `200` `known_positive` (từ `manual_queries.csv`), `20` `category_level`, `1` `manual_verified` (`EN = 110`, `VI = 111`).
- **OOD (`ood_queries.csv`)**: `400` truy vấn (`VAL = 240`, `TEST = 160`, cân bằng 50% ID / 50% OOD và 50% EN / 50% VI).

### Kết quả chọn trọng số trên VAL (130 truy vấn)
- Cấu hình được chọn (ưu tiên `MRR@10 → Recall@5 → Precision@5`): **`CLIP+BLIP | P1 | 0.2/0.8`** (`MRR@10 = 0.4773`, `Recall@5 = 0.5941`, `Hit@5 = 0.6615`), vượt trội so với `CLIP-only | P1` (`MRR@10 = 0.3238`, `Recall@5 = 0.4478`, `Hit@5 = 0.5077`).

### Kết quả đánh giá trên TEST (91 truy vấn, `Candidate Recall@50` đạt `0.8443–0.8484`)

| Cấu hình | Recall@1 | Recall@5 | Precision@5 | MRR@10 | Hit@1 | Hit@5 |
|---|---:|---:|---:|---:|---:|---:|
| `CLIP-only \| P1` | 0.2423 | 0.4530 | 0.1956 | 0.4511 | 0.3516 | 0.5604 |
| `CLIP-only \| P2` | 0.2533 | 0.4860 | 0.2022 | 0.4534 | 0.3626 | 0.5934 |
| `CLIP-only \| P3` | 0.2093 | 0.3982 | 0.1890 | 0.4090 | 0.3187 | 0.5055 |
| `Multilingual CLIP-only \| P1` | 0.2093 | 0.4422 | 0.1978 | 0.4119 | 0.3187 | 0.5495 |
| `CLIP+BLIP \| P1 \| 0.8/0.2` | 0.2533 | 0.5226 | 0.2110 | 0.4901 | 0.3626 | 0.6374 |
| `CLIP+BLIP \| P1 \| 0.5/0.5` | **0.3558** | 0.5996 | 0.2286 | 0.5708 | **0.4725** | 0.7143 |
| `CLIP+BLIP \| P1 \| 0.2/0.8` (VAL best) | 0.3339 | 0.6034 | 0.2330 | 0.5692 | 0.4505 | 0.7143 |
| `CLIP+BLIP \| P2 \| VAL-best-weight` | 0.3448 | **0.6217** | **0.2352** | **0.5732** | 0.4615 | **0.7363** |
| `CLIP+BLIP \| P3 \| VAL-best-weight` | 0.3339 | 0.6107 | 0.2330 | 0.5647 | 0.4505 | 0.7253 |
| `CLIP+BLIP + Hard-negative \| VAL-best-weight` | 0.3339 | 0.6034 | 0.2330 | 0.5692 | 0.4505 | 0.7143 |

> **Phân tích lỗi (`error_analysis_10plus_queries.csv`, 91 test queries)**: `41` thành công Top-1, `24` đúng trong Top-5, `26` thất bại ngoài Top-5; so với `CLIP-only`, BLIP cải thiện MRR ở `32` truy vấn, giữ nguyên ở `46`, và làm giảm ở `13`.

### Hiệu chỉnh ngưỡng OOD trên TEST (160 truy vấn: 80 ID / 80 OOD)
- Ngưỡng cố định `0.18` cho `Balanced Accuracy = 0.50` (`OOD Rejection = 0.00`).
- Sau hiệu chỉnh trên VAL (`ood_thresholds.json`):
  - **Tốt nhất**: `CLIP | P2 - Photo of` (ngưỡng `0.3039`) đạt `Balanced Accuracy = 0.8438`, `AUROC = 0.8758`, `ID Acceptance = 0.7625`, `OOD Rejection = 0.9250`, `F1 = 0.8299`.
  - Các ngưỡng hiệu chỉnh khác: `CLIP P1 = 0.2931`, `CLIP P3 = 0.2898`; `Multilingual P1 = 0.2823`, `P2 = 0.2999`, `P3 = 0.3022` (AUROC `0.8147–0.8359`).

### Độ trễ truy vấn (`latency_benchmark.csv`, không dùng BLIP cache, 10 lần đo/cấu hình)

| Cấu hình | Mean (ms) | Median (ms) | P95 (ms) |
|---|---:|---:|---:|
| `CLIP-only` (`TopN=50`) | 9.84 | 9.67 | 10.92 |
| `Multilingual CLIP-only` (`TopN=50`) | 11.32 | 11.27 | 11.64 |
| `CLIP+BLIP` (`TopN=20`) | 699.53 | 646.90 | 1,127.56 |
| `CLIP+BLIP` (`TopN=50`) | 1,816.66 | 1,867.54 | 2,377.76 |
| `CLIP+BLIP` (`TopN=100`) | 3,482.66 | 3,223.64 | 4,637.22 |

*(Khi hit cache BLIP trong đánh giá `test_summary.csv`, độ trễ trung bình giảm còn ~`17.6–22.9 ms`.)*

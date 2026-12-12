# Giải thích chi tiết từng Cell — Notebook `Natural_Image_Search_Project1_Ver3_KQ_Comments.ipynb`

Tài liệu này giải thích chi tiết nhiệm vụ, hàm/lớp, tham số, đầu vào và đầu ra của toàn bộ **50 cell** (từ `Cell 0` đến `Cell 49`) trong [Natural_Image_Search_Project1_Ver3_KQ_Comments.ipynb](Natural_Image_Search_Project1_Ver3_KQ_Comments.ipynb).

---

## Tổng quan phân bố Cell

| Nhóm cell | Mục trong Notebook | Vai trò chính |
|---|---|---|
| Cell 0 – 6 | Tiêu đề, Mục 0–2 | Cài thư viện, mount Google Drive, thiết lập đường dẫn, seed & cấu hình `CFG` |
| Cell 7 – 10 | Mục 3–4 | Quét & kiểm tra tính toàn vẹn 2,007 ảnh, ánh xạ `image_id`, tạo tập truy vấn VAL/TEST |
| Cell 11 – 14 | Mục 5–6 | Quản lý lazy-loading 4 mô hình (`ModelRegistry`), tiền xử lý ngôn ngữ, dịch VI→EN, hàm encode |
| Cell 15 – 20 | Mục 7–9 | Tạo/tái sử dụng CLIP image embeddings, FAISS `IndexFlatIP`, SQLite cache điểm BLIP-ITM |
| Cell 21 – 26 | Mục 10–11b | Lõi `ImageSearchEngine` (OOD gate, Hybrid, BLIP rerank, Hard-negative), smoke test & hiệu chỉnh OOD |
| Cell 27 – 40 | Mục 12–18 | Định nghĩa metric, đánh giá VAL/TEST, đo latency/RAM/VRAM, phân tích lỗi & vẽ biểu đồ |
| Cell 41 – 49 | Mục 19–23 | Demo Image-to-Image / Hybrid, giao diện Gradio 2 tab, xuất báo cáo tổng kết & checklist |

---

## Chi tiết từng Cell

### Cell 0 (Markdown) — Tiêu đề & Hướng dẫn khởi chạy
- Giới thiệu đề tài **Tìm kiếm ảnh bằng ngôn ngữ tự nhiên** (Project 1 • CLIP, FAISS và BLIP-ITM).
- Nêu điều kiện chuẩn bị trước khi chạy: bật GPU Colab, chuẩn bị thư mục `MyDrive/ChuyenDeCNTT/data` và 3 file CSV (`artifacts/metadata/images_metadata.csv`, `outputs/evaluation/manual_queries.csv`, `outputs/evaluation/ood_queries.csv`).
- Nhắc cơ chế tái sử dụng cache/index khi hợp lệ và cách dùng giao diện Gradio.

---

### Cell 1 (Markdown) & Cell 2 (Code) — Mục 0: Cài thư viện
- **Cell 1**: Tiêu đề mục `0. Cài thư viện`.
- **Cell 2**: Chạy `%pip -q install` để cài các gói cần thiết với phiên bản ràng buộc, giữ nguyên bản PyTorch có sẵn trên Colab:
  - `transformers>=4.45,<5`, `sentence-transformers>=3.0,<6`, `accelerate>=1.2`
  - `faiss-cpu>=1.8`, `sentencepiece>=0.2`, `sacremoses>=0.1.1`
  - `gradio>=5,<6`, `pandas>=2.0`, `pillow>=10`, `tqdm>=4.66`, `matplotlib>=3.7`, `psutil>=5.9`, `tabulate>=0.9`

---

### Cell 3 (Markdown) & Cell 4 (Code) — Mục 1: Kết nối Drive và thiết lập đường dẫn
- **Cell 3**: Tiêu đề mục `1. Kết nối Drive và thiết lập đường dẫn`.
- **Cell 4**:
  - Mount Google Drive vào `/content/drive` (`force_remount=False`).
  - Khai báo `PROJECT_DIR = Path('/content/drive/MyDrive/ChuyenDeCNTT')` và `DATA_DIR` (`data`, fallback sang `Data` nếu `data` chưa tồn tại).
  - Tạo dictionary `DIRS` gồm 9 thư mục con trong `artifacts/` (`metadata`, `embeddings`, `faiss`, `cache`) và `outputs/` (`evaluation`, `figures`, `traces`, `logs`, `reports`), tự động gọi `mkdir(parents=True, exist_ok=True)`.
  - Kiểm tra `assert` sự tồn tại của `PROJECT_DIR` và `DATA_DIR`.

---

### Cell 5 (Markdown) & Cell 6 (Code) — Mục 2: Cấu hình mô hình và thiết bị
- **Cell 5**: Tiêu đề mục `2. Cấu hình mô hình và thiết bị`.
- **Cell 6**:
  - Import các thư viện chuẩn (`os`, `re`, `json`, `time`, `hashlib`, `sqlite3`, `uuid`, `gc`,...) và thư viện xử lý dữ liệu/AI (`numpy`, `pandas`, `torch`, `PIL`, `matplotlib`, `psutil`).
  - Đặt `ImageFile.LOAD_TRUNCATED_IMAGES = False` để bắt lỗi ảnh bị cắt cụt.
  - Cố định `SEED = 42` cho `random`, `numpy` và `torch` (cả CUDA).
  - Chọn `DEVICE` (`cuda:0` nếu có GPU, ngược lại `cpu`), bật `USE_FP16 = (DEVICE.type == 'cuda')`, bật TF32 (`allow_tf32 = True`) và dọn cache GPU.
  - Khởi tạo từ điển cấu hình `CFG`:
    - 4 model IDs: `openai/clip-vit-base-patch32`, `Salesforce/blip-itm-base-coco`, `Helsinki-NLP/opus-mt-vi-en`, `sentence-transformers/clip-ViT-B-32-multilingual-v1`.
    - Ngưỡng dữ liệu tối thiểu: `min_images = 2000`, `min_categories = 10`.
    - Batch & truy xuất: `image_batch_size = 32`, `blip_batch_size = 8`, `top_n = 50`, `default_top_k = 5`, `index_type = 'IndexFlatIP'`.
    - Cache & Hard-negative: `blip_cache_max_rows = 300000`, `translation_cache_max_items = 4096`, `hard_negative_max_texts = 3`, `hard_negative_strength = 0.35`.
  - **Output thực tế**: Python `3.13.18`, PyTorch `2.14.1+cu130`, `Device: cuda:0`, `GPU: Tesla T4`, `FP16: True`.

---

### Cell 7 (Markdown) & Cell 8 (Code) — Mục 3: Kiểm tra ảnh và giữ Image ID
- **Cell 7**: Tiêu đề mục `3. Kiểm tra ảnh và giữ Image ID`.
- **Cell 8**:
  - Định nghĩa `CATEGORY_FOLDER_MAP` ánh xạ tên thư mục biến thể về 10 tên chủ đề chuẩn (ví dụ: `Meterial` → `Material`, `Sports` → `Sport`, `Techdevices` → `TechDevice`), cùng `IMAGE_EXTS` (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`), hàm `normalize_name()` và `sha256_text()`.
  - Đọc file metadata chuẩn `REFERENCE_META` (`artifacts/metadata/images_metadata.csv`), kiểm tra đủ cột `image_id`, `file_path`, `md5` và không bị trùng/thiếu; tạo bảng tra cứu `REFERENCE_BY_PATH` và `REFERENCE_BY_MD5`.
  - Hàm `scan_dataset(root)`:
    - Quét thư mục trực tiếp hoặc lồng 1 cấp; ghi nhận thư mục chứa ảnh nhưng không ánh xạ được vào `unmapped`.
    - Với từng file ảnh: chạy `im.verify()`, mở lại đọc `original_mode`, xoay theo EXIF (`ImageOps.exif_transpose`), chuyển sang `RGB`, kiểm tra `width > 0` và `height > 0`, tính `md5`. Ảnh lỗi được ghi vào `invalid`.
    - Ánh xạ giữ nguyên `image_id` gốc theo `(file_path, md5)` hoặc `md5` duy nhất; báo `RuntimeError` nếu không khớp hoặc tập `image_id` khác với benchmark đóng băng.
    - Phát hiện ảnh trùng nội dung MD5 (`is_exact_duplicate`, `duplicate_of`), ảnh gốc khác RGB (`was_converted_to_rgb`), ảnh nhỏ (`min(width, height) < 100`).
    - Kiểm tra điều kiện `>= 2000` ảnh và `>= 10` chủ đề; lưu `images_metadata.csv`, `dataset_validation.json`, `invalid_images.json`.
  - Tạo 3 từ điển tra nhanh: `IMAGE_PATH_BY_ID`, `CATEGORY_BY_ID`, `MD5_BY_ID`.
  - **Output thực tế**: 2,007 ảnh hợp lệ, 0 ảnh lỗi, 10 chủ đề, 16 nhóm trùng MD5, 1 ảnh non-RGB gốc, 1 ảnh nhỏ `< 100px`.

---

### Cell 9 (Markdown) & Cell 10 (Code) — Mục 4: Chuẩn bị truy vấn và đáp án
- **Cell 9**: Tiêu đề mục `4. Chuẩn bị truy vấn và đáp án`.
- **Cell 10**:
  - Định nghĩa `CATEGORY_QUERIES`: 10 cặp câu truy vấn mô tả chủ đề song ngữ Anh–Việt.
  - Kiểm tra sự tồn tại của `manual_queries.csv` và `ood_queries.csv`; tạo hoặc cập nhật schema cho `manual_queries_template.csv`.
  - Hàm `build_queries(metadata)`:
    - Xáo trộn 10 chủ đề theo `SEED = 42`, chia 5 chủ đề làm `test` (`['Food', 'Fruit', 'Landscape', 'Sport', 'TechDevice']`) và 5 chủ đề làm `val`, sinh 20 truy vấn `category_level` (10 EN + 10 VI).
    - Đọc `manual_queries.csv`, kiểm tra hợp lệ các trường (`query_id`, `query_text`, `language` ∈ `{vi, en}`, `split` ∈ `{val, test}`, ít nhất 1 `relevant_categories` hoặc `relevant_image_ids` tồn tại trong dataset), phân loại `query_type` (`known_positive` nếu `query_id` bắt đầu bằng `seed_`, ngược lại `manual_verified`).
    - Kiểm tra không trùng `query_id` và xuất `outputs/evaluation/queries.csv`.
  - **Output thực tế**: Tổng `221` truy vấn (`VAL = 130` [65 EN, 65 VI], `TEST = 91` [45 EN, 46 VI]).

---

### Cell 11 (Markdown) & Cell 12 (Code) — Mục 5: Quản lý mô hình
- **Cell 11**: Tiêu đề mục `5. Quản lý mô hình`.
- **Cell 12**:
  - Định nghĩa lớp `ModelRegistry` với cơ chế **lazy-loading** và khóa luồng `RLock` để chỉ nạp model vào RAM/VRAM khi thực sự được gọi:
    - `_dtype()`: trả về `torch.float16` trên CUDA hoặc `torch.float32` trên CPU.
    - `_revision(model)`: trích `_commit_hash` phục vụ truy vết phiên bản model.
    - `get_clip()`: nạp `CLIPProcessor` và `CLIPModel`.
    - `get_blip()`: nạp `AutoProcessor` và `BlipForImageTextRetrieval`.
    - `get_translation()`: nạp `AutoTokenizer` và `AutoModelForSeq2SeqLM` (`opus-mt-vi-en`).
    - `get_multilingual_text()`: nạp `SentenceTransformer` và kiểm tra bắt buộc chiều vector `== 512` để tương thích không gian vector CLIP ViT-B/32.
    - `snapshot()`: trả về bản sao JSON trạng thái (`loaded`, `revision`) của cả 4 model.
    - `unload(name)`: giải phóng model khỏi bộ nhớ kèm `gc.collect()` và `torch.cuda.empty_cache()`.
  - Khởi tạo biến toàn cục `MODELS = ModelRegistry(CFG, DEVICE)`.

---

### Cell 13 (Markdown) & Cell 14 (Code) — Mục 6: Mã hóa ảnh và văn bản
- **Cell 13**: Tiêu đề mục `6. Mã hóa ảnh và văn bản`.
- **Cell 14**:
  - Định nghĩa 3 mẫu prompt tiếng Anh `PROMPT_TEMPLATES` (`P1 - Direct`, `P2 - Photo of`, `P3 - Image depicting`) và 3 mẫu tiếng Việt tương ứng `PROMPT_TEMPLATES_VI`.
  - Nhận diện & dịch ngôn ngữ:
    - `detect_language(text)`: phát hiện `'vi'` dựa trên bộ ký tự có dấu tiếng Việt (`VI_DIACRITICS`), cụm từ tiếng Việt có dấu (`VI_PHRASES`) và không dấu (`VI_UNACCENTED_PHRASES`); mặc định `'en'`.
    - `translate_vi_to_en(text)`: dịch Việt→Anh bằng Opus-MT (`max_length=128`, `max_new_tokens=96`, `num_beams=4`), lưu LRU cache `OrderedDict` tối đa `4,096` mục (`_TRANSLATION_CACHE`).
    - `prepare_query_text(text, language, text_encoder)`: nếu `text_encoder == 'multilingual'` thì giữ nguyên văn bản gốc; nếu `'clip'` và ngôn ngữ `'vi'` thì dịch sang tiếng Anh (có cơ chế fallback về nguyên văn kèm cảnh báo nếu dịch lỗi).
  - Các hàm render & encode:
    - `render_query_prompt()`: điền truy vấn vào template theo ngôn ngữ và encoder.
    - `multilingual_encode_text()`: encode văn bản trực tiếp ra vector `float32` chuẩn hóa L2 (512 chiều).
    - `clip_encode_images()`, `clip_encode_image()`: chuyển ảnh sang RGB (theo EXIF), trích `get_image_features`, chuẩn hóa L2, trả về `float32`.
    - `clip_encode_text()`: tokenize tối đa `77` token, trích `get_text_features`, chuẩn hóa L2, trả về vector `float32`.
    - `load_rgb(path)`: mở ảnh an toàn theo EXIF và chuyển `RGB`.

---

### Cell 15 (Markdown) & Cell 16 (Code) — Mục 7: Tạo và lưu embedding ảnh
- **Cell 15**: Tiêu đề mục `7. Tạo và lưu embedding ảnh`.
- **Cell 16**:
  - Đường dẫn đầu ra: `clip_image_embeddings.npy`, `vector_ids.json`, `embedding_manifest.json`.
  - `dataset_fingerprint(metadata)`: tính SHA-256 trên toàn bộ danh sách `(image_id, file_path, file_size, md5)` để phát hiện mọi thay đổi dữ liệu.
  - `expected_embedding_manifest()`: tạo manifest kỳ vọng gồm `model_id`, `model_revision`, `dataset_fingerprint`, `dimension`, `count`, `normalization='L2'`, `dtype='float32'`.
  - `validate_embedding_cache()`: kiểm tra tệp tồn tại, khớp manifest & `vector_ids`, đúng shape `(2007, 512)`, không có `NaN/Inf`, chuẩn L2 `≈ 1.0` (`atol=2e-3`).
  - `build_image_embeddings(metadata, batch_size)`: tái sử dụng cache nếu hợp lệ; nếu chưa có thì chạy `clip_encode_images` theo batch (`32`), tự động giảm đôi `current_batch` khi gặp `torch.cuda.OutOfMemoryError`, kiểm tra chuẩn L2 và ghi nguyên tử (atomic write qua `.tmp.npy`).
  - **Output thực tế**: Tái sử dụng CLIP embedding cache thành công, shape `(2007, 512)`.

---

### Cell 17 (Markdown) & Cell 18 (Code) — Mục 8: Tạo hoặc nạp FAISS index
- **Cell 17**: Tiêu đề mục `8. Tạo hoặc nạp FAISS index`.
- **Cell 18**:
  - Đường dẫn đầu ra: `clip_index_flat_ip.faiss`, `vector_ids.json`, `index_manifest.json`.
  - `build_or_load_faiss(matrix, ids, embedding_manifest)`:
    - Tính `expected` manifest gồm `index_type='IndexFlatIP'`, `dimension`, `ntotal`, `embedding_manifest_sha256`, `ids_sha256`.
    - Nếu các tệp đã tồn tại và khớp hoàn toàn manifest, danh sách ID, `ntotal` và `d`, nạp lại trực tiếp từ đĩa.
    - Ngược lại, khởi tạo `faiss.IndexFlatIP(512)`, thêm toàn bộ vector (`index.add(matrix)`), kiểm tra `ntotal == len(ids)` và lưu nguyên tử qua `.tmp.faiss`.
  - Kiểm tra `assert` 1-1 giữa `index.ntotal`, `len(meta)`, `index_ids` và thứ tự `meta.image_id`.
  - **Output thực tế**: Tái sử dụng FAISS index `2,007` vectors.

---

### Cell 19 (Markdown) & Cell 20 (Code) — Mục 9: Lưu điểm BLIP vào cache
- **Cell 19**: Tiêu đề mục `9. Lưu điểm BLIP vào cache`.
- **Cell 20**:
  - Đồng bộ file SQLite từ Drive (`artifacts/cache/blip_itm_scores.sqlite`) về ổ cục bộ Colab (`/content/natural_image_search_cache/blip_itm_scores.sqlite`) để tránh lỗi khóa file (file locking) khi ghi SQLite trực tiếp trên Google Drive.
  - Định nghĩa lớp `SQLiteScoreCache` (thread-safe với `RLock`, bảng `itm_scores(cache_key, score, updated_at, last_access)`, `PRAGMA journal_mode=DELETE`, `PRAGMA synchronous=NORMAL`):
    - `get_many(keys)`: truy vấn theo từng cụm `800` khóa và cập nhật `last_access` phục vụ LRU.
    - `set_many(items)`: `INSERT ... ON CONFLICT DO UPDATE`, tự động xóa các bản ghi cũ nhất theo `last_access` nếu vượt `max_rows = 300,000`, đồng thời checkpoint định kỳ lên Drive.
    - `_checkpoint_to_drive_locked(force)` & `checkpoint_to_drive()`: mỗi `30` giây dùng `sqlite3.Connection.backup()` sao lưu ra file `.tmp` rồi `os.replace` lên Drive.
    - `count()`, `close()`.
  - Khởi tạo `BLIP_CACHE`.
  - **Output thực tế**: Cache cục bộ và bản sao Drive đồng bộ với `30,228` bản ghi.

---

### Cell 21 (Markdown) & Cell 22 (Code) — Mục 10: Truy xuất và xếp hạng ảnh
- **Cell 21**: Tiêu đề mục `10. Truy xuất và xếp hạng ảnh`.
- **Cell 22**:
  - Định nghĩa `OutOfDomainQueryError`, `sync_device()`, `minmax_normalize(values)` (trả về `0.5` nếu hiệu `hi - lo < 1e-8`), và `metric_ground_truth(qrow, metadata)` (ưu tiên `relevant_image_ids`, nếu rỗng mới lấy toàn bộ ảnh thuộc `relevant_categories`).
  - Định nghĩa lớp lõi `ImageSearchEngine`:
    - `_blip_scores(prompted_text, image_ids, use_cache)`: tạo khóa SHA-256 từ `blip_model | revision | prompted_text | md5`, tra `BLIP_CACHE`; các ảnh chưa có cache được chạy qua `BlipForImageTextRetrieval(..., use_itm_head=True)` theo batch `8` (tự giảm batch nếu OOM), lấy xác suất khớp `softmax(itm_score, dim=-1)[:, 1]` và ghi lại vào cache.
    - `retrieve(...)`: thực thi trọn vẹn pipeline tìm kiếm:
      1. Kiểm tra đầu vào (`top_k` ∈ `{5, 10}`, `mode` ∈ `{'clip-only', 'clip+blip'}`, `template`, `text_encoder`, `hard_negative_strength` ∈ `[0, 1]`, độ dài query `<= 1000`).
      2. Chuẩn bị văn bản: tạo `prompted_text` cho text encoder; nếu dùng `multilingual` với tiếng Việt mà bật BLIP thì dịch thêm bản tiếng Anh `blip_prompted_text` cho BLIP. Nếu chỉ có ảnh (không có text), tự động chuyển `mode` về `clip-only`.
      3. Mã hóa `text_vec` và/hoặc `image_vec`.
      4. **OOD Gate**: nếu có `text_vec`, tìm `max(cosine)` trên toàn kho (hoặc trong tập `categories` được lọc). Nếu nhỏ hơn `ood_threshold` (mặc định lấy từ `BEST_OOD_THRESHOLDS`, fallback `0.18`), ghi trace `rejected_ood` (nếu `write_trace=True`) và ném `OutOfDomainQueryError`.
      5. **Hybrid Fusion**: nếu có cả ảnh và chữ, trộn `qvec = normalize(alpha_text * text_vec + (1 - alpha_text) * image_vec)`.
      6. **FAISS Search (Stage 1)**: lấy `top_n` ứng viên gần nhất (nếu lọc category thì quét `ntotal` rồi lọc lấy `top_n` đầu).
      7. **BLIP-ITM & Hard-negative Reranking (Stage 2)**: nếu `effective_mode == 'clip+blip'` và có text, chấm điểm BLIP trên `candidate_ids` → `positive_norm = minmax_normalize(blip_scores)`. Nếu có `hard_negative_texts` (tối đa 3 câu, tự dịch VI→EN nếu cần), tính `hn_max_scores = max(neg_scores)`, `hn_margin_scores = blip_scores - hn_max_scores`, `hn_norm = minmax_normalize(hn_margin_scores)`, rồi trộn `blip_norm = (1 - strength)*positive_norm + strength*hn_norm`. Tổng hợp `final_scores = w_clip_n * clip_norm + w_blip_n * blip_norm`.
      8. Sắp xếp giảm dần lấy `top_k`, đóng gói kết quả, độ trễ từng bước (`translation`, `encode`, `faiss`, `blip`, `total`), và ghi log vào `outputs/traces/query_traces.jsonl` khi `write_trace=True`.
  - Khởi tạo `ENGINE = ImageSearchEngine(index, index_ids, meta)`.

---

### Cell 23 (Markdown) & Cell 24 (Code) — Mục 11: Kiểm thử nhanh
- **Cell 23**: Tiêu đề mục `11. Kiểm thử nhanh`.
- **Cell 24**: Chạy 3 smoke test (tắt OOD bằng `ood_threshold=-1.0`, tắt trace) để xác nhận hệ thống hoạt động đúng:
  1. **CLIP + FAISS**: query `'a red vehicle on a road'`, `clip-only`, `top_n=20` → PASS (Top-5 toàn bộ thuộc `Vehicles`).
  2. **CLIP + BLIP-ITM**: query `'a red vehicle on a road'`, `clip+blip`, `top_n=10`, `0.5/0.5` → PASS (kiểm tra có `blip_score` khác `None`).
  3. **Multilingual CLIP**: query tiếng Việt `'Một chiếc ô tô màu đỏ đang chạy trên đường'`, `language='vi'`, `text_encoder='multilingual'`, `clip-only` → PASS (xác nhận `MODELS.snapshot()['multilingual_text']['loaded'] is True`).

---

### Cell 25 (Markdown) & Cell 26 (Code) — Mục 11b: Hiệu chỉnh và kiểm tra ngưỡng OOD
- **Cell 25**: Tiêu đề mục `11b. Hiệu chỉnh và kiểm tra ngưỡng OOD`.
- **Cell 26**:
  - Đọc `ood_queries.csv` (`400` truy vấn gồm `val` và `test`, nhãn `1` = ID, `0` = OOD).
  - Chạy `ENGINE.retrieve(..., mode='clip-only', ood_threshold=-1.0)` cho cả 400 query × 2 encoder × 3 prompt template để lấy `best_text_similarity`, lưu `outputs/evaluation/ood_scores.csv`.
  - Hàm `ood_metrics(frame, threshold)` tính `balanced_accuracy`, `id_acceptance`, `ood_rejection`, `false_acceptance`, `false_rejection`, `f1`, `auroc`, `tp/tn/fp/fn`.
  - Quét toàn bộ điểm giữa (midpoints) trên tập `VAL` cho từng cặp `(encoder, template)`, chọn ngưỡng tối ưu theo `(balanced_accuracy, id_acceptance, -threshold)` → lưu vào biến toàn cục `BEST_OOD_THRESHOLDS` và `ood_thresholds.json`.
  - Lưu bảng quét VAL (`ood_validation_sweep.csv`) và kết quả so sánh ngưỡng cố định `0.18` với ngưỡng hiệu chỉnh trên TEST (`ood_test_results.csv`).
  - Chạy thêm đánh giá end-to-end (`ood_end_to_end.csv`) trên `80` truy vấn ID thuộc TEST với OOD gate bật để đo `accepted` và `known_positive_hit5`.

---

### Cell 27 (Markdown) & Cell 28 (Code) — Mục 12: Chỉ số đánh giá
- **Cell 27**: Tiêu đề mục `12. Chỉ số đánh giá`.
- **Cell 28**:
  - Định nghĩa `retrieval_metrics(retrieved_ids, relevant_ids)`: loại trùng `retrieved_ids` giữ nguyên thứ tự, tính `recall@1`, `recall@5`, `hit@1`, `hit@5`, `precision@5`, `mrr@10`.
  - Chạy unit test kiểm chứng công thức bằng `assert np.isclose(...)` trên ví dụ giả lập (`Metric unit tests: PASS`).

---

### Cell 29 (Markdown) & Cell 30 (Code) — Mục 13: Thiết kế thực nghiệm
- **Cell 29**: Tiêu đề mục `13. Thiết kế thực nghiệm`.
- **Cell 30**:
  - Khai báo `WEIGHT_CONFIGS = {'w_0.8_0.2': (0.8, 0.2), 'w_0.5_0.5': (0.5, 0.5), 'w_0.2_0.8': (0.2, 0.8)}` và `TOP_N_EVAL = 50`.
  - Hàm `evaluate_one_query(qrow, config, top_n, use_cache)`: chạy `ENGINE.retrieve` với `top_k=10`, `ood_threshold=-1.0`, tính các chỉ số retrieval + `candidate_recall@50` + `latency_ms`.
  - Hàm `summarize_eval(per_query)`: tính trung bình các chỉ số theo `config` và hiển thị bảng phân rã theo `query_type`.
  - Kiểm tra hợp lệ cấu hình (`Experiment design checks: PASS`).

---

### Cell 31 (Markdown) & Cell 32 (Code) — Mục 14: Chọn trọng số trên VAL
- **Cell 31**: Tiêu đề mục `14. Chọn trọng số trên VAL`.
- **Cell 32**:
  - Định nghĩa `VAL_EXPERIMENTS` gồm 5 cấu hình trên prompt `P1 - Direct`: `CLIP-only`, 3 cặp trọng số `CLIP+BLIP` (`0.8/0.2`, `0.5/0.5`, `0.2/0.8`), và `Multilingual CLIP-only`.
  - Đánh giá trên toàn bộ `130` truy vấn VAL, sắp xếp giảm dần theo `['mrr@10', 'recall@5', 'precision@5']`.
  - Chọn cấu hình `CLIP+BLIP` tốt nhất **chỉ trên VAL**: `CLIP+BLIP | P1 | 0.2/0.8` (`BEST_W_CLIP = 0.2`, `BEST_W_BLIP = 0.8`).
  - Lưu `val_per_query.csv` và `val_summary.csv`.

---

### Cell 33 (Markdown) & Cell 34 (Code) — Mục 15: Đánh giá trên TEST
- **Cell 33**: Tiêu đề mục `15. Đánh giá trên TEST`.
- **Cell 34**:
  - Định nghĩa `TEST_EXPERIMENTS` gồm 10 cấu hình trên `91` truy vấn TEST:
    - `CLIP-only` với 3 prompt `P1`, `P2`, `P3`.
    - `CLIP+BLIP | P1` với 3 cặp trọng số (`0.8/0.2`, `0.5/0.5`, `0.2/0.8`).
    - `CLIP+BLIP | P2 | VAL-best-weight` và `P3 | VAL-best-weight`.
    - `Multilingual CLIP-only | P1`.
    - `CLIP+BLIP + Hard-negative | VAL-best-weight` (`hard_negative_strength = 0.35`).
  - Chạy đánh giá (`91 × 10 = 910` dòng), lưu `test_per_query.csv` và `test_summary.csv`, đồng thời tạo các bảng cắt `comparison_test`, `weight_test`, `prompt_test`.

---

### Cell 35 (Markdown) & Cell 36 (Code) — Mục 16: Đo thời gian và bộ nhớ
- **Cell 35**: Tiêu đề mục `16. Đo thời gian và bộ nhớ`.
- **Cell 36**:
  - Hàm `benchmark_latency(config, qrows, repeats=2, warmup=1, top_n=50)`: chạy trên `5` query đầu của TEST (`warmup=1`, lặp `2` lần → `10` lượt đo), **tắt cache BLIP** (`use_blip_cache=False`) và tắt OOD để đo thời gian suy luận thực tế (`mean`, `median`, `p95` cho từng khâu `translation`, `encode`, `faiss`, `blip`, `total`).
  - Đo 5 cấu hình: `CLIP-only (TopN=50)`, `Multilingual CLIP-only (TopN=50)`, và `CLIP+BLIP` với `TopN = 20, 50, 100`. Xuất `latency_benchmark.csv`.
  - Thu thập dung lượng file index/embedding, số bản ghi metadata/BLIP cache, RAM tiến trình (`psutil`) và GPU peak memory (`torch.cuda.max_memory_allocated`) vào `storage_report.json`.

---

### Cell 37 (Markdown) & Cell 38 (Code) — Mục 17: Phân tích truy vấn đúng và sai
- **Cell 37**: Tiêu đề mục `17. Phân tích truy vấn đúng và sai`.
- **Cell 38**:
  - So sánh chi tiết `CLIP-only | P1` với `CLIP+BLIP | VAL-best-weight (+ HN when supplied)` trên cả `91` truy vấn TEST.
  - Gán nhãn kết quả `reranked_outcome` (`Thành công (Top-1 đúng)`: 41, `Một phần (có ảnh đúng trong Top-5)`: 24, `Thất bại (không có ảnh đúng trong Top-5)`: 26) và hiệu ứng `rerank_effect_vs_clip` (`BLIP cải thiện MRR`: 32, `MRR không đổi`: 46, `BLIP làm giảm MRR`: 13).
  - Lưu `error_analysis_10plus_queries.csv` (kèm cột trống `manual_interpretation` để nhận xét thủ công) và `error_analysis_top5.csv`.
  - Dựng ảnh tổng hợp đối chiếu Top-1 của 10 truy vấn TEST đầu tiên (kích thước `1800×440`, 2 hàng: CLIP-only vs CLIP+BLIP) lưu tại `outputs/figures/test_queries_top1_contact_sheet.jpg`.

---

### Cell 39 (Markdown) & Cell 40 (Code) — Mục 18: Vẽ biểu đồ kết quả
- **Cell 39**: Tiêu đề mục `18. Vẽ biểu đồ kết quả`.
- **Cell 40**: Vẽ và lưu 3 biểu đồ (`dpi=180`) vào `outputs/figures/`:
  1. `dataset_category_distribution.png`: Biểu đồ cột số lượng ảnh theo 10 chủ đề.
  2. `test_weight_ablation.png`: So sánh `Recall@1`, `Recall@5`, `Precision@5`, `MRR@10` giữa `CLIP-only | P1` và 3 cặp trọng số `CLIP+BLIP` trên TEST.
  3. `test_prompt_ablation.png`: Ảnh hưởng của 3 prompt template (`P1`, `P2`, `P3`) với `CLIP-only` trên TEST.

---

### Cell 41 (Markdown) & Cell 42 (Code) — Mục 19: Tìm bằng ảnh và kết hợp ảnh với chữ
- **Cell 41**: Tiêu đề mục `19. Tìm bằng ảnh và kết hợp ảnh với chữ`.
- **Cell 42**: Minh họa kỹ thuật 2 chế độ tìm kiếm ngoài text thuần (tắt OOD và trace):
  - **Image-to-image**: dùng ảnh `Clothing/1.jpg`, chế độ `clip-only`, `top_n=50` → Top-1 trả về chính `Clothing/1.jpg` (`clip_score = 0.999998`).
  - **Hybrid (ảnh + chữ)**: kết hợp `Clothing/1.jpg` với mô tả `'a close-up photograph of this object'`, `alpha_text=0.6`, `clip+blip`, `top_n=30`, trọng số `0.5/0.5`.

---

### Cell 43 (Markdown) & Cell 44 (Code) — Mục 20: Giao diện tìm kiếm và đóng góp
- **Cell 43**: Tiêu đề mục `20. Giao diện tìm kiếm và đóng góp`.
- **Cell 44**: Xây dựng ứng dụng web `gradio.Blocks` gồm 2 tab và 2 hàm xử lý chính:
  - `_parse_semicolon_values()`: tách chuỗi phân cách bằng dấu `;`.
  - `gradio_search(...)`: callback cho tab **🔎 Tìm kiếm ảnh** — hỗ trợ nhập chữ, tải ảnh (hoặc cả hai), chọn `top_k` (`5`/`10`), ngôn ngữ (`auto`/`vi`/`en`), encoder (`CLIP` dịch VI→EN hoặc `Multilingual CLIP` trực tiếp), phương pháp (`CLIP + BLIP-ITM` / `CLIP-only`), prompt, `top_n` (`20`/`50`/`100`), thanh trượt `CLIP weight`, `alpha_text` (Hybrid), lọc đa chủ đề, ngưỡng OOD (`Auto` hoặc `0.10–0.40`), `hard_negative_texts` + `hard_negative_strength`. Hiển thị Gallery ảnh, bảng điểm chi tiết, thông tin độ trễ và JSON trace (có ghi `query_traces.jsonl`).
  - `save_and_evaluate_user_query(...)`: callback cho tab **🧪 Đóng góp truy vấn & đánh giá** — kiểm tra hợp lệ category/image ID/hard negatives (tối đa 3), sinh `query_id` dạng `user_<hex>`, lưu bổ sung vào `manual_queries.csv` (split=`test`), chấm điểm tức thì 3–4 cấu hình (`CLIP-only`, `Multilingual CLIP-only`, `CLIP + BLIP`, và `CLIP + BLIP + Hard-negative` nếu có) theo phạm vi toàn bộ dataset hoặc chỉ category đã chọn, đồng thời lưu log vào `user_query_evaluations.csv`.

---

### Cell 45 (Markdown) & Cell 46 (Code) — Mục 21: Mở ứng dụng Gradio
- **Cell 45**: Tiêu đề mục `21. Mở ứng dụng Gradio`.
- **Cell 46**: Kích hoạt hàng đợi `demo.queue(max_size=32, default_concurrency_limit=1)` và khởi chạy `demo.launch(share=True, debug=False, show_error=True)` để tạo public URL tạm thời (`*.gradio.live`).

---

### Cell 47 (Markdown) & Cell 48 (Code) — Mục 22: Xuất kết quả và tổng kết
- **Cell 47**: Tiêu đề mục `22. Xuất kết quả và tổng kết`.
- **Cell 48**:
  - Ép đồng bộ toàn bộ cache SQLite BLIP từ local lên Google Drive (`BLIP_CACHE.checkpoint_to_drive(force=True)`).
  - Xuất bản sao bảng tổng hợp cho báo cáo vào `outputs/reports/`: `test_summary_for_report.csv`, `val_summary_for_report.csv`, `query_analysis_for_report.csv`.
  - Tạo file tổng hợp môi trường & kết quả `outputs/reports/runtime_summary.json`.
  - Chạy `ARTIFACT CHECK` kiểm tra sự tồn tại của 14 artifact trọng yếu (`OK` toàn bộ) và in `FINAL SUMMARY`.

---

### Cell 49 (Markdown) — Mục 23: Kiểm tra trước khi nộp
- Danh sách rà soát cuối cùng trước khi nộp bài: đủ ảnh/chủ đề (`>= 2,000` ảnh, `>= 10` chủ đề), embedding/FAISS index hợp lệ, đủ 3 cặp trọng số, 3 prompt template, metric, latency, bộ nhớ, Gradio, và nhắc bổ sung nhận xét thủ công cho tối thiểu 10 truy vấn đúng/sai dựa trên số liệu thực tế.

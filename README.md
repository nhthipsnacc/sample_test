# AI Medical v2.0 — Hệ thống Hỗ trợ Sàng lọc & Giải thích Chẩn đoán X-Quang Ngực Đa Kiến Trúc (KHKT 2026–2027)

> **Khuyến cáo y khoa & phạm vi nghiên cứu:** **AI Medical v2.0** là **nguyên mẫu Dự án Kỹ thuật** (Lĩnh vực **#8 Công nghệ thông tin** theo Thông tư **84/2026/TT-BGDĐT**) đóng vai trò công cụ hỗ trợ sàng lọc sơ bộ, định vị tổn thương và trực quan hóa bằng chứng XAI cho mục đích nghiên cứu/đào tạo; **không thay thế quyết định chẩn đoán của bác sĩ chuyên khoa**. Quy tắc phân tầng triệu chứng đa phương thức (`compute_multimodal_triage`) là quy tắc **heuristic định sẵn** và hệ thống **chưa thực hiện thử nghiệm lâm sàng trên người** hay khảo sát SUS có người tham gia.

---

## 1. Mục tiêu & Điểm mới khoa học (Scientific Novelty)

Dự án tập trung giải quyết 4 nút thắt kỹ thuật khi triển khai AI hỗ trợ đọc phim X-quang ngực tại **tuyến y tế cơ sở chi phí thấp (laptop GPU 4GB VRAM, hoạt động 100% ngoại tuyến)**:

1. **Hợp nhất lai Transformer + CNN có hiệu chỉnh xác suất liên tục (`Calibrated Per-Class WBF`):**
   - Kết hợp 3 mô hình đa dạng kiến trúc huấn luyện ở `1024×1024` trên VinDr-CXR (9 lớp bệnh lý):
     - `RT-DETR-L` (Transformer end-to-end không NMS — mạnh ở ngữ cảnh toàn cục và tổn thương lớn/lan tỏa).
     - `YOLOv8m` & `YOLO11m` (CNN đa tỉ lệ — nhạy với tổn thương nhỏ/cục bộ như `Nodule/Mass`, `Pneumothorax`).
   - Áp dụng **Temperature Scaling liên tục (`scipy.optimize.minimize_scalar`, `bounds=(0.12, 5.0)`)** trên tập Calibration tách biệt (khử kẹt biên `T=0.50`), **tách biệt `ranking_score` và `calibrated_prob`** trong Per-Class WBF (khắc phục điểm bất động `0.50` của hàm `sigmoid(logit(p)/T)`), và đo bất định liên kiến trúc (`Epistemic Uncertainty`).
   - Khóa cứng `tta_hflip=false` khi suy luận để bảo toàn giải phẫu Trái/Phải lồng ngực *(ghi chú minh bạch: trọng số cũ `model/best1..3.pt` được huấn luyện từ trước với `fliplr=0.5`; dự án cung cấp đầy đủ `scripts/train_clean.py` khóa cứng `fliplr=0.0` và chia tách theo `PatientID` cho tái huấn luyện sạch trên GPU Cloud ≥ 16GB)*.
2. **XAI Trung thực (Gỡ Box Prior Bias) & Giải phẫu học chuẩn X-quang + Đo CTR tự động:**
   - **Pure Gradient XAI theo từng tổn thương (Per-Instance, 0 box prior):** Sinh bản đồ **Detection HiResCAM** (và **Detection Grad-CAM**) cho từng vùng tổn thương riêng biệt trên cả 3 mô hình (`RT-DETR-L`, `YOLOv8m`, `YOLO11m`) thông qua hàng đợi bất đồng bộ (`JOB_MANAGER`) để tránh timeout HTTP. Chế độ `Hybrid Display` (chứa spatial box prior) được tách riêng làm lớp hiển thị trực quan (`is_pure_xai: false`) và **không** tính vào điểm XAI thuần.
   - Kiểm chứng XAI toàn diện bằng **Pointing Game**, **Energy-Based Pointing Game (EBPG)** (cả overall union GT lẫn same-class GT), tách biệt per-instance cùng lớp, **Faithfulness (Insertion/Deletion AUC)** và **Weight-Randomization Sanity Check** (Adebayo et al., 2018).
   - **TorchXRayVision ChestX-Det `PSPNet` (512×512 Aspect-Preserving Letterbox + Unpad):** Phân vùng Phổi Trái, Phổi Phải, Tim theo đúng quy ước X-quang (*Radiological Convention*: nửa trái màn hình = Phổi Phải bệnh nhân) và **tự động tính Chỉ số Tim–Ngực (CTR)** với ngưỡng thống nhất trong `config.yaml` (`PA > 0.50`, `AP > 0.55`), đối chuẩn ngoài trên `138` ảnh PA có mặt nạ thủ công của **MontgomerySet**.
3. **Tối ưu thực chiến cho phần cứng giới hạn (`NVIDIA RTX A1000 Laptop GPU` 4GB VRAM):**
   - Chiến lược **RAM-Resident + Sequential GPU FP16 Swap** kết hợp hàng đợi đơn luồng (`queue.Queue`), giữ đỉnh bộ nhớ GPU (`peak_vram_reserved_mb`) ở mức **`388.0 MB`** (Ensemble FP16 Swap), **`894.0 MB`** (End-to-End gồm PSPNet CTR), và **`1,992.0–1,998.0 MB`** (Full 3-model Per-Instance HiResCAM) — luôn an toàn dưới ngân sách `3,300 MB` / `4,096 MB` của RTX A1000 dưới Windows DWM.
4. **An toàn dữ liệu y tế (Luật 91/2025/QH15), DICOM 12/16-bit thực & 100% Offline:**
   - **Tự động xóa thẻ PHI & Private Tags trên DICOM** (`core/dicom_security.py`) ngay khi tải lên và khi chạy ca demo, đồng thời bảo toàn `PixelData` 12/16-bit, `VOI LUT`, `MONOCHROME1`, `PixelSpacing`.
   - **DICOM Window Center / Window Width (WW/WL) 12/16-bit thực** qua `/api/result/<id>/dicom_window` trên Medical Viewer HTML5 Canvas (kèm preset Mặc định / Phổi / Trung thất và tách biệt rõ chế độ 8-bit Display Filter cho PNG/JPG).
   - **Bảo mật ứng dụng toàn diện:** Di dời toàn bộ ảnh bệnh nhân ra khỏi `static/` vào `storage/` bảo vệ qua route `/media/<kind>/<path:filename>` kiểm tra `@login_required` + sở hữu `doctor_id`; bật `Flask-WTF` (`CSRFProtect`), POST-only cho mọi route đổi trạng thái, xóa `localStorage auth_token`, loại bỏ hoàn toàn `innerHTML` chống DOM XSS, vá OTP (`secrets`, hết hạn 5 phút, giới hạn 5 lần sai không xóa user), chống IDOR `job_id`/`finding_id`, kiểm tra tệp upload (magic bytes + PIL/`pydicom`) trước khi commit CSDL, và **0 URL tài nguyên mạng ngoài** trong `templates/`.

---

## 2. Kiến trúc hệ thống

```text
KHKT_2025-main/
├── app.py                        # Entry point Flask (CSRFProtect, DB migration, tắt reloader chống trùng VRAM)
├── config.yaml                   # Cấu hình trung tâm: offline_demo_auth=false, 4GB VRAM, ngưỡng CTR PA/AP, 9 lớp bệnh
├── models.py                     # SQLAlchemy ORM: User, UserSettings, Patient (UniqueConstraint doctor+id), Visit, DiagnosisResult, Finding, DoctorFeedback
├── core/
│   ├── dicom_security.py         # Xóa PHI/Private Tags DICOM, xác thực upload magic bytes, DICOM 12/16-bit WW/WL VOI LUT
│   ├── preprocess.py             # Đọc DICOM/PNG/JPG, VOI LUT + MONOCHROME1, CLAHE, un-letterbox, Input QC
│   ├── inference.py              # Engine RTX A1000 4GB (FP16 Sequential Swap + Async GPU Queue + doctor_id ownership)
│   ├── ensemble.py               # Temperature Scaling liên tục + Per-Class WBF (tách ranking_score & calibrated_prob) + Uncertainty
│   ├── anatomy.py                # TorchXRayVision PSPNet (512 square letterbox + unpad) + Robust p95 CTR + Định vị Trái/Phải
│   ├── xai.py                    # Per-Instance Detection HiResCAM/Grad-CAM (RT-DETR-L, YOLOv8m, YOLO11m) + Faithfulness & Sanity Check
│   ├── clinical.py               # Multimodal Triage (heuristic), Giải thích tiếng Việt, Longitudinal Comparison chuẩn hóa
│   ├── pipeline.py               # Điều phối End-to-End & Async On-Demand XAI + Active Learning ZIP (ảnh non-CLAHE)
│   └── demo_cases.py             # 6 ca Demo Hội trường 1-Click Offline (gồm sample_cardiomegaly_PA.dcm đã xóa 100% PHI)
├── routes/                       # auth.py, diagnosis.py, patients.py, settings.py, analytics.py, helpers.py
├── scripts/                      # prepare_splits.py, train_clean.py, evaluate.py, evaluate_xai.py, evaluate_anatomy.py, evaluate_external.py, benchmark_hardware.py, prefetch_assets.py
├── storage/                      # Thư mục lưu trữ riêng tư ngoài static/ (uploads/, results/, xai/) — chỉ truy cập qua /media/
├── tests/                        # Bộ kiểm thử tự động pytest (45 test cases bao phủ dữ liệu, ensemble, XAI, giải phẫu, bảo mật & migration)
├── docs/                         # 8 tài liệu khoa học & hồ sơ tuân thủ Thông tư 84/2026/TT-BGDĐT
├── data/evaluation/              # 5 báo cáo JSON định lượng gốc & prediction cache (*.json.gz)
├── model/                        # best1.pt (RT-DETR-L), best2.pt (YOLOv8m), best3.pt (YOLO11m), pspnet_chestxray_best_model_4.pth, registry.yaml
├── static/js/medical_viewer.js   # Trình xem phim X-quang HTML5 Canvas Offline (DICOM 12/16-bit WW/WL + Per-Model XAI Switcher)
└── templates/                    # Toàn bộ giao diện HTML offline (0 URL mạng ngoài)
```

---

## 3. Hướng dẫn cài đặt, khởi chạy & chế độ Demo Hội trường

### 3.1. Khởi chạy tiêu chuẩn (An toàn mặc định: `offline_demo_auth: false`)
Trong `config.yaml`, tùy chọn `app.offline_demo_auth` mặc định là **`false`** nhằm tắt hoàn toàn đăng nhập không mật khẩu (`/demo_login`) trong vận hành thường nhật:
```powershell
.\.venv\Scripts\python.exe app.py
```
Truy cập tại: `http://127.0.0.1:5001`

### 3.2. Khởi chạy chế độ Demo Hội trường Offline (Không cần sửa `config.yaml`)
Khi trình diễn trực tiếp trước Hội đồng Giám khảo tại hội trường không có Internet, chạy trực tiếp tệp **`run_demo_hoi_truong.bat`** hoặc bật tạm thời biến môi trường `OFFLINE_DEMO_AUTH=1` cho phiên chạy hiện tại:
```powershell
$env:OFFLINE_DEMO_AUTH='1'; .\.venv\Scripts\python.exe app.py
```

### 3.3. Cài đặt mới từ đầu & tải sẵn tài sản Offline
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prefetch_assets.py
```

### 3.4. Chạy bộ kiểm thử & tái lập thực nghiệm khoa học
```powershell
# 1. Toàn bộ bộ kiểm thử tự động pytest (45/45 test cases)
$env:SKIP_MODEL_LOAD='1'; .\.venv\Scripts\pytest.exe -v

# 2. Chuẩn bị split sạch (gộp GT đa bác sĩ 0-overlap, cô lập ca Demo, hỗ trợ PhysioNet Test 3.000 ảnh)
.\.venv\Scripts\python.exe scripts/prepare_splits.py

# 3. Đánh giá Ablation 6 bước, OOS Calibration & Kiểm định thống kê (DeLong / Bootstrap / McNemar + Holm)
.\.venv\Scripts\python.exe scripts/evaluate.py

# 4. Đánh giá giải phẫu PSPNet (MontgomerySet 138 ảnh + VinDr CTR consistency)
.\.venv\Scripts\python.exe scripts/evaluate_anatomy.py

# 5. Đối chuẩn độc lập ngoài (MontgomerySet 138 ảnh, 0% trùng lặp VinDr-CXR)
.\.venv\Scripts\python.exe scripts/evaluate_external.py

# 6. Kiểm chứng định lượng XAI trung thực (105 ảnh bất thường, Faithfulness & Weight-Randomization Sanity Check)
.\.venv\Scripts\python.exe scripts/evaluate_xai.py

# 7. Benchmark phần cứng thực tế trên RTX A1000 4GB (12 mẫu đa dạng, Allocated/Reserved/NVML & E2E)
.\.venv\Scripts\python.exe scripts/benchmark_hardware.py
```

---

## 4. Kết quả thực nghiệm (Đo trực tiếp trên `NVIDIA RTX A1000 Laptop GPU` 4GB VRAM)

Toàn bộ số liệu dưới đây được trích xuất nguyên văn 100% từ 5 tệp JSON gốc trong `data/evaluation/` (không làm tròn sai lệch, không ước lượng).

### 4.1. Đối chuẩn Độc lập Ngoài (External Validation — `MontgomerySet`, 0% VinDr Overlap)
Nguồn: `data/evaluation/external_validation_report.json` & `data/evaluation/anatomy_report.json` (**138 ảnh PA**, 80 Bình thường / 58 Bất thường, kèm mặt nạ phổi thủ công của NLM/NIH — không huấn luyện lại).

- **Sàng lọc bất thường cấp ảnh (Unthresholded `max(calibrated_prob)`):**
  - **Ensemble Đề xuất (`Calibrated Per-Class WBF`):** **AUROC = `0.9487`** (95% CI `[0.9059, 0.9832]`), **AUPRC = `0.9024`**.
  - Điểm vận hành: **Sensitivity = `94.83%`** (`55/58`), **Specificity = `88.75%`** (`71/80`), **Normal FPR = `11.25%`**, PPV = `85.94%`, **NPV = `95.95%`**.
  - Các mô hình đơn lẻ (AUROC): `RT-DETR-L` = `0.9516` `[0.9094, 0.9857]`, `YOLOv8m` = `0.9366` `[0.8890, 0.9774]`, `YOLO11m` = `0.9302` `[0.8809, 0.9701]`.
- **Phân vùng giải phẫu phổi `PSPNet` (512×512 Aspect-Preserving Letterbox) & CTR:**
  - `anatomy_report.json` (138/138 ảnh không vuông): **Combined Lung Dice = `0.8663`** (`[0.8624, 0.8703]`, IoU `0.7649`), **Right Lung Dice = `0.9039`**, **Left Lung Dice = `0.8243`**, tỷ lệ đo CTR hợp lệ = **`99.28%` (`137/138`)**, trung bình `CTR = 0.4240 ± 0.0524` *(bản chạy qua luồng CLAHE trong `external_validation_report.json`: Combined Dice `0.8658`, IoU `0.7641`)*.
  - Nhất quán CTR vs `Cardiomegaly` trên tập phát triển VinDr (`192/194` ảnh hợp lệ = `98.97%`): dương tính `0.5153 ± 0.0422` vs âm tính `0.4558 ± 0.0530`, **Mann–Whitney $p = 1.821 \times 10^{-15}$**, **CTR AUROC = `0.8404`** `[0.7823, 0.8913]`.

### 4.2. Hiệu chỉnh Xác suất Out-of-Sample & Ablation Study (`evaluation_report.json`)
> **Lưu ý khoa học trung thực:** Thực nghiệm mục 4.2 chạy trên tập phát triển/chẩn đoán nội bộ `data/val_subset` sau khi cô lập hoàn toàn `6` ca Demo (còn **`194` ảnh**), gộp GT đa bác sĩ đưa số cặp hộp trùng lặp từ **`491` → `0`**, chia tách phân tầng **`97` Cal / `97` Held-Out Test** (`19` ảnh Normal). Vì `zero_train_leakage_verified = false` trên `val_subset`, báo cáo đối chuẩn 0% leakage sử dụng **MontgomerySet** (Mục 4.1) và pipeline sẵn sàng cho **VinDr-CXR PhysioNet Test Set (3.000 ảnh)** tại `scripts/prepare_splits.py`.

- **Temperature Scaling liên tục (Out-of-Sample trên Held-Out Test):**
  - `RT-DETR-L`: `T = 0.4096` — Test OOS ECE **`0.0611` → `0.0054`** (-91.2%), Brier `0.0152 → 0.0093`, NLL `0.0872 → 0.0364`.
  - `YOLOv8m`: `T = 1.1104` — Test OOS ECE **`0.0652` → `0.0550`**, Brier `0.1084 → 0.1067`.
  - `YOLO11m`: `T = 1.2286` — Test OOS ECE **`0.0635` → `0.0402`**, Brier `0.1017 → 0.0992`.
- **Raw vs CLAHE Ablation (`IoU = 0.50`):** CLAHE vượt trội trên cả 3 mô hình (`RT-DETR-L` `0.5052` vs `0.4420`; `YOLOv8m` `0.5211` vs `0.5096`; `YOLO11m` `0.5163` vs `0.4404`).

| Phương pháp (`IoU = 0.50`, ngưỡng `0.25`) | mAP@50 | mAP@50:95 | Precision | Recall | F1-Score `[95% CI]` | Mean FROC | Image AUROC | OOS ECE ↓ | Normal FPR ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RT-DETR-L` | 50.52% | 26.57% | 22.23% | **74.51%** | 34.24% `[31.13, 38.31]` | 43.01% | 76.11% | 0.0611 | 57.89% |
| `YOLOv8m` | 52.11% | 23.99% | 63.18% | 39.56% | 48.66% `[42.81, 55.02]` | 42.86% | 73.75% | 0.0652 | 57.89% |
| `YOLO11m` | 51.63% | 23.12% | 62.86% | 32.04% | 42.44% `[36.48, 48.72]` | 40.19% | 77.60% | 0.0635 | 52.63% |
| `RT-DETR-L (+Cal)` | 50.52% | 26.57% | 40.71% | 58.50% | 48.01% `[44.10, 51.83]` | 43.01% | 76.11% | **0.0054** | 52.63% |
| `YOLOv8m (+Cal)` | 52.11% | 23.99% | 61.30% | 43.45% | 50.85% `[44.77, 56.74]` | 42.86% | 73.75% | 0.0550 | 57.89% |
| `YOLO11m (+Cal)` | 51.63% | 23.12% | 61.98% | 36.41% | 45.87% `[39.83, 52.16]` | 40.19% | 77.60% | 0.0402 | 57.89% |
| `NMS Ensemble (+Cal)` | 58.17% | 28.48% | **78.12%** | 30.34% | 43.71% `[38.54, 49.29]` | 50.87% | 74.36% | 0.0383 | **36.84%** |
| `Standard WBF (+Cal)` | 57.22% | 28.37% | 69.40% | 39.08% | 50.00% `[43.74, 56.11]` | 49.32% | 74.22% | 0.0338 | 47.37% |
| `Per-Class WBF (+Cal, no cons)` | **62.78%** | **30.77%** | 66.14% | 51.21% | **57.73%** `[51.83, 62.97]` | 51.55% | **78.48%** | 0.0330 | 52.63% |
| **`Calibrated Per-Class WBF` (Đề xuất)** | **62.61%** | **30.59%** | 65.43% | 51.46% | **57.61%** `[51.89, 62.71]` | **51.65%** | **78.48%** | **0.0330** | 52.63% |

*(Paired Bootstrap `B=2000` + Holm-Bonferroni: F1 của `Calibrated Per-Class WBF` vượt trội có ý nghĩa thống kê với **$p_{\text{Holm}} = 0.0025$** so với cả 5 baseline `RT-DETR-L`, `YOLOv8m`, `YOLO11m`, `NMS Ensemble (+Cal)` và `Standard WBF (+Cal)`.)*

### 4.3. Kiểm chứng Định lượng XAI Trung thực (`xai_report.json` — `105` ảnh bất thường, Peak Reserved `1,998.0 MB <= 3,300 MB`)

#### A. Pure Model Saliency (`raw_model_saliency` — 0 Box Prior)
| Phương pháp XAI thuần (0 box prior) | Phạm vi so khớp GT | Pointing Game | EBPG (Energy in GT) | Heatmap-Box IoU |
|---|---|---:|---:|---:|
| `raw_multiscale_eigencam` (class-agnostic) | Overall union GT (`n=105`) | 24.76% | 11.80% | 8.63% |
| `detection_gradcam` (CNN Grad-CAM) | Overall union GT (`n=105`) | 59.05% | 12.34% | 9.86% |
| **`detection_hirescam` (Ensemble HiResCAM)** | Overall union GT (`n=105`) | **86.67%** | **60.90%** | 9.75% |
| **`rtdetr_l_hirescam` (Transformer HiResCAM)** | Overall union GT (`n=105`) | **77.14%** | **42.06%** | 5.06% |
| **`yolov8m_hirescam` (CNN HiResCAM)** | Overall union GT (`n=105`) | **87.62%** | **81.51%** | 7.40% |
| **`yolo11m_hirescam` (CNN HiResCAM)** | Overall union GT (`n=105`) | **87.62%** | **80.34%** | 6.33% |
| `detection_gradcam_class_matched` | Same-class GT (`n=105`) | 43.21% | 5.29% | 8.10% |
| **`detection_hirescam_class_matched`** | Same-class GT (`n=105`) | **81.70%** | **46.27%** | **9.76%** |

- **Tách biệt từng tổn thương cùng lớp (Per-Instance Separation):** `77` cặp cùng lớp trong cùng ảnh đạt `mean_cosine_sim = 0.3175`, `median = 0.1910`, **`92.21%` cặp `< 0.90` (PASS)**.
- **Faithfulness (Insertion / Deletion AUC, `n = 60` ảnh, 16 bước):**
  - `YOLOv8m` (`detection_hirescam`): Insertion **`0.6386`**, Deletion **`0.3130`**, `Ins − Del = +0.3256` *(so với `detection_gradcam` `+0.1139`, `eigencam` `+0.1320`, `random` `+0.0021`)*.
  - `RT-DETR-L` (`rtdetr_l_hirescam`): Insertion **`0.7249`**, Deletion **`0.5164`**, `Ins − Del = +0.2084` *(so với `random` `-0.0048`)*.
- **Weight-Randomization Sanity Check (`n = 25` ảnh):**
  - `YOLOv8m`: **PASS** (`PG 96.0% → 60.0%`, `EBPG 83.49% → 37.50%`, Wilcoxon $p = 10^{-6}$, `cosine = 0.3159`).
  - `RT-DETR-L`: **PASS** (`PG 80.0% → 56.0%`, `Ins-AUC 0.7044 → 0.6552`, Wilcoxon $p = 0.001392$, `cosine = 0.1285`, `spearman = 0.1050`).
  - *(Ghi chú trung thực: `rtdetr_l_hirescam` có EBPG `42.06%` thấp hơn CNN `81.51%` do cơ chế tự chú ý toàn cục `AIFI` phân bố năng lượng ngữ cảnh rộng hơn biên hộp chật, nhưng vẫn vượt kiểm định Pointing Game, Faithfulness và Sanity Check mà không dùng bất kỳ box prior nào.)*
- **Chế độ hiển thị riêng (`hybrid_display`, `is_pure_xai: false`):** Chứa spatial box prior chỉ phục vụ trực quan hóa lâm sàng (`PG 98.10%`, `EBPG 31.96%`, `IoU 46.98%`) — **không** dùng để đánh giá độ trung thực XAI.

### 4.4. Benchmark Phần cứng Thực tế (`hardware_benchmark.json` — `RTX A1000` 4GB, `12` mẫu đa dạng, `baseline_nvml_used_mb = 1,126.3 MB`)

| Cấu hình chạy (`imgsz = 1024`) | Latency Mean ± SD (p95) | FPS | Peak Allocated | Peak Reserved | NVML Total | ≤ 4GB |
|---|---:|---:|---:|---:|---:|:---:|
| CPU (FP32) — Ensemble 3 mô hình (`n=3`) | `2,931.1 ± 218.3 ms` (`3,145.6`) | 0.34 | 0.0 MB | 0.0 MB | 0.0 MB | ✓ |
| RTX A1000 (FP32 Swap) — Ensemble 3 mô hình | `1,393.3 ± 7.1 ms` (`1,404.6`) | 0.72 | 541.9 MB | 702.0 MB | 1,568.1 MB | ✓ |
| **RTX A1000 (FP16 Swap) — Ensemble 3 mô hình** | **`747.9 ± 6.8 ms`** (`755.1`) | **1.34** | **300.8 MB** | **388.0 MB** | **1,478.1 MB** | ✓ |
| RTX A1000 (FP16 No-Swap Control, Inference-Only) | `623.0 ± 1.9 ms` (`625.7`) | 1.61 | 300.8 MB | 430.0 MB | 1,656.3 MB | ✓ |
| RTX A1000 (FP16) — Chế độ Nhanh (`YOLOv8m`) | `283.2 ± 2.8 ms` (`286.6`) | 3.53 | 260.8 MB | 318.0 MB | 1,478.1 MB | ✓ |
| On-Demand Dual-Architecture EigenCAM (3 mô hình) | `1,804.6 ± 173.3 ms` (`2,047.1`) | 0.55 | 365.5 MB | 478.0 MB | 1,478.1 MB | ✓ |
| **On-Demand Detection HiResCAM (Production: Per-Instance, 3 mô hình)** | **`4,275.0 ± 3,150.9 ms`** (`9,488.4`) | 0.23 | **1,842.4 MB** | **1,992.0 MB** | **1,522.1 MB** | ✓ |
| Lung & Heart Segmentation (`PSPNet` 512 Letterbox) + CTR | `1,219.9 ± 16.7 ms` (`1,234.9`) | 0.82 | 704.3 MB | 894.0 MB | 1,538.1 MB | ✓ |
| **End-to-End Pipeline (Preprocess + FP16 Swap + WBF + CTR + Render)** | **`2,059.1 ± 37.6 ms`** (`2,112.3`) | **0.49** | **704.3 MB** | **894.0 MB** | **1,538.1 MB** | ✓ |

*(Phân rã End-to-End trung bình: `preprocess = 37.9 ms`, `inference = 756.9 ms`, `wbf = 0.6 ms`, `anatomy = 1,226.5 ms`, `render = 37.1 ms`. Kiểm thử giao diện trình duyệt thật bằng Headless Chrome CDP ghi nhận **0 lỗi console / 0 JS exception / 0 lỗi HTTP** trên toàn bộ luồng.)*

---

## 5. Kịch bản Demo KHKT tại hội trường (3–5 phút, 100% Offline)

1. **Khởi chạy offline với cờ hội trường:** Cắm sạc laptop (`RTX A1000`), chạy `$env:OFFLINE_DEMO_AUTH='1'; .\.venv\Scripts\python.exe app.py` và mở `http://127.0.0.1:5001`.
2. **Bấm vào Chế độ Hội trường → chọn 1-Click `"Ca tim mạch (DICOM) — Bóng tim to & Đo CTR"`:**
   - Quan sát tiến độ GPU chạy tuần tự RT-DETR-L → YOLOv8m → YOLO11m → PSPNet CTR (~2 giây).
   - Mở **Medical Viewer & XAI**: kéo thanh **DICOM 12/16-bit WW/WL Thực** (chuyển preset *Phổi / Trung thất*), xem badge **`DICOM PHI-Free`** và thước đo **`CTR = 0.55 (> 0.50)`** vẽ trực tiếp trên phim.
   - Bấm **"Sinh Grad-CAM & XAI (GPU)"** (chạy bất đồng bộ) → bật từng mô hình **`RT-DETR-L` / `YOLOv8m` / `YOLO11m`** để đối chiếu sự đồng thuận và sự khác biệt giữa Transformer và CNN; bật XAI riêng cho từng tổn thương.
3. **Bấm 1-Click `"Ca khẩn cấp — Tràn khí màng phổi"`:** Minh họa phân tầng ưu tiên **Mức 3 — Khẩn cấp** (nêu rõ là quy tắc heuristic minh họa) và ghi nhận phản hồi bác sĩ (*Đúng / Báo giả / Khoanh vùng bỏ sót*).
4. **Mở trang `/analytics` ("Hiệu năng AI & KHKT"):** Trình bày bảng External Validation (`MontgomerySet`), Ablation Study + OOS ECE, XAI Faithfulness & Sanity Check, Benchmark `RTX A1000` 4GB VRAM và xuất gói **Active Learning YOLO (.zip)** dùng ảnh non-CLAHE gốc.
5. **Mở Phiếu in A4 (`In A4`):** Xác nhận đầy đủ khuyến cáo giới hạn y khoa, quy ước giải phẫu Trái/Phải và bộ hồ sơ pháp lý trong thư mục `docs/`.

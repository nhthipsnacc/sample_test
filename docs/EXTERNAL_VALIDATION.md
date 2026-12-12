# BÁO CÁO ĐỐI CHUẨN ĐỘC LẬP (EXTERNAL VALIDATION) & KIỂM CHỨNG GIẢI PHẪU / HIỆU CHỈNH

Tài liệu này tổng hợp toàn bộ kết quả thực nghiệm **đo trực tiếp từ mã nguồn trên `NVIDIA RTX A1000 Laptop GPU` 4GB VRAM** từ 5 báo cáo JSON gốc:
- `data/evaluation/external_validation_report.json` (Đối chuẩn ngoài 100% không trùng tập train VinDr-CXR)
- `data/evaluation/anatomy_report.json` (Định lượng phân vùng giải phẫu PSPNet & CTR)
- `data/evaluation/evaluation_report.json` (Hiệu chỉnh xác suất OOS, Ablation 6 bước không nhiễu & kiểm định thống kê trên tập phát triển đã gộp GT đa bác sĩ và cô lập 6 ca Demo)
- `data/evaluation/xai_report.json` (Kiểm chứng XAI trung thực không Box Prior Bias, Faithfulness Insertion/Deletion & Weight-Randomization Sanity Check trên 105 ảnh bất thường)
- `data/evaluation/hardware_benchmark.json` (Benchmark phần cứng thực tế 9 cấu hình trên 12 mẫu đa dạng với `allocated`/`reserved`/`pynvml` & E2E latency)

---

## 1. Đối chuẩn Độc lập Trên Montgomery County CXR Set (0% VinDr-CXR Overlap)

Bộ dữ liệu **Montgomery County Chest X-ray Set** (Thư viện Y khoa Quốc gia Hoa Kỳ — NLM/NIH) gồm **`138` ảnh X-quang ngực PA** (80 bình thường, 58 bất thường/lao phổi) kèm mặt nạ phổi trái/phải vẽ tay bởi chuyên gia, hoàn toàn độc lập với VinDr-CXR (`0%` trùng lặp).

### 1.1. Sàng lọc Bất thường Cấp Ảnh (Image-Level Screening — Không Huấn luyện Lại)
Đánh giá bằng điểm cấp ảnh không cắt ngưỡng `max(calibrated_prob)` theo quy trình chuẩn:

| Mô hình / Phương pháp | Image AUROC (95% CI) | AUPRC | Ghi chú |
|---|---:|---:|---|
| `RT-DETR-L` (Transformer) | `0.9516` `[0.9094, 0.9857]` | `0.9099` | Mạnh ở ngữ cảnh toàn phổi |
| `YOLOv8m` (CNN) | `0.9366` `[0.8890, 0.9774]` | `0.8756` | |
| `YOLO11m` (CNN) | `0.9302` `[0.8809, 0.9701]` | `0.8620` | |
| **Ensemble Đề xuất (`Calibrated Per-Class WBF`)** | **`0.9487`** `[0.9059, 0.9832]` | **`0.9024`** | Điểm vận hành: **Sensitivity = `94.83%` (`55/58`)**, **Specificity = `88.75%` (`71/80`)**, Normal FPR = `11.25%`, PPV = `85.94%`, **NPV = `95.95%`** |

### 1.2. Phân vùng Giải phẫu Phổi `PSPNet` (Aspect-Preserving Letterbox 512×512) & CTR Trên Montgomery
Toàn bộ `138/138` ảnh Montgomery có tỉ lệ không vuông (`non_square_image_ratio = 1.0`), được chuẩn hóa bằng **aspect-preserving square letterbox 512×512** + unpad chính xác:

| Chỉ số phân vùng (`MontgomerySet`, `n = 138`) | Mean ± SD | 95% CI |
|---|---:|---:|
| **Right Lung Dice** | **`0.9017 ± 0.0297`** | `[0.8964, 0.9066]` |
| **Right Lung IoU** | **`0.8222 ± 0.0471`** | `[0.8139, 0.8301]` |
| **Left Lung Dice** | `0.8256 ± 0.0363` | `[0.8193, 0.8319]` |
| **Left Lung IoU** | `0.7046 ± 0.0520` | `[0.6956, 0.7138]` |
| **Combined Lung Dice** | **`0.8658 ± 0.0236`** | `[0.8619, 0.8698]` |
| **Combined Lung IoU** | **`0.7641 ± 0.0364`** | `[0.7581, 0.7702]` |

- **Độ ổn định đo CTR (`anatomy_report.json`):** Hợp lệ trên **`137 / 138` ảnh (`99.28%`)**, trung bình `CTR = 0.4240 ± 0.0524` (trung vị `0.4210`), tỷ lệ vượt ngưỡng PA (`> 0.50`) là `8.76%`.
- **Đối chứng Letterbox vs Stretch trực tiếp (`anatomy_report.json`):** Combined Lung Dice `0.8663` vs `0.8706` (`Δ = -0.0043`), chênh lệch rất nhỏ về Dice trong khi letterbox bảo toàn hình học lồng ngực và bóng tim cho phép đo CTR chính xác trên phim chữ nhật. *(Ghi chú sai khác `0.0005` giữa `0.8658` ở bảng trên và `0.8663` ở `anatomy_report.json` là do `evaluate_external.py` chạy cùng luồng CLAHE còn `evaluate_anatomy.py` chạy trực tiếp trên ảnh gốc letterbox.)*

### 1.3. Trạng thái Đối chuẩn Ngoài Bổ sung (`NIH ChestX-ray14 BBox_List_2017`)
- Đã tải sẵn và đối chiếu metadata (`984` dòng bbox trong `BBox_List_2017.csv`), ánh xạ tường minh 5 lớp tương đương lâm sàng (`1: Cardiomegaly`, `3: Lung Opacity`, `4: Nodule/Mass`, `5: Pleural effusion`, `7: Pneumothorax`) và loại trừ 4 lớp VinDr không có trong NIH BBox (`0, 2, 6, 8`). Gói ảnh `.png` NIH dung lượng lớn sẵn sàng chạy ngay qua `scripts/evaluate_external.py --nih-image-dir <path>` khi nạp đĩa ngoài.

---

## 2. Kiểm chứng Tính Nhất quán Giải phẫu CTR vs Nhãn Cardiomegaly (VinDr Dev Subset, `n = 194`)

*(Cô lập hoàn toàn 6 ca Demo; gộp GT đa bác sĩ đưa số cặp hộp trùng lặp từ **`491` → `0` cặp**; `192/194` ảnh đo được CTR hợp lệ = **`98.97%`**)*

| Nhóm nhãn `Cardiomegaly` (GT gộp) | Số ảnh | CTR Mean ± SD | Kiểm định Mann–Whitney U | Image AUROC từ CTR thuần |
|---|---:|---:|---:|---:|
| **Dương tính (`Cardiomegaly`)** | `71` | **`0.5153 ± 0.0422`** | **$p = 1.821 \times 10^{-15}$** | **`0.8404`** (95% CI `[0.7823, 0.8913]`) |
| **Âm tính** | `121` | **`0.4558 ± 0.0530`** | | |

- Tại ngưỡng thống nhất `PA = 0.50` (`config.yaml`): Accuracy = `76.04%`, Sensitivity = `59.15%` (`42/71`), Specificity = `85.95%` (`104/121`), PPV = `71.19%`, NPV = `78.20%`, Cohen's $\kappa = 0.4674$. Điều này chứng minh thước đo CTR từ `PSPNet` có ý nghĩa phân tách thống kê rất mạnh ($p < 10^{-14}$) và bổ trợ trực tiếp cho detector khi hộp `Cardiomegaly` dưới ngưỡng.

---

## 3. Hiệu chỉnh Xác suất Out-of-Sample & Ablation 6 Bước Không Nhiễu

*(Tập phát triển nội bộ `data/val_subset`: loại 6 ca Demo còn `194` ảnh, gộp GT đa bác sĩ `491 -> 0` overlap, chia tách phân tầng `97` Cal / `97` Held-Out Test, `19` ảnh Normal trong Test. **Lưu ý khoa học:** Vì `zero_train_leakage_verified = false` trên `val_subset`, đây là kết quả chẩn đoán nội bộ đã khử trùng GT & demo; đối chuẩn chính thức 0% leakage sử dụng MontgomerySet ở Mục 1 và VinDr PhysioNet Test 3.000 ảnh qua `scripts/prepare_splits.py`.)*

### 3.1. Temperature Scaling Liên tục (`minimize_scalar`, Out-of-Sample trên Held-Out Test)

| Mô hình | Nhiệt độ $T$ tối ưu | Test OOS ECE (Trước → Sau) | Test OOS Brier (Trước → Sau) | Test OOS NLL (Trước → Sau) | Số mẫu Test |
|---|---:|---:|---:|---:|---:|
| `RT-DETR-L` | **`0.4096`** *(không kẹt biên 0.50)* | `0.0611` → **`0.0054`** (-91.2%) | `0.0152` → **`0.0093`** | `0.0872` → **`0.0364`** | `27,631` |
| `YOLOv8m` | **`1.1104`** | `0.0652` → **`0.0550`** | `0.1084` → **`0.1067`** | `0.3564` → **`0.3468`** | `1,726` |
| `YOLO11m` | **`1.2286`** | `0.0635` → **`0.0402`** | `0.1017` → **`0.0992`** | `0.3496` → **`0.3322`** | `1,845` |

### 3.2. Ablation Raw vs CLAHE (Held-Out Test, `IoU = 0.50`)

| Mô hình | Raw `mAP@50` | CLAHE `mAP@50` | Raw Image AUROC | CLAHE Image AUROC | Kết luận |
|---|---:|---:|---:|---:|---|
| `RT-DETR-L` | `0.4420` | **`0.5052`** (+0.0632) | `0.7402` | **`0.7611`** | CLAHE thắng |
| `YOLOv8m` | `0.5096` | **`0.5211`** (+0.0115) | `0.7045` | **`0.7375`** | CLAHE thắng |
| `YOLO11m` | `0.4404` | **`0.5163`** (+0.0759) | `0.7483` | **`0.7760`** | CLAHE thắng |

### 3.3. Ma trận Ablation 6 Bước Cô lập Biến (`IoU = 0.50`, ngưỡng chuẩn `0.25`) & Kiểm định Thống kê

| Phương pháp | mAP@50 | mAP@50:95 | Precision | Recall | F1-Score `[95% CI]` | Mean FROC | Image AUROC `[95% CI]` | OOS ECE | $p_{\text{Holm}}$ (F1 vs Proposed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RT-DETR-L` (Raw) | `0.5052` | `0.2657` | `0.2223` | **`0.7451`** | `0.3424` `[0.3113, 0.3831]` | `0.4301` | `0.7611` `[0.6019, 0.8924]` | `0.0611` | `0.0025` |
| `YOLOv8m` (Raw) | `0.5211` | `0.2399` | `0.6318` | `0.3956` | `0.4866` `[0.4281, 0.5502]` | `0.4286` | `0.7375` `[0.5911, 0.8664]` | `0.0652` | `0.0025` |
| `YOLO11m` (Raw) | `0.5163` | `0.2312` | `0.6286` | `0.3204` | `0.4244` `[0.3648, 0.4872]` | `0.4019` | `0.7760` `[0.6319, 0.8964]` | `0.0635` | `0.0025` |
| `RT-DETR-L (+Cal)` | `0.5052` | `0.2657` | `0.4071` | `0.5850` | `0.4801` `[0.4410, 0.5183]` | `0.4301` | `0.7611` `[0.6019, 0.8924]` | **`0.0054`** | — |
| `YOLOv8m (+Cal)` | `0.5211` | `0.2399` | `0.6130` | `0.4345` | `0.5085` `[0.4477, 0.5674]` | `0.4286` | `0.7375` `[0.5911, 0.8664]` | `0.0550` | — |
| `YOLO11m (+Cal)` | `0.5163` | `0.2312` | `0.6198` | `0.3641` | `0.4587` `[0.3983, 0.5216]` | `0.4019` | `0.7760` `[0.6319, 0.8964]` | `0.0402` | — |
| `NMS Ensemble (+Cal)` | `0.5817` | `0.2848` | **`0.7812`** | `0.3034` | `0.4371` `[0.3854, 0.4929]` | `0.5087` | `0.7436` `[0.5816, 0.8866]` | `0.0383` | `0.0025` |
| `Standard WBF (+Cal)` | `0.5722` | `0.2837` | `0.6940` | `0.3908` | `0.5000` `[0.4374, 0.5611]` | `0.4932` | `0.7422` `[0.5769, 0.8840]` | `0.0338` | `0.0025` |
| `Per-Class WBF (+Cal, no cons)` | **`0.6278`** | **`0.3077`** | `0.6614` | `0.5121` | **`0.5773`** `[0.5183, 0.6297]` | `0.5155` | **`0.7848`** `[0.6464, 0.9015]` | `0.0330` | — |
| **`Calibrated Per-Class WBF` (Đề xuất)** | **`0.6261`** | **`0.3059`** | `0.6543` | `0.5146` | **`0.5761`** `[0.5189, 0.6271]` | **`0.5165`** | **`0.7848`** `[0.6464, 0.9015]` | **`0.0330`** | *Baseline* |

- **Điểm FROC của Mô hình Đề xuất:** `0.2573` @ `0.25 FP/img`, `0.4126` @ `0.5`, `0.5437` @ `1.0`, `0.6383` @ `2.0`, `0.7306` @ `4.0` (Mean FROC = **`0.5165`**).
- **Chế độ vận hành lâm sàng (`per_class_thresholds` 0.20–0.30):** `mAP@50 = 0.6261`, `Precision = 0.6733`, `Recall = 0.4951`, `F1 = 0.5706`.
- **Phân tích nhạy `IoU = 0.45`:** `mAP@50 = 0.6261`, `Precision = 0.6698`, `Recall = 0.5267`, `F1 = 0.5897`.
- **Đỉnh bộ nhớ GPU khi đánh giá:** `peak_vram_mb = 303.0 MB` allocated, **`peak_vram_reserved_mb = 364.0 MB`** (rất an toàn dưới mức 4,096 MB của RTX A1000).

---

## 4. Kiểm chứng Định lượng XAI Trung thực (Không Box Prior Bias — `xai_report.json`)

*(Chạy trực tiếp trên GPU `RTX A1000`, `105` ảnh bất thường VinDr sau khi cô lập `6` ca Demo và gộp GT `IoU >= 0.50`, thời gian chạy `3,137.5 giây`, `binarization_threshold = 0.50`, `peak_xai_reserved_mb = 1,992.0 MB`, `peak_rtdetr_xai_reserved_mb = 1,998.0 MB <= 3,300.0 MB`.)*

### 4.1. Pure Model Saliency (`raw_model_saliency` — 0 Box Prior)

| Phương pháp XAI thuần (0 Box Prior) | Phạm vi so khớp GT | Pointing Game | EBPG (Energy in GT) | Heatmap-Box IoU | Số ảnh |
|---|---|---:|---:|---:|---:|
| `raw_multiscale_eigencam` (class-agnostic) | Overall union GT | `24.76%` | `11.80%` | `8.63%` | `105` |
| `detection_gradcam` (CNN Grad-CAM) | Overall union GT | `59.05%` | `12.34%` | `9.86%` | `105` |
| **`detection_hirescam` (Ensemble HiResCAM)** | Overall union GT | **`86.67%`** | **`60.90%`** | `9.75%` | `105` |
| **`rtdetr_l_hirescam` (Transformer HiResCAM)** | Overall union GT | **`77.14%`** | **`42.06%`** | `5.06%` | `105` |
| **`yolov8m_hirescam` (CNN HiResCAM)** | Overall union GT | **`87.62%`** | **`81.51%`** | `7.40%` | `105` |
| **`yolo11m_hirescam` (CNN HiResCAM)** | Overall union GT | **`87.62%`** | **`80.34%`** | `6.33%` | `105` |
| `detection_gradcam_class_matched` | Same-class GT | `43.21%` | `5.29%` | `8.10%` | `105` |
| **`detection_hirescam_class_matched`** | Same-class GT | **`81.70%`** | **`46.27%`** | **`9.76%`** | `105` |

- **Kiểm định tách biệt theo từng tổn thương cùng lớp (`per_instance_same_class_separation`):** Kiểm thử trên **`77` cặp** tổn thương cùng lớp trong cùng một ảnh: `mean_cosine_sim = 0.3175`, `median = 0.1910`, tỷ lệ cặp có cosine `< 0.90` đạt **`92.21%` (`criterion_passed_below_0_90 = true`)**.

### 4.2. Faithfulness (Insertion / Deletion AUC, `n = 60` ảnh, 16 bước) & Weight-Randomization Sanity Check (`n = 25` ảnh)

| Mô hình đích | Phương pháp XAI | Insertion AUC ↑ | Deletion AUC ↓ | `Ins − Del` ↑ | Sanity Check (`n = 25`) |
|---|---|---:|---:|---:|---|
| `YOLOv8m` | `raw_multiscale_eigencam` | `0.5480` | `0.4160` | `+0.1320` | — |
| `YOLOv8m` | `detection_gradcam` | `0.5350` | `0.4211` | `+0.1139` | — |
| `YOLOv8m` | **`detection_hirescam`** | **`0.6386`** | **`0.3130`** | **`+0.3256`** | **PASS:** PG `96.0% → 60.0%`, EBPG `83.49% → 37.50%` ($p = 10^{-6}$), Ins `0.6033 → 0.5994`, cosine `0.3159` |
| `YOLOv8m` | `random_saliency_baseline` | `0.4756` | `0.4736` | `+0.0021` | Baseline ngẫu nhiên |
| `RT-DETR-L` | **`rtdetr_l_hirescam`** | **`0.7249`** | **`0.5164`** | **`+0.2084`** | **PASS:** PG `80.0% → 56.0%`, EBPG `42.20% → 34.04%` ($p = 0.0909$), **Ins `0.7044 → 0.6552` ($p = 0.001392$)**, cosine `0.1285`, Spearman `0.1050` |
| `RT-DETR-L` | `random_saliency_baseline` | `0.6261` | `0.6309` | `-0.0048` | Baseline ngẫu nhiên |

- **Tách biệt minh bạch `hybrid_display` (`is_pure_xai = false`):** Chế độ hiển thị kết hợp spatial box prior (`PG = 98.10%`, `EBPG = 31.96%`, `IoU = 46.98%`) được gắn cảnh báo tường minh là chế độ trực quan hóa cho giao diện, **không** dùng để chứng minh độ trung thực XAI.

---

## 5. Benchmark Phần cứng Thực tế Trên `NVIDIA RTX A1000` 4GB (`hardware_benchmark.json`)

*(Đo trực tiếp trên `12` mẫu đầu vào đa dạng: `5` abnormal PNG, `1` DICOM 12/16-bit, `3` multi-lesion, `3` normal; `vram_total_mb = 4,095.6 MB`, nền Windows DWM `baseline_nvml_used_mb = 1,126.3 MB`; 9/9 cấu hình `within_4gb_budget = true`.)*

| Cấu hình (`imgsz = 1024`) | `n` | Latency Mean ± SD (ms) | p95 (ms) | FPS | Allocated (MB) | Reserved (MB) | NVML Total (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU (FP32) — Ensemble 3 mô hình | 3 | `2,931.1 ± 218.3` | `3,145.6` | `0.34` | `0.0` | `0.0` | `0.0` |
| RTX A1000 (FP32 Swap) — Ensemble 3 mô hình | 12 | `1,393.3 ± 7.1` | `1,404.6` | `0.72` | `541.9` | `702.0` | `1,568.1` |
| **RTX A1000 (FP16 Swap) — Ensemble 3 mô hình** | 12 | **`747.9 ± 6.8`** | **`755.1`** | **`1.34`** | **`300.8`** | **`388.0`** | **`1,478.1`** |
| RTX A1000 (FP16 No-Swap Control, Inference-Only) | 12 | `623.0 ± 1.9` | `625.7` | `1.61` | `300.8` | `430.0` | `1,656.3` |
| RTX A1000 (FP16) — Chế độ Nhanh (`YOLOv8m`) | 12 | `283.2 ± 2.8` | `286.6` | `3.53` | `260.8` | `318.0` | `1,478.1` |
| On-Demand EigenCAM (3 mô hình) | 12 | `1,804.6 ± 173.3` | `2,047.1` | `0.55` | `365.5` | `478.0` | `1,478.1` |
| **On-Demand Detection HiResCAM (Production: Per-Instance, 3 mô hình)** | 12 | **`4,275.0 ± 3,150.9`** | **`9,488.4`** | `0.23` | **`1,842.4`** | **`1,992.0`** | **`1,522.1`** |
| Lung & Heart Segmentation (`PSPNet` 512 Letterbox) + CTR | 12 | `1,219.9 ± 16.7` | `1,234.9` | `0.82` | `704.3` | `894.0` | `1,538.1` |
| **End-to-End Pipeline (Preprocess + FP16 Swap + WBF + CTR + Render)** | 12 | **`2,059.1 ± 37.6`** | **`2,112.3`** | **`0.49`** | **`704.3`** | **`894.0`** | **`1,538.1`** |

- **Phân rã độ trễ End-to-End trung bình (`2,059.1 ms`):** `preprocess = 37.9 ms` + `inference = 756.9 ms` + `wbf = 0.6 ms` + `anatomy_pspnet_ctr = 1,226.5 ms` + `render = 37.1 ms`.
- **Ý nghĩa của đối chứng `FP16 Swap` vs `FP16 No-Swap Control`:** Khi chỉ chạy suy luận thuần, `No-Swap` nhanh hơn `124.9 ms` (`623.0` vs `747.9 ms`), nhưng tốn thêm `+178.2 MB` NVML (`1,656.3` vs `1,478.1 MB`) khi giữ cả 3 mô hình trên GPU. Trong thực tế vận hành đầy đủ (cộng thêm `PSPNet` + `HiResCAM` backward `1,992 MB` trên nền Windows DWM `~1,126 MB`), cơ chế **Sequential FP16 Swap** là yếu tố quyết định đảm bảo không tràn VRAM 4GB.



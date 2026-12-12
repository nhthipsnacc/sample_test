# PHÂN TÍCH CA SAI SÓT & GIỚI HẠN KHOA HỌC (FAILURE ANALYSIS)

Tài liệu này phân tích có hệ thống các trường hợp dương tính giả (FP), âm tính giả (FN) và giới hạn kiến trúc của **AI Medical v2.0** dựa trên số liệu thực nghiệm trong `data/evaluation/evaluation_report.json`, `data/evaluation/anatomy_report.json`, `data/evaluation/external_validation_report.json`, `data/evaluation/xai_report.json` và `data/evaluation/hardware_benchmark.json`.

---

## 1. Phân tích Hiệu năng Theo Từng Lớp Bệnh (`Per-Class AP@50`)

Từ bảng đánh giá trên tập Held-Out Test (`97` ảnh sau gộp GT đa bác sĩ không chồng lấn, `IoU = 0.50`):

| Mã lớp | Tên bệnh lý (EN / VI) | `AP@50` (`Calibrated Per-Class WBF`) | Nhóm hiệu năng & Nguyên nhân kỹ thuật |
|---:|---|---:|---|
| `1` | `Cardiomegaly` (Bóng tim to) | **`0.8711`** | **Cao nhất:** Cấu trúc giải phẫu lớn, ranh giới trung thất dưới rõ, được hỗ trợ thêm bởi thước đo CTR từ `PSPNet`. |
| `0` | `Aortic enlargement` (Giãn/vôi hóa quai ĐMC) | **`0.8457`** | **Rất cao:** Vị trí giải phẫu ổn định ở trung thất trên, ít bị che khuất bởi nhu mô phổi. |
| `4` | `Nodule/Mass` (Nốt/Khối phổi) | **`0.7367`** | **Khá tốt:** Nhờ giữ độ phân giải đầu vào `1024×1024` và kết hợp CNN (`YOLOv8m`/`YOLO11m`) nhạy đặc trưng cục bộ. |
| `8` | `Pulmonary fibrosis` (Xơ phổi) | `0.6040` | **Trung bình:** Tổn thương dạng dải xơ ranh giới mờ, độ đồng thuận giữa các bác sĩ đọc phim vốn thấp hơn tổn thương khối. |
| `5` | `Pleural effusion` (Tràn dịch màng phổi) | `0.5765` | **Trung bình:** Mức độ tù góc sườn hoành nhẹ dễ trùng lặp với dày màng phổi (`Pleural thickening`). |
| `2` | `ILD` (Bệnh phổi kẽ) | `0.5441` | **Trung bình – Thấp:** Tổn thương lan tỏa dạng lưới/kính mờ không có ranh giới hộp rõ ràng; số lượng mẫu hiếm. |
| `3` | `Lung Opacity` (Mờ phổi) | `0.5109` | **Trung bình – Thấp:** Nhóm bao trùm nhiều hình thái mờ phổi không đặc hiệu, dễ chồng lấn hộp với `ILD`/`Pulmonary fibrosis`. |
| `7` | `Pneumothorax` (Tràn khí màng phổi) | `0.4950` | **Thấp (Lớp hiếm & biên mỏng):** Viền màng phổi tạng mảnh ở đỉnh/rìa phổi dễ bị che bởi xương sườn/xương đòn; số ca dương tính trong tập ít. |
| `6` | `Pleural thickening` (Dày màng phổi) | **`0.4507`** | **Thấp nhất:** Dải mờ mỏng dọc thành ngực/đỉnh phổi dễ nhầm với bóng xương sườn hoặc góc sườn hoành bình thường. |

---

## 2. Phân loại Ca Sai sót (Failure Case Taxonomy — 6 Trục Kỹ thuật)

### 2.1. Sai số theo Kích thước & Độ rõ Tổn thương
- **Tổn thương viền mảnh / kích thước nhỏ (`Pneumothorax`, `Pleural thickening`):** Khi tổn thương chỉ là đường viền khí mỏng ở đỉnh phổi hoặc rãnh liên thùy, `RT-DETR-L` có Recall tổng thể cao (`74.51%`) nhưng Precision rất thấp (`22.23%`), kéo theo nhiều FP ở các mô hình đơn lẻ. Bộ lọc đồng thuận `Calibrated Per-Class WBF` giúp tăng Precision lên **`65.43%`** (`+43.20%` so với `RT-DETR-L`), tuy nhiên vẫn còn bỏ sót một phần tổn thương viền mảnh nếu chỉ 1/3 mô hình đạt độ tin cậy thấp.

### 2.2. Sai số trên Ảnh Bình thường (`Normal FPR`)
- Trên `19` ảnh Normal của tập Held-Out Test VinDr (`1` ảnh = `5.26%`), `Normal FPR` ở ngưỡng `0.25` là `52.63%` (`10/19` ảnh có ít nhất 1 hộp vượt ngưỡng), dù **AUROC cấp ảnh đạt `0.7848`** (và AUPRC `0.9305`). Nguyên nhân chính:
  1. Ở ngưỡng phát hiện hộp thấp (`0.25`) ưu tiên độ nhạy sàng lọc (`Sensitivity = 96.15%`), một số vùng chồng lấn xương sườn/mạch máu rốn phổi vượt ngưỡng đơn lẻ.
  2. Trên tập ngoài **MontgomerySet (`80` ảnh Normal / `58` ảnh Abnormal)**, nhờ `calibrated_prob` sạch, hệ thống đạt **AUROC = `0.9487`** và **Specificity = `88.75%`** (`Normal FPR = 11.25%`), cho thấy hiệu năng phân biệt bình thường/bất thường trên phim chuẩn thực tế cao hơn đáng kể so với tập phát triển nội bộ.

### 2.3. Sai số Giải phẫu & Đo Chỉ số Tim–Ngực (CTR)
- Trong `194` ảnh VinDr kiểm tra CTR (`anatomy_report.json`), có **`2` ảnh (`1.03%`)** không đo được CTR hợp lệ (bị loại bởi kiểm tra biên sinh lý `CTR ∉ [0.20, 0.90]` hoặc diện tích mask quá nhỏ). Trên MontgomerySet, tỷ lệ thất bại là **`1/138` (`0.72%`)**.
- Ở ngưỡng `PA = 0.50`, so với nhãn `Cardiomegaly`, thước đo CTR thuần đạt `Specificity = 85.95%` nhưng `Sensitivity = 59.15%` (`29` ca FN, `17` ca FP). Nguyên nhân: một số phim chụp ở tư thế không chuẩn (hít vào chưa sâu hoặc xoay nhẹ, hoặc tràn dịch màng phổi che bờ tim/góc sườn hoành) làm `PSPNet` ước lượng hẹp hơn bờ tim thực hoặc rộng hơn lồng ngực. Do đó, hệ thống kết hợp **cả detector `Cardiomegaly` (`AP@50 = 0.8711`) lẫn thước đo CTR** chứ không dùng CTR đơn lẻ.

### 2.4. Giới hạn do Tiền xử lý & Augmentation Trọng số Cũ
- Các trọng số `model/best1..3.pt` hiện có trên đĩa được huấn luyện từ trước với `fliplr=0.5`. Mặc dù hệ thống đã **khóa cứng `tta_hflip=false`** khi suy luận để bảo toàn giải phẫu Trái/Phải và xuất sẵn `scripts/train_clean.py` (`fliplr=0.0`, `PatientID` split), việc tái huấn luyện toàn phần `1024×1024` cần GPU Cloud ≥ 16GB VRAM (không thể chạy an toàn trên `RTX A1000` 4GB VRAM).

### 2.5. Giới hạn XAI giữa Transformer (`RT-DETR-L`) và CNN (`YOLOv8m`/`YOLO11m`) & Độ trễ Đuôi XAI Đa tổn thương
- **Đánh đổi trung thực giữa Transformer và CNN (`xai_report.json`, `n = 105`):** Sau khi loại bỏ hoàn toàn box prior khỏi đánh giá XAI thuần (`raw_model_saliency`), `rtdetr_l_hirescam` vượt qua cả 3 kiểm định cốt lõi: Pointing Game **`77.14%`**, Faithfulness **`Ins − Del = +0.2084`** (vs random `-0.0048`) và Weight-Randomization Sanity Check (**PASS**, Insertion-AUC giảm từ `0.7044 → 0.6552` với Wilcoxon $p = 0.001392$, cosine gốc–ngẫu nhiên chỉ `0.1285`). Tuy nhiên, chỉ số độ tập trung năng lượng trong khung GT (**EBPG**) của `RT-DETR-L` (`42.06%`, Sanity EBPG $p = 0.0909$) thấp hơn đáng kể so với hai mô hình CNN (`yolov8m_hirescam` `81.51%`, $p = 10^{-6}$; `yolo11m_hirescam` `80.34%`). **Nguyên nhân kiến trúc:** tầng mã hóa Transformer `AIFI` sử dụng self-attention toàn cục thu thập ngữ cảnh từ phổi đối bên và vùng giải phẫu xung quanh, nên năng lượng gradient trải rộng hơn biên hộp chật so với trường tiếp nhận cục bộ của CNN. Dự án công bố nguyên trạng sự đánh đổi này thay vì gắn box prior để "làm đẹp" EBPG; đồng thời gắn nhãn tường minh `is_pure_xai: false` cho chế độ `hybrid_display`.
- **Độ trễ đuôi trên ca đa tổn thương (`hardware_benchmark.json`):** Sinh Detection HiResCAM per-instance cho đủ 3 mô hình có trung bình `4,275.0 ms` nhưng độ lệch chuẩn cao (`± 3,150.9 ms`, **`p95 = 9,488.4 ms`**) vì số lượt backward tăng tuyến tính theo số tổn thương phát hiện trong phim. Để tránh treo giao diện hoặc hết thời gian chờ HTTP, hệ thống đã chuyển hoàn toàn luồng sinh XAI sang hàng đợi GPU bất đồng bộ (`JOB_MANAGER`) kèm theo dõi tiến độ trực tiếp trên Medical Viewer.

### 2.6. Giới hạn Quy tắc Lâm sàng & Kiểm chứng Con người
- **Quy tắc phân tầng đa phương thức (`compute_multimodal_triage`):** Trọng số kết hợp tổn thương + CTR + Symptom Chips + tuổi (và ngưỡng khẩn cấp `score >= 82.0`) trong `core/clinical.py` là **quy tắc heuristic định sẵn**, chưa được hiệu chuẩn trên dữ liệu bệnh án thực tế.
- **Chưa thực hiện Clinical Reader Study:** Dự án mới đối chuẩn định lượng trên dữ liệu chuẩn mở (VinDr-CXR, MontgomerySet) và xin ý kiến phản biện chuyên gia theo Thông tư 84/2026/TT-BGDĐT; chưa đo tác động trực tiếp lên quyết định của bác sĩ trong quy trình bệnh viện.


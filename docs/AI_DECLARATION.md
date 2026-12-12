# PHIẾU KHAI BÁO SỬ DỤNG CÔNG NGHỆ SỐ, TRÍ TUỆ NHÂN TẠO TRONG NGHIÊN CỨU

*(Soạn theo yêu cầu **Điều 15** và **Điều 18 khoản 3 điểm e** Quy chế Cuộc thi KHKT cấp quốc gia ban hành kèm theo **Thông tư số 84/2026/TT-BGDĐT ngày 30/09/2026** — sẵn sàng chuyển tải lên mẫu biểu thống nhất của Bộ GD&ĐT tại Điều 14.4 & Điều 26)*

---

## 1. Thông tin Dự án & Tác giả
- **Tên dự án:** AI Medical v2.0 — Hệ thống Hỗ trợ Sàng lọc & Giải thích Chẩn đoán X-Quang Ngực Đa Kiến Trúc Tối Ưu Cho Phần Cứng 4GB VRAM
- **Lĩnh vực dự thi:** #8. Công nghệ thông tin — **Dự án Kỹ thuật**
- **Học sinh thực hiện:** `[ĐIỀN HỌ TÊN HỌC SINH — LỚP — TRƯỜNG]`
- **Giáo viên hướng dẫn nghiên cứu (GVHD):** `[ĐIỀN HỌ TÊN GVHD — ĐƠN VỊ CÔNG TÁC]`
- **Đơn vị dự thi:** `[ĐIỀN TÊN SỞ GD&ĐT / ĐƠN VỊ]`

---

## 2. Phân loại Sử dụng Công cụ Số và Trí tuệ Nhân tạo (Điều 15.1)

### 2.1. Nhóm Mức độ (a) — Được phép sử dụng, không bắt buộc khai báo chi tiết (Điều 15.1a)
- Tra cứu tài liệu khoa học, bài báo gốc (VinDr-CXR, CheXNet, WBF, Temperature Scaling, Grad-CAM/HiResCAM, TorchXRayVision PSPNet, Thông tư 84/2026/TT-BGDĐT) và tài liệu API kỹ thuật (PyTorch, Ultralytics, Flask, pydicom, SciPy, scikit-learn).
- Kiểm tra chính tả, ngữ pháp tiếng Việt và thuật ngữ chuyên ngành tiếng Anh trong báo cáo.

### 2.2. Nhóm Mức độ (b) — Được phép sử dụng CÓ KHAI BÁO TRUNG THỰC (Điều 15.1b & 15.2)

| STT | Tên công cụ số / Hệ thống AI | Mục đích sử dụng | Phạm vi áp dụng cụ thể | Mức độ sử dụng & Cách học sinh kiểm chứng, làm chủ |
|---:|---|---|---|---|
| 1 | **Trợ lý lập trình & kiểm toán mã nguồn AI (LLM Coding Assistant)** | Hỗ trợ rà soát lỗi lập trình, tái cấu trúc mã nguồn, sinh khung kiểm thử tự động (`pytest`), chuẩn hóa tài liệu kỹ thuật | - Rà soát lỗi bảo mật web (CSRF, XSS, IDOR, ẩn danh PHI DICOM, di dời `/media/`).<br>- Hỗ trợ tối ưu mã Python cho đánh giá thống kê (`scipy.optimize.minimize_scalar`, DeLong, McNemar, Holm-Bonferroni, Bootstrap) và viết bài test đơn vị (`45` test cases).<br>- Kiểm tra cấu trúc tuân thủ Quy chế 84/2026/TT-BGDĐT. | **Hỗ trợ từng phần (không thay thế học sinh):** Mọi đề xuất mã đều được học sinh đọc hiểu cơ sở toán học/kỹ thuật, chạy thực nghiệm trực tiếp trên máy cục bộ (`RTX A1000`), kiểm chứng qua **`45/45` bài test `pytest`**, kiểm thử trình duyệt thật Headless Chrome CDP và đối chiếu với 5 tệp JSON dữ liệu gốc trên đĩa. |
| 2 | **Thư viện & Mô hình nền nguồn mở (Open-Source Pretrained Models)** | Làm thành phần kiến trúc nền để huấn luyện/đánh giá nguyên mẫu kỹ thuật | - Ultralytics (`RT-DETR-L`, `YOLOv8m`, `YOLO11m`) fine-tune trên dữ liệu X-quang ngực VinDr-CXR.<br>- TorchXRayVision (`ChestX-Det PSPNet`) phân vùng giải phẫu tim & phổi phục vụ đo CTR.<br>- `ensemble_boxes`, `pydicom`, `OpenCV`, `Flask`, `Bootstrap`. | Khai thác hợp lệ theo giấy phép nguồn mở; nhóm trực tiếp thiết kế kiến trúc tích hợp (Sequential FP16 Swap 4GB VRAM, tách `ranking_score` vs `calibrated_prob`, cơ chế XAI per-instance & kiểm định Faithfulness, đường ống DICOM WW/WL 12/16-bit). |
| 3 | **Công cụ trực quan hóa & phân tích số liệu tự động (`matplotlib`, `scipy`, `scikit-learn`)** | Vẽ biểu đồ kết quả thực nghiệm và tính toán kiểm định thống kê | Sinh trực tiếp các biểu đồ (`ablation_chart.png`, `per_class_ap.png`, `confusion_matrix.png`) và tệp JSON từ kết quả chạy thật trên phần cứng. | 100% số liệu và hình ảnh biểu đồ được sinh tự động từ đầu ra mô hình trên tập dữ liệu thật, lưu vết đầy đủ trong `data/evaluation/`. |

### 2.3. Cam kết KHÔNG Vi phạm Các Hành vi Bị Nghiêm cấm (Điều 15.1c & Điều 15.3)
Học sinh và GVHD khẳng định dự án **KHÔNG** thực hiện bất kỳ hành vi nào sau đây:
1. **Không** sử dụng công cụ số hoặc AI để giả mạo quá trình nghiên cứu, tạo lập hay làm sai lệch dữ liệu, số liệu thực nghiệm (Điều 15.3a). Mọi chỉ số đều xuất trực tiếp từ script thực thi trên phần cứng thực tế (`RTX A1000`) và có tệp cache/JSON gốc đối chứng.
2. **Không** sao chép, chiếm đoạt kết quả nghiên cứu của tổ chức, cá nhân khác làm kết quả của mình (Điều 15.3b); mọi nguồn dữ liệu (VinDr-CXR, MontgomerySet, NIH) và thư viện nguồn mở đều trích dẫn rõ ràng.
3. **Không** che giấu hay kê khai sai lệch việc sử dụng công cụ số, AI (Điều 15.3c).
4. **Không** dùng AI tạo lập bằng chứng không có thực, giả mạo Nhật ký nghiên cứu, dữ liệu gốc hoặc làm thay học sinh các nội dung nghiên cứu cốt lõi theo Điều 16.2 (Điều 15.3d).

---

## 3. Khẳng định Quyền Làm chủ Nội dung Nghiên cứu Cốt lõi của Học sinh (Điều 16.2)

Đối với **Dự án Kỹ thuật**, học sinh trực tiếp nắm vững, thực hiện và sẵn sàng bảo vệ trực tiếp trước Ban Giám khảo toàn bộ nội dung cốt lõi:
- **Thiết kế kiến trúc:** Vì sao kết hợp Transformer (`RT-DETR-L`) với CNN (`YOLOv8m`, `YOLO11m`); vì sao cần tách `calibrated_prob` khỏi `ranking_score` để khắc phục điểm bất động `0.50` của hàm `sigmoid(logit(p)/T)`; vì sao tắt lật ngang `fliplr=0.0` và `tta_hflip=false` trên phim X-quang ngực.
- **Chế tạo & tối ưu nguyên mẫu:** Cơ chế nạp RAM + chuyển tuần tự FP16 (Sequential GPU Swap) giữ `reserved VRAM < 3.3 GB` dưới Windows DWM; thiết kế XAI per-instance loại bỏ Box Prior Bias; kỹ thuật ẩn danh PHI DICOM và tách vùng lưu trữ `/media/` có kiểm tra quyền `doctor_id`.
- **Kiểm tra & phân tích giới hạn:** Tự đọc hiểu kết quả Ablation 6 bước, kiểm định DeLong/McNemar/Holm-Bonferroni, phân tích ca sai sót (`FAILURE_ANALYSIS.md`) và công bố minh bạch các giới hạn của nguyên mẫu.

---

## 4. Xác nhận Kê khai (Điều 15.2 & Điều 15.4)

| Vai trò | Họ và tên | Nội dung xác nhận | Chữ ký & Ngày |
|---|---|---|---|
| **Học sinh thực hiện 1** | `[ĐIỀN HỌ TÊN HS 1]` | Cam kết chịu trách nhiệm về tính trung thực của nội dung kê khai và tính nguyên gốc của dự án (Điều 15.2). | `[KÝ TÊN — NGÀY .../.../202...]` |
| **Học sinh thực hiện 2** *(nếu có)* | `[ĐIỀN HỌ TÊN HS 2]` | Cam kết chịu trách nhiệm về tính trung thực của nội dung kê khai và tính nguyên gốc của dự án (Điều 15.2). | `[KÝ TÊN — NGÀY .../.../202...]` |
| **Giáo viên hướng dẫn (GVHD)** | `[ĐIỀN HỌ TÊN GVHD]` | Xác nhận đã hướng dẫn học sinh sử dụng công cụ số, AI đúng mục đích, an toàn, có trách nhiệm và xác nhận nội dung khai báo trên là trung thực (Điều 15.4). | `[KÝ TÊN — NGÀY .../.../202...]` |


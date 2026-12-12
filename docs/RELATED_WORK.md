# TỔNG QUAN NGHIÊN CỨU LIÊN QUAN & SO SÁNH HỆ THỐNG (RELATED WORK)

Tài liệu này đặt **AI Medical v2.0** trong bối cảnh các công trình học thuật tiêu biểu và các hệ thống AI phân tích X-quang ngực thương mại hàng đầu nhằm làm rõ **vấn đề kỹ thuật, điểm khác biệt kiến trúc, ràng buộc phần cứng 4GB VRAM và giới hạn phạm vi** (đáp ứng Tiêu chí II.1 & IV.1 Phụ lục 2, Thông tư 84/2026/TT-BGDĐT).

---

## 1. Bối cảnh Các Hệ thống Chẩn đoán X-Quang Ngực Hiện có

1. **CheXNet (Rajpurkar et al., Stanford 2017):**
   - Kiến trúc CNN phân loại cấp ảnh (`DenseNet-121`) huấn luyện trên `ChestX-ray14` (112,120 ảnh), tập trung phát hiện viêm phổi và 14 bệnh lý cấp ảnh.
   - **Hạn chế cho bài toán tuyến cơ sở:** Chỉ xuất nhãn cấp ảnh (classification) chứ không vẽ hộp khoanh vùng tổn thương (object detection); bản đồ giải thích dừng ở CAM đơn tầng độ phân giải thấp; không tích hợp đo giải phẫu CTR hay quy trình xử lý DICOM/PHI hoàn chỉnh.
2. **VinDr-CXR Baseline (Nguyen et al., VinBigData / PhysioNet 2022):**
   - Công bố bộ dữ liệu X-quang ngực chuẩn Việt Nam (`15,000` ảnh train gán nhãn bởi 3 bác sĩ độc lập + `3,000` ảnh test gán nhãn đồng thuận bởi 5 bác sĩ) cùng các baseline đơn/đa detector (`Faster R-CNN`, `EfficientDet`, `YOLOv5`) chạy chủ yếu trên máy chủ GPU 16–32GB VRAM.
   - **Khoảng trống kỹ thuật:** Các baseline học thuật chưa tối ưu cho laptop phổ thông 4GB VRAM, chưa hiệu chỉnh xác suất liên kiến trúc (Transformer + CNN) gắn với phân tách `ranking_score` vs `calibrated_prob`, và chưa đóng gói thành hệ thống web offline tuân thủ ẩn danh hóa PHI/bảo mật ứng dụng.
3. **Qure.ai (`qXR`) & Lunit (`INSIGHT CXR`):**
   - Là các sản phẩm y tế thương mại đã đạt chứng nhận lâm sàng (CE Mark / FDA 510(k) cho một số chỉ định cụ thể), huấn luyện trên hàng triệu phim X-quang đa trung tâm, tích hợp PACS/HL7 doanh nghiệp.
   - **Khoảng trống tiếp cận tại tuyến y tế cơ sở / giáo dục:** Chi phí bản quyền cao, thường yêu cầu hạ tầng cloud hoặc máy chủ GPU chuyên dụng (đòi hỏi băng thông Internet/quy trình phê duyệt hạ tầng phức tạp), mã nguồn đóng khiến không thể kiểm chứng trực tiếp mức độ trung thực XAI hay tùy biến luồng Active Learning phục vụ đào tạo tại chỗ.

---

## 2. Bảng So sánh Toàn diện (Kiến trúc, XAI, Giải phẫu CTR, Phần cứng 4GB VRAM & Bảo mật PHI)

| Tiêu chí so sánh | CheXNet (2017) | VinDr-CXR Academic Baseline (2022) | Qure.ai `qXR` / Lunit `INSIGHT CXR` | **AI Medical v2.0 (Dự án Kỹ thuật KHKT)** |
|---|---|---|---|---|
| **Mức độ đầu ra** | Phân loại cấp ảnh (Image-level classification) | Định vị tổn thương (Bounding box detection) | Phân loại + Định vị + Chấm điểm bất thường cấp lâm sàng | **Định vị đa nhãn 9 lớp (Bounding Box) + Sàng lọc cấp ảnh + Đo kích thước `mm` theo `PixelSpacing`** |
| **Kiến trúc mô hình** | Đơn kiến trúc CNN (`DenseNet-121`) | Chủ yếu họ CNN (`Faster R-CNN`, `YOLOv5`, `EfficientDet`) | Ensemble CNN/ViT độc quyền cỡ lớn (mã nguồn đóng) | **Lai đa kiến trúc Transformer (`RT-DETR-L`) + CNN (`YOLOv8m` + `YOLO11m`)** huấn luyện ở `1024×1024` |
| **Hợp nhất & Hiệu chỉnh xác suất** | Softmax/Sigmoid đơn mô hình | WBF/NMS cơ bản, ít tập trung hiệu chỉnh ECE liên họ | Hiệu chỉnh nội bộ trên tập đa trung tâm quy mô lớn | **Temperature Scaling liên tục (`minimize_scalar`) + Per-Class AP-Weighted WBF**, tách biệt `ranking_score` và `calibrated_prob` (khử điểm bất động `0.50`) + đo bất định Transformer–CNN |
| **Giải thích mô hình (XAI)** | Grad-CAM đơn tầng cấp ảnh (không tách từng tổn thương cùng lớp) | Thường không tích hợp hoặc chỉ hiển thị bbox | Heatmap đường viền bất thường (không công khai kiểm định Sanity Check/Faithfulness mã nguồn mở) | **XAI đa tầng trung thực (gỡ Box Prior Bias):** `raw_model_saliency` HiResCAM per-instance (`PG 86.67%`, `RT-DETR-L 77.14%`, 77 cặp cùng lớp `92.21% < 0.90`), đạt Insertion/Deletion (`+0.3256` / `+0.2084`) & Sanity Check (cả CNN và Transformer PASS) |
| **Giải phẫu & Đo CTR tự động** | Không | Không | Có (tích hợp trong gói thương mại) | **TorchXRayVision `PSPNet` (aspect-preserving letterbox 512)** phân vùng Phổi Trái/Phải & Tim đúng quy ước X-quang, tự động tính **CTR** (ngưỡng PA `0.50` / AP `0.55`), đối chuẩn trên `MontgomerySet` (**Combined Dice `0.8663`**, CTR valid `99.28%`; VinDr CTR AUROC `0.8404`) |
| **Ràng buộc phần cứng & Offline** | GPU tiêu chuẩn (nhẹ nhưng chỉ 224×224) | Máy chủ GPU 16–32GB VRAM cho ensemble 1024×1024 | Cloud API hoặc On-premise GPU server chuyên dụng (chi phí cao) | **100% Offline trên Laptop `RTX A1000` 4GB VRAM** nhờ Sequential FP16 Swap (**E2E `2,059.1 ms`**, `reserved VRAM 894.0 MB`; 3-model HiResCAM `1,992.0 MB`), 0 URL mạng ngoài |
| **Xử lý DICOM & Bảo mật PHI** | Đọc PNG 8-bit tiền xử lý sẵn | Script nghiên cứu rời rạc, không có tầng web/bảo mật | Đạt chuẩn doanh nghiệp (HIPAA/DICOM PACS, chi phí cao) | **Đọc DICOM nén (`pylibjpeg`, `VOI LUT`, `MONOCHROME1`)**, **tự động xóa 100% thẻ PHI/Private Tags**, đường ống **DICOM WW/WL 12/16-bit thực**, cô lập ảnh tại `storage/` qua `/media/` theo `doctor_id`, CSRF, chống XSS/IDOR |
| **Quy mô kiểm chứng & Mức sẵn sàng lâm sàng** | Kiểm chứng học thuật trên ChestX-ray14 | Kiểm chứng học thuật trên VinDr-CXR (3,000 ảnh test) | **Đã kiểm chứng lâm sàng đa trung tâm (FDA/CE)** | **Nguyên mẫu kỹ thuật nghiên cứu học sinh:** đối chuẩn ngoài `MontgomerySet` (**AUROC `0.9487`, Normal FPR `11.25%`**) + VinDr dev (`mAP@50 62.61%`, `F1 57.61%`, `45/45 pytest`), **chưa qua Clinical Reader Study**, không thay thế bác sĩ |

---

## 3. Phân tích Kỹ thuật Các Lựa chọn Thiết kế Cốt lõi của AI Medical v2.0

1. **Tại sao kết hợp `RT-DETR-L` + `YOLOv8m` + `YOLO11m` thay vì một mô hình lớn hơn?**
   - `RT-DETR-L` sử dụng cơ chế Transformer tự chú ý toàn cục không cần NMS nên có lợi thế nắm bắt ngữ cảnh toàn phổi cho các tổn thương lan tỏa/lớn (như `Cardiomegaly`, `Aortic enlargement`, `Pleural effusion`). Ngược lại, `YOLOv8m` và `YOLO11m` mạnh ở đặc trưng cục bộ đa tỉ lệ cho các tổn thương nhỏ/biên sắc (`Nodule/Mass`, `Pneumothorax`).
   - Kết hợp hai họ kiến trúc tạo ra tín hiệu **bất định tri thức (Epistemic Uncertainty)** trực quan cho người dùng khi Transformer và CNN bất đồng, đồng thời có thể chạy tuần tự trên 4GB VRAM với tổng dung lượng trọng số chỉ `~152 MB` (`63.3 + 49.7 + 38.7 MB`).
2. **Tại sao phải tách `ranking_score` và `calibrated_prob`?**
   - Trong WBF chuẩn chia cho `sum(all_weights)` và nhân hệ số đồng thuận (`0.78×` cho `1/3` mô hình), xác suất của các hộp phát hiện bởi 1 mô hình bị nén xuống dải `[0, 0.33]`. Về mặt toán học, hàm hiệu chỉnh chuẩn `sigmoid(logit(p)/T)` luôn giữ điểm bất động tại `p = 0.50` nên không thể khôi phục xác suất đã bị nén. Tách `calibrated_prob` tính trung bình có trọng số **chỉ trên các mô hình tham gia cụm** giúp giữ thang xác suất trung thực cho các chỉ số Out-of-Sample ECE, Brier Score, NLL và Image-level AUROC.
3. **Tại sao phải khóa `fliplr=0.0` / `tta_hflip=false` trong X-quang ngực?**
   - Khác với ảnh tự nhiên (COCO), lồng ngực người **bất đối xứng giải phẫu** (mỏm tim và quai động mạch chủ nằm lệch trái, vòm hoành phải thường cao hơn vòm hoành trái do gan). Lật ngang ảnh tạo ra hình ảnh đảo ngược phủ tạng (*situs inversus*) giả tạo làm sai lệch đặc trưng giải phẫu; do đó hệ thống khóa cứng `tta_hflip=false` ở suy luận và xuất sẵn `scripts/train_clean.py` với `fliplr=0.0` cho tái huấn luyện sạch.
4. **Định vị trung thực so với sản phẩm thương mại:**
   - AI Medical v2.0 **không** cạnh tranh trực tiếp với các thiết bị y tế đã đạt chứng nhận FDA/CE như `qXR` hay `INSIGHT CXR` về độ phủ dữ liệu lâm sàng. Thay vào đó, dự án chứng minh một **nguyên mẫu kỹ thuật mã nguồn mở, minh bạch toán học, chạy 100% offline trên laptop 4GB VRAM chi phí thấp** với quy trình kiểm chứng định lượng khắt khe (Zero-Overlap GT, Statistical Testing, XAI Faithfulness, PHI Scrubbing) phù hợp cho hỗ trợ sàng lọc sơ bộ, nghiên cứu và đào tạo y khoa.

---

## 4. Tài liệu Tham khảo Chính
1. Rajpurkar, P. et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning*. arXiv:1711.05225.
2. Nguyen, H. Q. et al. (2022). *VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations*. Scientific Data (Nature), 9, 429.
3. Solovyev, R., Wang, W., & Gabruseva, T. (2021). *Weighted boxes fusion: Ensembling boxes from different object detection models*. Image and Vision Computing, 107, 104117.
4. Guo, C. et al. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.
5. Draelos, R. L., & Carin, L. (2020). *Use HiResCAM instead of Grad-CAM for faithful explanations of convolutional neural networks*. arXiv:2011.08891.
6. Adebayo, J. et al. (2018). *Sanity Checks for Saliency Maps*. NeurIPS 2018.
7. Cohen, J. P. et al. (2022). *TorchXRayVision: A library of chest X-ray datasets and models*. MIDL 2022.
8. Jaeger, S. et al. (2014). *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases (Montgomery & Shenzhen)*. Quantitative Imaging in Medicine and Surgery, 4(6), 475–477.
9. Bộ Giáo dục và Đào tạo (2026). *Thông tư số 84/2026/TT-BGDĐT ngày 30/09/2026 ban hành Quy chế Cuộc thi nghiên cứu khoa học, kỹ thuật cấp quốc gia dành cho học sinh THCS và THPT*.


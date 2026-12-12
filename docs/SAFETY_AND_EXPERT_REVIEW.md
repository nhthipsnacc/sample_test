# HỒ SƠ ĐÁNH GIÁ AN TOÀN, ĐẠO ĐỨC NGHIÊN CỨU & PHẢN BIỆN CHUYÊN GIA

*(Đối chiếu **Điều 4 khoản 4**, **Điều 5 khoản 3b**, **Điều 12 khoản 3**, **Điều 17 khoản 1đ**, **Điều 18 khoản 3g** Thông tư **84/2026/TT-BGDĐT** và **Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15**)*

---

## 1. Phân loại Mức độ An toàn & Phạm vi Không Thử nghiệm Trên Người

### 1.1. Xác định phân loại theo Điều 4.4 Thông tư 84/2026/TT-BGDĐT
- **Không thuộc Mức cấm tuyệt đối (Điều 4.4a):** Dự án là phần mềm kỹ thuật tin học hỗ trợ sàng lọc ảnh X-quang ngực chạy trên bộ dữ liệu nghiên cứu công khai đã ẩn danh. Dự án **không** sử dụng tác nhân sinh học, hóa chất, bức xạ, **không** can thiệp lâm sàng và **không** đưa ra quyết định điều trị trên bệnh nhân thật.
- **Không thực hiện khảo sát người tham gia (Không chạy SUS có người tham gia):** Nhằm tuân thủ chặt chẽ nguyên tắc an toàn nghiên cứu ở cấp trung học và tránh phát sinh thu thập dữ liệu cá nhân người tham gia theo Điều 4.4b, nhóm dự thi **KHÔNG tổ chức khảo sát System Usability Scale (SUS)** hay nghiên cứu đọc phim (Clinical Reader Study) trên bác sĩ/bệnh nhân thật.
- **Cơ chế đối chuẩn thay thế chuẩn mực khoa học:**
  1. **Đối chuẩn vàng chẩn đoán tổn thương:** Sử dụng dữ liệu công khai đã được hội đồng chuyên môn thẩm định (**VinDr-CXR PhysioNet** — chuẩn 5 bác sĩ Chẩn đoán hình ảnh độc lập; cùng bộ metadata đối chiếu **NIH ChestX-ray14**).
  2. **Đối chuẩn vàng phân vùng giải phẫu phổi:** Sử dụng bộ **Montgomery County CXR Set** (`138` ảnh PA công khai của Thư viện Y khoa Quốc gia Hoa Kỳ — NLM/NIH kèm mặt nạ phổi trái/phải vẽ tay bởi chuyên gia).
  3. **Xin ý kiến phản biện độc lập của 01 chuyên gia trình độ ≥ Thạc sĩ / Bác sĩ** (không phải GVHD) theo **Điều 5.3b** và **Điều 17.1đ** để đánh giá tính hợp lý y khoa, giới hạn an toàn và khả năng ứng dụng hỗ trợ đào tạo/sàng lọc bước đầu.

### 1.2. Công bố Minh bạch Các Giới hạn An toàn Y khoa & Kỹ thuật
Mọi màn hình chẩn đoán, báo cáo kết quả và phiếu in A4 đều hiển thị rõ khuyến cáo: *"Hệ thống chỉ hỗ trợ sàng lọc và trực quan hóa; không thay thế quyết định chẩn đoán của bác sĩ chuyên khoa."* Ngoài ra, dự án công bố trung thực các giới hạn kỹ thuật sau:
1. **Quy tắc phân tầng đa phương thức (`compute_multimodal_triage`):** Bảng trọng số cộng dồn giữa tổn thương hình ảnh, chỉ số tim–ngực (CTR), triệu chứng lâm sàng và tuổi bệnh nhân trong `core/clinical.py` là **quy tắc heuristic định sẵn** nhằm minh họa khả năng kết hợp thông tin đa phương thức của nguyên mẫu phần mềm, **chưa qua kiểm chứng lâm sàng thực tế trên hồ sơ bệnh án**.
2. **Trọng số mô hình phiên bản đầu (`best1..3.pt`):** Các checkpoint `model/best1..3.pt` ban đầu được huấn luyện với `fliplr=0.5`. Để tránh đảo ngược giải phẫu tim/vòm hoành khi vận hành, hệ thống đã **khóa cứng `tta_hflip=false`** trong mọi nhánh suy luận (`config.yaml`, `core/inference.py`, `models.py`) và cung cấp sẵn mã nguồn tái huấn luyện sạch `scripts/train_clean.py` (`fliplr=0.0`, `flipud=0.0`, `copy_paste=0.0`, chia tách theo `PatientID`) phục vụ tái huấn luyện trên GPU Cloud (Kaggle/Colab 16GB+).
3. **Không có Clinical Reader Study:** Các kết quả định lượng trong hồ sơ phản ánh năng lực thuật toán trên dữ liệu chuẩn mở, chưa đánh giá tác động thực tế lên thời gian/độ chính xác chẩn đoán của bác sĩ tại bệnh viện.

---

## 2. Biện pháp Bảo vệ Dữ liệu Cá nhân & An toàn Thông tin Y tế (Luật 91/2025/QH15)

| Nguy cơ an toàn thông tin y tế | Giải pháp kỹ thuật đã triển khai trong nguyên mẫu | Kiểm chứng tự động |
|---|---|---|
| **Rò rỉ định danh bệnh nhân (PHI) trong tệp DICOM** | Tự động xóa toàn bộ thẻ PHI (`PatientName`, `PatientID`, `PatientBirthDate`, `InstitutionName`, `ReferringPhysicianName`, `AccessionNumber`, Private Tags...) ngay khi tải lên và khi chạy ca demo (`core/preprocess.py` & `routes/diagnosis.py`), đồng thời bảo toàn `PixelData` 12/16-bit và thông số `WindowCenter`/`WindowWidth`/`PixelSpacing`. Làm sạch `data/demo_cases/sample_cardiomegaly_PA.dcm`. | `pytest` xác minh **0 thẻ PHI** tồn tại trên tệp DICOM lưu trên đĩa & ca demo. |
| **Truy cập trái phép ảnh X-quang bệnh nhân** | Di dời toàn bộ ảnh upload, kết quả, bản đồ XAI và DICOM nguồn từ `static/` sang thư mục bảo vệ `storage/`, chỉ cấp phát qua route `/media/<kind>/<path:filename>` có `@login_required` và kiểm tra quyền sở hữu `doctor_id` ở tầng CSDL. | `pytest` xác minh truy cập ẩn danh hoặc bác sĩ khác trả về `401`/`403`/`404`. |
| **Tấn công giả mạo yêu cầu (CSRF) & XSS** | Bật `Flask-WTF` (`CSRFProtect`), đổi toàn bộ route đổi trạng thái sang `POST`, xóa lưu `auth_token` vô hạn trong `localStorage`, thay toàn bộ nối chuỗi `innerHTML` bằng tạo nút DOM an toàn (`textContent`). | `pytest` xác minh POST thiếu CSRF trả `400`, GET route đổi trạng thái trả `405`. |
| **Truy cập chéo tài nguyên (IDOR) & Upload độc hại** | Kiểm tra `doctor_id` cho `/api/job_status/<job_id>`, kiểm tra `f_obj.result_id == res.id` cho `finding_id`, kiểm tra `doctor_id` khi xuất Active Learning; xác thực phần mở rộng + magic bytes/PIL/`pydicom` **trước khi commit** bản ghi `Patient`/`Visit` vào CSDL. | `pytest` xác minh 0 bản ghi mồ côi khi upload lỗi & chặn 100% IDOR chéo bác sĩ. |
| **Vận hành ngoại tuyến (Offline) & Xác thực mặc định an toàn** | Loại bỏ 100% tài nguyên URL ngoài (`http://`/`https://`) trong giao diện; khóa mặc định `offline_demo_auth: false` trong `config.yaml` (chỉ bật tạm qua biến môi trường `OFFLINE_DEMO_AUTH=1` khi demo hội trường); nạp mô hình và trọng số `PSPNet` cục bộ để ảnh y tế không rời khỏi máy trạm. | Quét tự động `templates/` xác nhận **0 URL ngoài**; `45/45` `pytest` PASS; kiểm thử trình duyệt Headless Chrome CDP (Phase 4A & 4B) đạt **0 lỗi console / 0 JS exception / 0 lỗi HTTP**. |

---

## 3. Mẫu Thư Mời & Phiếu Góp ý Chuyên môn của Chuyên gia (Điều 5.3b & Điều 17.1đ)

*(Lưu ý Quy chế: Chuyên gia phải có trình độ từ **Thạc sĩ trở lên** hoặc Bác sĩ chuyên khoa có chuyên môn phù hợp, **không phải** Giáo viên hướng dẫn của dự án; chỉ cung cấp bộ tóm tắt kỹ thuật và số liệu thực nghiệm **không chứa PHI**.)*

### 3.1. Mẫu Công văn / Thư mời Góp ý Chuyên môn
> **Kính gửi:** `[ĐIỀN HỌC HÀM, HỌC VỊ, HỌ TÊN CHUYÊN GIA]`  
> **Đơn vị công tác:** `[ĐIỀN TÊN BỆNH VIỆN / TRƯỜNG ĐẠI HỌC / VIỆN NGHIÊN CỨU]`  
>
> Nhóm học sinh `[ĐIỀN HỌ TÊN HỌC SINH]` — Trường `[ĐIỀN TÊN TRƯỜNG]` hiện đang thực hiện Dự án Kỹ thuật thuộc lĩnh vực **#8 Công nghệ thông tin** tham dự Cuộc thi KHKT cấp quốc gia (Thông tư 84/2026/TT-BGDĐT): **"AI Medical v2.0 — Hệ thống Hỗ trợ Sàng lọc & Giải thích Chẩn đoán X-Quang Ngực Đa Kiến Trúc Tối Ưu Cho Phần Cứng 4GB VRAM"**.
>
> Kính đề nghị Quý Chuyên gia xem xét hồ sơ kỹ thuật (không chứa dữ liệu định danh bệnh nhân thật) và cho ý kiến nhận xét độc lập bằng văn bản về: (1) Tính phù hợp của quy ước giải phẫu, chỉ số tim–ngực (CTR) và bản đồ giải thích XAI; (2) Tính đầy đủ của các khuyến cáo an toàn và công bố giới hạn y khoa; (3) Khả năng ứng dụng thực tế ở vai trò công cụ hỗ trợ học tập/sàng lọc sơ bộ tại tuyến cơ sở.

### 3.2. Phiếu Nhận xét Độc lập của Chuyên gia (Đính kèm Hồ sơ Điều 18.3g / 5.3b)
- **Họ và tên chuyên gia:** `[ĐIỀN HỌ TÊN]`
- **Học vị / Chức danh chuyên môn:** `[ĐIỀN: Thạc sĩ / Tiến sĩ / BS CKI / BS CKII...]`
- **Đơn vị công tác:** `[ĐIỀN NƠI CÔNG TÁC]`
- **Xác nhận độc lập:** Tôi xác nhận **không** phải là Giáo viên hướng dẫn nghiên cứu của dự án này và không có xung đột lợi ích theo quy định Cuộc thi.
- **Nội dung nhận xét chuyên môn & Đánh giá sơ bộ mức độ an toàn:**
  1. *Về tính an toàn & đạo đức dữ liệu:* `[CHUYÊN GIA GHI NHẬN XÉT: Dự án chỉ sử dụng dữ liệu công khai ẩn danh, không can thiệp trên người, có xóa PHI DICOM và cảnh báo rõ không thay thế bác sĩ...]`
  2. *Về quy ước giải phẫu (Trái/Phải X-quang, CTR PA/AP) & trực quan hóa XAI:* `[CHUYÊN GIA GHI NHẬN XÉT]`
  3. *Về giới hạn cần tiếp tục lưu ý:* `[CHUYÊN GIA GHI NHẬN XÉT — ví dụ: quy tắc triage heuristic cần kiểm chứng lâm sàng nếu triển khai thực tế, cần giữ khuyến cáo rõ ràng]`
- **Kết luận đề xuất cho Cơ sở giáo dục phê duyệt:** `[ĐẠT YÊU CẦU AN TOÀN / ĐỀ NGHỊ BỔ SUNG ...]`
- **Chữ ký của Chuyên gia:** `[KÝ TÊN, GHI RÕ HỌ TÊN — NGÀY .../.../202...]`

### 3.3. Xác nhận Đánh giá Sơ bộ Mức độ An toàn của Cơ sở Giáo dục (Điều 17.1đ)
- **Đơn vị:** `[ĐIỀN TÊN TRƯỜNG]`
- Căn cứ kế hoạch nghiên cứu của học sinh và ý kiến bằng văn bản của chuyên gia nêu trên, nhà trường xác nhận dự án **không thực hiện thử nghiệm lâm sàng trên người**, **không khảo sát thu thập dữ liệu cá nhân người tham gia**, đáp ứng yêu cầu an toàn nghiên cứu và bảo vệ dữ liệu cá nhân theo Thông tư 84/2026/TT-BGDĐT.
- **Người đứng đầu cơ sở giáo dục (Hiệu trưởng/Giám đốc):** `[KÝ TÊN, ĐÓNG DẤU — NGÀY .../.../202...]`


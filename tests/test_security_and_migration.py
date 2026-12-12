import io
import json
import os
import re
import sqlite3
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from werkzeug.security import generate_password_hash

os.environ["SKIP_MODEL_LOAD"] = "1"

from app import create_app
from core.dicom_security import (
    PHI_TAG_KEYWORDS,
    deidentify_dicom_file,
    render_dicom_window_png,
    validate_uploaded_medical_file,
)
from core.inference import JOB_MANAGER
from models import DiagnosisResult, DoctorFeedback, Finding, Patient, User, Visit, db


def _extract_csrf(html: str) -> str:
    m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
    if m:
        return m.group(1)
    m2 = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html)
    return m2.group(1) if m2 else ""


def _build_dicom_bytes(
    include_phi: bool = True,
    with_preamble: bool = True,
    wc: int = 2048,
    ww: int = 4096,
) -> bytes:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.ComputedRadiographyImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    preamble = (b"\0" * 128) if with_preamble else None
    ds = FileDataset(None, {}, file_meta=file_meta, preamble=preamble)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.Modality = "DX"
    ds.ViewPosition = "PA"
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelSpacing = [0.15, 0.15]
    ds.SamplesPerPixel = 1
    ds.Rows = 64
    ds.Columns = 64
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.WindowCenter = wc
    ds.WindowWidth = ww
    arr = np.linspace(200, 3800, 64 * 64, dtype=np.uint16).reshape(64, 64)
    ds.PixelData = arr.tobytes()

    if include_phi:
        ds.PatientName = "NGUYEN^VAN^PHI"
        ds.PatientID = "PHI-99999"
        ds.PatientBirthDate = "19800101"
        ds.InstitutionName = "Benh Vien Test PHI"
        ds.ReferringPhysicianName = "BS^TEST"
        ds.add_new((0x0011, 0x1010), "LO", "PRIVATE_PHI_TAG")

    buf = io.BytesIO()
    if with_preamble:
        ds.save_as(buf, enforce_file_format=True)
    else:
        ds.save_as(buf, enforce_file_format=False)
    return buf.getvalue()


@pytest.fixture
def sec_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OFFLINE_DEMO_AUTH", "1")
    db_file = tmp_path / "sec_test.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_file}"
    app = create_app(load_models_on_start=False)
    app.config["TESTING"] = True
    app.config["STORAGE_FOLDER"] = str(tmp_path / "storage")
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "storage" / "uploads")
    app.config["RESULT_FOLDER"] = str(tmp_path / "storage" / "results")
    app.config["XAI_FOLDER"] = str(tmp_path / "storage" / "xai")
    for d in (app.config["UPLOAD_FOLDER"], app.config["RESULT_FOLDER"], app.config["XAI_FOLDER"]):
        os.makedirs(d, exist_ok=True)

    # Tạo tệp ảnh & DICOM mẫu cho Doctor 1
    orig_png = os.path.join(app.config["UPLOAD_FOLDER"], "doc1_orig.png")
    clahe_png = os.path.join(app.config["UPLOAD_FOLDER"], "doc1_clahe.png")
    xai_png = os.path.join(app.config["XAI_FOLDER"], "doc1_xai.png")
    Image.new("RGB", (200, 100), color=(90, 90, 90)).save(orig_png)
    Image.new("RGB", (200, 100), color=(210, 210, 210)).save(clahe_png)
    Image.new("RGB", (200, 100), color=(255, 0, 0)).save(xai_png)

    dcm_path = os.path.join(app.config["UPLOAD_FOLDER"], "doc1_clean.dcm")
    with open(dcm_path, "wb") as f:
        f.write(_build_dicom_bytes(include_phi=False, with_preamble=True))

    with app.app_context():
        d1 = User(
            username="secret_doc_handle",
            email="doc1@example.com",
            password=generate_password_hash("pass1234"),
            full_name="BS Một",
            is_verified=True,
            auth_token="tok_doc1",
            auth_token_expires_at=datetime.now() + timedelta(hours=1),
        )
        d2 = User(
            username="doc2",
            email="doc2@example.com",
            password=generate_password_hash("pass1234"),
            full_name="BS Hai",
            is_verified=True,
        )
        db.session.add_all([d1, d2])
        db.session.commit()

        p1 = Patient(unique_id="PAT-001", name="BN 1", dob="01/01/1980", age=46, gender="Nam", doctor_id=d1.id)
        p2 = Patient(unique_id="PAT-002", name="BN 2", dob="01/01/1985", age=41, gender="Nữ", doctor_id=d2.id)
        db.session.add_all([p1, p2])
        db.session.flush()

        v1 = Visit(patient_id=p1.id, symptoms="Ho")
        v2 = Visit(patient_id=p2.id, symptoms="Sốt")
        db.session.add_all([v1, v2])
        db.session.flush()

        r1 = DiagnosisResult(
            image_name="doc1.dcm",
            original_path="uploads/doc1_orig.png",
            clahe_path="uploads/doc1_clahe.png",
            result_path="uploads/doc1_orig.png",
            source_dicom_path="uploads/doc1_clean.dcm",
            per_model_xai_json=json.dumps({"yolov8m": "xai/doc1_xai.png"}),
            dicom_meta_json=json.dumps({}),  # Cố tình để trống để test đọc size thực từ đĩa (200x100)
            visit_id=v1.id,
        )
        r2 = DiagnosisResult(
            image_name="doc2.png",
            original_path="uploads/doc2_orig.png",
            result_path="uploads/doc2_orig.png",
            visit_id=v2.id,
        )
        db.session.add_all([r1, r2])
        db.session.flush()

        f1_reviewed = Finding(
            result_id=r1.id, class_id=1, class_name="Cardiomegaly", class_name_vi="Bóng tim to",
            confidence=0.85, x1=20, y1=10, x2=180, y2=90,
        )
        f1_unreviewed = Finding(
            result_id=r1.id, class_id=4, class_name="Nodule/Mass", class_name_vi="Nốt phổi",
            confidence=0.45, x1=10, y1=10, x2=40, y2=40,
        )
        f2 = Finding(
            result_id=r2.id, class_id=7, class_name="Pneumothorax", class_name_vi="Tràn khí",
            confidence=0.90, x1=10, y1=10, x2=50, y2=50,
        )
        db.session.add_all([f1_reviewed, f1_unreviewed, f2])
        db.session.commit()

        ids = {
            "d1_id": d1.id, "d2_id": d2.id,
            "r1_id": r1.id, "r2_id": r2.id,
            "f1_rev_id": f1_reviewed.id, "f1_unrev_id": f1_unreviewed.id, "f2_id": f2.id,
        }

    return app, ids


def _login(client, username: str, password: str = "pass1234") -> str:
    pg = client.get("/")
    csrf = _extract_csrf(pg.get_data(as_text=True))
    client.post("/", data={"username": username, "password": password, "csrf_token": csrf})
    dash = client.get("/dashboard")
    return _extract_csrf(dash.get_data(as_text=True))


def test_csrf_enforced_400_and_state_changing_get_blocked_405(sec_env):
    app, _ = sec_env
    with app.test_client() as c:
        # POST không có CSRF -> 400
        assert c.post("/", data={"username": "secret_doc_handle", "password": "pass1234"}).status_code == 400
        assert c.post("/demo_login").status_code == 400
        # GET trên các route đổi trạng thái -> 405
        for route in ("/logout", "/demo_login", "/skip_email_verification", "/cancel_verification"):
            assert c.get(route).status_code == 405


def test_media_isolation_blocks_anonymous_and_cross_doctor(sec_env):
    app, _ = sec_env
    with app.test_client() as anon:
        # Ẩn danh truy cập /media/ -> redirect login (302) hoặc 401
        r_anon = anon.get("/media/uploads/doc1_orig.png")
        assert r_anon.status_code in (302, 401)
        # /static/uploads/ không tồn tại file nhạy cảm -> 404
        assert anon.get("/static/uploads/doc1_orig.png").status_code == 404

    with app.test_client() as c2:
        _login(c2, "doc2")
        # Doctor 2 truy cập ảnh / per_model_xai của Doctor 1 -> 403
        assert c2.get("/media/uploads/doc1_orig.png").status_code == 403
        assert c2.get("/media/xai/doc1_xai.png").status_code == 403

    with app.test_client() as c1:
        _login(c1, "secret_doc_handle")
        assert c1.get("/media/uploads/doc1_orig.png").status_code == 200
        assert c1.get("/media/xai/doc1_xai.png").status_code == 200


def test_dicom_phi_scrub_ww_wl_and_sample_demo_clean(sec_env, tmp_path):
    app, ids = sec_env
    # 1. Kiểm tra sample_cardiomegaly_PA.dcm trong repo đã sạch 0 thẻ PHI
    sample_dcm = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "demo_cases", "sample_cardiomegaly_PA.dcm")
    if os.path.exists(sample_dcm):
        ds_sample = pydicom.dcmread(sample_dcm, stop_before_pixels=True, force=True)
        for kw in PHI_TAG_KEYWORDS:
            assert kw not in ds_sample, f"PHI tag '{kw}' still present in sample_cardiomegaly_PA.dcm"

    # 2. Kiểm tra deidentify_dicom_file xóa sạch PHI & PrivateTags nhưng giữ PixelData + WW/WL + PixelSpacing
    dirty = tmp_path / "dirty.dcm"
    clean = tmp_path / "clean.dcm"
    dirty.write_bytes(_build_dicom_bytes(include_phi=True, with_preamble=True))
    info = deidentify_dicom_file(str(dirty), str(clean))
    assert "PatientName" in info["removed_tags"]
    assert any(t.startswith("PrivateTags(") for t in info["removed_tags"])

    ds_clean = pydicom.dcmread(str(clean), force=True)
    for kw in PHI_TAG_KEYWORDS:
        assert kw not in ds_clean
    assert "PixelData" in ds_clean
    assert list(ds_clean.PixelSpacing) == [0.15, 0.15]
    assert int(ds_clean.WindowWidth) == 4096

    # 3. Kiểm tra endpoint /api/result/<id>/dicom_window trả PNG khác nhau theo WC/WW
    with app.test_client() as c1:
        _login(c1, "secret_doc_handle")
        r_w1 = c1.get(f"/api/result/{ids['r1_id']}/dicom_window?wc=1000&ww=1000")
        r_w2 = c1.get(f"/api/result/{ids['r1_id']}/dicom_window?wc=3000&ww=1000")
        assert r_w1.status_code == 200 and r_w1.mimetype == "image/png"
        assert r_w2.status_code == 200 and r_w2.data != r_w1.data

    # 4. Kiểm tra hàm render_dicom_window_png hoạt động trực tiếp
    png_b = render_dicom_window_png(str(clean), wc=2048, ww=2000, invert=True)
    assert png_b.startswith(b"\x89PNG")


def test_preambleless_dicom_and_invalid_upload_leaves_zero_orphan_db_rows(sec_env):
    app, _ = sec_env
    # 1. DICOM không có preamble 128-byte vẫn phải hợp lệ qua validate_uploaded_medical_file
    from werkzeug.datastructures import FileStorage
    no_preamble_bytes = _build_dicom_bytes(include_phi=False, with_preamble=False)
    fs_dcm = FileStorage(stream=io.BytesIO(no_preamble_bytes), filename="ảnh_phổi_việt.dcm")
    ok, err, meta = validate_uploaded_medical_file(fs_dcm)
    assert ok is True, err
    assert meta["is_dicom"] is True
    assert meta["safe_name"].endswith(".dcm")

    # 2. Upload file giả mạo (.html hoặc .png giả byte) qua /api/analyze_async -> 400 & 0 bản ghi mồ côi
    with app.app_context():
        p_before = Patient.query.count()
        v_before = Visit.query.count()

    with app.test_client() as c1:
        csrf = _login(c1, "secret_doc_handle")
        r_html = c1.post(
            "/api/analyze_async",
            data={
                "csrf_token": csrf,
                "name": "Orphan Test",
                "dob_d": "01", "dob_m": "01", "dob_y": "1990",
                "file": (io.BytesIO(b"<script>alert(1)</script>"), "evil.html"),
            },
            content_type="multipart/form-data",
        )
        assert r_html.status_code == 400

        r_fake_png = c1.post(
            "/api/analyze_async",
            data={
                "csrf_token": csrf,
                "name": "Orphan Test 2",
                "dob_d": "01", "dob_m": "01", "dob_y": "1990",
                "file": (io.BytesIO(b"NOT_A_REAL_PNG_CONTENT_123456"), "fake.png"),
            },
            content_type="multipart/form-data",
        )
        assert r_fake_png.status_code == 400

    with app.app_context():
        assert Patient.query.count() == p_before
        assert Visit.query.count() == v_before


def test_reset_otp_expiry_lockout_preserves_user_and_neutral_forgot_password(sec_env):
    app, _ = sec_env
    with app.test_client() as c:
        fp_get = c.get("/forgot_password")
        csrf = _extract_csrf(fp_get.get_data(as_text=True))

        # Phản hồi forgot_password cho email tồn tại vs không tồn tại phải trung tính & không lộ username
        r_exist = c.post("/forgot_password", data={"email": "doc1@example.com", "csrf_token": csrf}, follow_redirects=True)
        r_none = c.post("/forgot_password", data={"email": "nobody@example.com", "csrf_token": csrf}, follow_redirects=True)
        txt_exist = r_exist.get_data(as_text=True)
        txt_none = r_none.get_data(as_text=True)
        assert "secret_doc_handle" not in txt_exist
        assert "Nếu email tồn tại" in txt_exist and "Nếu email tồn tại" in txt_none

        # Nhập sai OTP 5 lần trên doc1 -> vô hiệu hóa OTP nhưng KHÔNG xóa tài khoản User doc1
        c.post("/forgot_password", data={"email": "doc1@example.com", "csrf_token": csrf})
        for _ in range(5):
            vr = c.get("/verify_reset_otp")
            if vr.status_code == 302:
                break
            v_csrf = _extract_csrf(vr.get_data(as_text=True))
            c.post("/verify_reset_otp", data={"otp_code": "000000", "csrf_token": v_csrf})

    with app.app_context():
        u = User.query.filter_by(username="secret_doc_handle").first()
        assert u is not None
        assert u.verification_code is None

        # Test hết hạn > 5 phút
        u.verification_code = "123456"
        u.otp_created_at = datetime.now() - timedelta(minutes=6)
        db.session.commit()

    with app.test_client() as c_exp:
        with c_exp.session_transaction() as sess:
            sess["reset_email"] = "doc1@example.com"
        vr_exp = c_exp.get("/verify_reset_otp")
        v_csrf = _extract_csrf(vr_exp.get_data(as_text=True))
        r_exp = c_exp.post("/verify_reset_otp", data={"otp_code": "123456", "csrf_token": v_csrf}, follow_redirects=True)
        assert "hết hạn" in r_exp.get_data(as_text=True)


def test_auth_token_revoked_on_logout_and_idor_blocked(sec_env):
    app, ids = sec_env
    # 1. auth_token bị thu hồi sau /logout
    with app.test_client() as c1:
        csrf_login = _extract_csrf(c1.get("/").get_data(as_text=True))
        r_tok = c1.post("/api/login_via_token", json={"token": "tok_doc1"}, headers={"X-CSRFToken": csrf_login})
        assert r_tok.status_code == 200

        csrf_dash = _extract_csrf(c1.get("/dashboard").get_data(as_text=True))
        c1.post("/logout", data={"csrf_token": csrf_dash})

        csrf_after = _extract_csrf(c1.get("/").get_data(as_text=True))
        r_tok_after = c1.post("/api/login_via_token", json={"token": "tok_doc1"}, headers={"X-CSRFToken": csrf_after})
        assert r_tok_after.status_code == 401

    # 2. IDOR: Doctor 2 không thể xem job của Doctor 1 hoặc gắn feedback vào finding_id của Doctor 1
    job_id = JOB_MANAGER.submit(lambda cb: {"ok": True}, doctor_id=ids["d1_id"])
    with app.test_client() as c2:
        csrf2 = _login(c2, "doc2")
        r_job = c2.get(f"/api/job_status/{job_id}")
        assert r_job.status_code == 403

        # Doctor 2 gửi finding_id thuộc Doctor 1 lên kết quả r2 của Doctor 2 -> 404
        r_fb = c2.post(
            f"/api/result/{ids['r2_id']}/feedback",
            json={"verdict": "correct", "finding_id": ids["f1_rev_id"]},
            headers={"X-CSRFToken": csrf2},
        )
        assert r_fb.status_code == 404


def test_patient_unique_id_sqlite_table_rebuild_migration(tmp_path):
    # Tạo DB SQLite schema CŨ có UNIQUE(unique_id) toàn cục + 1 bản ghi visit liên kết FK
    db_file = tmp_path / "legacy_rebuild.db"
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        PRAGMA foreign_keys=ON;
        CREATE TABLE user (
            id INTEGER PRIMARY KEY,
            username VARCHAR(150) UNIQUE NOT NULL,
            email VARCHAR(150) UNIQUE NOT NULL,
            password VARCHAR(255) NOT NULL,
            full_name VARCHAR(150) NOT NULL
        );
        CREATE TABLE patient (
            id INTEGER PRIMARY KEY,
            unique_id VARCHAR(100) UNIQUE NOT NULL,
            name VARCHAR(150) NOT NULL,
            dob VARCHAR(20),
            age INTEGER,
            gender VARCHAR(10) NOT NULL,
            address VARCHAR(255),
            created_at DATETIME,
            doctor_id INTEGER REFERENCES user(id) ON DELETE CASCADE
        );
        CREATE TABLE visit (
            id INTEGER PRIMARY KEY,
            visit_date DATETIME,
            symptoms TEXT,
            patient_id INTEGER NOT NULL REFERENCES patient(id) ON DELETE CASCADE
        );
        INSERT INTO user (id, username, email, password, full_name) VALUES (1, 'd1', 'd1@t.com', 'x', 'D1');
        INSERT INTO user (id, username, email, password, full_name) VALUES (2, 'd2', 'd2@t.com', 'x', 'D2');
        INSERT INTO patient (id, unique_id, name, gender, doctor_id) VALUES (1, 'DEMO-01', 'BN Demo', 'Nam', 1);
        INSERT INTO visit (id, symptoms, patient_id) VALUES (1, 'Ho', 1);
        """
    )
    conn.close()

    os.environ["DATABASE_URL"] = f"sqlite:///{db_file}"
    app = create_app(load_models_on_start=False)
    with app.app_context():
        # Bác sĩ 2 tạo cùng unique_id='DEMO-01' KHÔNG còn bị IntegrityError
        p2 = Patient(unique_id="DEMO-01", name="BN Demo D2", gender="Nữ", doctor_id=2)
        db.session.add(p2)
        db.session.commit()
        assert Patient.query.filter_by(unique_id="DEMO-01").count() == 2

        # Kiểm tra foreign_key_check sạch 100%
        raw = db.engine.raw_connection()
        try:
            fk = raw.cursor().execute("PRAGMA foreign_key_check").fetchall()
            assert fk == []
        finally:
            raw.close()


def test_active_learning_export_non_clahe_clamped_reviewed_only(sec_env):
    app, ids = sec_env
    with app.test_client() as c1:
        csrf = _login(c1, "secret_doc_handle")
        # Duyệt 1 finding + thêm 1 missed_lesion có tọa độ tràn ngoài khung ảnh (200x100)
        c1.post(
            f"/api/result/{ids['r1_id']}/feedback",
            json={"verdict": "correct", "finding_id": ids["f1_rev_id"]},
            headers={"X-CSRFToken": csrf},
        )
        c1.post(
            f"/api/result/{ids['r1_id']}/feedback",
            json={
                "verdict": "missed_lesion",
                "corrected_class_id": 7,
                "bbox": [-50.0, -20.0, 260.0, 150.0],
            },
            headers={"X-CSRFToken": csrf},
        )

        r_zip = c1.get("/api/analytics/export_active_learning")
        assert r_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r_zip.data), "r") as zf:
            manifest = json.loads(zf.read("active_learning_manifest.json").decode("utf-8"))
            assert len(manifest) == 1
            assert manifest[0]["source_type"] == "original_non_clahe"
            assert manifest[0]["image_size"] == [200, 100]
            # Chỉ xuất 2 hộp (1 reviewed + 1 missed_lesion), bỏ qua f1_unreviewed
            assert manifest[0]["num_boxes_exported"] == 2

            # Ảnh xuất phải là original_path (màu 90) chứ KHÔNG phải clahe_path (màu 210)
            img_bytes = zf.read(f"images/al_result_{ids['r1_id']}.png")
            with Image.open(io.BytesIO(img_bytes)) as im:
                assert im.getpixel((10, 10))[0] == 90

            # Mọi tọa độ YOLO phải được clamp chặt trong [0.0, 1.0]
            lbl_txt = zf.read(f"labels/al_result_{ids['r1_id']}.txt").decode("utf-8").strip().splitlines()
            assert len(lbl_txt) == 2
            for line in lbl_txt:
                parts = line.split()
                vals = [float(v) for v in parts[1:]]
                assert all(0.0 <= v <= 1.0 for v in vals)

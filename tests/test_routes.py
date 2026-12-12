import io
import os
import re
import zipfile
import pytest
from PIL import Image
from werkzeug.security import generate_password_hash

os.environ["SKIP_MODEL_LOAD"] = "1"

from app import create_app
from models import DiagnosisResult, Finding, Patient, User, Visit, db


def extract_csrf_token(html: str) -> str:
    m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
    if m:
        return m.group(1)
    m2 = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html)
    return m2.group(1) if m2 else ""


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("OFFLINE_DEMO_AUTH", "1")
    db_file = tmp_path / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_file}"
    app = create_app(load_models_on_start=False)
    app.config["TESTING"] = True
    app.config["STORAGE_FOLDER"] = str(tmp_path / "storage")
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "storage" / "uploads")
    app.config["RESULT_FOLDER"] = str(tmp_path / "storage" / "results")
    app.config["XAI_FOLDER"] = str(tmp_path / "storage" / "xai")
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["RESULT_FOLDER"], exist_ok=True)
    os.makedirs(app.config["XAI_FOLDER"], exist_ok=True)

    # Tạo ảnh thật trong storage/uploads để test /media/ và Active Learning export
    img_path = os.path.join(app.config["UPLOAD_FOLDER"], "cxr_test.png")
    Image.new("RGB", (512, 512), color=(120, 120, 120)).save(img_path)

    with app.app_context():
        u = User(
            username="dr_test",
            email="dr_test@example.com",
            password=generate_password_hash("secret123"),
            full_name="Nguyễn Test",
            is_verified=True,
        )
        db.session.add(u)
        db.session.commit()

        p = Patient(
            unique_id="0001234567",
            name="Bệnh Nhân A",
            dob="01/01/1970",
            age=56,
            gender="Nam",
            address="Phường Ba Đình, Thành phố Hà Nội",
            doctor_id=u.id,
        )
        db.session.add(p)
        db.session.flush()

        v = Visit(
            patient_id=p.id,
            symptoms="Khó thở khi gắng sức",
            triage_level=2,
            triage_score=72.0,
        )
        db.session.add(v)
        db.session.flush()

        r = DiagnosisResult(
            image_name="cxr_test.png",
            result_path="uploads/cxr_test.png",
            original_path="uploads/cxr_test.png",
            ai_result="Cardiomegaly",
            confidence=0.82,
            is_warning=True,
            max_severity=2,
            ctr_ratio=0.55,
            visit_id=v.id,
        )
        db.session.add(r)
        db.session.flush()

        f = Finding(
            result_id=r.id,
            class_id=1,
            class_name="Cardiomegaly",
            class_name_vi="Bóng tim to",
            confidence=0.82,
            x1=100, y1=200, x2=400, y2=450,
            consensus_count=3, total_models=3,
            contributing_models="RT-DETR-L, YOLOv8m, YOLO11m",
            severity=2,
            anatomical_region="Vùng bóng tim / Trung thất dưới",
        )
        db.session.add(f)
        db.session.commit()

    with app.test_client() as c:
        login_page = c.get("/")
        csrf = extract_csrf_token(login_page.get_data(as_text=True))
        c.post("/", data={"username": "dr_test", "password": "secret123", "csrf_token": csrf})
        yield c


def test_main_pages_render_200(client):
    for url in ("/dashboard", "/patients_list", "/patient/1", "/print_visit/1", "/settings", "/analytics"):
        resp = client.get(url)
        assert resp.status_code == 200, f"Failed on {url}"


def test_print_visit_displays_visit_symptoms_and_findings(client):
    resp = client.get("/print_visit/1")
    html = resp.get_data(as_text=True)
    assert "Khó thở khi gắng sức" in html
    assert "Bóng tim to" in html
    assert "Vùng bóng tim" in html


def test_result_details_and_feedback_api(client):
    r1 = client.get("/api/result/1/details")
    assert r1.status_code == 200
    j = r1.get_json()
    assert j["success"] is True
    assert len(j["findings"]) == 1
    assert j["original_url"].startswith("/media/uploads/")

    dash_html = client.get("/dashboard").get_data(as_text=True)
    csrf = extract_csrf_token(dash_html)

    r2 = client.post(
        "/api/result/1/feedback",
        json={"verdict": "correct", "finding_id": 1, "note": "Khớp lâm sàng"},
        headers={"X-CSRFToken": csrf},
    )
    assert r2.status_code == 200
    assert r2.get_json()["success"] is True

    # Active learning export trả về file zip hợp lệ
    r3 = client.get("/api/analytics/export_active_learning")
    assert r3.status_code == 200
    assert r3.mimetype == "application/zip"
    with zipfile.ZipFile(io.BytesIO(r3.data), "r") as zf:
        assert "classes.txt" in zf.namelist()
        assert "active_learning_manifest.json" in zf.namelist()


def test_address_csv_loaded_without_missing_header_rows(client):
    r = client.get("/api/get_wards/Thành phố Hà Nội")
    assert r.status_code == 200
    wards = r.get_json()
    assert "Phường Hoàn Kiếm" in wards
    assert "Phường Cửa Nam" in wards


def test_offline_hall_demo_login_and_skip_register(client):
    # Đăng xuất bằng POST + CSRF
    dash_html = client.get("/dashboard").get_data(as_text=True)
    csrf = extract_csrf_token(dash_html)
    r_out = client.post("/logout", data={"csrf_token": csrf}, follow_redirects=True)
    assert r_out.status_code == 200

    # Vào nhanh hội trường qua POST /demo_login + CSRF
    csrf_login = extract_csrf_token(r_out.get_data(as_text=True))
    r_demo = client.post("/demo_login", data={"csrf_token": csrf_login}, follow_redirects=True)
    assert r_demo.status_code == 200
    assert "Bảng điều khiển Chẩn đoán" in r_demo.get_data(as_text=True)

    # Đăng xuất lại và test đăng ký bỏ qua xác minh email online
    csrf_dash2 = extract_csrf_token(r_demo.get_data(as_text=True))
    client.post("/logout", data={"csrf_token": csrf_dash2})

    reg_page = client.get("/register")
    csrf_reg = extract_csrf_token(reg_page.get_data(as_text=True))
    r_reg = client.post(
        "/register",
        data={
            "csrf_token": csrf_reg,
            "username": "offline_tester",
            "email": "offline_tester@local.test",
            "password": "password123",
            "full_name": "BS. Testing Hội Trường",
            "dob_d": "10",
            "dob_m": "05",
            "dob_y": "1990",
            "workplace": "Bệnh viện KHKT",
            "clinic_address": "Hà Nội",
            "hotline": "0901234567",
            "skip_email_verify": "1",
        },
        follow_redirects=True,
    )
    assert r_reg.status_code == 200
    assert "Bảng điều khiển Chẩn đoán" in r_reg.get_data(as_text=True)

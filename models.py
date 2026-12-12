import json
import os
import shutil
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from sqlalchemy import inspect, text

db = SQLAlchemy()


class User(UserMixin, db.Model):
    __tablename__ = "user"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    full_name = db.Column(db.String(150), nullable=False)
    age = db.Column(db.Integer)
    workplace = db.Column(db.String(255))
    clinic_address = db.Column(db.String(255))
    hotline = db.Column(db.String(20))
    clinic_logo = db.Column(db.String(255))
    is_verified = db.Column(db.Boolean, default=False)
    is_admin = db.Column(db.Boolean, default=False)
    verification_code = db.Column(db.String(10))
    otp_created_at = db.Column(db.DateTime)
    otp_failed_attempts = db.Column(db.Integer, default=0)
    auth_token = db.Column(db.String(100), unique=True, nullable=True)
    auth_token_expires_at = db.Column(db.DateTime, nullable=True)

    settings = db.relationship("UserSettings", backref="user", uselist=False, cascade="all, delete-orphan")
    patients = db.relationship("Patient", backref="doctor", cascade="all, delete-orphan")

    def __repr__(self):
        return f"{self.full_name} ({self.username})"


class UserSettings(db.Model):
    __tablename__ = "user_settings"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id", ondelete="CASCADE"), unique=True, nullable=False)
    ai_confidence = db.Column(db.Float, default=0.25)
    is_ai_active = db.Column(db.Boolean, default=True)
    # True = Deep Hybrid Ensemble (RT-DETR-L + YOLOv8m + YOLO11m); False = Fast Mode (YOLOv8m FP16)
    ai_deep_analysis = db.Column(db.Boolean, default=True)
    # True = Tự động chạy Lung Segmentation + đo CTR + tạo Consensus Map
    auto_analysis = db.Column(db.Boolean, default=True)
    # Bật TTA lật ngang khi chạy Deep Ensemble
    use_tta = db.Column(db.Boolean, default=False)
    specialty = db.Column(db.String(100), default="Chẩn đoán hình ảnh")


class Patient(db.Model):
    __tablename__ = "patient"
    __table_args__ = (
        db.UniqueConstraint("doctor_id", "unique_id", name="uq_patient_doctor_uid"),
    )
    id = db.Column(db.Integer, primary_key=True)
    unique_id = db.Column(db.String(100), nullable=False)
    name = db.Column(db.String(150), nullable=False)
    dob = db.Column(db.String(20))
    age = db.Column(db.Integer)
    gender = db.Column(db.String(10), nullable=False)
    address = db.Column(db.String(255))
    created_at = db.Column(db.DateTime, default=datetime.now)
    doctor_id = db.Column(db.Integer, db.ForeignKey("user.id", ondelete="CASCADE"))

    visits = db.relationship("Visit", backref="patient", cascade="all, delete-orphan")

    @property
    def latest_visit(self):
        if not self.visits:
            return None
        return max(self.visits, key=lambda v: v.visit_date or datetime.min)

    @property
    def latest_triage_level(self) -> int:
        lv = self.latest_visit
        if not lv:
            return 0
        if lv.triage_level is not None:
            return int(lv.triage_level)
        # Fallback cho dữ liệu cũ
        return 2 if any(r.is_warning for r in lv.results) else 0

    @property
    def latest_triage_score(self) -> float:
        lv = self.latest_visit
        if not lv:
            return 0.0
        if lv.triage_score is not None:
            return float(lv.triage_score)
        return 50.0 if any(r.is_warning for r in lv.results) else 0.0

    @property
    def has_latest_warning(self) -> bool:
        lv = self.latest_visit
        if not lv:
            return False
        return (lv.triage_level or 0) >= 2 or any(r.is_warning for r in lv.results)


class Visit(db.Model):
    __tablename__ = "visit"
    id = db.Column(db.Integer, primary_key=True)
    visit_date = db.Column(db.DateTime, default=datetime.now)
    symptoms = db.Column(db.Text)
    symptom_chips_json = db.Column(db.Text, default="[]")
    triage_level = db.Column(db.Integer, default=0)  # 0: Bình thường, 1: Lưu ý, 2: Theo dõi, 3: Khẩn cấp
    triage_score = db.Column(db.Float, default=0.0)
    clinical_summary = db.Column(db.Text)
    patient_id = db.Column(db.Integer, db.ForeignKey("patient.id", ondelete="CASCADE"), nullable=False)

    results = db.relationship("DiagnosisResult", backref="visit", cascade="all, delete-orphan")

    @property
    def symptom_chips(self) -> list:
        try:
            return json.loads(self.symptom_chips_json or "[]")
        except Exception:
            return []


class DiagnosisResult(db.Model):
    __tablename__ = "diagnosis_result"
    id = db.Column(db.Integer, primary_key=True)
    image_name = db.Column(db.String(255))
    result_path = db.Column(db.String(255))  # Đường dẫn ảnh kết quả ensemble (relative to storage/)
    original_path = db.Column(db.String(255))  # Đường dẫn ảnh gốc PNG lossless (relative to storage/)
    clahe_path = db.Column(db.String(255))  # Đường dẫn ảnh CLAHE (relative to storage/)
    xai_heatmap_path = db.Column(db.String(255))  # Heatmap tổng hợp Hybrid XAI (relative to storage/)
    gradcam_path = db.Column(db.String(255))      # Heatmap Detection Grad-CAM gradient thật (relative to storage/)
    consensus_map_path = db.Column(db.String(255))  # Bản đồ đồng thuận 3 model (relative to storage/)
    source_dicom_path = db.Column(db.String(255), nullable=True)  # Đường dẫn DICOM đã ẩn danh PHI (relative to storage/)
    per_model_xai_json = db.Column(db.Text, default="{}")  # Bản đồ XAI theo từng mô hình (RT-DETR-L, YOLOv8m, YOLO11m)
    ai_result = db.Column(db.String(255))  # Tóm tắt kết luận (VD: "Pneumothorax, Cardiomegaly" hoặc "Không phát hiện bất thường")
    confidence = db.Column(db.Float, default=0.0)  # Độ tin cậy của tổn thương nặng/cao nhất (0.0 nếu không có phát hiện)
    is_warning = db.Column(db.Boolean, default=False)
    max_severity = db.Column(db.Integer, default=0)  # 0..3
    mode_used = db.Column(db.String(50), default="deep_ensemble")
    model_version = db.Column(db.String(80), default="v2.0-hybrid-ensemble")
    uncertainty_level = db.Column(db.String(20), default="Low")  # Low / Medium / High
    uncertainty_score = db.Column(db.Float, default=0.0)
    qc_status = db.Column(db.String(20), default="pass")  # pass / warning / rejected
    qc_messages_json = db.Column(db.Text, default="[]")
    dicom_meta_json = db.Column(db.Text, default="{}")
    ctr_ratio = db.Column(db.Float, nullable=True)
    ctr_meta_json = db.Column(db.Text, default="{}")
    raw_model_outputs_json = db.Column(db.Text, default="{}")
    clinical_narrative = db.Column(db.Text)
    latency_ms = db.Column(db.Float, default=0.0)
    vram_peak_mb = db.Column(db.Float, default=0.0)
    visit_id = db.Column(db.Integer, db.ForeignKey("visit.id", ondelete="CASCADE"), nullable=False)

    findings = db.relationship("Finding", backref="result", cascade="all, delete-orphan")
    feedbacks = db.relationship("DoctorFeedback", backref="result", cascade="all, delete-orphan")

    @property
    def qc_messages(self) -> list:
        try:
            return json.loads(self.qc_messages_json or "[]")
        except Exception:
            return []

    @property
    def dicom_meta(self) -> dict:
        try:
            return json.loads(self.dicom_meta_json or "{}")
        except Exception:
            return {}

    @property
    def ctr_meta(self) -> dict:
        try:
            return json.loads(self.ctr_meta_json or "{}")
        except Exception:
            return {}

    @property
    def raw_model_outputs(self) -> dict:
        try:
            return json.loads(self.raw_model_outputs_json or "{}")
        except Exception:
            return {}

    @property
    def per_model_xai(self) -> dict:
        try:
            return json.loads(self.per_model_xai_json or "{}")
        except Exception:
            return {}


class Finding(db.Model):
    __tablename__ = "finding"
    id = db.Column(db.Integer, primary_key=True)
    result_id = db.Column(db.Integer, db.ForeignKey("diagnosis_result.id", ondelete="CASCADE"), nullable=False)
    class_id = db.Column(db.Integer, nullable=False)
    class_name = db.Column(db.String(100), nullable=False)
    class_name_vi = db.Column(db.String(150))
    confidence = db.Column(db.Float, nullable=False)
    x1 = db.Column(db.Float, nullable=False)
    y1 = db.Column(db.Float, nullable=False)
    x2 = db.Column(db.Float, nullable=False)
    y2 = db.Column(db.Float, nullable=False)
    consensus_count = db.Column(db.Integer, default=1)
    total_models = db.Column(db.Integer, default=3)
    contributing_models = db.Column(db.String(150), default="")
    severity = db.Column(db.Integer, default=1)
    anatomical_region = db.Column(db.String(150), default="Chưa xác định")
    size_mm = db.Column(db.Float, nullable=True)
    box_area_ratio = db.Column(db.Float, default=0.0)
    xai_path = db.Column(db.String(255), nullable=True)
    gradcam_path = db.Column(db.String(255), nullable=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "class_name_vi": self.class_name_vi,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(self.x1), 1), round(float(self.y1), 1), round(float(self.x2), 1), round(float(self.y2), 1)],
            "consensus_count": self.consensus_count,
            "total_models": self.total_models,
            "contributing_models": self.contributing_models,
            "severity": self.severity,
            "anatomical_region": self.anatomical_region,
            "size_mm": round(float(self.size_mm), 1) if self.size_mm is not None else None,
            "box_area_ratio": round(float(self.box_area_ratio or 0.0), 4),
            "xai_path": self.xai_path,
            "gradcam_path": self.gradcam_path,
        }


class DoctorFeedback(db.Model):
    __tablename__ = "doctor_feedback"
    id = db.Column(db.Integer, primary_key=True)
    result_id = db.Column(db.Integer, db.ForeignKey("diagnosis_result.id", ondelete="CASCADE"), nullable=False)
    finding_id = db.Column(db.Integer, db.ForeignKey("finding.id", ondelete="SET NULL"), nullable=True)
    doctor_id = db.Column(db.Integer, db.ForeignKey("user.id", ondelete="CASCADE"), nullable=False)
    verdict = db.Column(db.String(30), nullable=False)  # correct / false_positive / missed_lesion / wrong_class
    corrected_class_id = db.Column(db.Integer, nullable=True)
    corrected_class_name = db.Column(db.String(100), nullable=True)
    box_x1 = db.Column(db.Float, nullable=True)
    box_y1 = db.Column(db.Float, nullable=True)
    box_x2 = db.Column(db.Float, nullable=True)
    box_y2 = db.Column(db.Float, nullable=True)
    note = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.now)


def _has_global_unique_patient_uid(raw_conn) -> bool:
    """Phát hiện bảng SQLite `patient` cũ còn ràng buộc UNIQUE toàn cục trên `unique_id`."""
    cur = raw_conn.cursor()
    indexes = cur.execute("PRAGMA index_list('patient')").fetchall()
    for idx in indexes:
        # idx: (seq, name, unique, origin, partial)
        idx_name = idx[1]
        is_unique = bool(idx[2])
        if not is_unique:
            continue
        cols = [row[2] for row in cur.execute(f'PRAGMA index_info("{idx_name}")').fetchall()]
        if cols == ["unique_id"]:
            return True
    return False


def _rebuild_patient_table_sqlite() -> bool:
    """
    Safe SQLite Table-Rebuild Migration cho bảng `patient`:
    Đổi UNIQUE(unique_id) toàn cục sang UNIQUE(doctor_id, unique_id) mà KHÔNG làm hỏng khóa ngoại bảng `visit`.
    Quy trình: PRAGMA foreign_keys=OFF -> CREATE patient_new -> INSERT SELECT -> DROP patient -> RENAME -> PRAGMA foreign_keys=ON -> foreign_key_check.
    """
    raw_conn = db.engine.raw_connection()
    try:
        # sqlite3 connection wrapper (SQLAlchemy PoolProxiedConnection -> driver_connection)
        sqlite_conn = getattr(raw_conn, "driver_connection", None) or getattr(raw_conn, "connection", raw_conn)
        prev_isolation = sqlite_conn.isolation_level
        sqlite_conn.isolation_level = None  # autocommit để PRAGMA foreign_keys có hiệu lực ngoài transaction
        cur = sqlite_conn.cursor()

        if not _has_global_unique_patient_uid(sqlite_conn):
            sqlite_conn.isolation_level = prev_isolation
            return False

        cur.execute("PRAGMA foreign_keys=OFF")
        cur.execute("BEGIN")
        try:
            cur.execute("DROP TABLE IF EXISTS patient_new")
            cur.execute(
                """
                CREATE TABLE patient_new (
                    id INTEGER NOT NULL,
                    unique_id VARCHAR(100) NOT NULL,
                    name VARCHAR(150) NOT NULL,
                    dob VARCHAR(20),
                    age INTEGER,
                    gender VARCHAR(10) NOT NULL,
                    address VARCHAR(255),
                    created_at DATETIME,
                    doctor_id INTEGER,
                    PRIMARY KEY (id),
                    CONSTRAINT uq_patient_doctor_uid UNIQUE (doctor_id, unique_id),
                    FOREIGN KEY(doctor_id) REFERENCES user (id) ON DELETE CASCADE
                )
                """
            )
            cur.execute(
                """
                INSERT INTO patient_new (id, unique_id, name, dob, age, gender, address, created_at, doctor_id)
                SELECT id, unique_id, name, dob, age, gender, address, created_at, doctor_id
                FROM patient
                """
            )
            cur.execute("DROP TABLE patient")
            cur.execute("ALTER TABLE patient_new RENAME TO patient")
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise
        finally:
            cur.execute("PRAGMA foreign_keys=ON")
            sqlite_conn.isolation_level = prev_isolation

        fk_violations = cur.execute("PRAGMA foreign_key_check").fetchall()
        if fk_violations:
            raise RuntimeError(f"Kiểm tra khóa ngoại SQLite thất bại sau rebuild patient: {fk_violations}")
        print("[Migration] Đã rebuild bảng patient sang UNIQUE(doctor_id, unique_id) an toàn (foreign_key_check OK).")
        return True
    finally:
        raw_conn.close()


def _migrate_static_runtime_to_storage(app) -> None:
    """
    Di chuyển các tệp ảnh bệnh nhân cũ từ static/{uploads,results,xai} sang storage/{uploads,results,xai}
    để không còn rò rỉ công khai qua /static/ mà vẫn giữ nguyên liên kết với bản ghi DB cũ.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    static_root = os.path.join(base_dir, "static")
    folder_map = {
        "uploads": app.config.get("UPLOAD_FOLDER", os.path.join(base_dir, "storage", "uploads")),
        "results": app.config.get("RESULT_FOLDER", os.path.join(base_dir, "storage", "results")),
        "xai": app.config.get("XAI_FOLDER", os.path.join(base_dir, "storage", "xai")),
    }
    moved = 0
    for kind, dst_dir in folder_map.items():
        src_dir = os.path.join(static_root, kind)
        if not os.path.isdir(src_dir):
            continue
        if os.path.abspath(src_dir) == os.path.abspath(dst_dir):
            continue
        os.makedirs(dst_dir, exist_ok=True)
        for fname in os.listdir(src_dir):
            src_f = os.path.join(src_dir, fname)
            if not os.path.isfile(src_f):
                continue
            dst_f = os.path.join(dst_dir, fname)
            if not os.path.exists(dst_f):
                shutil.copy2(src_f, dst_f)
            try:
                os.remove(src_f)
                moved += 1
            except OSError:
                pass
    if moved > 0:
        print(f"[Migration] Đã di chuyển {moved} tệp y khoa từ static/ sang storage/ bảo vệ.")


def _normalize_legacy_media_paths() -> None:
    """Chuẩn hóa đường dẫn cũ trong DB (bỏ tiền tố static/ nếu có, đổi backslash sang slash)."""
    path_cols_dr = (
        "result_path",
        "original_path",
        "clahe_path",
        "xai_heatmap_path",
        "gradcam_path",
        "consensus_map_path",
        "source_dicom_path",
    )
    path_cols_f = ("xai_path", "gradcam_path")
    with db.engine.begin() as conn:
        for col in path_cols_dr:
            conn.execute(
                text(
                    f"UPDATE diagnosis_result SET {col} = REPLACE(LTRIM(REPLACE({col}, '\\', '/'), '/'), 'static/', '') "
                    f"WHERE {col} IS NOT NULL AND ({col} LIKE 'static/%' OR {col} LIKE '/static/%' OR {col} LIKE '%\\%')"
                )
            )
        for col in path_cols_f:
            conn.execute(
                text(
                    f"UPDATE finding SET {col} = REPLACE(LTRIM(REPLACE({col}, '\\', '/'), '/'), 'static/', '') "
                    f"WHERE {col} IS NOT NULL AND ({col} LIKE 'static/%' OR {col} LIKE '/static/%' OR {col} LIKE '%\\%')"
                )
            )


def ensure_schema_upgraded(app) -> None:
    """Safely create new tables, add missing columns, rebuild patient unique constraint, and migrate storage."""
    with app.app_context():
        db.create_all()
        inspector = inspect(db.engine)

        expected_columns = {
            "user": {
                "is_admin": "BOOLEAN DEFAULT 0",
                "auth_token_expires_at": "DATETIME",
            },
            "user_settings": {
                "use_tta": "BOOLEAN DEFAULT 0",
            },
            "visit": {
                "symptom_chips_json": "TEXT DEFAULT '[]'",
                "triage_level": "INTEGER DEFAULT 0",
                "triage_score": "FLOAT DEFAULT 0.0",
                "clinical_summary": "TEXT",
            },
            "diagnosis_result": {
                "original_path": "VARCHAR(255)",
                "clahe_path": "VARCHAR(255)",
                "xai_heatmap_path": "VARCHAR(255)",
                "gradcam_path": "VARCHAR(255)",
                "consensus_map_path": "VARCHAR(255)",
                "source_dicom_path": "VARCHAR(255)",
                "per_model_xai_json": "TEXT DEFAULT '{}'",
                "max_severity": "INTEGER DEFAULT 0",
                "mode_used": "VARCHAR(50) DEFAULT 'deep_ensemble'",
                "model_version": "VARCHAR(80) DEFAULT 'v2.0-hybrid-ensemble'",
                "uncertainty_level": "VARCHAR(20) DEFAULT 'Low'",
                "uncertainty_score": "FLOAT DEFAULT 0.0",
                "qc_status": "VARCHAR(20) DEFAULT 'pass'",
                "qc_messages_json": "TEXT DEFAULT '[]'",
                "dicom_meta_json": "TEXT DEFAULT '{}'",
                "ctr_ratio": "FLOAT",
                "ctr_meta_json": "TEXT DEFAULT '{}'",
                "raw_model_outputs_json": "TEXT DEFAULT '{}'",
                "clinical_narrative": "TEXT",
                "latency_ms": "FLOAT DEFAULT 0.0",
                "vram_peak_mb": "FLOAT DEFAULT 0.0",
            },
            "finding": {
                "gradcam_path": "VARCHAR(255)",
            },
        }

        with db.engine.begin() as conn:
            for table_name, cols in expected_columns.items():
                if not inspector.has_table(table_name):
                    continue
                existing = {c["name"] for c in inspector.get_columns(table_name)}
                for col_name, col_ddl in cols.items():
                    if col_name not in existing:
                        conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}"))

        # SQLite Table-Rebuild cho Patient.unique_id -> UNIQUE(doctor_id, unique_id)
        if db.engine.dialect.name == "sqlite" and inspector.has_table("patient"):
            _rebuild_patient_table_sqlite()

        _normalize_legacy_media_paths()
        if not app.config.get("TESTING"):
            _migrate_static_runtime_to_storage(app)


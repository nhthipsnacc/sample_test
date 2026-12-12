import os
import secrets
from datetime import timedelta
from dotenv import load_dotenv
from flask import Flask, abort, redirect, request, send_from_directory, url_for
from flask_admin import Admin
from flask_admin.contrib.sqla import ModelView
from flask_login import LoginManager, current_user, login_required
from flask_mail import Mail
from flask_migrate import Migrate
from flask_wtf.csrf import CSRFProtect
from sqlalchemy import or_
from werkzeug.security import generate_password_hash

from core.config_loader import BASE_DIR, load_config
from core.inference import ENGINE
from models import (
    DiagnosisResult,
    DoctorFeedback,
    Finding,
    Patient,
    User,
    UserSettings,
    Visit,
    db,
    ensure_schema_upgraded,
)
from routes.analytics import register_analytics_routes
from routes.auth import register_auth_routes
from routes.diagnosis import register_diagnosis_routes
from routes.helpers import build_media_url, load_address_data
from routes.patients import register_patient_routes
from routes.settings import register_settings_routes

load_dotenv()

csrf = CSRFProtect()


def _load_or_create_secret_key() -> str:
    env_key = os.environ.get("SECRET_KEY", "").strip()
    if env_key:
        return env_key
    instance_dir = os.path.join(BASE_DIR, "instance")
    os.makedirs(instance_dir, exist_ok=True)
    key_file = os.path.join(instance_dir, ".secret_key")
    if os.path.exists(key_file):
        try:
            with open(key_file, "r", encoding="utf-8") as f:
                stored = f.read().strip()
            if len(stored) >= 32:
                return stored
        except OSError:
            pass
    new_key = secrets.token_hex(32)
    try:
        with open(key_file, "w", encoding="utf-8") as f:
            f.write(new_key)
    except OSError:
        pass
    return new_key


class SecureAdminModelView(ModelView):
    def is_accessible(self):
        return current_user.is_authenticated and bool(getattr(current_user, "is_admin", False))

    def inaccessible_callback(self, name, **kwargs):
        return redirect(url_for("login", next=request.url))


class UserAdminView(SecureAdminModelView):
    column_list = ("username", "email", "full_name", "workplace", "is_verified", "is_admin")
    form_columns = ("username", "email", "password", "full_name", "workplace", "is_verified", "is_admin")

    def on_model_change(self, form, model, is_created):
        if form.password.data and not form.password.data.startswith(("scrypt:", "pbkdf2:")):
            model.password = generate_password_hash(form.password.data)


def create_app(load_models_on_start: bool = True) -> Flask:
    cfg = load_config()
    app_cfg = cfg.get("app", {})

    app = Flask(__name__)
    app.config["SECRET_KEY"] = _load_or_create_secret_key()
    app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get("DATABASE_URL", "sqlite:///database.db")
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["MAX_CONTENT_LENGTH"] = int(app_cfg.get("max_upload_mb", 100)) * 1024 * 1024
    app.config["STORAGE_FOLDER"] = os.path.join(BASE_DIR, "storage")
    app.config["UPLOAD_FOLDER"] = os.path.join(app.config["STORAGE_FOLDER"], "uploads")
    app.config["RESULT_FOLDER"] = os.path.join(app.config["STORAGE_FOLDER"], "results")
    app.config["XAI_FOLDER"] = os.path.join(app.config["STORAGE_FOLDER"], "xai")
    app.config["LOGO_FOLDER"] = os.path.join(BASE_DIR, "static", "logos")
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(minutes=60)
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.config["REMEMBER_COOKIE_HTTPONLY"] = True
    app.config["REMEMBER_COOKIE_SAMESITE"] = "Lax"

    app.config["MAIL_SERVER"] = os.environ.get("MAIL_SERVER", "smtp.gmail.com")
    app.config["MAIL_PORT"] = int(os.environ.get("MAIL_PORT", 587))
    app.config["MAIL_USE_TLS"] = True
    app.config["MAIL_USERNAME"] = os.environ.get("MAIL_USERNAME", "")
    app.config["MAIL_PASSWORD"] = os.environ.get("MAIL_PASSWORD", "")

    for folder in (
        app.config["STORAGE_FOLDER"],
        app.config["UPLOAD_FOLDER"],
        app.config["RESULT_FOLDER"],
        app.config["XAI_FOLDER"],
        app.config["LOGO_FOLDER"],
    ):
        os.makedirs(folder, exist_ok=True)

    db.init_app(app)
    Migrate(app, db)
    mail = Mail(app)
    csrf.init_app(app)

    app.jinja_env.globals["media_url"] = build_media_url

    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = "login"

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    admin = Admin(app, name="Hệ Thống Quản Lý AI Medical")
    admin.add_view(UserAdminView(User, db, name="Người dùng"))
    admin.add_view(SecureAdminModelView(Patient, db, name="Bệnh nhân"))
    admin.add_view(SecureAdminModelView(Visit, db, name="Lượt khám"))
    admin.add_view(SecureAdminModelView(DiagnosisResult, db, name="Kết quả AI"))
    admin.add_view(SecureAdminModelView(Finding, db, name="Tổn thương"))
    admin.add_view(SecureAdminModelView(DoctorFeedback, db, name="Phản hồi BS"))
    admin.add_view(SecureAdminModelView(UserSettings, db, name="Cài đặt AI"))

    load_address_data()
    ensure_schema_upgraded(app)

    register_auth_routes(app, mail)
    register_diagnosis_routes(app)
    register_patient_routes(app)
    register_settings_routes(app)
    register_analytics_routes(app)

    @app.route("/media/<kind>/<path:filename>")
    @login_required
    def serve_protected_media(kind, filename):
        """Phục vụ tệp ảnh y khoa trong storage/ có xác thực và kiểm tra quyền sở hữu bác sĩ (chống lộ ảnh công khai & IDOR)."""
        folder_map = {
            "uploads": app.config["UPLOAD_FOLDER"],
            "results": app.config["RESULT_FOLDER"],
            "xai": app.config["XAI_FOLDER"],
        }
        if kind not in folder_map:
            abort(404)

        norm_fname = (filename or "").replace("\\", "/").lstrip("/")
        if not norm_fname or ".." in norm_fname.split("/") or norm_fname.startswith("/"):
            abort(404)

        rel_key = f"{kind}/{norm_fname}"

        # Kiểm tra quyền sở hữu trên toàn bộ cột tệp của DiagnosisResult thuộc bác sĩ hiện tại
        owned_res = (
            DiagnosisResult.query.join(Visit)
            .join(Patient)
            .filter(
                Patient.doctor_id == current_user.id,
                or_(
                    DiagnosisResult.original_path == rel_key,
                    DiagnosisResult.clahe_path == rel_key,
                    DiagnosisResult.result_path == rel_key,
                    DiagnosisResult.consensus_map_path == rel_key,
                    DiagnosisResult.xai_heatmap_path == rel_key,
                    DiagnosisResult.gradcam_path == rel_key,
                    DiagnosisResult.source_dicom_path == rel_key,
                    DiagnosisResult.per_model_xai_json.contains(rel_key),
                ),
            )
            .first()
        )
        # Xác minh chính xác giá trị trong JSON per_model_xai nếu chỉ khớp qua contains()
        is_owner = False
        if owned_res is not None:
            direct_paths = {
                owned_res.original_path,
                owned_res.clahe_path,
                owned_res.result_path,
                owned_res.consensus_map_path,
                owned_res.xai_heatmap_path,
                owned_res.gradcam_path,
                owned_res.source_dicom_path,
            }
            if rel_key in direct_paths or rel_key in set((owned_res.per_model_xai or {}).values()):
                is_owner = True

        if not is_owner:
            # Kiểm tra thêm bảng Finding (xai_path, gradcam_path)
            owned_finding = (
                Finding.query.join(DiagnosisResult)
                .join(Visit)
                .join(Patient)
                .filter(
                    Patient.doctor_id == current_user.id,
                    or_(Finding.xai_path == rel_key, Finding.gradcam_path == rel_key),
                )
                .first()
            )
            if owned_finding is not None:
                is_owner = True

        if not is_owner:
            abort(403)

        target_dir = folder_map[kind]
        abs_target = os.path.abspath(os.path.join(target_dir, norm_fname))
        if not abs_target.startswith(os.path.abspath(target_dir) + os.sep) or not os.path.isfile(abs_target):
            abort(404)

        resp = send_from_directory(target_dir, norm_fname)
        resp.headers["Cache-Control"] = "private, no-store"
        return resp

    if load_models_on_start:
        ENGINE.load_models()

    return app


app = create_app(load_models_on_start=(os.environ.get("SKIP_MODEL_LOAD", "0") != "1"))


if __name__ == "__main__":
    cfg = load_config().get("app", {})
    # QUAN TRỌNG: use_reloader=False để tránh Flask tạo 2 process nạp trùng model làm tràn RTX A1000 4GB VRAM!
    app.run(
        host=os.environ.get("FLASK_HOST", cfg.get("host", "127.0.0.1")),
        port=int(os.environ.get("FLASK_PORT", cfg.get("port", 5001))),
        debug=bool(cfg.get("debug", False)),
        use_reloader=False,
    )

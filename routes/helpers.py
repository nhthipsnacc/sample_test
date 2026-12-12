import os
import secrets
import string
from datetime import datetime
from typing import Optional, Tuple
import pandas as pd
from flask import url_for

from core.config_loader import BASE_DIR
from models import db, Patient, UserSettings

ADDRESS_DATA = {}


def load_address_data() -> dict:
    """Đọc data_phuong_xa.csv với header=0 (đã sửa lỗi lệch dòng header=2 bỏ sót dữ liệu)."""
    global ADDRESS_DATA
    try:
        csv_path = os.path.join(BASE_DIR, "data_phuong_xa.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path, header=0, encoding="utf-8-sig")
            col_tinh = df.columns[0]
            col_xa = df.columns[1]
            df = df.dropna(subset=[col_tinh, col_xa])
            df[col_tinh] = df[col_tinh].astype(str).str.strip()
            df[col_xa] = df[col_xa].astype(str).str.strip()
            ADDRESS_DATA.clear()
            ADDRESS_DATA.update(
                df.groupby(col_tinh)[col_xa].apply(lambda x: sorted(list(set(x)))).to_dict()
            )
            print(f"[Address] Đã load {len(ADDRESS_DATA)} Tỉnh/Thành phố từ data_phuong_xa.csv (header=0).")
        else:
            ADDRESS_DATA.clear()
            ADDRESS_DATA.update({
                "Thành phố Hà Nội": ["Phường Ba Đình", "Phường Hoàn Kiếm"],
                "Thành phố Hồ Chí Minh": ["Phường Bến Nghé", "Xã Củ Chi"],
            })
    except Exception as e:
        print(f"[Address] Lỗi load dữ liệu địa chỉ: {e}")
    return ADDRESS_DATA


def validate_dob(d, m, y):
    try:
        if not d or not m or not y:
            return False, 0, None
        d, m, y = int(d), int(m), int(y)
        birth_date = datetime(y, m, d)
        today = datetime.now()
        if birth_date > today:
            return False, 0, None
        age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
        dob_str = f"{d:02d}/{m:02d}/{y}"
        return True, age, dob_str
    except ValueError:
        return False, 0, None


def get_user_settings(user) -> UserSettings:
    if not user.settings:
        new_settings = UserSettings(user_id=user.id)
        db.session.add(new_settings)
        db.session.commit()
    return user.settings


def generate_patient_id(doctor_id: Optional[int] = None) -> str:
    while True:
        new_id = "".join(secrets.choice(string.digits) for _ in range(10))
        q = Patient.query.filter_by(unique_id=new_id)
        if doctor_id is not None:
            q = q.filter_by(doctor_id=doctor_id)
        if not q.first():
            return new_id


def send_email_safe(app, mail, msg) -> Tuple[bool, Optional[str]]:
    """
    Gửi email trực tiếp trong app context và trả về trạng thái (ok, error_message) rõ ràng
    thay vì nuốt ngoại lệ SMTP trong daemon thread.
    """
    if not app.config.get("MAIL_USERNAME") or not app.config.get("MAIL_PASSWORD"):
        err = "Chưa cấu hình SMTP (MAIL_USERNAME / MAIL_PASSWORD)."
        print(f"[Mail] {err}")
        return False, err
    try:
        with app.app_context():
            mail.send(msg)
        return True, None
    except Exception as e:
        err = f"Lỗi kết nối SMTP: {e}"
        print(f"[Mail] {err}")
        return False, err


def send_async_email(app, mail, msg) -> Tuple[bool, Optional[str]]:
    """Tương thích ngược — gọi send_email_safe để không bao giờ nuốt lỗi SMTP."""
    return send_email_safe(app, mail, msg)


def build_media_url(rel_path: Optional[str]) -> Optional[str]:
    """Chuyển đường dẫn tương đối trong storage/ thành URL bảo vệ /media/<kind>/<filename>."""
    if not rel_path:
        return None
    clean = str(rel_path).replace("\\", "/").lstrip("/")
    if clean.startswith("static/"):
        clean = clean[len("static/"):]
    if "/" in clean:
        kind, fname = clean.split("/", 1)
        if kind in ("uploads", "results", "xai"):
            return url_for("serve_protected_media", kind=kind, filename=fname)
    return url_for("static", filename=clean)

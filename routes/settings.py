import os
from datetime import datetime
from flask import flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from werkzeug.security import check_password_hash, generate_password_hash

from core.config_loader import load_registry
from core.dicom_security import validate_uploaded_image_file
from core.inference import ENGINE
from models import db
from routes.helpers import get_user_settings


def register_settings_routes(app):
    @app.route("/settings", methods=["GET", "POST"])
    @login_required
    def settings():
        user_settings = get_user_settings(current_user)
        active_tab = request.args.get("active_tab", "profile")

        if request.method == "POST":
            action = request.form.get("action")
            if action == "update_profile":
                current_user.full_name = request.form.get("full_name") or current_user.full_name
                current_user.workplace = request.form.get("workplace")
                current_user.clinic_address = request.form.get("clinic_address")
                current_user.hotline = request.form.get("hotline")
                spec = request.form.get("specialty")
                if spec is not None and spec.strip():
                    user_settings.specialty = spec.strip()

                logo_file = request.files.get("clinic_logo")
                if logo_file and logo_file.filename != "":
                    ok_logo, err_logo, logo_info = validate_uploaded_image_file(logo_file)
                    if not ok_logo:
                        flash(f"Logo phòng khám không hợp lệ: {err_logo}", "error")
                        return redirect(url_for("settings", active_tab="profile"))

                    if current_user.clinic_logo:
                        try:
                            old_filename = os.path.basename(current_user.clinic_logo)
                            old_file_path = os.path.join(app.config["LOGO_FOLDER"], old_filename)
                            if os.path.exists(old_file_path):
                                os.remove(old_file_path)
                        except Exception as e:
                            print(f"[Settings] Lỗi xóa logo cũ: {e}")
                    timestamp = int(datetime.now().timestamp())
                    logo_ext = logo_info.get("ext", ".png")
                    filename = f"logo_user_{current_user.id}_{timestamp}{logo_ext}"
                    save_path = os.path.join(app.config["LOGO_FOLDER"], filename)
                    logo_file.save(save_path)
                    current_user.clinic_logo = f"logos/{filename}"
                try:
                    db.session.commit()
                    flash("Cập nhật hồ sơ thành công!", "success")
                except Exception as e:
                    db.session.rollback()
                    flash(f"Lỗi chi tiết: {str(e)}", "error")
                return redirect(url_for("settings", active_tab="profile"))

            elif action == "update_ai":
                conf_pct = request.form.get("ai_confidence")
                if conf_pct is not None:
                    user_settings.ai_confidence = max(0.05, min(0.95, int(conf_pct) / 100.0))
                user_settings.ai_deep_analysis = bool(request.form.get("ai_deep_analysis"))
                user_settings.auto_analysis = bool(request.form.get("auto_analysis"))
                # Khóa cứng use_tta=False để không lật ngang giải phẫu phim X-quang ngực (P3-03)
                user_settings.use_tta = False
                db.session.commit()
                flash("Đã lưu cấu hình AI thành công!", "success")
                return redirect(url_for("settings", active_tab="ai"))

            elif action == "change_password":
                curr = request.form.get("current_password")
                new = request.form.get("new_password")
                if not curr or not new:
                    flash("Thiếu thông tin!", "warning")
                elif len(new) < 6:
                    flash("Mật khẩu mới phải có ít nhất 6 ký tự!", "warning")
                elif check_password_hash(current_user.password, curr):
                    current_user.password = generate_password_hash(new)
                    # Thu hồi auth_token cũ sau khi đổi mật khẩu
                    current_user.auth_token = None
                    current_user.auth_token_expires_at = None
                    db.session.commit()
                    flash("Đổi mật khẩu thành công!", "success")
                else:
                    flash("Mật khẩu cũ sai!", "error")
                return redirect(url_for("settings", active_tab="security"))

        hw_status = ENGINE.get_hardware_status()
        registry = load_registry()
        return render_template(
            "settings.html",
            settings=user_settings,
            user=current_user,
            name=current_user.full_name,
            active_tab=active_tab,
            hw_status=hw_status,
            registry=registry,
        )


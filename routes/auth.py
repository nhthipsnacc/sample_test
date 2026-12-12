import os
import secrets
from datetime import datetime, timedelta
from flask import flash, jsonify, redirect, render_template, request, session, url_for
from flask_login import current_user, login_required, login_user, logout_user
from flask_mail import Message
from werkzeug.security import check_password_hash, generate_password_hash

from core.config_loader import load_config
from models import User, db
from routes.helpers import ADDRESS_DATA, send_email_safe, validate_dob


def _is_offline_demo_enabled() -> bool:
    """Ưu tiên biến môi trường OFFLINE_DEMO_AUTH, sau đó mới đọc config.yaml (mặc định an toàn False)."""
    env_override = os.environ.get("OFFLINE_DEMO_AUTH")
    if env_override is not None and env_override.strip() != "":
        return env_override.strip().lower() in ("1", "true", "yes", "on")
    return bool(load_config().get("app", {}).get("offline_demo_auth", False))


def _generate_otp_code() -> str:
    """Sinh mã OTP 6 chữ số bằng bộ sinh ngẫu nhiên mật mã học `secrets`."""
    return f"{secrets.randbelow(1_000_000):06d}"


def register_auth_routes(app, mail):
    @app.route("/api/get_provinces")
    def get_provinces():
        provinces = sorted(list(ADDRESS_DATA.keys()))
        return jsonify(provinces)

    @app.route("/api/get_wards/<path:province_name>")
    def get_wards(province_name):
        return jsonify(ADDRESS_DATA.get(province_name, []))

    @app.route("/api/login_via_token", methods=["POST"])
    def login_via_token():
        data = request.get_json(silent=True) or {}
        token = (data.get("token") or "").strip()
        if not token:
            return jsonify({"success": False, "message": "Không có token"}), 401
        user = User.query.filter_by(auth_token=token).first()
        if (
            not user
            or not user.is_verified
            or not user.auth_token_expires_at
            or datetime.now() > user.auth_token_expires_at
        ):
            if user and user.auth_token_expires_at and datetime.now() > user.auth_token_expires_at:
                user.auth_token = None
                user.auth_token_expires_at = None
                db.session.commit()
            return jsonify({"success": False, "message": "Token không hợp lệ hoặc đã hết hạn"}), 401
        login_user(user, remember=False)
        return jsonify({"success": True})

    @app.route("/", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        new_user_data = {
            "username": request.args.get("new_user", ""),
            "name": request.args.get("new_name", ""),
        }
        if request.method == "POST":
            is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest"
            user = User.query.filter_by(username=request.form.get("username")).first()
            if user and check_password_hash(user.password, request.form.get("password", "")):
                if not user.is_verified:
                    session["pending_user_id"] = user.id
                    if is_ajax:
                        return jsonify({
                            "success": False,
                            "redirect": url_for("verify_email"),
                            "message": "Tài khoản chưa xác minh email!",
                        })
                    flash("Tài khoản chưa xác minh!", "warning")
                    return redirect(url_for("verify_email"))

                remember = bool(request.form.get("remember"))
                # Không cấp auth_token dài hạn ra localStorage; dùng session cookie HttpOnly/SameSite=Lax
                user.auth_token = None
                user.auth_token_expires_at = None
                db.session.commit()

                login_user(user, remember=remember)
                if is_ajax:
                    return jsonify({
                        "success": True,
                        "username": user.username,
                        "name": user.full_name,
                    })
                return redirect(url_for("dashboard"))

            if is_ajax:
                return jsonify({"success": False, "message": "Tên đăng nhập hoặc mật khẩu không đúng!"}), 401
            flash("Tên đăng nhập hoặc mật khẩu không đúng!", "error")
        return render_template("login.html", new_user=new_user_data, offline_demo_auth=_is_offline_demo_enabled())

    @app.route("/demo_login", methods=["POST"])
    def demo_login():
        """Vào nhanh chế độ Hội trường / Testing (Offline) không cần đăng ký/xác minh email online (chỉ POST + CSRF)."""
        if not _is_offline_demo_enabled():
            flash("Chế độ vào nhanh hội trường đang tắt (offline_demo_auth: false).", "warning")
            return redirect(url_for("login"))

        demo_user = User.query.filter_by(username="demo_khkt").first()
        if not demo_user:
            demo_user = User(
                username="demo_khkt",
                email="demo_khkt@local.offline",
                password=generate_password_hash(secrets.token_urlsafe(24)),
                full_name="Hội Đồng KHKT (Testing Offline)",
                age=35,
                workplace="Phòng khám Thực hành AI Medical",
                clinic_address="Chế độ Demo Hội trường (Offline)",
                hotline="0900 000 000",
                is_verified=True,
                is_admin=False,
            )
            db.session.add(demo_user)
            db.session.commit()
        elif not demo_user.is_verified:
            demo_user.is_verified = True
            db.session.commit()

        login_user(demo_user, remember=False)
        flash("Đã vào nhanh Chế độ Hội trường / Testing (Offline) — bỏ qua bước đăng ký & xác minh email.", "success")
        return redirect(url_for("dashboard"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated and "pending_user_id" not in session:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            otp_code = _generate_otp_code()
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            confirm_password = request.form.get("confirm_password")
            if confirm_password is not None and password != confirm_password:
                flash("Mật khẩu nhập lại không khớp!", "error")
                return render_template("register.html", offline_demo_auth=_is_offline_demo_enabled())

            d, m, y = request.form.get("dob_d"), request.form.get("dob_m"), request.form.get("dob_y")
            is_valid, calc_age, _ = validate_dob(d, m, y)
            if not is_valid:
                flash("Ngày sinh không hợp lệ! Vui lòng kiểm tra lại ngày/tháng/năm.", "error")
                return redirect(url_for("register"))

            existing_user = User.query.filter_by(username=username).first()
            if existing_user:
                if existing_user.is_verified:
                    flash("Tên đăng nhập đã tồn tại!", "error")
                    return redirect(url_for("register"))
                db.session.delete(existing_user)
                db.session.commit()

            email = (request.form.get("email") or "").strip()
            existing_email = User.query.filter_by(email=email).first()
            if existing_email:
                flash("Email này đã được sử dụng. Vui lòng dùng email khác!", "danger")
                return render_template("register.html", offline_demo_auth=_is_offline_demo_enabled())

            skip_verify = _is_offline_demo_enabled() and bool(request.form.get("skip_email_verify"))
            hotline = (request.form.get("hotline") or request.form.get("phone") or "").strip()

            new_user = User(
                username=username,
                email=email,
                password=generate_password_hash(password),
                full_name=(request.form.get("full_name") or "").strip(),
                age=calc_age,
                workplace=(request.form.get("workplace") or "").strip(),
                clinic_address=(request.form.get("clinic_address") or "").strip(),
                hotline=hotline,
                is_verified=skip_verify,
                is_admin=False,
                verification_code=None if skip_verify else otp_code,
                otp_created_at=None if skip_verify else datetime.now(),
                otp_failed_attempts=0,
            )
            db.session.add(new_user)
            db.session.commit()

            if skip_verify:
                login_user(new_user, remember=False)
                flash("Đăng ký thành công (Chế độ Testing Offline — đã bỏ qua xác minh email)!", "success")
                return redirect(url_for("dashboard"))

            session["pending_user_id"] = new_user.id

            msg = Message(
                subject="Mã xác minh AI Medical",
                sender=app.config.get("MAIL_USERNAME") or "noreply@aimedical.local",
                recipients=[new_user.email],
            )
            msg.body = f"Xin chào {new_user.full_name},\n\nMã OTP của bạn là: {otp_code}\nMã có hiệu lực trong 5 phút."
            ok, mail_err = send_email_safe(app, mail, msg)
            if not ok:
                flash(f"Không thể gửi email xác minh ({mail_err}). Vui lòng kiểm tra cấu hình SMTP.", "warning")

            return redirect(url_for("verify_email"))
        return render_template("register.html", offline_demo_auth=_is_offline_demo_enabled())

    @app.route("/verify_email", methods=["GET", "POST"])
    def verify_email():
        pending_id = session.get("pending_user_id")
        if not pending_id:
            return redirect(url_for("login"))
        user = db.session.get(User, pending_id)
        if not user:
            return redirect(url_for("register"))
        if request.method == "POST":
            if user.otp_created_at and datetime.now() > user.otp_created_at + timedelta(minutes=5):
                db.session.delete(user)
                db.session.commit()
                session.pop("pending_user_id", None)
                flash("Mã OTP đã hết hạn (quá 5 phút). Vui lòng đăng ký lại.", "error")
                return redirect(url_for("register"))
            otp_input = (request.form.get("otp_code") or "").strip()
            if (
                user.verification_code is not None
                and bool(otp_input)
                and secrets.compare_digest(otp_input, str(user.verification_code))
            ):
                user.is_verified = True
                user.verification_code = None
                user.otp_created_at = None
                user.otp_failed_attempts = 0
                db.session.commit()
                session.pop("pending_user_id", None)
                login_user(user)
                flash("Xác minh thành công! Chào mừng bác sĩ.", "success")
                return redirect(url_for("dashboard"))

            user.otp_failed_attempts = (user.otp_failed_attempts or 0) + 1
            db.session.commit()
            remaining = 5 - user.otp_failed_attempts
            if user.otp_failed_attempts >= 5:
                db.session.delete(user)
                db.session.commit()
                session.pop("pending_user_id", None)
                flash("Bạn đã nhập sai quá 5 lần. Đăng ký đã bị hủy, vui lòng làm lại từ đầu.", "error")
                return redirect(url_for("register"))
            flash(f"Mã OTP không đúng! Bạn còn {remaining} lần thử.", "error")

        return render_template("verify_email.html", email=user.email, offline_demo_auth=_is_offline_demo_enabled())

    @app.route("/skip_email_verification", methods=["POST"])
    def skip_email_verification():
        """Bỏ qua bước nhập OTP email khi hội trường mất mạng / testing (chỉ POST + CSRF)."""
        if not _is_offline_demo_enabled():
            return redirect(url_for("verify_email"))
        pending_id = session.get("pending_user_id")
        if not pending_id:
            return redirect(url_for("login"))
        user = db.session.get(User, pending_id)
        if not user:
            return redirect(url_for("login"))
        user.is_verified = True
        user.verification_code = None
        user.otp_created_at = None
        user.otp_failed_attempts = 0
        db.session.commit()
        session.pop("pending_user_id", None)
        login_user(user, remember=False)
        flash("Đã bỏ qua xác minh Email (Chế độ Testing Offline). Chào mừng bác sĩ!", "success")
        return redirect(url_for("dashboard"))

    @app.route("/cancel_verification", methods=["POST"])
    def cancel_verification():
        pending_id = session.get("pending_user_id")
        if pending_id:
            user_to_delete = db.session.get(User, pending_id)
            if user_to_delete and not user_to_delete.is_verified:
                db.session.delete(user_to_delete)
                db.session.commit()
        session.pop("pending_user_id", None)
        session.clear()
        logout_user()
        flash("Đã hủy đăng ký cũ. Bạn có thể đăng ký lại ngay.", "info")
        return redirect(url_for("register"))

    @app.route("/forgot_password", methods=["GET", "POST"])
    def forgot_password():
        if request.method == "POST":
            email = (request.form.get("email") or "").strip()
            neutral_msg = "Nếu email tồn tại trong hệ thống, mã OTP đặt lại mật khẩu đã được gửi. Vui lòng kiểm tra hộp thư."
            user = User.query.filter_by(email=email).first() if email else None
            if user:
                otp = _generate_otp_code()
                user.verification_code = otp
                user.otp_created_at = datetime.now()
                user.otp_failed_attempts = 0
                db.session.commit()
                msg = Message(
                    subject="Mã đặt lại mật khẩu AI Medical",
                    sender=app.config.get("MAIL_USERNAME") or "noreply@aimedical.local",
                    recipients=[email],
                )
                msg.body = (
                    f"Xin chào {user.full_name or user.username},\n\n"
                    f"Mã OTP đặt lại mật khẩu của bạn là: {otp}\nMã có hiệu lực trong 5 phút."
                )
                ok, mail_err = send_email_safe(app, mail, msg)
                if not ok:
                    print(f"[ForgotPassword] SMTP không gửi được: {mail_err}")
            # Trả phản hồi trung tính giống hệt nhau dù email có tồn tại hay không (chống dò tài khoản & lộ username)
            if email:
                session["reset_email"] = email
                flash(neutral_msg, "info")
                return redirect(url_for("verify_reset_otp"))
            flash("Vui lòng nhập địa chỉ email hợp lệ.", "error")
        return render_template("forgot_password.html")

    @app.route("/verify_reset_otp", methods=["GET", "POST"])
    def verify_reset_otp():
        email = session.get("reset_email")
        if not email:
            return redirect(url_for("forgot_password"))
        if request.method == "POST":
            otp = (request.form.get("otp_code") or "").strip()
            user = User.query.filter_by(email=email).first()

            # Không có user hoặc không có mã OTP đang hoạt động -> từ chối an toàn
            if not user or user.verification_code is None:
                flash("Mã OTP không hợp lệ hoặc đã hết hạn!", "error")
                return render_template("verify_reset_otp.html", email=email)

            # Kiểm tra hết hạn 5 phút
            if user.otp_created_at and datetime.now() > user.otp_created_at + timedelta(minutes=5):
                user.verification_code = None
                user.otp_created_at = None
                user.otp_failed_attempts = 0
                db.session.commit()
                session.pop("reset_email", None)
                session.pop("can_reset_password", None)
                flash("Mã OTP đã hết hạn (quá 5 phút). Vui lòng yêu cầu mã mới.", "error")
                return redirect(url_for("forgot_password"))

            # Xác thực mã OTP (bắt buộc không rỗng & so sánh an toàn thời gian hằng)
            if bool(otp) and secrets.compare_digest(otp, str(user.verification_code)):
                user.otp_failed_attempts = 0
                db.session.commit()
                session["can_reset_password"] = True
                return redirect(url_for("reset_new_password"))

            # Sai OTP -> tăng bộ đếm, khóa ở lần thứ 5 (CHỈ xóa mã & session, TUYỆT ĐỐI không xóa tài khoản)
            user.otp_failed_attempts = (user.otp_failed_attempts or 0) + 1
            if user.otp_failed_attempts >= 5:
                user.verification_code = None
                user.otp_created_at = None
                user.otp_failed_attempts = 0
                db.session.commit()
                session.pop("reset_email", None)
                session.pop("can_reset_password", None)
                flash("Bạn đã nhập sai quá 5 lần. Mã OTP đã bị vô hiệu hóa, vui lòng yêu cầu lại.", "error")
                return redirect(url_for("forgot_password"))

            db.session.commit()
            remaining = 5 - user.otp_failed_attempts
            flash(f"Mã OTP không đúng! Bạn còn {remaining} lần thử.", "error")

        return render_template("verify_reset_otp.html", email=email)

    @app.route("/reset_new_password", methods=["GET", "POST"])
    def reset_new_password():
        if not session.get("can_reset_password") or not session.get("reset_email"):
            return redirect(url_for("login"))
        if request.method == "POST":
            password = request.form.get("password") or ""
            confirm = request.form.get("confirm_password") or ""
            if len(password) < 6:
                flash("Mật khẩu mới phải có ít nhất 6 ký tự.", "error")
            elif password != confirm:
                flash("Mật khẩu không khớp.", "error")
            else:
                user = User.query.filter_by(email=session.get("reset_email")).first()
                if user:
                    user.password = generate_password_hash(password)
                    user.verification_code = None
                    user.otp_created_at = None
                    user.otp_failed_attempts = 0
                    # Thu hồi toàn bộ auth_token cũ sau khi đặt lại mật khẩu
                    user.auth_token = None
                    user.auth_token_expires_at = None
                    db.session.commit()
                    session.pop("reset_email", None)
                    session.pop("can_reset_password", None)
                    flash("Đặt lại mật khẩu thành công. Vui lòng đăng nhập lại.", "success")
                    return redirect(url_for("login"))
                flash("Có lỗi xảy ra, người dùng không tồn tại.", "error")
                return redirect(url_for("login"))
        return render_template("reset_new_password.html")

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        # Thu hồi auth_token trong CSDL khi đăng xuất
        current_user.auth_token = None
        current_user.auth_token_expires_at = None
        db.session.commit()
        logout_user()
        session.clear()
        return redirect(url_for("login"))


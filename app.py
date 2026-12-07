import random
import os
import pydicom
import uuid
import cv2
import numpy as np
import pandas as pd 
from threading import Thread
from pydicom.pixel_data_handlers.util import apply_voi_lut
from datetime import datetime, timedelta
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin, login_user, LoginManager, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from flask_mail import Mail, Message
from ultralytics import YOLO
from PIL import Image
import string
from flask_admin import Admin
from flask_admin.contrib.sqla import ModelView
from flask import abort

def validate_dob(d, m, y):
    try:
        if not d or not m or not y: 
            return False, 0, None
        d, m, y = int(d), int(m), int(y)
        birth_date = datetime(y, m, d)
        today = datetime.now()
        age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
        dob_str = f"{d:02d}/{m:02d}/{y}"
        return True, age, dob_str
    except ValueError:
        return False, 0, None

app = Flask(__name__)

app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'khoa-hoc-ky-thuat-2025-secure-key')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'
app.config['LOGO_FOLDER'] = os.path.join(app.root_path, 'static', 'logos')
os.makedirs(app.config['LOGO_FOLDER'], exist_ok=True)
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(minutes=60)

app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = os.environ.get('MAIL_USERNAME', 'nvu355923@gmail.com')
app.config['MAIL_PASSWORD'] = os.environ.get('MAIL_PASSWORD', 'uysk ukwt nfmd zbpn')

mail = Mail(app)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# --- THAY THẾ ĐOẠN LOAD MODEL CŨ BẰNG ĐOẠN NÀY ---
MODELS = {} # Khai báo biến MODELS là một dictionary trống trước
try:
    print("--- Đang khởi tạo 3 Model AI ---")
    # Đảm bảo bạn đã có 3 file này trong thư mục model/
    MODELS['Model_1'] = YOLO('model/best1.pt')  # Hoặc tên file thực tế của bạn
    MODELS['Model_2'] = YOLO('model/best2.pt')  # Thay đổi đường dẫn nếu file khác nhau
    MODELS['Model_3'] = YOLO('model/best3.pt')
    
    print(f"✅ Đã load thành công {len(MODELS)} Model!")
except Exception as e:
    print(f"❌ LỖI KHI LOAD MODEL: {e}")
    # Nếu lỗi, MODELS vẫn là {} nên hàm dashboard sẽ không bị crash NameError
# -----------------------------------------------
ADDRESS_DATA = {}

def load_address_data():
    global ADDRESS_DATA
    try:
        csv_path = 'data_phuong_xa.csv'
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path, header=2)
            col_tinh = df.columns[0]
            col_xa = df.columns[1]
            df = df.dropna(subset=[col_tinh, col_xa])
            grouped = df.groupby(col_tinh)[col_xa].apply(lambda x: sorted(list(set(x)))).to_dict()
            ADDRESS_DATA = grouped
            print(f"--- Đã load thành công {len(ADDRESS_DATA)} Tỉnh/Thành phố từ file CSV! ---")
        else:
            print("--- Cảnh báo: Không tìm thấy file data_phuong_xa.csv ---")
            ADDRESS_DATA = {
                "Thành phố Hà Nội": ["Phường Ba Đình", "Phường Hoàn Kiếm"],
                "Thành phố Hồ Chí Minh": ["Phường Bến Nghé", "Xã Củ Chi"]
            }
    except Exception as e:
        print(f"--- Lỗi load dữ liệu: {e} ---")

load_address_data()

# --- HÀM GỬI MAIL BẤT ĐỒNG BỘ (KHÔNG TREO APP) ---
def send_async_email(app, msg):
    with app.app_context():
        try:
            mail.send(msg)
        except Exception as e:
            print(f"Lỗi gửi mail async: {e}")

@app.route('/api/get_provinces')
def get_provinces():
    provinces = list(ADDRESS_DATA.keys())
    provinces.sort()
    return jsonify(provinces)

@app.route('/api/get_wards/<path:province_name>')
def get_wards(province_name):
    wards = ADDRESS_DATA.get(province_name, [])
    return jsonify(wards)

class User(UserMixin, db.Model):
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
    verification_code = db.Column(db.String(10))
    otp_created_at = db.Column(db.DateTime)
    otp_failed_attempts = db.Column(db.Integer, default=0)
    auth_token = db.Column(db.String(100), unique=True, nullable=True)
    settings = db.relationship('UserSettings', backref='user', uselist=False, cascade="all, delete-orphan")
    patients = db.relationship('Patient', backref='doctor', cascade="all, delete-orphan")
    def __repr__(self):
        return f"{self.full_name} ({self.username})"

class UserSettings(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id', ondelete='CASCADE'), unique=True, nullable=False)
    ai_confidence = db.Column(db.Float, default=0.25)
    is_ai_active = db.Column(db.Boolean, default=True)
    ai_deep_analysis = db.Column(db.Boolean, default=False)
    auto_analysis = db.Column(db.Boolean, default=True)
    specialty = db.Column(db.String(100), default="Chẩn đoán hình ảnh")

class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    unique_id = db.Column(db.String(100), unique=True, nullable=False)
    name = db.Column(db.String(150), nullable=False)
    dob = db.Column(db.String(20)) 
    age = db.Column(db.Integer)
    gender = db.Column(db.String(10), nullable=False)
    address = db.Column(db.String(255))
    created_at = db.Column(db.DateTime, default=datetime.now)
    doctor_id = db.Column(db.Integer, db.ForeignKey('user.id', ondelete='CASCADE'))
    visits = db.relationship('Visit', backref='patient', cascade="all, delete-orphan")

class Visit(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    visit_date = db.Column(db.DateTime, default=datetime.now)
    symptoms = db.Column(db.Text) 
    patient_id = db.Column(db.Integer, db.ForeignKey('patient.id', ondelete='CASCADE'), nullable=False)
    results = db.relationship('DiagnosisResult', backref='visit', cascade="all, delete-orphan")

class DiagnosisResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    image_name = db.Column(db.String(255))
    result_path = db.Column(db.String(255))
    ai_result = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    is_warning = db.Column(db.Boolean, default=False)
    visit_id = db.Column(db.Integer, db.ForeignKey('visit.id', ondelete='CASCADE'), nullable=False)

class AdminCheckView(ModelView):
    column_list = ('username', 'email', 'full_name', 'is_verified')
    form_columns = ('username', 'email', 'password', 'full_name', 'workplace', 'is_verified')

    def on_model_change(self, form, model, is_created):
        if form.password.data:
            model.password = generate_password_hash(form.password.data)

class AdminCheckView(ModelView):
    def is_accessible(self):
        return current_user.is_authenticated and current_user.username == 'admin'
    def inaccessible_callback(self, name, **kwargs):
        return redirect(url_for('login', next=request.url)) 

admin = Admin(app, name='Hệ Thống Quản Lý AI Medical')
admin.add_view(ModelView(User, db.session, name="Người dùng"))
admin.add_view(ModelView(Patient, db.session, name="Bệnh nhân"))
admin.add_view(ModelView(Visit, db.session, name="Lượt khám"))
admin.add_view(ModelView(DiagnosisResult, db.session, name="Kết quả AI"))
admin.add_view(ModelView(UserSettings, db.session, name="Cài đặt AI"))  

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def get_user_settings(user):
    if not user.settings:
        new_settings = UserSettings(user_id=user.id)
        db.session.add(new_settings)
        db.session.commit()
    return user.settings

def remove_accents(input_str):
    s1 = u'ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝàáâãèéêìíòóôõùúýĂăĐđĨĩŨũƠơƯưẠạẢảẤấẦầẨẩẪẫẬậẮắẰằẲẳẴẵẶặẸẹẺẻẼẽẾếỀềỂểỄễỆệỈỉỊịỌọỎỏỐốỒồỔổỖỗỘộỚớỜờỞởỠỡỢợỤụỦủỨứỪừỬửỮữỰựỲỳỴỵỶỷỸỹ'
    s0 = u'AAAAEEEIIOOOOUUYaaaaeeeiioooouuyAaDdIiUuOoUuAaAaAaAaAaAaAaAaAaAaAaAaEeEeEeEeEeEeEeEeIiIiOoOoOoOoOoOoOoOoOoOoOoOoUuUuUuUuUuUuUuYyYyYyYy'
    s = ''
    input_str = input_str.strip()
    for c in input_str:
        if c in s1: s += s0[s1.index(c)]
        else: s += c
    return s.replace(" ", "")

def generate_patient_id():
    while True:
        new_id = ''.join(random.choices(string.digits, k=10))
        if not Patient.query.filter_by(unique_id=new_id).first():
            return new_id

def process_dicom_image(dicom_path, save_path):
    """
    Wrapper function: Sử dụng process_dicom để xử lý và lưu ảnh xuống đĩa.
    """
    try:
        processed_img, _, _, _, _, _ = process_dicom(dicom_path, target_size=1024)
        
        cv2.imwrite(save_path, processed_img)

        print(save_path)
        
        return True
    except Exception as e:
        print(f"Lỗi khi xử lý file {dicom_path}: {str(e)}")
        return False
    
def process_dicom(dicom_path, target_size=1024):
    dcm = pydicom.dcmread(dicom_path)
    if 'WindowWidth' in dcm:
        img = apply_voi_lut(dcm.pixel_array, dcm)
    else:
        img = dcm.pixel_array
        if dcm.PhotometricInterpretation == "MONOCHROME1":
            img = np.max(img) - img
    img = (img - np.min(img)) / (np.max(img) - np.min(img))
    img = (img * 255).astype('uint8')
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img = clahe.apply(img)
    h, w = img.shape[:2]
    scale = min(target_size/h, target_size/w)
    new_h, new_w = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_size, target_size), 114, dtype=np.uint8)
    pad_y = (target_size - new_h) // 2
    pad_x = (target_size - new_w) // 2
    canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = img_resized
    return canvas, scale, pad_x, pad_y, w, h 

@app.route('/api/login_via_token', methods=['POST'])
def login_via_token():
    data = request.json
    token = data.get('token')
    if not token:
        return jsonify({'success': False, 'message': 'Không có token'})
    user = User.query.filter_by(auth_token=token).first()
    if user:
        login_user(user, remember=True)
        return jsonify({'success': True})
    return jsonify({'success': False, 'message': 'Token hết hạn'})

@app.route('/api/search_patients')
@login_required
def search_patients():
    query = request.args.get('q', '').strip()
    if not query: return jsonify([])
    patients = Patient.query.filter(
        Patient.doctor_id == current_user.id,
        Patient.name.ilike(f'%{query}%')
    ).limit(20).all() 
    results = []
    for p in patients:
        results.append({
            'id': p.unique_id,
            'name': p.name,
            'dob': p.dob or "??/??/????",
            'address': p.address,
            'gender': p.gender
        })
    return jsonify(results)

@app.route('/api/get_patient_by_id/<patient_id>')
@login_required
def get_patient_by_id(patient_id):
    p = Patient.query.filter_by(unique_id=patient_id, doctor_id=current_user.id).first()
    if p:
        return jsonify({
            'found': True,
            'name': p.name,
            'dob': p.dob,
            'gender': p.gender,
            'address': p.address
        })
    return jsonify({'found': False})

@app.route('/', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated: return redirect(url_for('dashboard'))
    new_user_data = {
        'username': request.args.get('new_user', ''),
        'name': request.args.get('new_name', '')
    }
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form.get('username')).first()
        if user and check_password_hash(user.password, request.form.get('password')):
            if not user.is_verified:
                session['pending_user_id'] = user.id
                flash('Tài khoản chưa xác minh!', 'warning')
                return redirect(url_for('verify_email'))
            remember = True if request.form.get('remember') else False
            auth_token = None
            if remember:
                auth_token = str(uuid.uuid4())
                user.auth_token = auth_token
                db.session.commit()
            else:
                user.auth_token = None
                db.session.commit()

            login_user(user, remember=remember)
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({
                    'success': True,
                    'username': user.username,
                    'name': user.full_name,
                    'token': auth_token 
                })
            return redirect(url_for('dashboard'))
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'success': False, 'message': 'Sai thông tin đăng nhập'})
        flash('Tên đăng nhập hoặc mật khẩu không đúng!', 'error')
    return render_template('login.html', new_user=new_user_data)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated and 'pending_user_id' not in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        otp_code = str(random.randint(100000, 999999))
        username = request.form.get('username')
        d = request.form.get('dob_d')
        m = request.form.get('dob_m')
        y = request.form.get('dob_y')
        is_valid, calc_age, _ = validate_dob(d, m, y)
        if not is_valid:
            flash('Ngày sinh không hợp lệ! Vui lòng kiểm tra lại ngày/tháng/năm.', 'error')
            return redirect(url_for('register'))
        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            if existing_user.is_verified:
                flash('Tên đăng nhập đã tồn tại!', 'error')
                return redirect(url_for('register'))
            else:
                db.session.delete(existing_user)
                db.session.commit()
        email = request.form.get('email')
        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash('Email này đã được sử dụng. Vui lòng dùng email khác!', 'danger')
            return render_template('register.html')
        db.session.commit()
        new_user = User(
            username=username,
            email=request.form.get('email'),
            password=generate_password_hash(request.form.get('password')),
            full_name=request.form.get('full_name'),
            age=calc_age, # [MỚI] Lưu tuổi đã tính toán chính xác
            workplace=request.form.get('workplace'),
            clinic_address=request.form.get('clinic_address'),
            hotline=request.form.get('hotline'),
            is_verified=False, 
            verification_code=otp_code,
            otp_created_at=datetime.now(),
            otp_failed_attempts=0 
        )
        db.session.add(new_user)
        db.session.commit()
        session['pending_user_id'] = new_user.id
        try:
            msg = Message(
                subject="Mã xác minh AI Medical",
                sender=app.config['MAIL_USERNAME'],
                recipients=[new_user.email]
            )
            msg.body = f"Xin chào {new_user.full_name},\n\nMã OTP của bạn là: {otp_code}"
            Thread(target=send_async_email, args=(app, msg)).start()
        except Exception as e:
            print(f"Lỗi gửi mail: {e}")
            # Không chặn user nếu lỗi gửi mail async, chỉ log lỗi
        return redirect(url_for('verify_email'))
    return render_template('register.html')

@app.route('/verify_email', methods=['GET', 'POST'])

def verify_email():
    pending_id = session.get('pending_user_id')
    if not pending_id:
        return redirect(url_for('login'))
    user = User.query.get(pending_id)
    if not user:
        return redirect(url_for('register'))
    if request.method == 'POST':
        if datetime.now() > user.otp_created_at + timedelta(minutes=5):
            db.session.delete(user)
            db.session.commit()
            session.pop('pending_user_id', None)
            flash('Mã OTP đã hết hạn (quá 5 phút). Vui lòng đăng ký lại.', 'error')
            return redirect(url_for('register'))
        otp_input = request.form.get('otp_code')
        if otp_input == user.verification_code:
            user.is_verified = True
            user.verification_code = None
            user.otp_failed_attempts = 0
            db.session.commit()
            session.pop('pending_user_id', None)
            login_user(user)
            flash('Xác minh thành công! Chào mừng bác sĩ.', 'success')
            return redirect(url_for('dashboard'))
        else:
            user.otp_failed_attempts += 1
            db.session.commit()
            remaining_attempts = 5 - user.otp_failed_attempts
            if user.otp_failed_attempts >= 5:
                db.session.delete(user)
                db.session.commit()
                session.pop('pending_user_id', None)
                flash('Bạn đã nhập sai quá 5 lần. Đăng ký đã bị hủy, vui lòng làm lại từ đầu.', 'error')
                return redirect(url_for('register'))
            else:
                flash(f'Mã OTP không đúng! Bạn còn {remaining_attempts} lần thử.', 'error')
            
    return render_template('verify_email.html', email=user.email)

@app.route('/cancel_verification')
def cancel_verification():
    pending_id = session.get('pending_user_id')
    if pending_id:
        user_to_delete = User.query.get(pending_id)
        if user_to_delete and not user_to_delete.is_verified:
            db.session.delete(user_to_delete)
            db.session.commit()
            print(f"--- ĐÃ XÓA USER TẠM: {user_to_delete.username} ---")
    session.pop('pending_user_id', None)
    session.clear()
    logout_user()
    flash('Đã hủy đăng ký cũ. Bạn có thể đăng ký lại ngay.', 'info')
    return redirect(url_for('register'))

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email')
        user = User.query.filter_by(email=email).first()
        if user:
            user_name = user.username
            otp = ''.join(random.choices(string.digits, k=6))
            user.verification_code = otp
            db.session.commit()
            try:
                msg = Message(f'Mã đặt lại mật khẩu cho {user_name}', 
                              sender=app.config['MAIL_USERNAME'], 
                              recipients=[email])
                msg.body = f"Xin chào {user_name},\n\nMã OTP đặt lại mật khẩu của bạn là: {otp}"
                Thread(target=send_async_email, args=(app, msg)).start()
                session['reset_email'] = email
                flash(f'Mã OTP đã được gửi đến {user_name}.', 'success')
                return redirect(url_for('verify_reset_otp'))
            except Exception as e:
                print(e) 
                flash('Lỗi gửi mail.', 'error')
        else:
            flash('Email không tồn tại.', 'error')
    return render_template('forgot_password.html')

@app.route('/verify_reset_otp', methods=['GET', 'POST'])
def verify_reset_otp():
    email = session.get('reset_email')
    if not email: return redirect(url_for('forgot_password'))
    if request.method == 'POST':
        otp = request.form.get('otp_code')
        user = User.query.filter_by(email=email).first()
        if user and user.verification_code == otp:
            session['can_reset_password'] = True
            return redirect(url_for('reset_new_password'))
        flash('Mã sai!', 'error')
    return render_template('verify_reset_otp.html')

@app.route('/reset_new_password', methods=['GET', 'POST'])
def reset_new_password():
    # 1. Kiểm tra quyền truy cập trang này
    if not session.get('can_reset_password') or not session.get('reset_email'):
        return redirect(url_for('login'))

    if request.method == 'POST':
        password = request.form.get('password')
        confirm = request.form.get('confirm_password')

        if password != confirm:
            flash('Mật khẩu không khớp.', 'error')
        else:
            email = session.get('reset_email')
            user = User.query.filter_by(email=email).first()
            
            if user:
                # 2. Cập nhật mật khẩu mới
                user.password = generate_password_hash(password)
                user.verification_code = None
                db.session.commit()

                # 3. Xóa các biến session liên quan đến reset mật khẩu
                session.pop('reset_email', None)
                session.pop('can_reset_password', None)
                # Nếu bạn muốn đăng xuất mọi phiên làm việc cũ thì có thể dùng session.clear()

                flash('Đặt lại mật khẩu thành công. Vui lòng đăng nhập lại.', 'success')
                
                # 4. Quay về trang đăng nhập
                return redirect(url_for('login'))
            else:
                flash('Có lỗi xảy ra, người dùng không tồn tại.', 'error')
                return redirect(url_for('login'))

    return render_template('reset_new_password.html')

@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    user_settings = get_user_settings(current_user)
    total_cases = Patient.query.filter_by(doctor_id=current_user.id).count()
    warning_count = Patient.query.join(Visit).join(DiagnosisResult).filter(
        DiagnosisResult.is_warning == True,
        Patient.doctor_id == current_user.id
    ).distinct().count()
    new_patient = None
    current_results = []

    if 'latest_visit_id' in session:
        visit_id = session.pop('latest_visit_id')
        latest_visit = Visit.query.get(visit_id)
        if latest_visit:
            new_patient = latest_visit.patient
            current_results = latest_visit.results

    if request.method == 'POST':
        files = request.files.getlist('file')
        if files and files[0].filename != '':
            d, m, y = request.form.get('dob_d'), request.form.get('dob_m'), request.form.get('dob_y')
            is_valid, calc_age, dob_str = validate_dob(d, m, y)
            if not is_valid:
                flash('Ngày sinh không hợp lệ!', 'error')
                return redirect(url_for('dashboard'))

            req_id = request.form.get('patient_id', '').strip()
            patient = None
            if req_id:
                patient = Patient.query.filter_by(unique_id=req_id, doctor_id=current_user.id).first()
            
            if not patient:
                if not req_id: req_id = generate_patient_id()
                patient = Patient(unique_id=req_id, doctor_id=current_user.id)
                db.session.add(patient)

            patient.name = request.form.get('name')
            patient.dob = dob_str
            patient.age = calc_age
            patient.gender = request.form.get('gender')
            patient.address = request.form.get('address')
            db.session.commit() 

            # 2. Tạo lượt khám mới
            new_visit = Visit(
                patient_id=patient.id,
                symptoms=request.form.get('symptoms'),
                visit_date=datetime.now()
            )
            db.session.add(new_visit)
            db.session.commit() 

            WARNING_CLASSES = [1, 4, 5, 7]
            # Lấy độ nhạy chung từ Setting
            conf_threshold = user_settings.ai_confidence

            for file in files:
                if file.filename == '': continue
                
                # Lưu ảnh gốc
                safe_name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
                f_path = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
                file.save(f_path)
                
                # Chuẩn bị ảnh cho AI
                ai_input = os.path.join(app.config['RESULT_FOLDER'], "tmp_" + safe_name + ".jpg")
                # Tìm đoạn này trong route dashboard và sửa lại:
                # Sửa dòng kiểm tra đuôi file
                if file.filename.lower().endswith(('.dcm', '.dicom')): 
                    process_dicom_image(f_path, ai_input)
                else: 
                    Image.open(f_path).convert("RGB").resize((1024,1024)).save(ai_input)
                if MODELS:
                    for model_name, m in MODELS.items():
                        res = m.predict(ai_input, conf=conf_threshold)[0]
                        res_filename = f"res_{model_name}_{safe_name}.jpg"
                        res_path = f"results/{res_filename}"
                        full_res_path = os.path.join('static', res_path)
                        
                        # Lưu ảnh đã vẽ bounding box
                        cv2.imwrite(full_res_path, res.plot())

                        label, conf, is_danger = "Normal", 1.0, False
                        if len(res.boxes) > 0:
                            cls_id = int(res.boxes[0].cls[0])
                            label = f"[{model_name}] {res.names[cls_id]}"
                            conf = float(res.boxes[0].conf[0])
                            if cls_id in WARNING_CLASSES: is_danger = True
                        else:
                            label = f"[{model_name}] Normal"

                        # Lưu từng kết quả vào DB
                        res_db = DiagnosisResult(
                            image_name=file.filename, 
                            result_path=res_path, 
                            ai_result=label, 
                            confidence=conf, 
                            is_warning=is_danger, 
                            visit_id=new_visit.id 
                        )
                        db.session.add(res_db)
                else:
                    # Nếu không có model, lưu ảnh tạm làm kết quả
                    res_path = "results/res_" + safe_name + ".jpg"
                    full_res_path = os.path.join('static', res_path)
                    Image.open(ai_input).save(full_res_path)
                    res_db = DiagnosisResult(
                        image_name=file.filename, 
                        result_path=res_path, 
                        ai_result="No Model", 
                        confidence=0, 
                        visit_id=new_visit.id 
                    )
                    db.session.add(res_db)

            db.session.commit()
            session['latest_visit_id'] = new_visit.id
            return redirect(url_for('dashboard'))

    model_status = True if MODELS else False
    today_str = datetime.now().strftime('%d/%m/%Y')
    return render_template('dashboard.html', 
                           settings=user_settings, 
                           name=current_user.full_name, 
                           patient=new_patient, 
                           results=current_results, 
                           total_cases=total_cases, 
                           warning_count=warning_count,
                           model_status = True if MODELS else False,
                           today_date=today_str)

@app.route('/patients_list')
@login_required
def patients_list():
    filter_type = request.args.get('filter')
    # Khởi tạo query cơ bản
    query = Patient.query.filter_by(doctor_id=current_user.id)
    
    # Nếu filter là 'warning', thực hiện join để lọc các ca nguy hiểm
    if filter_type == 'warning':
        query = query.join(Visit).join(DiagnosisResult).filter(
            DiagnosisResult.is_warning == True
        ).distinct()
    
    patients = query.all()
    
    # Sắp xếp bệnh nhân theo ngày khám mới nhất
    patients.sort(
        key=lambda p: max([v.visit_date for v in p.visits]) if p.visits else p.created_at, 
        reverse=True
    )
    
    return render_template('patients_list.html', 
                           patients=patients, 
                           name=current_user.full_name, 
                           filter_type=filter_type)

@app.route('/patient/<int:patient_id>')
@login_required
def patient_detail(patient_id):
    patient = Patient.query.filter_by(id=patient_id, doctor_id=current_user.id).first()
    if not patient: return redirect(url_for('patients_list'))
    return render_template('patient_detail.html', patient=patient, name=current_user.full_name)

@app.route('/settings', methods=['GET', 'POST'])
@login_required
def settings():
    user_settings = get_user_settings(current_user)
    active_tab = request.args.get('active_tab', 'profile')
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'update_profile':
            current_user.full_name = request.form.get('full_name')
            current_user.workplace = request.form.get('workplace')
            current_user.clinic_address = request.form.get('clinic_address')
            current_user.hotline = request.form.get('hotline')
            user_settings.specialty = request.form.get('specialty')
            logo_file = request.files.get('clinic_logo')
            if logo_file and logo_file.filename != '':
                if current_user.clinic_logo:
                    try:
                        old_filename = os.path.basename(current_user.clinic_logo)
                        old_file_path = os.path.join(app.config['LOGO_FOLDER'], old_filename)
                        if os.path.exists(old_file_path):
                            os.remove(old_file_path)
                            print(f"--- Đã xóa logo cũ: {old_file_path} ---")
                    except Exception as e:
                        print(f"--- Lỗi khi xóa logo cũ: {e} ---")
                timestamp = int(datetime.now().timestamp())
                filename = f"logo_user_{current_user.id}_{timestamp}.png"
                save_path = os.path.join(app.config['LOGO_FOLDER'], filename)
                logo_file.save(save_path)
                current_user.clinic_logo = f"logos/{filename}"
            try: 
                db.session.commit()
                flash('Cập nhật thành công!', 'success')
            except Exception as e: 
                db.session.rollback()
                print(f"❌ LỖI DATABASE: {e}") 
                flash(f'Lỗi chi tiết: {str(e)}', 'error')
            return redirect(url_for('settings', active_tab='profile'))
        elif action == 'update_ai':
            user_settings.ai_confidence = int(request.form.get('ai_confidence'))/100.0
            user_settings.auto_analysis = True if request.form.get('auto_analysis') else False
            user_settings.ai_deep_analysis = True if request.form.get('ai_deep_analysis') else False
            db.session.commit()
            return redirect(url_for('settings', active_tab='ai'))
        elif action == 'change_password':
            curr, new = request.form.get('current_password'), request.form.get('new_password')
            if not curr or not new: flash('Thiếu thông tin!', 'warning')
            elif check_password_hash(current_user.password, curr):
                current_user.password = generate_password_hash(new)
                db.session.commit()
                flash('Đổi mật khẩu thành công!', 'success')
            else: flash('Mật khẩu cũ sai!', 'error')
            return redirect(url_for('settings', active_tab='security'))
    return render_template('settings.html', settings=user_settings, user=current_user, name=current_user.full_name, active_tab=active_tab)

@app.route('/print_visit/<int:visit_id>')
@login_required
def print_visit(visit_id):
    visit = Visit.query.get(visit_id)
    if not visit or visit.patient.doctor_id != current_user.id:
        flash("Không tìm thấy dữ liệu khám!", "error")
        return redirect(url_for('patients_list'))
    return render_template('print_record.html', 
                           patient=visit.patient, 
                           visit=visit,          
                           results=visit.results, 
                           doctor=current_user,
                           now=datetime.now())

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(host='0.0.0.0', port=5001, debug=True)
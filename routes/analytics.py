import io
import json
import os
import zipfile
from flask import jsonify, render_template, send_file
from flask_login import current_user, login_required
from PIL import Image

from core.config_loader import BASE_DIR, get_all_classes, load_registry
from core.inference import ENGINE
from core.pipeline import _resolve_storage_file
from models import DiagnosisResult, DoctorFeedback, Patient, Visit, db

EVAL_DIR = os.path.join(BASE_DIR, "data", "evaluation")


def _load_json_safe(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _clamp_yolo_box(x1: float, y1: float, x2: float, y2: float, w: float, h: float):
    """Chuẩn hóa & kẹp tuyệt đối tọa độ hộp về [0.0, 1.0] theo chuẩn YOLO."""
    w_f = max(1.0, float(w))
    h_f = max(1.0, float(h))
    cx1 = max(0.0, min(w_f, float(min(x1, x2))))
    cx2 = max(0.0, min(w_f, float(max(x1, x2))))
    cy1 = max(0.0, min(h_f, float(min(y1, y2))))
    cy2 = max(0.0, min(h_f, float(max(y1, y2))))
    bw = (cx2 - cx1) / w_f
    bh = (cy2 - cy1) / h_f
    if bw <= 1e-6 or bh <= 1e-6:
        return None
    xc = max(0.0, min(1.0, ((cx1 + cx2) / 2.0) / w_f))
    yc = max(0.0, min(1.0, ((cy1 + cy2) / 2.0) / h_f))
    bw = max(0.0, min(1.0, bw))
    bh = max(0.0, min(1.0, bh))
    return xc, yc, bw, bh


def register_analytics_routes(app):
    @app.route("/analytics")
    @login_required
    def analytics():
        eval_report = _load_json_safe(os.path.join(EVAL_DIR, "evaluation_report.json"))
        xai_report = _load_json_safe(os.path.join(EVAL_DIR, "xai_report.json"))
        hw_bench = _load_json_safe(os.path.join(EVAL_DIR, "hardware_benchmark.json"))
        ext_report = _load_json_safe(os.path.join(EVAL_DIR, "external_validation_report.json"))
        anatomy_report = _load_json_safe(os.path.join(EVAL_DIR, "anatomy_report.json"))
        registry = load_registry()
        hw_live = ENGINE.get_hardware_status()
        classes_meta = get_all_classes()

        # Thống kê Human-in-the-Loop (Phản hồi thực tế từ bác sĩ)
        my_feedbacks = (
            DoctorFeedback.query.filter_by(doctor_id=current_user.id)
            .order_by(DoctorFeedback.created_at.desc())
            .all()
        )
        fb_counts = {
            "total": len(my_feedbacks),
            "correct": sum(1 for f in my_feedbacks if f.verdict == "correct"),
            "false_positive": sum(1 for f in my_feedbacks if f.verdict == "false_positive"),
            "missed_lesion": sum(1 for f in my_feedbacks if f.verdict == "missed_lesion"),
            "wrong_class": sum(1 for f in my_feedbacks if f.verdict == "wrong_class"),
        }
        verified_denom = fb_counts["correct"] + fb_counts["false_positive"] + fb_counts["wrong_class"]
        fb_counts["real_world_precision"] = (
            round((fb_counts["correct"] / float(verified_denom)) * 100.0, 1) if verified_denom > 0 else None
        )

        # Hàng đợi Active Learning: ưu tiên các ca có độ bất định cao hoặc có phản hồi sửa đổi
        my_results = (
            DiagnosisResult.query.join(Visit)
            .join(Patient)
            .filter(Patient.doctor_id == current_user.id)
            .order_by(DiagnosisResult.uncertainty_score.desc(), DiagnosisResult.id.desc())
            .limit(25)
            .all()
        )
        active_queue = []
        for r in my_results:
            fb_n = len(r.feedbacks)
            if r.uncertainty_level in ("High", "Medium") or fb_n > 0:
                active_queue.append({
                    "result": r,
                    "patient": r.visit.patient,
                    "feedback_count": fb_n,
                })

        plot_dir = os.path.join(BASE_DIR, "static", "eval_plots")
        plots_available = {
            "ablation": os.path.exists(os.path.join(plot_dir, "ablation_chart.png")),
            "per_class": os.path.exists(os.path.join(plot_dir, "per_class_ap.png")),
            "confusion": os.path.exists(os.path.join(plot_dir, "confusion_matrix.png")),
        }

        return render_template(
            "analytics.html",
            name=current_user.full_name,
            eval_report=eval_report,
            xai_report=xai_report,
            hw_bench=hw_bench,
            ext_report=ext_report,
            anatomy_report=anatomy_report,
            hw_live=hw_live,
            registry=registry,
            classes_meta=classes_meta,
            fb_counts=fb_counts,
            active_queue=active_queue[:12],
            plots_available=plots_available,
        )

    @app.route("/api/analytics/export_active_learning")
    @login_required
    def export_active_learning():
        """
        Xuất gói dữ liệu Active Learning định dạng chuẩn YOLO (.zip) từ phản hồi bác sĩ:
        - Kiểm tra quyền sở hữu `res.visit.patient.doctor_id == current_user.id`
        - Xuất ảnh gốc `original_path` (KHÔNG CLAHE) để tránh double-CLAHE khi huấn luyện lại
        - Đọc kích thước ảnh thực từ đĩa nếu `dicom_meta` thiếu (không fallback cứng 1024)
        - CHỈ xuất các tổn thương đã được bác sĩ rà soát tường minh (`correct` / `wrong_class` / `missed_lesion`),
          loại trừ `false_positive` và các nhãn AI chưa được bác sĩ rà soát
        - Kẹp tọa độ YOLO chuẩn về [0, 1]
        """
        my_feedbacks = DoctorFeedback.query.filter_by(doctor_id=current_user.id).all()
        if not my_feedbacks:
            return jsonify({
                "success": False,
                "message": "Chưa có phản hồi bác sĩ nào để xuất gói dữ liệu Active Learning.",
            }), 400

        result_ids = sorted({fb.result_id for fb in my_feedbacks})
        storage_dir = app.config.get("STORAGE_FOLDER")

        mem = io.BytesIO()
        classes_meta = get_all_classes()
        summary = []

        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
            cls_lines = [f"{cid}: {classes_meta[cid]['name']}" for cid in sorted(classes_meta.keys())]
            zf.writestr("classes.txt", "\n".join(cls_lines))

            for rid in result_ids:
                res = db.session.get(DiagnosisResult, rid)
                if not res or not res.visit or not res.visit.patient:
                    continue
                # Kiểm tra quyền sở hữu theo bác sĩ hiện tại
                if res.visit.patient.doctor_id != current_user.id:
                    continue

                # Ưu tiên ảnh gốc (non-CLAHE) để tránh double-CLAHE khi tái huấn luyện Active Learning
                img_rel = res.original_path or res.result_path
                img_abs = _resolve_storage_file(img_rel, storage_dir=storage_dir) if img_rel else None
                if not img_abs or not os.path.isfile(img_abs):
                    continue

                # Đọc kích thước ảnh thực (không fallback cứng 1024)
                meta = res.dicom_meta or {}
                w = float(meta.get("orig_w") or 0.0)
                h = float(meta.get("orig_h") or 0.0)
                if w <= 0.0 or h <= 0.0:
                    try:
                        with Image.open(img_abs) as im:
                            iw, ih = im.size
                            w, h = float(iw), float(ih)
                    except Exception:
                        continue
                if w <= 0.0 or h <= 0.0:
                    continue

                stem = f"al_result_{res.id}"
                zf.write(img_abs, f"images/{stem}.png")

                # Tổng hợp nhãn CHỈ từ các tổn thương đã được bác sĩ rà soát tường minh
                fbs = [fb for fb in my_feedbacks if fb.result_id == rid]
                # Áp dụng phản hồi mới nhất cho mỗi finding_id
                fbs_sorted = sorted(fbs, key=lambda x: (x.created_at or 0, x.id))
                latest_by_finding = {}
                for fb in fbs_sorted:
                    if fb.finding_id:
                        latest_by_finding[fb.finding_id] = fb

                yolo_lines = []
                for f in res.findings:
                    fb = latest_by_finding.get(f.id)
                    if fb is None:
                        continue  # Bỏ qua nhãn AI chưa được bác sĩ xác nhận/rà soát
                    if fb.verdict == "false_positive":
                        continue
                    if fb.verdict == "correct":
                        cid = f.class_id
                    elif fb.verdict == "wrong_class" and fb.corrected_class_id is not None:
                        cid = int(fb.corrected_class_id)
                    else:
                        continue

                    clamped = _clamp_yolo_box(f.x1, f.y1, f.x2, f.y2, w, h)
                    if clamped is not None:
                        xc, yc, bw, bh = clamped
                        yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                # Bổ sung tổn thương bị bỏ sót do bác sĩ tự khoanh
                for fb in fbs:
                    if (
                        fb.verdict == "missed_lesion"
                        and fb.corrected_class_id is not None
                        and fb.box_x1 is not None
                        and fb.box_y1 is not None
                        and fb.box_x2 is not None
                        and fb.box_y2 is not None
                    ):
                        clamped = _clamp_yolo_box(fb.box_x1, fb.box_y1, fb.box_x2, fb.box_y2, w, h)
                        if clamped is not None:
                            xc, yc, bw, bh = clamped
                            yolo_lines.append(f"{int(fb.corrected_class_id)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                zf.writestr(f"labels/{stem}.txt", "\n".join(yolo_lines))
                summary.append({
                    "result_id": res.id,
                    "image_name": res.image_name,
                    "image_size": [int(w), int(h)],
                    "source_type": "original_non_clahe",
                    "uncertainty": res.uncertainty_level,
                    "num_boxes_exported": len(yolo_lines),
                    "feedbacks": [fb.verdict for fb in fbs],
                })

            zf.writestr("active_learning_manifest.json", json.dumps(summary, ensure_ascii=False, indent=2))

        if not summary:
            return jsonify({
                "success": False,
                "message": "Không có ảnh hợp lệ nào thuộc quyền sở hữu của bác sĩ để xuất Active Learning.",
            }), 400

        mem.seek(0)
        return send_file(
            mem,
            mimetype="application/zip",
            as_attachment=True,
            download_name="ai_medical_active_learning_yolo.zip",
        )


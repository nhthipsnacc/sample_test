from datetime import datetime
from flask import flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from core.clinical import TRIAGE_LABELS, compare_visits_longitudinal
from core.config_loader import get_all_classes
from models import Patient, Visit, db


def register_patient_routes(app):
    @app.route("/api/search_patients")
    @login_required
    def search_patients():
        query = request.args.get("q", "").strip()
        if not query:
            return jsonify([])
        patients = (
            Patient.query.filter(
                Patient.doctor_id == current_user.id,
                (Patient.name.ilike(f"%{query}%")) | (Patient.unique_id.ilike(f"%{query}%")),
            )
            .limit(20)
            .all()
        )
        return jsonify([
            {
                "id": p.unique_id,
                "name": p.name,
                "dob": p.dob or "??/??/????",
                "address": p.address,
                "gender": p.gender,
            }
            for p in patients
        ])

    @app.route("/api/get_patient_by_id/<patient_id>")
    @login_required
    def get_patient_by_id(patient_id):
        p = Patient.query.filter_by(unique_id=patient_id, doctor_id=current_user.id).first()
        if p:
            return jsonify({
                "found": True,
                "name": p.name,
                "dob": p.dob,
                "gender": p.gender,
                "address": p.address,
            })
        return jsonify({"found": False})

    @app.route("/patients_list")
    @login_required
    def patients_list():
        filter_type = request.args.get("filter")
        sort_by = request.args.get("sort", "triage")  # Mặc định ưu tiên theo Triage lâm sàng

        patients = Patient.query.filter_by(doctor_id=current_user.id).all()

        if filter_type == "urgent":
            patients = [p for p in patients if p.latest_triage_level >= 3]
        elif filter_type == "warning":
            patients = [p for p in patients if p.has_latest_warning]
        elif filter_type == "high_uncertainty":
            patients = [
                p for p in patients
                if p.latest_visit and any(r.uncertainty_level == "High" for r in p.latest_visit.results)
            ]

        if sort_by == "recent":
            patients.sort(
                key=lambda p: (p.latest_visit.visit_date if p.latest_visit else p.created_at) or datetime.min,
                reverse=True,
            )
        else:
            # Sắp xếp ưu tiên Triage: mức khẩn cấp -> điểm Triage -> ngày khám mới nhất
            patients.sort(
                key=lambda p: (
                    p.latest_triage_level,
                    p.latest_triage_score,
                    (p.latest_visit.visit_date if p.latest_visit else p.created_at) or datetime.min,
                ),
                reverse=True,
            )

        return render_template(
            "patients_list.html",
            patients=patients,
            name=current_user.full_name,
            filter_type=filter_type,
            sort_by=sort_by,
            triage_labels=TRIAGE_LABELS,
        )

    @app.route("/patient/<int:patient_id>")
    @login_required
    def patient_detail(patient_id):
        patient = Patient.query.filter_by(id=patient_id, doctor_id=current_user.id).first()
        if not patient:
            return redirect(url_for("patients_list"))

        sorted_visits = sorted(patient.visits, key=lambda v: v.visit_date or datetime.min, reverse=True)

        # So sánh diễn tiến theo thời gian (Longitudinal) giữa 2 lượt khám
        longitudinal = None
        if len(sorted_visits) >= 2:
            v_curr_id = request.args.get("v_curr", type=int)
            v_prev_id = request.args.get("v_prev", type=int)
            v_curr = next((v for v in sorted_visits if v.id == v_curr_id), sorted_visits[0])
            v_prev = next((v for v in sorted_visits if v.id == v_prev_id and v.id != v_curr.id), sorted_visits[1])
            longitudinal = compare_visits_longitudinal(v_prev, v_curr)

        return render_template(
            "patient_detail.html",
            patient=patient,
            visits=sorted_visits,
            longitudinal=longitudinal,
            name=current_user.full_name,
            triage_labels=TRIAGE_LABELS,
            classes_meta=get_all_classes(),
        )

    @app.route("/print_visit/<int:visit_id>")
    @login_required
    def print_visit(visit_id):
        visit = db.session.get(Visit, visit_id)
        if not visit or visit.patient.doctor_id != current_user.id:
            flash("Không tìm thấy dữ liệu khám!", "error")
            return redirect(url_for("patients_list"))
        triage_meta = TRIAGE_LABELS.get(visit.triage_level or 0, TRIAGE_LABELS[0])
        return render_template(
            "print_record.html",
            patient=visit.patient,
            visit=visit,
            results=visit.results,
            doctor=current_user,
            triage_meta=triage_meta,
            now=datetime.now(),
        )


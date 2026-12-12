from datetime import datetime
from types import SimpleNamespace

from core.anatomy import localize_anatomical_region
from core.clinical import (
    build_clinical_narrative,
    compare_visits_longitudinal,
    compute_multimodal_triage,
    evaluate_ctr_status,
)


def test_radiological_left_right_convention():
    # Quy ước X-quang: Nửa TRÁI màn hình (x nhỏ) = Phổi PHẢI bệnh nhân; Nửa PHẢI màn hình (x lớn) = Phổi TRÁI bệnh nhân
    region_left_screen = localize_anatomical_region([120, 120, 260, 260], orig_w=1000, orig_h=1000, class_name="Nodule/Mass")
    region_right_screen = localize_anatomical_region([720, 720, 880, 880], orig_w=1000, orig_h=1000, class_name="Pleural effusion")

    assert "Phổi Phải" in region_left_screen
    assert "1/3 trên" in region_left_screen
    assert "Phổi Trái" in region_right_screen
    assert "1/3 dưới" in region_right_screen


def test_multimodal_triage_escalates_urgent_symptoms():
    findings = [
        {
            "class_id": 7,
            "class_name": "Pneumothorax",
            "class_name_vi": "Tràn khí màng phổi",
            "confidence": 0.78,
            "consensus_count": 3,
            "total_models": 3,
            "severity": 3,
            "anatomical_region": "1/3 trên — Phổi Phải",
        }
    ]
    t_no_sym = compute_multimodal_triage(findings, patient_age=35, symptom_chips=[])
    t_with_sym = compute_multimodal_triage(
        findings,
        patient_age=70,
        symptom_chips=["sudden_chest_pain", "dyspnea"],
        symptoms_text="Đau nhói ngực phải đột ngột, khó thở dữ dội",
    )
    assert t_with_sym["triage_level"] == 3
    assert t_with_sym["triage_score"] > t_no_sym["triage_score"]


def test_clinical_narrative_contains_disclaimer_and_ctr():
    text = build_clinical_narrative(
        findings=[
            {
                "class_id": 1,
                "class_name": "Cardiomegaly",
                "class_name_vi": "Bóng tim to",
                "confidence": 0.81,
                "consensus_count": 3,
                "total_models": 3,
                "contributing_models": "RT-DETR-L, YOLOv8m, YOLO11m",
                "anatomical_region": "Vùng bóng tim / Trung thất dưới",
                "size_mm": 165.0,
            }
        ],
        ctr_meta={"interpretation": "CTR = 0.56 (> 0.50): Gợi ý bóng tim to"},
        uncertainty_level="Low",
    )
    assert "CTR = 0.56" in text
    assert "không thay thế chẩn đoán" in text


def test_unified_ctr_thresholds_pa_vs_ap_consistency():
    # Trong dải (0.50, 0.55]: phim PA là bất thường (ctr > 0.50), phim AP là bình thường (ctr <= 0.55)
    pa_enlarged, pa_thr, _ = evaluate_ctr_status(ctr_ratio=0.53, view_position="PA")
    ap_enlarged, ap_thr, _ = evaluate_ctr_status(ctr_ratio=0.53, view_position="AP")
    assert pa_thr == 0.50
    assert ap_thr == 0.55
    assert pa_enlarged is True
    assert ap_enlarged is False

    # Triage phải đồng nhất với evaluate_ctr_status (không còn ngưỡng 0.52 hay 0.55 cứng)
    t_pa = compute_multimodal_triage([], ctr_ratio=0.53, view_position="PA")
    t_ap = compute_multimodal_triage([], ctr_ratio=0.53, view_position="AP")
    assert t_pa["triage_level"] >= 2
    assert t_ap["triage_level"] == 0


def test_longitudinal_normalized_iou_and_min_match_score():
    # Phim 1: 1000x1000, tổn thương [100, 100, 300, 300] (ratio 0.04)
    # Phim 2: 2000x2000 (gấp đôi độ phân giải), cùng vị trí tương đối [200, 200, 600, 600] (ratio 0.04)
    # + thêm 1 tổn thương khác lớp 4 không chồng lấn ở hai phim khác hẳn vùng -> KHÔNG được ghép nhầm!
    f_prev_1 = SimpleNamespace(
        class_id=3, class_name="Lung Opacity", class_name_vi="Mờ phổi",
        confidence=0.75, x1=100, y1=100, x2=300, y2=300,
        box_area_ratio=0.04, anatomical_region="1/3 trên — Phổi Phải", size_mm=40.0,
    )
    f_prev_2 = SimpleNamespace(
        class_id=4, class_name="Nodule/Mass", class_name_vi="Nốt/Khối phổi",
        confidence=0.70, x1=50, y1=50, x2=100, y2=100,
        box_area_ratio=0.0025, anatomical_region="1/3 trên — Phổi Phải", size_mm=10.0,
    )
    f_curr_1 = SimpleNamespace(
        class_id=3, class_name="Lung Opacity", class_name_vi="Mờ phổi",
        confidence=0.80, x1=200, y1=200, x2=600, y2=600,
        box_area_ratio=0.04, anatomical_region="1/3 trên — Phổi Phải", size_mm=40.0,
    )
    f_curr_2 = SimpleNamespace(
        class_id=4, class_name="Nodule/Mass", class_name_vi="Nốt/Khối phổi",
        confidence=0.72, x1=1600, y1=1600, x2=1700, y2=1700,
        box_area_ratio=0.0025, anatomical_region="1/3 dưới — Phổi Trái", size_mm=10.0,
    )

    prev_visit = SimpleNamespace(
        id=1, visit_date=datetime(2026, 1, 1),
        results=[SimpleNamespace(dicom_meta={"orig_w": 1000, "orig_h": 1000}, findings=[f_prev_1, f_prev_2], ctr_ratio=0.46)],
    )
    curr_visit = SimpleNamespace(
        id=2, visit_date=datetime(2026, 2, 1),
        results=[SimpleNamespace(dicom_meta={"orig_w": 2000, "orig_h": 2000}, findings=[f_curr_1, f_curr_2], ctr_ratio=0.49)],
    )

    diff = compare_visits_longitudinal(prev_visit, curr_visit)
    statuses = {(c["class_name"], c["status"]) for c in diff["changes"]}
    assert ("Lung Opacity", "Ổn định") in statuses
    # Tổn thương Nodule/Mass ở 2 vùng khác nhau với IoU=0 phải tách thành Mới xuất hiện & Không còn ghi nhận
    assert ("Nodule/Mass", "Mới xuất hiện") in statuses
    assert ("Nodule/Mass", "Không còn ghi nhận") in statuses
    assert diff["ctr_delta"]["diff"] == 0.03

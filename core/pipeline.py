import json
import os
import uuid
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from core.anatomy import ANATOMY_ANALYZER, localize_anatomical_region
from core.clinical import build_clinical_narrative, compute_multimodal_triage
from core.config_loader import BASE_DIR, load_registry
from core.ensemble import FusedFinding, fuse_detections
from core.inference import ENGINE
from core.preprocess import estimate_box_size_mm, preprocess_medical_image
from core.xai import (
    generate_detection_gradcam,
    generate_dual_architecture_xai,
    overlay_heatmap_on_rgb,
    render_consensus_map,
    render_ensemble_image,
)

STATIC_DIR = os.path.join(BASE_DIR, "static")
STORAGE_DIR = os.path.join(BASE_DIR, "storage")
RESULTS_DIR = os.path.join(STORAGE_DIR, "results")
XAI_DIR = os.path.join(STORAGE_DIR, "xai")


def _resolve_storage_file(rel_path: str, storage_dir: Optional[str] = None) -> str:
    """Tìm tệp tương đối ưu tiên trong storage/, fallback sang static/ nếu là dữ liệu chưa di dời."""
    clean = str(rel_path or "").replace("\\", "/").lstrip("/")
    if clean.startswith("static/"):
        clean = clean[len("static/"):]
    root = storage_dir or STORAGE_DIR
    cand = os.path.join(root, clean)
    if os.path.exists(cand):
        return cand
    legacy = os.path.join(STATIC_DIR, clean)
    if os.path.exists(legacy):
        return legacy
    return cand


def _save_rgb_png(rgb_arr: np.ndarray, abs_path: str) -> None:
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    # Dùng imencode để hỗ trợ tốt đường dẫn tiếng Việt/Unicode trên Windows
    ok, buf = cv2.imencode(".png", bgr)
    if ok:
        buf.tofile(abs_path)


def analyze_single_image(
    file_path: str,
    image_display_name: str,
    deep_mode: bool = True,
    auto_anatomy: bool = True,
    use_tta: bool = False,
    user_conf_override: Optional[float] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    storage_dir: Optional[str] = None,
    source_dicom_path: Optional[str] = None,
) -> Dict:
    """
    Chạy trọn bộ pipeline cho 1 ảnh y khoa:
    1. Tiền xử lý thống nhất + Input QC (Phase 1)
    2. Suy luận an toàn 4GB VRAM FP16 (Phase 2 — khóa cứng tta_hflip=False)
    3. Calibrated Per-Class WBF + Uncertainty (Phase 2)
    4. Phân vùng giải phẫu PSPNet + Đo CTR + Định vị Trái/Phải chuẩn X-quang (Phase 3)
    5. Render ảnh gốc PNG, CLAHE PNG, ảnh Ensemble sắc nét & Bản đồ đồng thuận vào storage/ bảo vệ
    """
    out_root = storage_dir or STORAGE_DIR
    os.makedirs(os.path.join(out_root, "results"), exist_ok=True)
    uid = uuid.uuid4().hex[:10]

    if progress_cb:
        progress_cb(10, f"Đang tiền xử lý & kiểm tra QC ảnh {image_display_name}...")
    prep = preprocess_medical_image(file_path)
    orig_h, orig_w = prep.original_rgb.shape[:2]

    orig_rel = f"results/orig_{uid}.png"
    clahe_rel = f"results/clahe_{uid}.png"
    _save_rgb_png(prep.original_rgb, os.path.join(out_root, orig_rel))
    _save_rgb_png(prep.clahe_rgb, os.path.join(out_root, clahe_rel))

    # Nếu ảnh bị QC loại bỏ (trống hoàn toàn)
    if prep.qc_status == "rejected":
        return {
            "image_name": image_display_name,
            "original_path": orig_rel,
            "clahe_path": clahe_rel,
            "result_path": orig_rel,
            "consensus_map_path": None,
            "xai_heatmap_path": None,
            "source_dicom_path": source_dicom_path,
            "ai_result": "Ảnh không đạt chất lượng đầu vào (QC Rejected)",
            "confidence": 0.0,
            "is_warning": False,
            "max_severity": 0,
            "mode_used": "deep_ensemble" if deep_mode else "fast",
            "model_version": load_registry().get("active_version", "v2.0-hybrid-ensemble"),
            "uncertainty_level": "High",
            "uncertainty_score": 1.0,
            "qc_status": prep.qc_status,
            "qc_messages": prep.qc_messages,
            "dicom_meta": prep.dicom_meta,
            "ctr_ratio": None,
            "ctr_meta": {},
            "raw_model_outputs": {},
            "findings": [],
            "clinical_narrative": "Ảnh bị từ chối bởi cổng kiểm tra chất lượng (Input QC): " + " ".join(prep.qc_messages),
            "latency_ms": 0.0,
            "vram_peak_mb": 0.0,
        }

    # 2. Chạy suy luận trên RTX A1000 4GB (hoặc CPU fallback) — khóa cứng tta_hflip=False để bảo toàn giải phẫu
    def _eng_cb(step, total, msg):
        if progress_cb:
            pct = 15 + int(55 * (step / float(max(1, total))))
            progress_cb(pct, msg)

    raw_by_model, perf = ENGINE.run_inference(
        preprocessed=prep,
        deep_mode=deep_mode,
        tta_hflip=False,
        raw_conf_thr=0.10,
        progress_cb=_eng_cb,
    )

    # 3. Hợp nhất Calibrated Per-Class WBF
    if progress_cb:
        progress_cb(75, "Đang hợp nhất đa mô hình (Calibrated Per-Class WBF)...")
    ens = fuse_detections(
        detections_by_model=raw_by_model,
        orig_w=orig_w,
        orig_h=orig_h,
        mode="per_class_wbf",
        user_conf_override=user_conf_override,
        use_calibration=True,
        apply_consensus_filter=deep_mode,
    )

    # 4. Phân vùng giải phẫu Lung/Heart (PSPNet) + Đo CTR tự động
    anatomy_masks = {}
    ctr_ratio = None
    ctr_meta = {}
    if auto_anatomy and ANATOMY_ANALYZER.is_available():
        if progress_cb:
            progress_cb(85, "Đang phân vùng phổi/tim & đo chỉ số CTR...")
        anat = ANATOMY_ANALYZER.segment_and_measure(
            prep.original_rgb,
            view_position=prep.dicom_meta.get("view_position"),
            use_cuda=ENGINE.use_cuda,
        )
        anatomy_masks = anat.get("masks", {})
        ctr_ratio = anat.get("ctr_ratio")
        ctr_meta = anat.get("ctr_meta", {})

    # 5. Làm giàu từng tổn thương với vị trí giải phẫu & kích thước mm
    img_area = float(max(1, orig_w * orig_h))
    pixel_spacing = prep.dicom_meta.get("pixel_spacing")
    findings_dicts: List[Dict] = []

    for f in ens.findings:
        region = localize_anatomical_region(
            f.box, orig_w, orig_h, class_name=f.class_name, anatomy_masks=anatomy_masks
        )
        size_mm = estimate_box_size_mm(f.box, pixel_spacing)
        area_ratio = ((f.box[2] - f.box[0]) * (f.box[3] - f.box[1])) / img_area
        findings_dicts.append({
            "class_id": f.class_id,
            "class_name": f.class_name,
            "class_name_vi": f.class_name_vi,
            "confidence": round(float(f.confidence), 4),
            "x1": round(float(f.box[0]), 1),
            "y1": round(float(f.box[1]), 1),
            "x2": round(float(f.box[2]), 1),
            "y2": round(float(f.box[3]), 1),
            "consensus_count": f.consensus_count,
            "total_models": f.total_models,
            "contributing_models": ", ".join(f.contributing_models),
            "severity": f.severity,
            "anatomical_region": region,
            "size_mm": size_mm,
            "box_area_ratio": round(float(area_ratio), 4),
        })

    # Lưu các box thô của từng model để Medical Viewer cho phép bật/tắt layer RT-DETR / YOLOv8 / YOLO11
    raw_serializable = {}
    for m_key, dets in raw_by_model.items():
        raw_serializable[m_key] = [
            {
                "class_id": d.class_id,
                "model_name": d.model_name,
                "family": d.family,
                "confidence": round(float(d.confidence), 4),
                "bbox": [round(float(v), 1) for v in d.box],
            }
            for d in dets
            if d.confidence >= 0.15
        ]

    # 6. Render ảnh kết quả sắc nét trên ảnh gốc & Bản đồ đồng thuận vào storage/
    if progress_cb:
        progress_cb(93, "Đang xuất ảnh chẩn đoán & báo cáo giải thích...")
    ens_img = render_ensemble_image(prep.original_rgb, ens.findings, ctr_meta=ctr_meta if ctr_meta else None)
    ens_rel = f"results/ens_{uid}.png"
    _save_rgb_png(ens_img, os.path.join(out_root, ens_rel))

    cons_img = render_consensus_map(prep.original_rgb, raw_by_model, ens.findings)
    cons_rel = f"results/cons_{uid}.png"
    _save_rgb_png(cons_img, os.path.join(out_root, cons_rel))

    mode_str = "deep_ensemble" if deep_mode else "fast"
    narrative = build_clinical_narrative(
        findings=findings_dicts,
        ctr_meta=ctr_meta,
        uncertainty_level=ens.uncertainty_level,
        transformer_cnn_disagree=ens.transformer_cnn_disagree,
        qc_messages=prep.qc_messages,
        mode_used=mode_str,
    )

    is_ctr_enlarged = bool(ctr_meta.get("is_cardiomegaly"))
    ai_result_summary = ens.summary_label
    if not ens.findings and is_ctr_enlarged:
        ctr_thr = ctr_meta.get("threshold", 0.50)
        if ctr_ratio is not None:
            ai_result_summary = f"Gợi ý bóng tim to (CTR = {ctr_ratio:.2f} > {float(ctr_thr):.2f})"
        else:
            ai_result_summary = "Gợi ý bóng tim to (CTR > ngưỡng)"

    return {
        "image_name": image_display_name,
        "original_path": orig_rel,
        "clahe_path": clahe_rel,
        "result_path": ens_rel,
        "consensus_map_path": cons_rel,
        "xai_heatmap_path": None,  # Sinh on-demand để tiết kiệm VRAM 4GB và tăng tốc phân tích
        "source_dicom_path": source_dicom_path,
        "ai_result": ai_result_summary,
        "confidence": ens.top_confidence,
        "is_warning": ens.is_warning or is_ctr_enlarged,
        "max_severity": max(ens.max_severity, 2 if is_ctr_enlarged else 0),
        "mode_used": mode_str,
        "model_version": load_registry().get("active_version", "v2.0-hybrid-ensemble"),
        "uncertainty_level": ens.uncertainty_level,
        "uncertainty_score": ens.uncertainty_score,
        "qc_status": prep.qc_status,
        "qc_messages": prep.qc_messages,
        "dicom_meta": prep.dicom_meta,
        "ctr_ratio": ctr_ratio,
        "ctr_meta": ctr_meta,
        "raw_model_outputs": raw_serializable,
        "findings": findings_dicts,
        "clinical_narrative": narrative,
        "latency_ms": perf.get("latency_ms", 0.0),
        "vram_peak_mb": perf.get("vram_peak_mb", 0.0),
    }


def generate_on_demand_xai(
    result_obj,
    db_session,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    storage_dir: Optional[str] = None,
) -> Dict:
    """
    Sinh XAI đa tầng (Dual-Architecture Heatmap + Detection Grad-CAM/HiResCAM cho cả RT-DETR-L, YOLOv8m, YOLO11m)
    theo yêu cầu khi bác sĩ bấm bật XAI trên Medical Viewer -> bảo vệ 4GB VRAM!
    """
    out_root = storage_dir or STORAGE_DIR
    os.makedirs(os.path.join(out_root, "xai"), exist_ok=True)
    orig_rel = result_obj.original_path or result_obj.result_path
    orig_abs = _resolve_storage_file(orig_rel, storage_dir=out_root)
    if not os.path.exists(orig_abs):
        raise FileNotFoundError(f"Không tìm thấy ảnh gốc: {orig_abs}")

    if progress_cb:
        progress_cb(15, "Đang nạp ảnh gốc để sinh XAI đa kiến trúc...")

    prep = preprocess_medical_image(orig_abs)
    fused_list = [
        FusedFinding(
            class_id=f.class_id,
            class_name=f.class_name,
            class_name_vi=f.class_name_vi or f.class_name,
            confidence=float(f.confidence),
            box=[float(f.x1), float(f.y1), float(f.x2), float(f.y2)],
            consensus_count=int(f.consensus_count or 1),
            total_models=int(f.total_models or 3),
            contributing_models=[s.strip() for s in (f.contributing_models or "").split(",") if s.strip()],
            contributing_families=[],
            severity=int(f.severity or 1),
        )
        for f in result_obj.findings
    ]

    model_keys = None if result_obj.mode_used == "deep_ensemble" else ["yolov8m"]
    if progress_cb:
        progress_cb(35, "Đang sinh Dual-Architecture EigenCAM / Attention CAM (3 mô hình)...")
    xai_out = generate_dual_architecture_xai(ENGINE, prep, fused_list, model_keys=model_keys)

    # Bao gồm cả RT-DETR-L bên cạnh YOLOv8m và YOLO11m trong Detection Grad-CAM / HiResCAM
    gradcam_keys = ["rtdetr_l", "yolov8m", "yolo11m"] if result_obj.mode_used == "deep_ensemble" else ["yolov8m"]
    if progress_cb:
        progress_cb(65, "Đang sinh Detection Grad-CAM / HiResCAM (RT-DETR-L + YOLOv8m + YOLO11m)...")
    gradcam_out = generate_detection_gradcam(
        ENGINE, prep, fused_list, method="hirescam", model_keys=gradcam_keys, include_per_class=True
    )

    if progress_cb:
        progress_cb(88, "Đang xuất bản đồ nhiệt XAI vào kho bảo vệ...")

    uid = f"r{result_obj.id}_{uuid.uuid4().hex[:6]}"
    hybrid_overlay = overlay_heatmap_on_rgb(prep.original_rgb, xai_out["hybrid_heatmap"], alpha=0.48)
    hybrid_rel = f"xai/hybrid_{uid}.png"
    _save_rgb_png(hybrid_overlay, os.path.join(out_root, hybrid_rel))
    result_obj.xai_heatmap_path = hybrid_rel

    gradcam_overlay = overlay_heatmap_on_rgb(prep.original_rgb, gradcam_out["overall_gradcam"], alpha=0.50, threshold=0.22)
    gradcam_rel = f"xai/gradcam_{uid}.png"
    _save_rgb_png(gradcam_overlay, os.path.join(out_root, gradcam_rel))
    result_obj.gradcam_path = gradcam_rel

    # Lưu thêm heatmap riêng theo từng tổn thương (cả Hybrid XAI và Class-Specific Grad-CAM)
    per_finding_paths = {}
    per_finding_gradcam_paths = {}
    for f_db, hm, ghm in zip(result_obj.findings, xai_out["per_finding_heatmaps"], gradcam_out["per_finding_gradcam"]):
        ov = overlay_heatmap_on_rgb(prep.original_rgb, hm, alpha=0.50)
        rel = f"xai/finding_{f_db.id}_{uid}.png"
        _save_rgb_png(ov, os.path.join(out_root, rel))
        f_db.xai_path = rel
        per_finding_paths[f_db.id] = rel

        gov = overlay_heatmap_on_rgb(prep.original_rgb, ghm, alpha=0.52, threshold=0.22)
        grel = f"xai/finding_gradcam_{f_db.id}_{uid}.png"
        _save_rgb_png(gov, os.path.join(out_root, grel))
        f_db.gradcam_path = grel
        per_finding_gradcam_paths[f_db.id] = grel

    # Lưu riêng heatmap theo từng họ kiến trúc (RT-DETR-L vs YOLOv8m vs YOLO11m) và lưu bền vững vào DB
    per_model_paths = {}
    per_model_source = gradcam_out.get("per_model_gradcam") or {}
    for m_key, m_cam in xai_out.get("per_model_cams", {}).items():
        chosen_cam = per_model_source.get(m_key, m_cam)
        ov = overlay_heatmap_on_rgb(prep.original_rgb, chosen_cam, alpha=0.48)
        rel = f"xai/model_{m_key}_{uid}.png"
        _save_rgb_png(ov, os.path.join(out_root, rel))
        per_model_paths[m_key] = rel
    for m_key, m_cam in per_model_source.items():
        if m_key not in per_model_paths:
            ov = overlay_heatmap_on_rgb(prep.original_rgb, m_cam, alpha=0.48)
            rel = f"xai/model_{m_key}_{uid}.png"
            _save_rgb_png(ov, os.path.join(out_root, rel))
            per_model_paths[m_key] = rel

    result_obj.per_model_xai_json = json.dumps(per_model_paths, ensure_ascii=False)
    db_session.commit()
    return {
        "result_id": result_obj.id,
        "hybrid_xai_path": hybrid_rel,
        "gradcam_path": gradcam_rel,
        "per_finding_xai": per_finding_paths,
        "per_finding_gradcam": per_finding_gradcam_paths,
        "per_model_xai": per_model_paths,
    }


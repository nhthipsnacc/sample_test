from typing import Dict, List, Optional, Tuple

from core.config_loader import load_config, get_class_info
from core.ensemble import FusedFinding, compute_iou


TRIAGE_LABELS = {
    0: {"label": "Bình thường / Sàng lọc âm tính", "badge": "success", "color": "#16a34a"},
    1: {"label": "Mức 1 — Lưu ý lâm sàng", "badge": "info", "color": "#0284c7"},
    2: {"label": "Mức 2 — Cần theo dõi chuyên sâu", "badge": "warning", "color": "#ea580c"},
    3: {"label": "Mức 3 — KHẨN CẤP / Ưu tiên đọc ngay", "badge": "danger", "color": "#dc2626"},
}

MIN_MATCH_SCORE = 0.25


def get_ctr_thresholds() -> Tuple[float, float]:
    """Đọc ngưỡng CTR thống nhất (PA / AP) từ config.yaml để đồng bộ tuyệt đối giữa anatomy, pipeline & clinical."""
    ctr_cfg = load_config().get("ctr", {}) or {}
    pa_thr = float(ctr_cfg.get("pa_threshold", 0.50))
    ap_thr = float(ctr_cfg.get("ap_threshold", 0.55))
    return pa_thr, ap_thr


def evaluate_ctr_status(
    ctr_ratio: Optional[float],
    ctr_meta: Optional[Dict] = None,
    view_position: Optional[str] = None,
    is_cardiomegaly: Optional[bool] = None,
) -> Tuple[bool, float, Optional[float]]:
    """
    Xác định trạng thái bóng tim to theo ngưỡng CTR thống nhất từ config.yaml (PA=0.50, AP=0.55).
    Trả về (is_enlarged, threshold, ctr_value).
    """
    pa_thr, ap_thr = get_ctr_thresholds()
    meta = ctr_meta or {}
    val = ctr_ratio if ctr_ratio is not None else meta.get("ctr")
    val_f = float(val) if val is not None else None

    vp = str(view_position or meta.get("view_position") or "").upper().strip()
    is_ap = vp == "AP" or vp.startswith("AP ")
    if meta.get("threshold") is not None:
        thr = float(meta["threshold"])
    else:
        thr = ap_thr if is_ap else pa_thr

    if is_cardiomegaly is not None:
        return bool(is_cardiomegaly), thr, val_f
    if "is_cardiomegaly" in meta:
        return bool(meta["is_cardiomegaly"]), thr, val_f
    if val_f is not None:
        return (val_f > thr), thr, val_f
    return False, thr, None


def extract_symptom_signals(symptom_chips: List[str], free_text: str) -> Tuple[List[Dict], List[str]]:
    """Kết hợp thẻ triệu chứng chuẩn hóa (Symptom Chips) và từ khóa tiếng Việt trong ghi chú tự do."""
    cfg_chips = load_config().get("symptom_chips", [])
    selected_set = set(symptom_chips or [])
    text_lower = (free_text or "").lower()

    keyword_map = {
        "sudden_chest_pain": ["đau ngực", "tức ngực", "đau nhói ngực"],
        "dyspnea": ["khó thở", "hụt hơi", "thở gấp", "suy hô hấp"],
        "hemoptysis": ["ho ra máu", "khạc máu", "đờm máu"],
        "chronic_cough": ["ho kéo dài", "ho khan", "ho nhiều tuần", "ho mãn"],
        "fever": ["sốt", "ớn lạnh"],
        "weight_loss": ["sụt cân", "gầy sút", "mệt mỏi kéo dài"],
        "smoking": ["hút thuốc", "thuốc lá"],
        "hypertension": ["tăng huyết áp", "huyết áp cao", "bệnh tim", "suy tim"],
    }

    matched_chips = []
    matched_labels = []
    for chip in cfg_chips:
        cid = chip["id"]
        hit = cid in selected_set or any(kw in text_lower for kw in keyword_map.get(cid, []))
        if hit:
            matched_chips.append(chip)
            matched_labels.append(chip["label"])

    return matched_chips, matched_labels


def compute_multimodal_triage(
    all_findings: List[Dict],
    patient_age: Optional[int] = None,
    symptom_chips: Optional[List[str]] = None,
    symptoms_text: str = "",
    ctr_ratio: Optional[float] = None,
    uncertainty_level: str = "Low",
    ctr_meta: Optional[Dict] = None,
    is_cardiomegaly: Optional[bool] = None,
    view_position: Optional[str] = None,
) -> Dict:
    """
    Hệ thống phân tầng ưu tiên đa phương thức (Multimodal Clinical Triage — quy tắc heuristic minh bạch):
    Kết hợp: (1) Mức độ & đồng thuận hình ảnh AI + (2) Chỉ số CTR (thống nhất PA=0.50 / AP=0.55 từ config.yaml)
    + (3) Triệu chứng lâm sàng + (4) Tuổi bệnh nhân.
    """
    matched_chips, matched_labels = extract_symptom_signals(symptom_chips or [], symptoms_text)
    reasons: List[str] = []

    ctr_enlarged, ctr_thr, ctr_val = evaluate_ctr_status(
        ctr_ratio=ctr_ratio,
        ctr_meta=ctr_meta,
        view_position=view_position,
        is_cardiomegaly=is_cardiomegaly,
    )

    if not all_findings and not ctr_enlarged:
        # Nếu không có tổn thương trên phim nhưng triệu chứng đỏ (ho ra máu / đau ngực + khó thở) -> vẫn nhắc bác sĩ
        symptom_score = sum(float(c.get("urgency_weight", 0)) for c in matched_chips) * 0.4
        if symptom_score >= 15.0:
            reasons.append(f"Triệu chứng lâm sàng đáng chú ý ({', '.join(matched_labels)}) dù AI chưa ghi nhận bất thường rõ trên phim.")
            return {
                "triage_level": 1,
                "triage_score": round(min(45.0, symptom_score), 1),
                "triage_meta": TRIAGE_LABELS[1],
                "matched_symptoms": matched_labels,
                "reasons": reasons,
            }
        return {
            "triage_level": 0,
            "triage_score": 0.0,
            "triage_meta": TRIAGE_LABELS[0],
            "matched_symptoms": matched_labels,
            "reasons": ["Không phát hiện tổn thương bất thường trên ngưỡng sàng lọc."],
        }

    # 1. Điểm hình ảnh cơ bản theo mức độ tổn thương nặng nhất
    max_sev = max([int(f.get("severity", 1)) for f in all_findings], default=0)
    detected_cids = {int(f["class_id"]) for f in all_findings}

    # Thống nhất ngưỡng CTR với anatomy.py & pipeline.py (không còn hardcode 0.52 / 0.55)
    if ctr_enlarged:
        detected_cids.add(1)  # Cardiomegaly
        if max_sev < 2:
            max_sev = 2
        ctr_txt = f"{ctr_val:.2f}" if ctr_val is not None else "vượt ngưỡng"
        reasons.append(f"Chỉ số tim-ngực CTR = {ctr_txt} (> {ctr_thr:.2f}) gợi ý bóng tim to.")

    base_by_sev = {0: 0.0, 1: 30.0, 2: 55.0, 3: 78.0}
    score = base_by_sev.get(max_sev, 30.0)

    # 2. Điều chỉnh theo độ đồng thuận & đa tổn thương
    best_consensus_ratio = max(
        [float(f.get("consensus_count", 1)) / float(max(1, f.get("total_models", 1))) for f in all_findings],
        default=0.5,
    )
    score += 10.0 * best_consensus_ratio
    if len(detected_cids) >= 2:
        score += min(10.0, 4.0 * (len(detected_cids) - 1))
        reasons.append(f"Phát hiện đồng thời {len(detected_cids)} nhóm tổn thương trên phim.")

    # 3. Cộng hưởng Triệu chứng lâm sàng khớp với bệnh phát hiện trên phim
    triage_level = max_sev
    for chip in matched_chips:
        boost_cids = set(int(c) for c in chip.get("boost_classes", []))
        if detected_cids & boost_cids:
            w = float(chip.get("urgency_weight", 10))
            score += w * 0.45
            reasons.append(f"Triệu chứng '{chip['label']}' tương hợp với tổn thương hình ảnh (+ưu tiên).")
            # Tràn khí / tràn dịch + khó thở / đau ngực đột ngột -> Chắc chắn KHẨN CẤP MỨC 3
            if chip["id"] in ("sudden_chest_pain", "dyspnea") and (7 in detected_cids or 5 in detected_cids):
                triage_level = 3
            # Ho ra máu + Nodule/Mass -> nâng lên mức 3 để ưu tiên đọc sớm
            if chip["id"] == "hemoptysis" and 4 in detected_cids:
                triage_level = 3
        else:
            score += float(chip.get("urgency_weight", 10)) * 0.12

    # 4. Yếu tố tuổi cao
    if patient_age is not None and patient_age >= 65:
        score += 5.0
        reasons.append(f"Bệnh nhân cao tuổi ({patient_age} tuổi).")

    # 5. Độ bất định cao -> nhắc bác sĩ kiểm tra kỹ
    if uncertainty_level == "High":
        reasons.append("Các mô hình AI (Transformer & CNN) có sự bất đồng — cần bác sĩ đối chiếu trực tiếp.")

    score = round(min(100.0, max(0.0, score)), 1)
    if score >= 82.0 and triage_level < 3 and max_sev >= 2:
        triage_level = 3

    return {
        "triage_level": int(triage_level),
        "triage_score": score,
        "triage_meta": TRIAGE_LABELS.get(int(triage_level), TRIAGE_LABELS[1]),
        "matched_symptoms": matched_labels,
        "reasons": reasons,
    }


def build_clinical_narrative(
    findings: List[Dict],
    ctr_meta: Optional[Dict] = None,
    uncertainty_level: str = "Low",
    transformer_cnn_disagree: bool = False,
    qc_messages: Optional[List[str]] = None,
    mode_used: str = "deep_ensemble",
) -> str:
    """Sinh đoạn giải thích lâm sàng có cấu trúc bằng tiếng Việt dễ hiểu cho bác sĩ & phiếu in A4."""
    lines: List[str] = []
    mode_txt = "Hợp nhất đa kiến trúc (RT-DETR-L + YOLOv8m + YOLO11m)" if mode_used == "deep_ensemble" else "Chế độ nhanh (YOLOv8m FP16)"

    if not findings:
        if ctr_meta and ctr_meta.get("is_cardiomegaly"):
            lines.append(
                f"Hệ thống phát hiện tổn thương ({mode_txt}) chưa ghi nhận hộp tổn thương khu trú vượt ngưỡng, "
                "tuy nhiên phân vùng giải phẫu PSPNet ghi nhận chỉ số Tim-Ngực (CTR) vượt ngưỡng — gợi ý bóng tim to."
            )
        else:
            lines.append(f"Hệ thống AI ({mode_txt}) không ghi nhận tổn thương bất thường vượt ngưỡng sàng lọc trên phim này.")
    else:
        lines.append(f"Phân tích hình ảnh ({mode_txt}) ghi nhận {len(findings)} vùng nghi ngờ tổn thương:")
        for idx, f in enumerate(findings, start=1):
            cls_info = get_class_info(int(f["class_id"]))
            size_part = f", đường kính ước tính ~{f['size_mm']} mm" if f.get("size_mm") else ""
            cons_part = f"đồng thuận {f['consensus_count']}/{f['total_models']} mô hình"
            if f.get("contributing_models"):
                cons_part += f" ({f['contributing_models']})"
            lines.append(
                f"  {idx}. {f['class_name_vi']} ({f['class_name']}) tại {f.get('anatomical_region', 'vùng phổi')}"
                f"{size_part} — độ tin cậy {int(round(f['confidence'] * 100))}%, {cons_part}. "
                f"[{cls_info.get('severity_label', '')}] {cls_info.get('clinical_note', '')}"
            )

    if ctr_meta and ctr_meta.get("interpretation"):
        lines.append(f"• Chỉ số Tim-Ngực tự động (Lung+Heart Segmentation): {ctr_meta['interpretation']}.")

    if uncertainty_level == "High" or transformer_cnn_disagree:
        lines.append("• Lưu ý độ tin cậy: Có sự bất đồng giữa mô hình Transformer (RT-DETR) và CNN (YOLO) — đề nghị bác sĩ bật bản đồ XAI để kiểm tra kỹ.")

    if qc_messages:
        lines.append("• Cảnh báo chất lượng phim (Input QC): " + " | ".join(qc_messages))

    lines.append("Lưu ý y khoa: Kết quả AI chỉ mang tính chất hỗ trợ sàng lọc và định vị tổn thương, không thay thế chẩn đoán của bác sĩ chuyên khoa.")
    return "\n".join(lines)


def compare_visits_longitudinal(prev_visit, curr_visit) -> Dict:
    """
    So sánh diễn tiến bệnh lý theo thời gian (Longitudinal Comparison) giữa 2 lượt khám của cùng 1 bệnh nhân.
    Phân loại từng tổn thương: Mới xuất hiện / Tiến triển / Cải thiện / Ổn định / Không còn ghi nhận.
    """
    def _normalize_box(box: List[float], orig_w: float, orig_h: float) -> List[float]:
        x1, y1, x2, y2 = [float(v) for v in box]
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
            nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        else:
            w = max(1.0, float(orig_w))
            h = max(1.0, float(orig_h))
            nx1, ny1, nx2, ny2 = x1 / w, y1 / h, x2 / w, y2 / h
        nx1 = max(0.0, min(1.0, nx1))
        ny1 = max(0.0, min(1.0, ny1))
        nx2 = max(0.0, min(1.0, nx2))
        ny2 = max(0.0, min(1.0, ny2))
        if nx2 < nx1:
            nx1, nx2 = nx2, nx1
        if ny2 < ny1:
            ny1, ny2 = ny2, ny1
        return [nx1, ny1, nx2, ny2]

    def _collect_findings(visit) -> List[Dict]:
        items = []
        for r in visit.results:
            dmeta = getattr(r, "dicom_meta", None) or {}
            orig_w = float(dmeta.get("orig_w") or 0.0)
            orig_h = float(dmeta.get("orig_h") or 0.0)
            if orig_w <= 0.0 or orig_h <= 0.0:
                orig_w = 1024.0
                orig_h = 1024.0
            for f in r.findings:
                raw_box = [float(f.x1), float(f.y1), float(f.x2), float(f.y2)]
                norm_box = _normalize_box(raw_box, orig_w, orig_h)
                norm_area = max(1e-6, (norm_box[2] - norm_box[0]) * (norm_box[3] - norm_box[1]))
                items.append({
                    "class_id": f.class_id,
                    "class_name": f.class_name,
                    "class_name_vi": f.class_name_vi or f.class_name,
                    "confidence": float(f.confidence),
                    "box": raw_box,
                    "norm_box": norm_box,
                    "area": norm_area,
                    "area_ratio": float(f.box_area_ratio or 0.0),
                    "region": f.anatomical_region or "",
                    "size_mm": f.size_mm,
                })
        return items

    prev_items = _collect_findings(prev_visit)
    curr_items = _collect_findings(curr_visit)

    used_prev = set()
    changes = []

    for c in curr_items:
        best_idx = -1
        best_score = -1.0
        for idx, p in enumerate(prev_items):
            if idx in used_prev or p["class_id"] != c["class_id"]:
                continue
            iou = compute_iou(c["norm_box"], p["norm_box"])
            same_region = 0.25 if (c["region"] and c["region"] == p["region"]) else 0.0
            match_score = iou + same_region
            # Bắt buộc phải có overlap không bằng 0 (iou >= 0.15 hoặc same_region kèm iou > 0) và vượt MIN_MATCH_SCORE
            qualifies = (iou >= 0.15) or (same_region > 0.0 and iou > 0.0)
            if qualifies and match_score >= MIN_MATCH_SCORE and match_score > best_score:
                best_score = match_score
                best_idx = idx

        if best_idx >= 0:
            used_prev.add(best_idx)
            p = prev_items[best_idx]
            # So sánh tỉ lệ diện tích tương đối (không phụ thuộc chênh lệch độ phân giải giữa 2 phim)
            p_metric = p["area_ratio"] if p["area_ratio"] > 0 else p["area"]
            c_metric = c["area_ratio"] if c["area_ratio"] > 0 else c["area"]
            pct_change = ((c_metric - p_metric) / max(p_metric, 1e-6)) * 100.0
            if pct_change >= 20.0:
                status, badge = "Tăng kích thước / Tiến triển", "danger"
            elif pct_change <= -20.0:
                status, badge = "Thu nhỏ / Cải thiện", "success"
            else:
                status, badge = "Ổn định", "secondary"
            changes.append({
                "class_name": c["class_name"],
                "class_name_vi": c["class_name_vi"],
                "region": c["region"],
                "status": status,
                "badge": badge,
                "pct_change": round(pct_change, 1),
                "prev_conf": round(p["confidence"] * 100, 1),
                "curr_conf": round(c["confidence"] * 100, 1),
            })
        else:
            changes.append({
                "class_name": c["class_name"],
                "class_name_vi": c["class_name_vi"],
                "region": c["region"],
                "status": "Mới xuất hiện",
                "badge": "warning",
                "pct_change": None,
                "prev_conf": None,
                "curr_conf": round(c["confidence"] * 100, 1),
            })

    for idx, p in enumerate(prev_items):
        if idx not in used_prev:
            changes.append({
                "class_name": p["class_name"],
                "class_name_vi": p["class_name_vi"],
                "region": p["region"],
                "status": "Không còn ghi nhận",
                "badge": "info",
                "pct_change": -100.0,
                "prev_conf": round(p["confidence"] * 100, 1),
                "curr_conf": None,
            })

    # So sánh CTR nếu cả 2 lần khám đều có
    prev_ctrs = [r.ctr_ratio for r in prev_visit.results if r.ctr_ratio]
    curr_ctrs = [r.ctr_ratio for r in curr_visit.results if r.ctr_ratio]
    ctr_delta = None
    if prev_ctrs and curr_ctrs:
        ctr_delta = {
            "prev": round(prev_ctrs[0], 3),
            "curr": round(curr_ctrs[0], 3),
            "diff": round(curr_ctrs[0] - prev_ctrs[0], 3),
        }

    return {
        "prev_visit_id": prev_visit.id,
        "curr_visit_id": curr_visit.id,
        "prev_date": prev_visit.visit_date.strftime("%d/%m/%Y %H:%M") if prev_visit.visit_date else "",
        "curr_date": curr_visit.visit_date.strftime("%d/%m/%Y %H:%M") if curr_visit.visit_date else "",
        "changes": changes,
        "ctr_delta": ctr_delta,
    }


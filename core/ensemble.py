import math
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    from ensemble_boxes import weighted_boxes_fusion, nms as eb_nms
except ImportError:
    weighted_boxes_fusion = None
    eb_nms = None

from core.config_loader import load_config, load_registry, get_class_info


@dataclass
class RawDetection:
    class_id: int
    confidence: float
    box: List[float]  # [x1, y1, x2, y2] in original image pixel coords
    model_key: str
    model_name: str
    family: str       # "transformer" or "cnn"


@dataclass
class FusedFinding:
    class_id: int
    class_name: str
    class_name_vi: str
    confidence: float
    box: List[float]  # [x1, y1, x2, y2] in original image pixel coords
    consensus_count: int
    total_models: int
    contributing_models: List[str]
    contributing_families: List[str]
    severity: int
    raw_confidences: List[float] = field(default_factory=list)
    # Phase 2 (P2-02): Tách biệt ranking_score (có trọng số đồng thuận) & calibrated_prob (trung bình chỉ các model tham gia cụm)
    calibrated_prob: float = 0.0
    ranking_score: float = 0.0
    passes_operating_point: bool = True

    def __post_init__(self):
        if self.calibrated_prob == 0.0 and self.confidence > 0.0:
            self.calibrated_prob = float(self.confidence)
        if self.ranking_score == 0.0 and self.confidence > 0.0:
            self.ranking_score = float(self.confidence)


@dataclass
class EnsembleOutput:
    findings: List[FusedFinding]
    uncertainty_score: float       # 0.0 -> 1.0
    uncertainty_level: str         # "Low" / "Medium" / "High"
    transformer_cnn_disagree: bool
    summary_label: str
    max_severity: int
    is_warning: bool
    top_confidence: float


def calibrate_confidence(prob: float, temperature: float = 1.0) -> float:
    """
    Temperature Scaling trên xác suất dạng logit: p_cal = sigmoid(logit(p) / T).
    Đưa phân phối điểm tự tin của RT-DETR (không NMS) và YOLO (có NMS) về cùng thang đo.
    """
    p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
    t = max(float(temperature), 0.1)
    if abs(t - 1.0) < 1e-4:
        return p
    logit = math.log(p / (1.0 - p))
    cal_logit = logit / t
    # Tránh overflow
    if cal_logit >= 0:
        z = math.exp(-cal_logit)
        return 1.0 / (1.0 + z)
    z = math.exp(cal_logit)
    return z / (1.0 + z)


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def _pure_python_wbf_single_class(
    boxes_per_model: List[List[List[float]]],
    scores_per_model: List[List[float]],
    weights: List[float],
    iou_thr: float = 0.45,
    skip_box_thr: float = 0.10,
) -> Tuple[List[List[float]], List[float], List[float]]:
    """
    Weighted Boxes Fusion cho 1 lớp bệnh cụ thể (hoạt động độc lập cả khi không có ensemble_boxes,
    đồng thời hỗ trợ trọng số riêng theo từng lớp chính xác).

    Trả về 3 danh sách:
      - fused_boxes: tọa độ [x1, y1, x2, y2] chuẩn hóa [0, 1]
      - fused_ranking_scores: sum(s_m * w_m) / sum(all_weights) — phản ánh độ đồng thuận cho xếp hạng
      - fused_calibrated_probs: sum(s_m * w_m) / sum(participating_weights) — giữ nguyên thang xác suất hiệu chỉnh
        (tránh nén hộp 1/3 xuống [0, 0.33] gây lỗi điểm bất động 0.50 khi tính ECE/Brier hậu ensemble).
    """
    all_entries = []
    total_weight = sum(weights) if sum(weights) > 0 else 1.0

    for m_idx, (m_boxes, m_scores) in enumerate(zip(boxes_per_model, scores_per_model)):
        w = float(weights[m_idx])
        if w <= 0:
            continue
        for b, s in zip(m_boxes, m_scores):
            if s < skip_box_thr:
                continue
            all_entries.append((float(s) * w, float(s), w, m_idx, [float(b[0]), float(b[1]), float(b[2]), float(b[3])]))

    if not all_entries:
        return [], [], []

    # Sắp xếp giảm dần theo điểm trọng số
    all_entries.sort(key=lambda x: x[0], reverse=True)

    clusters: List[List[Tuple]] = []
    weighted_boxes: List[List[float]] = []

    for entry in all_entries:
        _, score, w, m_idx, box = entry
        best_iou = -1.0
        best_c = -1
        for c_idx, wb in enumerate(weighted_boxes):
            iou = compute_iou(box, wb)
            if iou > best_iou:
                best_iou = iou
                best_c = c_idx

        if best_iou >= iou_thr and best_c >= 0:
            clusters[best_c].append(entry)
            # Cập nhật box trung bình có trọng số (score * model_weight)
            c_entries = clusters[best_c]
            ws = sum(e[1] * e[2] for e in c_entries)
            if ws > 1e-9:
                x1 = sum(e[4][0] * e[1] * e[2] for e in c_entries) / ws
                y1 = sum(e[4][1] * e[1] * e[2] for e in c_entries) / ws
                x2 = sum(e[4][2] * e[1] * e[2] for e in c_entries) / ws
                y2 = sum(e[4][3] * e[1] * e[2] for e in c_entries) / ws
                weighted_boxes[best_c] = [x1, y1, x2, y2]
        else:
            clusters.append([entry])
            weighted_boxes.append(list(box))

    fused_boxes = []
    fused_ranking_scores = []
    fused_calibrated_probs = []
    for c_entries, wb in zip(clusters, weighted_boxes):
        # Mỗi model chỉ đóng góp box mạnh nhất vào công thức tính confidence để tránh RT-DETR lặp query thổi phồng điểm
        best_per_model: Dict[int, Tuple[float, float]] = {}
        for _, score, w, m_idx, _ in c_entries:
            if m_idx not in best_per_model or score > best_per_model[m_idx][0]:
                best_per_model[m_idx] = (score, w)

        weighted_sum = sum(s * w for s, w in best_per_model.values())
        part_weight = sum(w for _s, w in best_per_model.values())
        rank_score = min(1.0, weighted_sum / total_weight)
        cal_prob = min(1.0, weighted_sum / max(part_weight, 1e-9))
        fused_boxes.append(wb)
        fused_ranking_scores.append(rank_score)
        fused_calibrated_probs.append(cal_prob)

    return fused_boxes, fused_ranking_scores, fused_calibrated_probs


def fuse_detections(
    detections_by_model: Dict[str, List[RawDetection]],
    orig_w: int,
    orig_h: int,
    mode: str = "per_class_wbf",
    user_conf_override: Optional[float] = None,
    use_calibration: bool = True,
    apply_consensus_filter: bool = True,
    iou_thr: Optional[float] = None,
    skip_box_thr: Optional[float] = None,
    eval_mode: bool = False,
) -> EnsembleOutput:
    """
    Hợp nhất kết quả từ các mô hình (RT-DETR-L, YOLOv8m, YOLO11m).
    Hỗ trợ 3 phương pháp để phục vụ Ablation Study:
      - 'nms': NMS trộn đều không trọng số theo lớp
      - 'standard_wbf': WBF chuẩn dùng trọng số bằng nhau/cố định theo từng model
      - 'per_class_wbf': Calibrated Per-Class WBF (điểm phát minh chính)

    Tham số `eval_mode`:
      - True: KHÔNG kẹp sàn ngưỡng 0.08 và KHÔNG loại bỏ hộp ở điểm vận hành trước khi
        trích xuất đường cong PR/mAP/FROC/AUROC; mỗi FusedFinding gắn cờ `passes_operating_point`.
      - False (production): Lọc hộp theo ngưỡng lớp và quy tắc đồng thuận 1/3 tách biệt.
    """
    cfg = load_config()
    reg = load_registry()
    ens_cfg = cfg.get("ensemble", {})
    models_reg = reg.get("models", {})
    per_class_thr = {int(k): float(v) for k, v in reg.get("per_class_thresholds", {}).items()}

    iou_thr = float(iou_thr if iou_thr is not None else ens_cfg.get("iou_thr", 0.45))
    if skip_box_thr is None:
        skip_box_thr = 0.01 if eval_mode else float(ens_cfg.get("skip_box_thr", 0.12))
    else:
        skip_box_thr = float(skip_box_thr)
    single_boost = float(ens_cfg.get("single_model_conf_boost", 0.12))
    high_recall_classes = set(int(c) for c in ens_cfg.get("high_recall_classes", [4, 5, 7]))
    high_recall_boost = float(ens_cfg.get("high_recall_single_boost", 0.05))

    active_model_keys = list(detections_by_model.keys())
    total_models = max(1, len(active_model_keys))

    # 1. Áp dụng Temperature Calibration cho từng model
    calibrated_by_model: Dict[str, List[RawDetection]] = {}
    all_classes_present = set()

    for m_key, dets in detections_by_model.items():
        m_meta = models_reg.get(m_key, {})
        temp = float(m_meta.get("temperature", 1.0)) if use_calibration else 1.0
        cal_list = []
        for d in dets:
            cal_conf = calibrate_confidence(d.confidence, temp)
            if cal_conf < skip_box_thr:
                continue
            cal_list.append(
                RawDetection(
                    class_id=d.class_id,
                    confidence=cal_conf,
                    box=d.box,
                    model_key=d.model_key,
                    model_name=d.model_name,
                    family=d.family,
                )
            )
            all_classes_present.add(d.class_id)
        calibrated_by_model[m_key] = cal_list

    fused_findings: List[FusedFinding] = []
    norm_w = float(max(orig_w, 1))
    norm_h = float(max(orig_h, 1))

    # 2. Hợp nhất theo từng lớp bệnh
    for cls_id in sorted(all_classes_present):
        boxes_per_model_norm: List[List[List[float]]] = []
        scores_per_model: List[List[float]] = []
        labels_per_model: List[List[int]] = []
        weights_for_cls: List[float] = []

        for m_key in active_model_keys:
            m_meta = models_reg.get(m_key, {})
            if mode == "per_class_wbf":
                cw_map = m_meta.get("class_weights", {})
                w = float(cw_map.get(cls_id, cw_map.get(str(cls_id), m_meta.get("default_weight", 1.0))))
            elif mode == "standard_wbf":
                w = float(m_meta.get("default_weight", 1.0))
            else:
                w = 1.0
            weights_for_cls.append(w)

            m_boxes = []
            m_scores = []
            m_labels = []
            for d in calibrated_by_model[m_key]:
                if d.class_id != cls_id:
                    continue
                bx = [
                    max(0.0, min(1.0, d.box[0] / norm_w)),
                    max(0.0, min(1.0, d.box[1] / norm_h)),
                    max(0.0, min(1.0, d.box[2] / norm_w)),
                    max(0.0, min(1.0, d.box[3] / norm_h)),
                ]
                if bx[2] <= bx[0] or bx[3] <= bx[1]:
                    continue
                m_boxes.append(bx)
                m_scores.append(float(d.confidence))
                m_labels.append(int(cls_id))
            boxes_per_model_norm.append(m_boxes)
            scores_per_model.append(m_scores)
            labels_per_model.append(m_labels)

        if not any(boxes_per_model_norm):
            continue

        # Chạy hợp nhất theo mode
        fused_cal_probs: Optional[List[float]] = None
        if mode == "nms" and eb_nms is not None:
            fb, fs, _ = eb_nms(
                boxes_per_model_norm,
                scores_per_model,
                labels_per_model,
                weights=weights_for_cls,
                iou_thr=iou_thr,
            )
            fused_norm_boxes = [list(map(float, b)) for b in fb]
            fused_scores = [float(s) for s in fs]
        elif mode == "standard_wbf" and weighted_boxes_fusion is not None:
            fb, fs, _ = weighted_boxes_fusion(
                boxes_per_model_norm,
                scores_per_model,
                labels_per_model,
                weights=[1.0] * len(weights_for_cls),
                iou_thr=iou_thr,
                skip_box_thr=skip_box_thr,
            )
            fused_norm_boxes = [list(map(float, b)) for b in fb]
            fused_scores = [float(s) for s in fs]
        else:
            fused_norm_boxes, fused_scores, fused_cal_probs = _pure_python_wbf_single_class(
                boxes_per_model_norm,
                scores_per_model,
                weights=weights_for_cls,
                iou_thr=iou_thr,
                skip_box_thr=skip_box_thr,
            )

        cls_info = get_class_info(cls_id)
        base_thr = per_class_thr.get(cls_id, float(cls_info.get("default_threshold", 0.25)))
        if eval_mode:
            cls_thr = base_thr if user_conf_override is None else float(user_conf_override)
        elif user_conf_override is not None:
            # Điều chỉnh tương đối quanh mức mặc định 0.25 để giữ ưu tiên tương đối giữa các lớp
            delta = float(user_conf_override) - 0.25
            cls_thr = max(0.08, min(0.90, base_thr + delta))
        else:
            cls_thr = base_thr

        for box_idx, (nb, score) in enumerate(zip(fused_norm_boxes, fused_scores)):
            orig_box = [nb[0] * norm_w, nb[1] * norm_h, nb[2] * norm_w, nb[3] * norm_h]

            # Truy vết đồng thuận: bao nhiêu model thực sự khớp với box hợp nhất này (IoU >= 0.28)
            contrib_models = []
            contrib_families = []
            raw_confs = []
            contrib_weights = []
            for m_key, m_w in zip(active_model_keys, weights_for_cls):
                best_m_conf = 0.0
                best_m_name = models_reg.get(m_key, {}).get("display_name", m_key)
                best_m_fam = models_reg.get(m_key, {}).get("family", "cnn")
                for d in calibrated_by_model[m_key]:
                    if d.class_id == cls_id and compute_iou(orig_box, d.box) >= 0.28:
                        if d.confidence > best_m_conf:
                            best_m_conf = d.confidence
                            best_m_name = d.model_name
                            best_m_fam = d.family
                if best_m_conf > 0.0:
                    contrib_models.append(best_m_name)
                    if best_m_fam not in contrib_families:
                        contrib_families.append(best_m_fam)
                    raw_confs.append(best_m_conf)
                    contrib_weights.append(float(m_w))

            consensus_cnt = max(1, len(contrib_models))

            # Thưởng/phạt đồng thuận mượt cho mô hình đa kiến trúc:
            # Phát hiện được 3/3 model đồng thuận giữ nguyên 100% điểm xếp hạng, 2/3 giữ 89%, 1/3 giữ 78%
            if apply_consensus_filter and total_models >= 3:
                cons_factor = 0.67 + 0.33 * (consensus_cnt / float(total_models))
                ranking_score = min(1.0, float(score) * cons_factor)
            else:
                ranking_score = float(score)

            # Xác suất hiệu chỉnh (calibrated_prob): trung bình có trọng số CHỈ trên các mô hình tham gia cụm hộp
            # -> giữ đúng thang xác suất [0, 1] và tránh lỗi điểm bất động 0.50 khi hậu hiệu chỉnh!
            if fused_cal_probs is not None:
                cal_prob = float(fused_cal_probs[box_idx])
            elif raw_confs and sum(contrib_weights) > 0:
                cal_prob = min(1.0, sum(c * w for c, w in zip(raw_confs, contrib_weights)) / sum(contrib_weights))
            else:
                cal_prob = float(score)

            # Kiểm soát dương tính giả (No finding suppression — sửa lỗi logic `and` cũ):
            # - Nhánh consensus_cnt == 1 (đa model >= 3): bắt buộc max_single_raw >= (cls_thr + boost)
            # - Nhánh consensus_cnt >= 2 (hoặc 1 model): kiểm tra ranking_score >= effective_thr
            effective_thr = cls_thr
            passes_op = True
            if apply_consensus_filter and total_models >= 3 and consensus_cnt == 1:
                boost = high_recall_boost if cls_id in high_recall_classes else single_boost
                max_single_raw = max(raw_confs) if raw_confs else cal_prob
                passes_op = (max_single_raw >= (cls_thr + boost))
            else:
                passes_op = (ranking_score >= effective_thr)

            if not eval_mode and not passes_op:
                continue

            fused_findings.append(
                FusedFinding(
                    class_id=cls_id,
                    class_name=cls_info["name"],
                    class_name_vi=cls_info["name_vi"],
                    confidence=ranking_score,
                    box=orig_box,
                    consensus_count=consensus_cnt,
                    total_models=total_models,
                    contributing_models=contrib_models,
                    contributing_families=contrib_families,
                    severity=int(cls_info.get("severity", 1)),
                    raw_confidences=raw_confs,
                    calibrated_prob=round(cal_prob, 6),
                    ranking_score=round(ranking_score, 6),
                    passes_operating_point=bool(passes_op),
                )
            )

    # Sắp xếp phát hiện: mức nguy hiểm giảm dần -> đồng thuận giảm dần -> confidence giảm dần
    fused_findings.sort(key=lambda f: (f.severity, f.consensus_count, f.confidence), reverse=True)

    # 3. Ước lượng độ bất định (Epistemic Uncertainty) & Bất đồng giữa Transformer và CNN
    transformer_cnn_disagree = False
    if total_models == 1:
        # Chế độ nhanh (1 model): bất định dựa trên khoảng cách độ tin cậy tới vùng ranh giới 0.5
        if not fused_findings:
            uncertainty_score = 0.15
        else:
            avg_margin = float(np.mean([abs(f.confidence - 0.5) * 2.0 for f in fused_findings]))
            uncertainty_score = round(max(0.15, min(0.85, 1.0 - avg_margin * 0.7)), 3)
    elif not fused_findings:
        # Kiểm tra xem có raw detection nào sát ngưỡng bị loại bỏ không -> bất định nhẹ
        near_miss = sum(
            1 for dets in calibrated_by_model.values() for d in dets if d.confidence >= skip_box_thr + 0.08
        )
        uncertainty_score = min(0.45, 0.08 + 0.07 * near_miss)
    else:
        disagreements = []
        for f in fused_findings:
            agree_ratio = f.consensus_count / float(total_models)
            # Kiểm tra bất đồng giữa họ Transformer (RT-DETR) và họ CNN (YOLOv8/YOLO11)
            if total_models >= 3 and len(f.contributing_families) == 1:
                transformer_cnn_disagree = True
            # Phương sai điểm giữa các model đóng góp
            var_term = float(np.std(f.raw_confidences)) if len(f.raw_confidences) >= 2 else 0.18
            disagreements.append((1.0 - agree_ratio) * 0.7 + min(0.3, var_term))
        uncertainty_score = round(min(1.0, float(np.mean(disagreements))), 3)

    if uncertainty_score >= 0.55 or (transformer_cnn_disagree and uncertainty_score >= 0.40):
        uncertainty_level = "High"
    elif uncertainty_score >= 0.28:
        uncertainty_level = "Medium"
    else:
        uncertainty_level = "Low"

    if not fused_findings:
        thr_pct = int(round((user_conf_override if user_conf_override is not None else 0.25) * 100))
        summary_label = f"Không phát hiện bất thường (ngưỡng {thr_pct}%)"
        max_severity = 0
        is_warning = False
        top_confidence = 0.0
    else:
        # Đa nhãn duy nhất không trùng tên
        seen = []
        for f in fused_findings:
            if f.class_name not in seen:
                seen.append(f.class_name)
        summary_label = ", ".join(seen[:4]) + ("..." if len(seen) > 4 else "")
        max_severity = max(f.severity for f in fused_findings)
        is_warning = max_severity >= 2
        top_confidence = float(max(f.confidence for f in fused_findings))

    return EnsembleOutput(
        findings=fused_findings,
        uncertainty_score=round(float(uncertainty_score), 3),
        uncertainty_level=uncertainty_level,
        transformer_cnn_disagree=transformer_cnn_disagree,
        summary_label=summary_label,
        max_severity=max_severity,
        is_warning=is_warning,
        top_confidence=round(top_confidence, 4),
    )

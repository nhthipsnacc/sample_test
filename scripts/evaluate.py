"""
Phase 2 (P2-01, P2-02, P2-03): Đánh giá Khoa học, Hiệu chỉnh Xác suất (Temperature Scaling),
Ablation 6 bước không nhiễu, FROC, Image-level Screening và Kiểm định Thống kê
(Stratified Bootstrap B=2000, DeLong test, Paired Bootstrap, McNemar + Holm-Bonferroni).

Đặc tính kỹ thuật:
1. Tách Prediction Caching (`raw_conf_thr=0.01`, lưu `.json.gz`) khỏi bước phân tích offline.
2. Gộp GT đa bác sĩ (`IoU >= 0.50`, kiểm chứng 0 overlap) & cô lập `data/demo_cases` (P1-01/02);
   hỗ trợ nạp trực tiếp VinDr-CXR Official PhysioNet Test Split (3.000 ảnh) qua `--physionet-manifest`.
3. Chia tách phân tầng theo nhóm (`StratifiedGroupKFold`) thay cho chẵn/lẻ `[::2]`/`[1::2]`.
4. `fit_temperature_scaling` dùng `scipy.optimize.minimize_scalar(bounds=(0.1, 5.0))` ở `IoU >= 0.50`,
   đo **Out-of-Sample ECE (15 bins), Brier Score, NLL trên Held-Out Test** cho cả mô hình đơn & hậu ensemble.
5. Ma trận Ablation 6 bước cô lập từng thành phần + báo cáo song song ngưỡng chuẩn `0.25` và
   `per_class_thresholds` (`0.20..0.30`), cộng thêm nhánh nhạy `IoU=0.45` và Ablation `Raw vs CLAHE`.
"""
import argparse
import gzip
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, norm
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.config_loader import get_all_classes, load_registry, save_registry
from core.ensemble import RawDetection, calibrate_confidence, compute_iou, fuse_detections
from core.inference import ENGINE
from core.preprocess import preprocess_medical_image
from scripts.prepare_splits import (
    ReaderBox,
    assert_zero_overlap,
    count_same_class_overlaps,
    merge_multi_reader_gt_boxes,
    stratified_group_split,
)


def load_gt_boxes(label_path: str, img_w: int, img_h: int, merge_iou_thr: Optional[float] = 0.50) -> List[Tuple[int, List[float]]]:
    """Đọc nhãn YOLO và tự động gộp GT đa bác sĩ trùng lặp nếu merge_iou_thr != None."""
    if not os.path.exists(label_path):
        return []
    raw_boxes: List[ReaderBox] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = max(0.0, (xc - bw / 2.0) * img_w)
            y1 = max(0.0, (yc - bh / 2.0) * img_h)
            x2 = min(float(img_w), (xc + bw / 2.0) * img_w)
            y2 = min(float(img_h), (yc + bh / 2.0) * img_h)
            if x2 > x1 and y2 > y1:
                raw_boxes.append(ReaderBox(class_id=cls_id, box=[x1, y1, x2, y2], rad_id=f"r{idx}"))

    if merge_iou_thr is not None and raw_boxes:
        merged = merge_multi_reader_gt_boxes(raw_boxes, iou_thr=merge_iou_thr, min_readers=1)
        return [(m.class_id, m.box) for m in merged]
    return [(rb.class_id, rb.box) for rb in raw_boxes]


def compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    xs = np.linspace(0, 1, 101)
    return float(np.mean(np.interp(xs, mrec, mpre)))


def compute_calibration_metrics(probs: Sequence[float], labels: Sequence[float], n_bins: int = 15) -> Dict[str, float]:
    """Tính ECE (15 bins), Brier Score và NLL trên vector (prob, is_tp)."""
    if len(probs) == 0:
        return {"ece": 0.0, "brier": 0.0, "nll": 0.0, "n_samples": 0}
    p_arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_arr = np.asarray(labels, dtype=np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        hi = bins[i + 1] + (1e-9 if i == n_bins - 1 else 0.0)
        m = (p_arr >= bins[i]) & (p_arr < hi)
        if np.any(m):
            ece += (np.sum(m) / len(p_arr)) * abs(float(np.mean(y_arr[m])) - float(np.mean(p_arr[m])))

    brier = float(np.mean((p_arr - y_arr) ** 2))
    nll = -float(np.mean(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr)))
    return {
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "nll": round(nll, 4),
        "n_samples": int(len(p_arr)),
    }


def _match_dets_for_calibration(
    gt_by_image: Dict[str, List[Tuple[int, List[float]]]],
    preds_by_image: Dict[str, List[Tuple[int, float, List[float]]]],
    iou_thr: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Khớp dự đoán với GT ở IoU >= 0.50; trả về (probs, is_tp, per_image_weights)."""
    probs, labels, weights = [], [], []
    for img_id, dets in preds_by_image.items():
        if not dets:
            continue
        gts = gt_by_image.get(img_id, [])
        matched = [False] * len(gts)
        w_img = 1.0 / float(max(1, len(dets)))  # Cân bằng theo ảnh tránh 300 query của RT-DETR lấn át NLL
        for cls_id, conf, pbox in sorted(dets, key=lambda x: x[1], reverse=True):
            best_iou, best_j = 0.0, -1
            for j, (gc, gbox) in enumerate(gts):
                if matched[j] or gc != cls_id:
                    continue
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            is_tp = 1.0 if (best_iou >= iou_thr and best_j >= 0) else 0.0
            if is_tp > 0.5:
                matched[best_j] = True
            probs.append(float(conf))
            labels.append(is_tp)
            weights.append(w_img)
    return (
        np.asarray(probs, dtype=np.float64),
        np.asarray(labels, dtype=np.float64),
        np.asarray(weights, dtype=np.float64),
    )


def fit_temperature_scaling(
    gt_by_image: Dict[str, List[Tuple[int, List[float]]]],
    raw_dets_by_image: Dict[str, List[RawDetection]],
    iou_thr: float = 0.50,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """
    Tối ưu liên tục Temperature T trong (0.1, 5.0) bằng minimize_scalar (không chạm biên 0.50),
    khớp TP/FP tại IoU >= 0.50 với trọng số cân bằng theo ảnh.
    Trả về: (best_T, cal_metrics_before, cal_metrics_after).
    """
    preds_map = {
        img_id: [(d.class_id, d.confidence, d.box) for d in dets]
        for img_id, dets in raw_dets_by_image.items()
    }
    probs_arr, labels_arr, w_arr = _match_dets_for_calibration(gt_by_image, preds_map, iou_thr=iou_thr)
    if len(probs_arr) < 15:
        zero = compute_calibration_metrics(probs_arr, labels_arr)
        return 1.0, zero, zero

    # Vector hóa logit để minimize_scalar chạy cực nhanh
    p_clip = np.clip(probs_arr, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    w_norm = w_arr / np.sum(w_arr)

    def _weighted_nll(t: float) -> float:
        z = np.clip(logits / float(t), -30.0, 30.0)
        cal = 1.0 / (1.0 + np.exp(-z))
        cal = np.clip(cal, 1e-6, 1.0 - 1e-6)
        loss = -(labels_arr * np.log(cal) + (1.0 - labels_arr) * np.log(1.0 - cal))
        return float(np.sum(w_norm * loss))

    res = minimize_scalar(_weighted_nll, bounds=(0.12, 5.0), method="bounded", options={"xatol": 1e-3})
    best_t = round(float(res.x), 4) if res.success else 1.0

    before = compute_calibration_metrics(probs_arr, labels_arr, n_bins=15)
    cal_best = np.array([calibrate_confidence(p, best_t) for p in probs_arr], dtype=np.float64)
    after = compute_calibration_metrics(cal_best, labels_arr, n_bins=15)
    return best_t, before, after


def compute_froc(
    gt_by_image: Dict[str, List[Tuple[int, List[float]]]],
    preds_by_image: Dict[str, List[Tuple[int, float, List[float]]]],
    fp_points: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    iou_thr: float = 0.50,
) -> Dict:
    """Tính đường cong FROC (Sensitivity tại 0.25, 0.5, 1.0, 2.0, 4.0 FP/ảnh)."""
    n_imgs = max(1, len(gt_by_image))
    total_gt = sum(len(v) for v in gt_by_image.values())
    if total_gt == 0:
        return {"points": {str(fp): 0.0 for fp in fp_points}, "mean_froc": 0.0}

    all_preds = []
    for img_id, preds in preds_by_image.items():
        for cls_id, score, box in preds:
            all_preds.append((img_id, cls_id, float(score), box))
    all_preds.sort(key=lambda x: x[2], reverse=True)

    matched = {img_id: [False] * len(gts) for img_id, gts in gt_by_image.items()}
    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)

    for i, (img_id, pc, _sc, pbox) in enumerate(all_preds):
        gts = gt_by_image.get(img_id, [])
        best_iou, best_j = 0.0, -1
        for j, (gc, gbox) in enumerate(gts):
            if matched[img_id][j] or gc != pc:
                continue
            iou = compute_iou(pbox, gbox)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr and best_j >= 0:
            tp[i] = 1.0
            matched[img_id][best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    sens_curve = cum_tp / float(total_gt)
    fp_per_img = cum_fp / float(n_imgs)

    froc_pts = {}
    vals = []
    for fpp in fp_points:
        mask = fp_per_img <= fpp
        s_val = float(sens_curve[mask][-1]) if np.any(mask) else 0.0
        froc_pts[str(fpp)] = round(s_val, 4)
        vals.append(s_val)

    return {
        "points": froc_pts,
        "mean_froc": round(float(np.mean(vals)), 4),
    }


def _delong_auc_and_var(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, np.ndarray]:
    """Thuật toán DeLong chuẩn (Sun & Xu 2014) trả về (AUC, structural components V10/V01)."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return 0.5, np.zeros(len(y_true))
    # Ma trận so sánh cặp (m, n)
    diff = pos[:, None] - neg[None, :]
    psi = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
    v10 = psi.mean(axis=1)  # (m,)
    v01 = psi.mean(axis=0)  # (n,)
    auc = float(v10.mean())
    return auc, (v10, v01)


def delong_paired_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> Dict[str, float]:
    """Kiểm định DeLong ghép cặp so sánh AUROC(score_a) vs AUROC(score_b)."""
    y_true = np.asarray(y_true, dtype=int)
    if len(np.unique(y_true)) < 2 or np.sum(y_true == 1) < 2 or np.sum(y_true == 0) < 2:
        return {"auc_a": 0.0, "auc_b": 0.0, "diff": 0.0, "z": 0.0, "p_value": 1.0}
    auc_a, (v10_a, v01_a) = _delong_auc_and_var(y_true, np.asarray(score_a, dtype=np.float64))
    auc_b, (v10_b, v01_b) = _delong_auc_and_var(y_true, np.asarray(score_b, dtype=np.float64))
    m, n = len(v10_a), len(v01_a)
    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    s = s10 / float(m) + s01 / float(n)
    var_diff = float(s[0, 0] + s[1, 1] - 2.0 * s[0, 1])
    diff = auc_a - auc_b
    if var_diff <= 1e-12:
        return {"auc_a": round(auc_a, 4), "auc_b": round(auc_b, 4), "diff": round(diff, 4), "z": 0.0, "p_value": 1.0}
    z = diff / math.sqrt(var_diff)
    p = float(2.0 * norm.sf(abs(z)))
    return {"auc_a": round(auc_a, 4), "auc_b": round(auc_b, 4), "diff": round(diff, 4), "z": round(z, 3), "p_value": round(p, 5)}


def mcnemar_exact_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    """Kiểm định McNemar chính xác cho quyết định nhị phân ghép cặp cấp ảnh."""
    ca = (np.asarray(pred_a) == np.asarray(y_true))
    cb = (np.asarray(pred_b) == np.asarray(y_true))
    n10 = int(np.sum(ca & (~cb)))  # A đúng, B sai
    n01 = int(np.sum((~ca) & cb))  # A sai, B đúng
    if n10 + n01 == 0:
        return {"n_a_only_correct": 0, "n_b_only_correct": 0, "p_value": 1.0}
    p = float(binomtest(min(n10, n01), n=n10 + n01, p=0.5, alternative="two-sided").pvalue)
    return {"n_a_only_correct": n10, "n_b_only_correct": n01, "p_value": round(p, 5)}


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Hiệu chỉnh đa kiểm định Holm-Bonferroni (alpha = 0.05)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 5)
    return adjusted


def evaluate_predictions(
    gt_by_image: Dict[str, List[Tuple[int, List[float]]]],
    preds_rank_by_image: Dict[str, List[Tuple[int, float, List[float]]]],
    preds_op_by_image: Optional[Dict[str, List[Tuple[int, float, List[float]]]]] = None,
    preds_prob_by_image: Optional[Dict[str, List[Tuple[int, float, List[float]]]]] = None,
    num_classes: int = 9,
    iou_thresholds: Optional[List[float]] = None,
    conf_eval_thr: Optional[float] = 0.25,
    match_iou_thr: float = 0.50,
) -> Dict:
    """
    Tính trọn bộ chỉ số Lesion-level & Image-level:
      - Lesion-level: mAP@50, mAP@50:95, per-class AP50, FROC, Precision/Recall/F1 (ở IoU >= match_iou_thr).
      - Image-level: AUROC, AUPRC (từ `max(unthresholded calibrated_prob)`), Sensitivity, Specificity,
        PPV, NPV, Normal FPR tại điểm vận hành, Youden J, và ngưỡng Sensitivity >= 90%.
      - Out-of-Sample Calibration: ECE (15 bins), Brier Score, NLL.
    """
    if iou_thresholds is None:
        iou_thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    if preds_prob_by_image is None:
        preds_prob_by_image = preds_rank_by_image

    per_class_ap50 = {}
    per_class_ap50_95 = {}
    pr_curves = {}

    for cls_id in range(num_classes):
        gt_cls_per_img = {}
        total_gt = 0
        for img_id, gts in gt_by_image.items():
            c_gts = [b for c, b in gts if c == cls_id]
            gt_cls_per_img[img_id] = c_gts
            total_gt += len(c_gts)

        if total_gt == 0:
            per_class_ap50[cls_id] = None
            per_class_ap50_95[cls_id] = None
            continue

        preds_cls = []
        for img_id, preds in preds_rank_by_image.items():
            for c, conf, box in preds:
                if c == cls_id:
                    preds_cls.append((img_id, conf, box))
        preds_cls.sort(key=lambda x: x[1], reverse=True)

        aps_at_ious = []
        for thr in iou_thresholds:
            matched = {img_id: [False] * len(boxes) for img_id, boxes in gt_cls_per_img.items()}
            tp = np.zeros(len(preds_cls), dtype=np.float32)
            fp = np.zeros(len(preds_cls), dtype=np.float32)

            for i, (img_id, _conf, pbox) in enumerate(preds_cls):
                gboxes = gt_cls_per_img.get(img_id, [])
                best_iou = 0.0
                best_j = -1
                for j, gbox in enumerate(gboxes):
                    if matched[img_id][j]:
                        continue
                    iou = compute_iou(pbox, gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_iou >= thr and best_j >= 0:
                    tp[i] = 1.0
                    matched[img_id][best_j] = True
                else:
                    fp[i] = 1.0

            if len(preds_cls) == 0:
                aps_at_ious.append(0.0)
                if abs(thr - 0.5) < 1e-4:
                    pr_curves[cls_id] = {"recall": [0.0], "precision": [0.0]}
                continue

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            rec = cum_tp / float(total_gt)
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            ap = compute_ap_from_pr(rec, prec)
            aps_at_ious.append(ap)
            if abs(thr - 0.5) < 1e-4:
                step = max(1, len(rec) // 40)
                pr_curves[cls_id] = {
                    "recall": [round(float(x), 4) for x in rec[::step]],
                    "precision": [round(float(x), 4) for x in prec[::step]],
                }

        per_class_ap50[cls_id] = round(float(aps_at_ious[0]), 4)
        per_class_ap50_95[cls_id] = round(float(np.mean(aps_at_ious)), 4)

    valid_ap50 = [v for v in per_class_ap50.values() if v is not None]
    valid_ap50_95 = [v for v in per_class_ap50_95.values() if v is not None]

    # Lesion-level Operating Point P / R / F1 (IoU >= match_iou_thr) + Image-level metrics
    tp_all, fp_all, fn_all = 0, 0, 0
    img_tp, img_fp, img_tn, img_fn = 0, 0, 0, 0
    conf_matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=int)

    img_ids_sorted = sorted(gt_by_image.keys())
    y_true_img = []
    y_score_img = []
    y_pred_img = []
    per_img_tp_fp_fn = {}

    for img_id in img_ids_sorted:
        gts = gt_by_image[img_id]
        is_abn = 1 if len(gts) > 0 else 0
        y_true_img.append(is_abn)

        # Điểm cấp ảnh KHÔNG cắt ngưỡng: max(calibrated_prob) để tính AUROC / DeLong chuẩn
        unthr_probs = [s for _c, s, _b in preds_prob_by_image.get(img_id, [])]
        y_score_img.append(max(unthr_probs) if unthr_probs else 0.0)

        if preds_op_by_image is not None:
            preds = preds_op_by_image.get(img_id, [])
        else:
            thr_v = float(conf_eval_thr if conf_eval_thr is not None else 0.25)
            preds = [(c, s, b) for c, s, b in preds_rank_by_image.get(img_id, []) if s >= thr_v]

        pred_abn = 1 if len(preds) > 0 else 0
        y_pred_img.append(pred_abn)
        if is_abn == 1 and pred_abn == 1:
            img_tp += 1
        elif is_abn == 1 and pred_abn == 0:
            img_fn += 1
        elif is_abn == 0 and pred_abn == 1:
            img_fp += 1
        else:
            img_tn += 1

        ltp, lfp, lfn = 0, 0, 0
        if len(gts) == 0:
            for c, _s, _b in preds:
                lfp += 1
                if 0 <= c < num_classes:
                    conf_matrix[num_classes, c] += 1
        else:
            matched_gt = [False] * len(gts)
            preds_sorted = sorted(preds, key=lambda x: x[1], reverse=True)
            for pc, _ps, pbox in preds_sorted:
                best_iou, best_g = 0.0, -1
                for gi, (gc, gbox) in enumerate(gts):
                    if matched_gt[gi]:
                        continue
                    iou = compute_iou(pbox, gbox)
                    if iou > best_iou:
                        best_iou, best_g = iou, gi
                if best_iou >= match_iou_thr and best_g >= 0:
                    gc = gts[best_g][0]
                    if gc == pc:
                        ltp += 1
                        matched_gt[best_g] = True
                        conf_matrix[gc, pc] += 1
                    else:
                        lfp += 1
                        conf_matrix[gc, pc] += 1
                else:
                    lfp += 1
                    if 0 <= pc < num_classes:
                        conf_matrix[num_classes, pc] += 1

            for gi, (gc, _gbox) in enumerate(gts):
                if not matched_gt[gi]:
                    lfn += 1
                    if 0 <= gc < num_classes:
                        conf_matrix[gc, num_classes] += 1

        tp_all += ltp
        fp_all += lfp
        fn_all += lfn
        per_img_tp_fp_fn[img_id] = (ltp, lfp, lfn)

    precision = tp_all / float(max(1, tp_all + fp_all))
    recall = tp_all / float(max(1, tp_all + fn_all))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    normal_imgs = img_tn + img_fp
    normal_fpr = img_fp / float(max(1, normal_imgs)) if normal_imgs > 0 else 0.0
    img_sens = img_tp / float(max(1, img_tp + img_fn))
    img_spec = img_tn / float(max(1, img_tn + img_fp))
    img_ppv = img_tp / float(max(1, img_tp + img_fp))
    img_npv = img_tn / float(max(1, img_tn + img_fn))

    yt_arr = np.asarray(y_true_img, dtype=int)
    ys_arr = np.asarray(y_score_img, dtype=np.float64)
    yp_arr = np.asarray(y_pred_img, dtype=int)

    if len(np.unique(yt_arr)) >= 2:
        img_auroc = float(roc_auc_score(yt_arr, ys_arr))
        img_auprc = float(average_precision_score(yt_arr, ys_arr))
        fpr_c, tpr_c, thr_c = roc_curve(yt_arr, ys_arr)
        youden_idx = int(np.argmax(tpr_c - fpr_c))
        youden_point = {
            "threshold": round(float(thr_c[youden_idx]), 4),
            "sensitivity": round(float(tpr_c[youden_idx]), 4),
            "specificity": round(float(1.0 - fpr_c[youden_idx]), 4),
        }
        hi_sens_idxs = np.where(tpr_c >= 0.90)[0]
        if len(hi_sens_idxs) > 0:
            hs_i = int(hi_sens_idxs[0])
            high_sens_point = {
                "threshold": round(float(thr_c[hs_i]), 4),
                "sensitivity": round(float(tpr_c[hs_i]), 4),
                "specificity": round(float(1.0 - fpr_c[hs_i]), 4),
            }
        else:
            high_sens_point = youden_point
    else:
        img_auroc, img_auprc = 0.0, 0.0
        youden_point = {"threshold": 0.0, "sensitivity": 0.0, "specificity": 0.0}
        high_sens_point = youden_point

    froc = compute_froc(gt_by_image, preds_rank_by_image, iou_thr=match_iou_thr)

    # Out-of-Sample Calibration metrics (ECE 15 bins, Brier, NLL) trên tập đang chấm
    cal_p, cal_y, _ = _match_dets_for_calibration(gt_by_image, preds_prob_by_image, iou_thr=match_iou_thr)
    cal_oos = compute_calibration_metrics(cal_p, cal_y, n_bins=15)

    return {
        "match_iou_thr": match_iou_thr,
        "mAP50": round(float(np.mean(valid_ap50)) if valid_ap50 else 0.0, 4),
        "mAP50_95": round(float(np.mean(valid_ap50_95)) if valid_ap50_95 else 0.0, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "froc": froc,
        "normal_images_count": normal_imgs,
        "normal_fpr": round(normal_fpr, 4),
        "image_level": {
            "auroc": round(img_auroc, 4),
            "auprc": round(img_auprc, 4),
            "sensitivity": round(img_sens, 4),
            "specificity": round(img_spec, 4),
            "ppv": round(img_ppv, 4),
            "npv": round(img_npv, 4),
            "youden_j_point": youden_point,
            "high_sensitivity_90_point": high_sens_point,
        },
        "calibration_oos": cal_oos,
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap50_95,
        "pr_curves": pr_curves,
        "confusion_matrix": conf_matrix.tolist(),
        # Dữ liệu nội bộ phục vụ Bootstrap / DeLong / McNemar (bị lược bỏ trước khi dump JSON)
        "_internal": {
            "img_ids": img_ids_sorted,
            "y_true_img": yt_arr,
            "y_score_img": ys_arr,
            "y_pred_img": yp_arr,
            "per_img_tp_fp_fn": per_img_tp_fp_fn,
        },
    }


def compute_bootstrap_ci_and_tests(
    gt_test: Dict[str, List[Tuple[int, List[float]]]],
    ablation_raw: Dict[str, Dict],
    rank_preds_by_method: Dict[str, Dict[str, List[Tuple[int, float, List[float]]]]],
    proposed_key: str = "Calibrated Per-Class WBF",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict:
    """
    Stratified Bootstrap B=2000 (95% CI cho F1, Image AUROC, mAP@50/FROC),
    DeLong test (AUROC), Paired Bootstrap (F1/mAP/FROC), McNemar (binary image-level),
    và hiệu chỉnh đa kiểm định Holm-Bonferroni (alpha = 0.05).
    """
    img_ids = sorted(gt_test.keys())
    normal_idx = np.array([i for i, k in enumerate(img_ids) if len(gt_test[k]) == 0], dtype=int)
    abn_idx = np.array([i for i, k in enumerate(img_ids) if len(gt_test[k]) > 0], dtype=int)
    rng = np.random.default_rng(seed)

    # Tạo sẵn 2.000 mẫu stratified bootstrap theo Normal / Abnormal
    boot_indices = []
    for _ in range(n_boot):
        s_n = rng.choice(normal_idx, size=len(normal_idx), replace=True) if len(normal_idx) > 0 else np.array([], dtype=int)
        s_a = rng.choice(abn_idx, size=len(abn_idx), replace=True) if len(abn_idx) > 0 else np.array([], dtype=int)
        boot_indices.append(np.concatenate([s_n, s_a]))

    # 1. Tính 95% CI cho từng phương pháp trên F1 và Image AUROC (B = 2000)
    ci_summary = {}
    boot_f1_store: Dict[str, np.ndarray] = {}
    for m_name, res in ablation_raw.items():
        intern = res["_internal"]
        yt = intern["y_true_img"]
        ys = intern["y_score_img"]
        triples = np.array([intern["per_img_tp_fp_fn"][k] for k in img_ids], dtype=np.float64)  # (N, 3)

        f1s = np.empty(n_boot, dtype=np.float64)
        aucs = []
        for bi, idx in enumerate(boot_indices):
            s_tp, s_fp, s_fn = triples[idx].sum(axis=0)
            p = s_tp / max(1.0, s_tp + s_fp)
            r = s_tp / max(1.0, s_tp + s_fn)
            f1s[bi] = (2.0 * p * r / max(1e-9, p + r))
            yt_b = yt[idx]
            if len(np.unique(yt_b)) >= 2:
                aucs.append(float(roc_auc_score(yt_b, ys[idx])))

        boot_f1_store[m_name] = f1s
        ci_summary[m_name] = {
            "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
            "auroc_ci95": [
                round(float(np.percentile(aucs, 2.5)), 4) if aucs else 0.0,
                round(float(np.percentile(aucs, 97.5)), 4) if aucs else 0.0,
            ],
        }

    # 2. So sánh ghép cặp Proposed vs các mô hình đơn lẻ (DeLong, Paired Bootstrap F1, McNemar) + Holm-Bonferroni
    comparisons = {}
    baselines = [k for k in ("RT-DETR-L", "YOLOv8m", "YOLO11m", "NMS Ensemble (+Cal)", "Standard WBF (+Cal)") if k in ablation_raw]
    prop_int = ablation_raw[proposed_key]["_internal"]

    raw_p_delong, raw_p_f1, raw_p_mcnemar = [], [], []
    for base_k in baselines:
        base_int = ablation_raw[base_k]["_internal"]
        dl = delong_paired_test(prop_int["y_true_img"], prop_int["y_score_img"], base_int["y_score_img"])
        mc = mcnemar_exact_test(prop_int["y_true_img"], prop_int["y_pred_img"], base_int["y_pred_img"])

        diff_f1 = boot_f1_store[proposed_key] - boot_f1_store[base_k]
        p_f1 = float(2.0 * min(np.mean(diff_f1 <= 0.0), np.mean(diff_f1 >= 0.0)))
        p_f1 = min(1.0, max(1.0 / float(n_boot), p_f1))

        comparisons[f"{proposed_key} vs {base_k}"] = {
            "delong_auroc": dl,
            "paired_bootstrap_f1": {
                "diff_mean": round(float(np.mean(diff_f1)), 4),
                "diff_ci95": [round(float(np.percentile(diff_f1, 2.5)), 4), round(float(np.percentile(diff_f1, 97.5)), 4)],
                "p_value": round(p_f1, 5),
            },
            "mcnemar_image_level": mc,
        }
        raw_p_delong.append(dl["p_value"])
        raw_p_f1.append(p_f1)
        raw_p_mcnemar.append(mc["p_value"])

    adj_dl = holm_bonferroni_adjust(raw_p_delong)
    adj_f1 = holm_bonferroni_adjust(raw_p_f1)
    adj_mc = holm_bonferroni_adjust(raw_p_mcnemar)
    for idx, base_k in enumerate(baselines):
        ck = f"{proposed_key} vs {base_k}"
        comparisons[ck]["delong_auroc"]["p_holm"] = adj_dl[idx]
        comparisons[ck]["paired_bootstrap_f1"]["p_holm"] = adj_f1[idx]
        comparisons[ck]["mcnemar_image_level"]["p_holm"] = adj_mc[idx]

    return {
        "n_bootstrap": n_boot,
        "alpha": 0.05,
        "correction": "Holm-Bonferroni",
        "method_ci95": ci_summary,
        "pairwise_vs_proposed": comparisons,
    }


def _save_prediction_cache(cache_path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with gzip.open(cache_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def _load_prediction_cache(cache_path: str) -> Dict:
    with gzip.open(cache_path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _serialize_raw_by_model(raw_by_m: Dict[str, List[RawDetection]]) -> Dict[str, List[Dict]]:
    return {
        mk: [
            {
                "class_id": d.class_id,
                "confidence": round(float(d.confidence), 6),
                "box": [round(float(x), 2) for x in d.box],
                "model_key": d.model_key,
                "model_name": d.model_name,
                "family": d.family,
            }
            for d in dets
        ]
        for mk, dets in raw_by_m.items()
    }


def _deserialize_raw_by_model(ser: Dict[str, List[Dict]]) -> Dict[str, List[RawDetection]]:
    return {
        mk: [
            RawDetection(
                class_id=int(item["class_id"]),
                confidence=float(item["confidence"]),
                box=[float(x) for x in item["box"]],
                model_key=str(item["model_key"]),
                model_name=str(item["model_name"]),
                family=str(item["family"]),
            )
            for item in dets
        ]
        for mk, dets in ser.items()
    }


def generate_plots(report: Dict, out_dir: str, class_names: Dict[int, str]):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

    # 1. Biểu đồ Ablation Study (mAP50, F1, Image AUROC, Specificity)
    ablation = report["ablation_heldout"]
    methods = list(ablation.keys())
    map50s = [ablation[m]["mAP50"] * 100 for m in methods]
    f1s = [ablation[m]["f1"] * 100 for m in methods]
    aurocs = [ablation[m]["image_level"]["auroc"] * 100 for m in methods]

    x = np.arange(len(methods))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=130)
    b1 = ax.bar(x - w, map50s, w, label="mAP@50 (%)", color="#2563eb")
    b2 = ax.bar(x, f1s, w, label="F1-Score (%)", color="#16a34a")
    b3 = ax.bar(x + w, aurocs, w, label="Image AUROC (%)", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Phần trăm (%)")
    ax.set_title("Ablation Study (IoU=0.50, Merged GT, Out-of-Sample Held-Out Test)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax.annotate(f"{hv:.1f}", (bar.get_x() + bar.get_width() / 2, hv + 1.0), ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ablation_chart.png"))
    plt.close(fig)

    # 2. Biểu đồ AP50 từng lớp: 3 Model đơn lẻ vs Calibrated Per-Class WBF
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=130)
    cids = list(range(9))
    c_labels = [class_names[c] for c in cids]
    series = [
        ("RT-DETR-L", ablation["RT-DETR-L"]["per_class_ap50"], "#8b5cf6"),
        ("YOLOv8m", ablation["YOLOv8m"]["per_class_ap50"], "#0ea5e9"),
        ("YOLO11m", ablation["YOLO11m"]["per_class_ap50"], "#10b981"),
        ("Per-Class WBF (Proposed)", ablation["Calibrated Per-Class WBF"]["per_class_ap50"], "#ef4444"),
    ]
    xc = np.arange(len(cids))
    bw = 0.2
    for idx, (lbl, ap_map, col) in enumerate(series):
        vals = [(ap_map.get(c) or ap_map.get(str(c)) or 0.0) * 100 for c in cids]
        ax.bar(xc + (idx - 1.5) * bw, vals, bw, label=lbl, color=col)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("AP@50 (%)")
    ax.set_title("So sánh AP@50 theo từng lớp bệnh lý (9 lớp VinDr-CXR — Merged GT)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "per_class_ap.png"))
    plt.close(fig)

    # 3. Confusion Matrix của Calibrated Per-Class WBF
    cm = np.array(ablation["Calibrated Per-Class WBF"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=130)
    im = ax.imshow(cm, cmap="Blues")
    tick_labels = [class_names[c] for c in range(9)] + ["Background"]
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(tick_labels, rotation=38, ha="right", fontsize=8.5)
    ax.set_yticklabels(tick_labels, fontsize=8.5)
    ax.set_xlabel("Dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thực đã gộp (Merged GT)")
    ax.set_title("Confusion Matrix — Calibrated Per-Class WBF (IoU >= 0.50)")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Đánh giá Khoa học, Calibration & Ablation 6 bước (Phase 2)")
    parser.add_argument("--data-dir", default="data/val_subset")
    parser.add_argument("--physionet-manifest", default="", help="Manifest VinDr-CXR PhysioNet Test Set (3.000 ảnh, Zero Leakage)")
    parser.add_argument("--out-dir", default="data/evaluation")
    parser.add_argument("--cache-dir", default="data/evaluation/cache")
    parser.add_argument("--preprocess-mode", choices=["clahe", "raw"], default="clahe")
    parser.add_argument("--ablate-clahe", action="store_true", help="Chạy thêm nhánh Raw vs CLAHE để kiểm chứng double-CLAHE")
    parser.add_argument("--merge-gt-iou", type=float, default=0.50)
    parser.add_argument("--exclude-demo", action="store_true", default=True)
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--update-registry", action="store_true", default=True)
    args = parser.parse_args()

    classes_meta = get_all_classes()
    class_names = {cid: classes_meta[cid]["name"] for cid in range(9)}

    # Tải danh sách ID ca demo để cô lập tuyệt đối khỏi mọi bảng số liệu (P1-01)
    demo_ids = set()
    demo_manifest = os.path.join(BASE_DIR, "data", "demo_cases", "manifest.json")
    if args.exclude_demo and os.path.exists(demo_manifest):
        with open(demo_manifest, "r", encoding="utf-8") as f:
            for item in json.load(f):
                if item.get("source_vindr_id"):
                    demo_ids.add(str(item["source_vindr_id"]))

    # Xây dựng danh sách ảnh & nhãn
    image_entries = []  # list of (stem, abs_img_path, gt_boxes_raw_or_merged, patient_id)
    is_physionet_clean = False
    overlaps_before_total = 0

    if args.physionet_manifest and os.path.exists(args.physionet_manifest):
        is_physionet_clean = True
        with open(args.physionet_manifest, "r", encoding="utf-8") as f:
            pm = json.load(f)
        for rec in pm["records"]:
            if rec.get("file_path") and os.path.exists(rec["file_path"]):
                gts = [(int(b["class_id"]), [float(v) for v in b["box"]]) for b in rec.get("gt_boxes", [])]
                image_entries.append((str(rec["image_id"]), rec["file_path"], gts, str(rec.get("patient_id", rec["image_id"]))))
        dataset_label = pm.get("dataset", "VinDr-CXR Official PhysioNet Test Set")
    else:
        img_dir = os.path.join(args.data_dir, "images")
        lbl_dir = os.path.join(args.data_dir, "labels")
        if not os.path.isdir(img_dir):
            print(f"Không tìm thấy thư mục dữ liệu: {img_dir}.")
            return
        for fname in sorted(os.listdir(img_dir)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".dcm", ".dicom")):
                continue
            stem = os.path.splitext(fname)[0]
            if stem in demo_ids:
                continue  # Cô lập hoàn toàn 6 ca Demo
            fpath = os.path.join(img_dir, fname)
            lpath = os.path.join(lbl_dir, f"{stem}.txt")
            image_entries.append((stem, fpath, lpath, stem))
        dataset_label = f"Dev/Diagnostic Subset ({args.data_dir}) — Merged Multi-Reader GT, Demo Cases Excluded"

    print(f"[Eval] Tập đánh giá: {dataset_label} ({len(image_entries)} ảnh, demo excluded={len(demo_ids)})")
    if not image_entries:
        return

    def _run_or_load_cache(prep_mode: str):
        nonlocal overlaps_before_total
        tag = "physionet" if is_physionet_clean else os.path.basename(os.path.normpath(args.data_dir))
        cache_file = os.path.join(args.cache_dir, f"preds_{tag}_{prep_mode}_conf001.json.gz")

        if args.reuse_cache and os.path.exists(cache_file):
            print(f"[Eval] Đọc prediction cache từ {cache_file}...")
            c = _load_prediction_cache(cache_file)
            gt_all = {k: [(int(ci), [float(x) for x in bx]) for ci, bx in v] for k, v in c["gt_all"].items()}
            dims_all = {k: (int(v[0]), int(v[1])) for k, v in c["dims_all"].items()}
            raw_all = {k: _deserialize_raw_by_model(v) for k, v in c["raw_all"].items()}
            return gt_all, dims_all, raw_all, c["perf_meta"]

        if not ENGINE.is_ready:
            ENGINE.load_models()

        gt_all: Dict[str, List[Tuple[int, List[float]]]] = {}
        dims_all: Dict[str, Tuple[int, int]] = {}
        raw_all: Dict[str, Dict[str, List[RawDetection]]] = {}
        latencies, vram_alloc_peaks, vram_res_peaks = [], [], []
        ov_before = 0

        t0 = time.perf_counter()
        for idx, (stem, fpath, gt_src, _pid) in enumerate(image_entries, start=1):
            prep = preprocess_medical_image(fpath, apply_clahe=(prep_mode == "clahe"))
            h, w = prep.original_rgb.shape[:2]
            dims_all[stem] = (w, h)

            if isinstance(gt_src, str):
                unmerged = load_gt_boxes(gt_src, w, h, merge_iou_thr=None)
                ov, _ = count_same_class_overlaps(unmerged, iou_thr=args.merge_gt_iou)
                ov_before += ov
                gt_all[stem] = load_gt_boxes(gt_src, w, h, merge_iou_thr=args.merge_gt_iou)
            else:
                gt_all[stem] = gt_src

            # Phase 2 (P2-01): Chạy suy luận ở raw_conf_thr=0.01 để không mất hộp khi T > 1
            raw_by_m, perf = ENGINE.run_inference(prep, deep_mode=True, tta_hflip=False, raw_conf_thr=0.01)
            raw_all[stem] = raw_by_m
            latencies.append(perf["latency_ms"])
            vram_alloc_peaks.append(perf["vram_peak_mb"])
            vram_res_peaks.append(perf.get("vram_reserved_peak_mb", 0.0))
            if idx % 25 == 0 or idx == len(image_entries):
                print(
                    f"  [{prep_mode}] {idx}/{len(image_entries)} ảnh | TB {np.mean(latencies):.0f} ms/ảnh "
                    f"| Peak Alloc {max(vram_alloc_peaks):.0f} MB | Peak Reserved {max(vram_res_peaks):.0f} MB"
                )

        assert_zero_overlap(gt_all, iou_thr=args.merge_gt_iou)
        overlaps_before_total = ov_before
        perf_meta = {
            "eval_runtime_sec": round(time.perf_counter() - t0, 1),
            "mean_latency_ms": round(float(np.mean(latencies)), 1),
            "std_latency_ms": round(float(np.std(latencies, ddof=1)) if len(latencies) > 1 else 0.0, 1),
            "peak_vram_mb": round(float(max(vram_alloc_peaks)), 1),
            "peak_vram_reserved_mb": round(float(max(vram_res_peaks)), 1),
            "gt_overlaps_before_merge": ov_before,
            "gt_overlaps_after_merge": 0,
        }
        _save_prediction_cache(cache_file, {
            "gt_all": gt_all,
            "dims_all": dims_all,
            "raw_all": {k: _serialize_raw_by_model(v) for k, v in raw_all.items()},
            "perf_meta": perf_meta,
        })
        return gt_all, dims_all, raw_all, perf_meta

    gt_all, dims_all, raw_all, perf_meta = _run_or_load_cache(args.preprocess_mode)

    # Chia tách phân tầng theo nhóm (StratifiedGroupKFold theo PatientID / image_id)
    stems_all = sorted(gt_all.keys())
    img_labels = {s: [c for c, _b in gt_all[s]] for s in stems_all}
    pid_map = {e[0]: e[3] for e in image_entries}
    cal_list, test_list = stratified_group_split(stems_all, img_labels, pid_map, val_ratio=0.50, seed=42)
    cal_ids, test_ids = set(cal_list), set(test_list)
    gt_cal = {k: gt_all[k] for k in cal_ids}
    gt_test = {k: gt_all[k] for k in test_ids}
    print(f"[Eval] StratifiedGroupKFold: Calibration={len(cal_ids)} ảnh | Held-Out Test={len(test_ids)} ảnh")

    # Bước 1: Fit Temperature Scaling liên tục (bounds=(0.12, 5.0), IoU=0.50) & học trọng số AP trên Calibration Split
    reg = load_registry(reload=True)
    model_keys = list(reg.get("models", {}).keys())
    calibration_report = {}
    per_model_cal_ap = {}

    for m_key in model_keys:
        cal_raw_m = {k: raw_all[k].get(m_key, []) for k in cal_ids}
        best_t, cal_before, cal_after = fit_temperature_scaling(gt_cal, cal_raw_m, iou_thr=0.50)

        # Đo Out-of-Sample Calibration (ECE 15 bins, Brier, NLL) trên Held-Out Test!
        test_raw_preds = {k: [(d.class_id, d.confidence, d.box) for d in raw_all[k].get(m_key, [])] for k in test_ids}
        test_cal_preds = {k: [(d.class_id, calibrate_confidence(d.confidence, best_t), d.box) for d in raw_all[k].get(m_key, [])] for k in test_ids}
        tp_b, ty_b, _ = _match_dets_for_calibration(gt_test, test_raw_preds, iou_thr=0.50)
        tp_a, ty_a, _ = _match_dets_for_calibration(gt_test, test_cal_preds, iou_thr=0.50)
        oos_before = compute_calibration_metrics(tp_b, ty_b, n_bins=15)
        oos_after = compute_calibration_metrics(tp_a, ty_a, n_bins=15)

        calibration_report[m_key] = {
            "temperature": best_t,
            "ece_before": oos_before["ece"],      # Mặc định hiển thị Out-of-Sample Test ECE!
            "ece_after": oos_after["ece"],
            "test_oos_before": oos_before,
            "test_oos_after": oos_after,
            "cal_insample_before": cal_before,
            "cal_insample_after": cal_after,
        }
        reg["models"][m_key]["temperature"] = best_t

        preds_cal = {k: [(d.class_id, d.confidence, d.box) for d in cal_raw_m[k]] for k in cal_ids}
        m_eval = evaluate_predictions(gt_cal, preds_cal, match_iou_thr=0.50)
        per_model_cal_ap[m_key] = m_eval["per_class_ap50"]
        print(
            f"  [Calibrate] {m_key}: T={best_t:.4f} | Test OOS ECE {oos_before['ece']:.4f} -> {oos_after['ece']:.4f} "
            f"| Brier {oos_before['brier']:.4f} -> {oos_after['brier']:.4f}"
        )

    for cid in range(9):
        aps = [max(0.05, float(per_model_cal_ap[mk].get(cid) or 0.15)) for mk in model_keys]
        mean_ap = float(np.mean(aps))
        for mk, ap_v in zip(model_keys, aps):
            w_cls = round(max(0.60, min(1.50, ap_v / max(mean_ap, 1e-4))), 3)
            reg["models"][mk].setdefault("class_weights", {})[cid] = w_cls

    reg["calibration_status"] = (
        f"calibrated_physionet ({len(cal_ids)} cal / {len(test_ids)} test)"
        if is_physionet_clean
        else f"calibrated_dev_merged_gt ({len(cal_ids)} cal / {len(test_ids)} test, demo excluded)"
    )
    if args.update_registry:
        save_registry(reg)
        print("[Eval] Đã cập nhật model/registry.yaml với Temperature liên tục & Per-Class WBF Weights!")

    # Bước 2: Ma trận Ablation 6 Bước Không Nhiễu trên Held-Out Test Split (IoU=0.50)
    per_class_thr = {int(k): float(v) for k, v in reg.get("per_class_thresholds", {}).items()}

    def _eval_single(m_key: str, use_cal: bool, use_per_class_thr: bool = False, match_iou: float = 0.50):
        temp = float(reg["models"][m_key]["temperature"]) if use_cal else 1.0
        rank_preds, op_preds = {}, {}
        for k in test_ids:
            items = []
            for d in raw_all[k].get(m_key, []):
                s = calibrate_confidence(d.confidence, temp) if use_cal else float(d.confidence)
                items.append((d.class_id, s, d.box))
            rank_preds[k] = items
            if use_per_class_thr:
                op_preds[k] = [(c, s, b) for c, s, b in items if s >= per_class_thr.get(c, 0.25)]
            else:
                op_preds[k] = [(c, s, b) for c, s, b in items if s >= 0.25]
        return evaluate_predictions(gt_test, rank_preds, preds_op_by_image=op_preds, preds_prob_by_image=rank_preds, match_iou_thr=match_iou), rank_preds

    def _eval_ens(mode: str, use_cal: bool, cons_flt: bool, use_per_class_thr: bool = False, match_iou: float = 0.50):
        rank_preds, prob_preds, op_preds = {}, {}, {}
        for k in test_ids:
            w, h = dims_all[k]
            out = fuse_detections(
                raw_all[k], orig_w=w, orig_h=h, mode=mode,
                user_conf_override=None if use_per_class_thr else 0.25,
                use_calibration=use_cal, apply_consensus_filter=cons_flt,
                skip_box_thr=0.01, eval_mode=True,
            )
            rank_preds[k] = [(f.class_id, f.ranking_score, f.box) for f in out.findings]
            prob_preds[k] = [(f.class_id, f.calibrated_prob, f.box) for f in out.findings]
            if use_per_class_thr:
                op_preds[k] = [(f.class_id, f.ranking_score, f.box) for f in out.findings if f.passes_operating_point]
            else:
                op_preds[k] = [(f.class_id, f.ranking_score, f.box) for f in out.findings if f.passes_operating_point]
        return evaluate_predictions(gt_test, rank_preds, preds_op_by_image=op_preds, preds_prob_by_image=prob_preds, match_iou_thr=match_iou), rank_preds

    # Chạy bộ Ablation chuẩn (ngưỡng đồng nhất 0.25, IoU=0.50)
    ablation_raw = {}
    rank_store = {}
    specs = [
        ("RT-DETR-L", lambda: _eval_single("rtdetr_l", use_cal=False)),
        ("YOLOv8m", lambda: _eval_single("yolov8m", use_cal=False)),
        ("YOLO11m", lambda: _eval_single("yolo11m", use_cal=False)),
        ("RT-DETR-L (+Cal)", lambda: _eval_single("rtdetr_l", use_cal=True)),
        ("YOLOv8m (+Cal)", lambda: _eval_single("yolov8m", use_cal=True)),
        ("YOLO11m (+Cal)", lambda: _eval_single("yolo11m", use_cal=True)),
        ("NMS Ensemble (+Cal)", lambda: _eval_ens("nms", use_cal=True, cons_flt=False)),
        ("Standard WBF (+Cal)", lambda: _eval_ens("standard_wbf", use_cal=True, cons_flt=False)),
        ("Per-Class WBF (+Cal, no cons)", lambda: _eval_ens("per_class_wbf", use_cal=True, cons_flt=False)),
        ("Calibrated Per-Class WBF", lambda: _eval_ens("per_class_wbf", use_cal=True, cons_flt=True)),
    ]
    for name, fn in specs:
        res, rp = fn()
        ablation_raw[name] = res
        rank_store[name] = rp

    # Song song: Điểm vận hành lâm sàng (`per_class_thresholds` 0.20..0.30) & Độ nhạy IoU=0.45
    clinical_op_proposed, _ = _eval_ens("per_class_wbf", use_cal=True, cons_flt=True, use_per_class_thr=True, match_iou=0.50)
    iou45_proposed, _ = _eval_ens("per_class_wbf", use_cal=True, cons_flt=True, use_per_class_thr=False, match_iou=0.45)

    # Kiểm định thống kê Bootstrap B=2000 + DeLong + McNemar + Holm-Bonferroni
    stats_tests = compute_bootstrap_ci_and_tests(
        gt_test=gt_test,
        ablation_raw=ablation_raw,
        rank_preds_by_method=rank_store,
        proposed_key="Calibrated Per-Class WBF",
        n_boot=args.bootstrap,
    )

    # Tùy chọn Ablation Raw vs CLAHE (kiểm chứng trực tiếp best1..3.pt trên ảnh Raw vs CLAHE!)
    raw_vs_clahe_report = None
    if args.ablate_clahe:
        other_mode = "raw" if args.preprocess_mode == "clahe" else "clahe"
        _, dims_o, raw_o, _ = _run_or_load_cache(other_mode)
        raw_vs_clahe_report = {"primary_mode": args.preprocess_mode, "comparison_mode": other_mode, "models": {}}
        for mk in model_keys:
            preds_o = {k: [(d.class_id, d.confidence, d.box) for d in raw_o[k].get(mk, [])] for k in test_ids}
            ev_o = evaluate_predictions(gt_test, preds_o, match_iou_thr=0.50)
            ev_p = ablation_raw[reg["models"][mk]["display_name"]]
            raw_vs_clahe_report["models"][mk] = {
                f"{args.preprocess_mode}_mAP50": ev_p["mAP50"],
                f"{other_mode}_mAP50": ev_o["mAP50"],
                f"{args.preprocess_mode}_auroc": ev_p["image_level"]["auroc"],
                f"{other_mode}_auroc": ev_o["image_level"]["auroc"],
            }

    # Lược bỏ trường `_internal` trước khi xuất JSON
    ablation_clean = {k: {fk: fv for fk, fv in v.items() if fk != "_internal"} for k, v in ablation_raw.items()}
    clinical_op_clean = {fk: fv for fk, fv in clinical_op_proposed.items() if fk != "_internal"}
    iou45_clean = {fk: fv for fk, fv in iou45_proposed.items() if fk != "_internal"}

    print("\n================ ABLATION STUDY (HELD-OUT TEST, IoU=0.50, MERGED GT) ================")
    for name, m in ablation_clean.items():
        print(
            f"  {name:30s} | mAP50: {m['mAP50']:.4f} | F1: {m['f1']:.4f} | FROC: {m['froc']['mean_froc']:.4f} "
            f"| AUROC: {m['image_level']['auroc']:.4f} | FPR: {m['normal_fpr']:.4f} | OOS ECE: {m['calibration_oos']['ece']:.4f}"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    report = {
        "dataset": dataset_label,
        "zero_train_leakage_verified": is_physionet_clean,
        "leakage_disclaimer": (
            "Đánh giá sạch trên VinDr-CXR Official PhysioNet Test Set (0% trùng train)."
            if is_physionet_clean
            else "LƯU Ý KHOA HỌC: Đây là tập phát triển/chẩn đoán nội bộ đã gộp GT đa bác sĩ & cô lập ca Demo; báo cáo khoa học chính thức phải dùng VinDr-CXR PhysioNet Test Set (3.000 ảnh) và External Validation."
        ),
        "preprocess_mode": args.preprocess_mode,
        "gt_merge_iou_thr": args.merge_gt_iou,
        "total_images": len(stems_all),
        "demo_cases_excluded": len(demo_ids),
        "calibration_split_size": len(cal_ids),
        "heldout_test_split_size": len(test_ids),
        "normal_images_in_test": ablation_clean["Calibrated Per-Class WBF"]["normal_images_count"],
        **perf_meta,
        "calibration": calibration_report,
        "ablation_heldout": ablation_clean,
        "proposed_clinical_per_class_thresholds": clinical_op_clean,
        "proposed_sensitivity_iou45": iou45_clean,
        "statistical_tests": stats_tests,
        "raw_vs_clahe_ablation": raw_vs_clahe_report,
        "class_names": class_names,
    }

    report_path = os.path.join(args.out_dir, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    generate_plots(report, args.out_dir, class_names)
    static_plots = os.path.join(BASE_DIR, "static", "eval_plots")
    os.makedirs(static_plots, exist_ok=True)
    for p_name in ("ablation_chart.png", "per_class_ap.png", "confusion_matrix.png"):
        src = os.path.join(args.out_dir, p_name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(static_plots, p_name))

    print(f"\n[Eval] Hoàn tất! Báo cáo & biểu đồ lưu tại {args.out_dir} và static/eval_plots/")


if __name__ == "__main__":
    main()

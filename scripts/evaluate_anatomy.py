"""
Phase 3 (P3-04): Đánh giá định lượng phân vùng giải phẫu PSPNet (Phổi Trái/Phải) & Chỉ số Tim-Ngực (CTR):
  1. External Lung Segmentation trên Montgomery County (138 ảnh PA + Manual Masks, 0% trùng VinDr-CXR):
     - So sánh trực tiếp Aspect-Preserving Letterbox 512x512 (P3-04) vs Legacy Direct Stretch Resize 512x512
     - Báo cáo Dice, IoU kèm Stratified/Bootstrap 95% CI (B=2000) cho Phổi Trái, Phổi Phải, Toàn phổi
     - Báo cáo tỉ lệ đo CTR hợp lệ và phân bố CTR trên tập Montgomery.
  2. Đối chiếu nhất quán CTR (ngưỡng PA = 0.50 thống nhất từ config.yaml) với nhãn Cardiomegaly (class_id=1)
     trên tập VinDr dev/diagnostic (`data/val_subset`, đã loại trừ 6 ca demo & gộp GT):
     - CTR mean ± std (Cardiomegaly+ vs Cardiomegaly-), kiểm định Mann-Whitney U
     - Image-level AUROC (95% CI) của chỉ số CTR thuần túy cho Cardiomegaly
     - Sensitivity, Specificity, PPV, NPV, F1, Cohen's Kappa tại ngưỡng PA thống nhất (CTR > 0.50).
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.metrics import cohen_kappa_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.anatomy import ANATOMY_ANALYZER, get_ctr_thresholds
from core.inference import ENGINE
from core.preprocess import preprocess_medical_image
from scripts.evaluate import load_gt_boxes


def _binary_dice_iou(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    p = pred.astype(bool)
    g = gt.astype(bool)
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    denom = float(p.sum() + g.sum())
    dice = (2.0 * inter / denom) if denom > 0 else 0.0
    iou = (inter / union) if union > 0 else 0.0
    return dice, iou


def _bootstrap_ci(values: List[float], n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 4),
        "ci95_low": round(float(np.percentile(means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(means, 97.5)), 4),
    }


def _bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    if len(np.unique(y_true)) < 2:
        return {"auroc": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    base = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, y_score[idx])))
    return {
        "auroc": round(base, 4),
        "ci95_low": round(float(np.percentile(aucs, 2.5)) if aucs else base, 4),
        "ci95_high": round(float(np.percentile(aucs, 97.5)) if aucs else base, 4),
    }


def _segment_legacy_stretch(original_rgb: np.ndarray, use_cuda: bool = True) -> Dict[str, np.ndarray]:
    """Đối chứng ablation: resize kéo giãn thẳng (512, 512) không giữ tỉ lệ như phiên bản trước P3-04."""
    import torch

    if not ANATOMY_ANALYZER._ensure_loaded():
        return {}
    orig_h, orig_w = original_rgb.shape[:2]
    device = torch.device("cuda:0" if (use_cuda and torch.cuda.is_available()) else "cpu")
    gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    img_norm = (2.0 * (gray / 255.0) - 1.0) * 1024.0
    img_512 = cv2.resize(img_norm, (512, 512), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(img_512)[None, None, ...].to(device)
    try:
        ANATOMY_ANALYZER._model.to(device)
        with torch.inference_mode():
            probs = torch.sigmoid(ANATOMY_ANALYZER._model(tensor))[0].detach().cpu().numpy()
        targets = list(ANATOMY_ANALYZER._model.targets)
        out = {}
        for k, t_name in (("left_lung", "Left Lung"), ("right_lung", "Right Lung"), ("heart", "Heart")):
            if t_name in targets:
                idx = targets.index(t_name)
                m_512 = (probs[idx] > 0.5).astype(np.uint8)
                out[k] = cv2.resize(m_512, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0
        return out
    finally:
        ANATOMY_ANALYZER._model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_montgomery_anatomy(
    montgomery_dir: str,
    use_cuda: bool = True,
    max_images: int = 0,
    compare_legacy_stretch: bool = True,
) -> Dict:
    img_dir = os.path.join(montgomery_dir, "CXR_png")
    left_dir = os.path.join(montgomery_dir, "ManualMask", "leftMask")
    right_dir = os.path.join(montgomery_dir, "ManualMask", "rightMask")

    if not os.path.isdir(img_dir):
        return {"status": "dataset_not_found", "expected_dir": img_dir}

    files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(".png")])
    if max_images > 0:
        files = files[:max_images]

    t0 = time.perf_counter()
    dice_l, iou_l, dice_r, iou_r, dice_b, iou_b = [], [], [], [], [], []
    leg_dice_b, leg_iou_b = [], []
    ctr_vals = []
    aspect_ratios = []

    for idx, fn in enumerate(files, start=1):
        fpath = os.path.join(img_dir, fn)
        lp = os.path.join(left_dir, fn)
        rp = os.path.join(right_dir, fn)
        if not (os.path.exists(lp) and os.path.exists(rp)):
            continue

        bgr = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        oh, ow = orig_rgb.shape[:2]
        aspect_ratios.append(round(float(ow) / float(max(1, oh)), 3))

        # Đọc mask GT và giảm về tối đa 1024px (giữ nguyên tỉ lệ) để so khớp nhanh, tránh ngốn 2GB RAM trên ảnh 20MP
        gt_l_raw = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
        gt_r_raw = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
        if gt_l_raw is None or gt_r_raw is None:
            continue
        if max(oh, ow) > 1024:
            sc = 1024.0 / float(max(oh, ow))
            ew, eh = int(round(ow * sc)), int(round(oh * sc))
            orig_rgb = cv2.resize(orig_rgb, (ew, eh), interpolation=cv2.INTER_AREA)
            gt_l = cv2.resize(gt_l_raw, (ew, eh), interpolation=cv2.INTER_NEAREST) > 127
            gt_r = cv2.resize(gt_r_raw, (ew, eh), interpolation=cv2.INTER_NEAREST) > 127
            ow, oh = ew, eh
        else:
            gt_l = gt_l_raw > 127
            gt_r = gt_r_raw > 127

        gt_l_cx = float(np.mean(np.where(gt_l)[1])) if np.any(gt_l) else 0.0
        gt_r_cx = float(np.mean(np.where(gt_r)[1])) if np.any(gt_r) else float(ow)
        if gt_l_cx < gt_r_cx:
            gt_right, gt_left = gt_l, gt_r
        else:
            gt_left, gt_right = gt_l, gt_r
        gt_both = gt_left | gt_right

        anat = ANATOMY_ANALYZER.segment_and_measure(orig_rgb, view_position="PA", use_cuda=use_cuda)
        masks = anat.get("masks", {})
        if "left_lung" in masks and "right_lung" in masks:
            pl, pr = masks["left_lung"], masks["right_lung"]
            dl, il = _binary_dice_iou(pl, gt_left)
            dr, ir = _binary_dice_iou(pr, gt_right)
            db, ib = _binary_dice_iou(pl | pr, gt_both)
            dice_l.append(dl); iou_l.append(il)
            dice_r.append(dr); iou_r.append(ir)
            dice_b.append(db); iou_b.append(ib)

        if anat.get("ctr_ratio") is not None:
            ctr_vals.append(float(anat["ctr_ratio"]))

        if compare_legacy_stretch:
            leg_masks = _segment_legacy_stretch(orig_rgb, use_cuda=use_cuda)
            if "left_lung" in leg_masks and "right_lung" in leg_masks:
                ldb, lib = _binary_dice_iou(leg_masks["left_lung"] | leg_masks["right_lung"], gt_both)
                leg_dice_b.append(ldb); leg_iou_b.append(lib)

        if idx % 30 == 0 or idx == len(files):
            print(
                f"  [Anatomy Montgomery] {idx}/{len(files)} ảnh | Letterbox Lung Dice={np.mean(dice_b):.4f}"
                + (f" vs Legacy Stretch={np.mean(leg_dice_b):.4f}" if leg_dice_b else ""),
                flush=True,
            )

    res = {
        "dataset": "Montgomery County Chest X-ray Set (138 PA images, 0% VinDr overlap)",
        "evaluated_images": len(dice_b),
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "non_square_image_ratio": round(float(np.mean([abs(ar - 1.0) > 0.02 for ar in aspect_ratios])), 4) if aspect_ratios else 0.0,
        "letterbox_aspect_preserving": {
            "left_lung_dice": _bootstrap_ci(dice_l),
            "left_lung_iou": _bootstrap_ci(iou_l),
            "right_lung_dice": _bootstrap_ci(dice_r),
            "right_lung_iou": _bootstrap_ci(iou_r),
            "combined_lung_dice": _bootstrap_ci(dice_b),
            "combined_lung_iou": _bootstrap_ci(iou_b),
        },
        "ctr_summary": {
            "valid_count": len(ctr_vals),
            "valid_rate": round(len(ctr_vals) / float(max(1, len(dice_b))), 4),
            "mean": round(float(np.mean(ctr_vals)), 4) if ctr_vals else None,
            "std": round(float(np.std(ctr_vals, ddof=1)), 4) if len(ctr_vals) > 1 else None,
            "median": round(float(np.median(ctr_vals)), 4) if ctr_vals else None,
            "pct_above_pa_threshold": round(float(np.mean(np.array(ctr_vals) > get_ctr_thresholds()[0])), 4) if ctr_vals else None,
        },
    }
    if leg_dice_b:
        res["legacy_direct_stretch_ablation"] = {
            "combined_lung_dice": _bootstrap_ci(leg_dice_b),
            "combined_lung_iou": _bootstrap_ci(leg_iou_b),
            "delta_dice_letterbox_minus_stretch": round(float(np.mean(dice_b) - np.mean(leg_dice_b)), 4),
            "delta_iou_letterbox_minus_stretch": round(float(np.mean(iou_b) - np.mean(leg_iou_b)), 4),
        }
    return res


def evaluate_ctr_vs_vindr_cardiomegaly(data_dir: str, use_cuda: bool = True, max_images: int = 0) -> Dict:
    img_dir = os.path.join(data_dir, "images")
    lbl_dir = os.path.join(data_dir, "labels")
    if not os.path.isdir(img_dir):
        return {"status": "dataset_not_found", "expected_dir": img_dir}

    demo_ids = set()
    demo_manifest = os.path.join(BASE_DIR, "data", "demo_cases", "manifest.json")
    if os.path.exists(demo_manifest):
        with open(demo_manifest, "r", encoding="utf-8") as f:
            for item in json.load(f):
                if item.get("source_vindr_id"):
                    demo_ids.add(str(item["source_vindr_id"]))

    files = []
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".dcm")):
            continue
        stem = os.path.splitext(fn)[0]
        if stem in demo_ids:
            continue
        files.append((stem, os.path.join(img_dir, fn), os.path.join(lbl_dir, f"{stem}.txt")))
    if max_images > 0:
        files = files[:max_images]

    pa_thr, ap_thr = get_ctr_thresholds()
    t0 = time.perf_counter()
    y_true, ctr_scores, y_pred = [], [], []
    invalid_ctr = 0

    for idx, (stem, fpath, lpath) in enumerate(files, start=1):
        bgr = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        oh, ow = orig_rgb.shape[:2]
        gts = load_gt_boxes(lpath, ow, oh, merge_iou_thr=0.50)
        has_cardio = 1 if any(c == 1 for c, _b in gts) else 0

        anat = ANATOMY_ANALYZER.segment_and_measure(orig_rgb, view_position="PA", use_cuda=use_cuda)
        ctr = anat.get("ctr_ratio")
        if ctr is None:
            invalid_ctr += 1
            continue
        y_true.append(has_cardio)
        ctr_scores.append(float(ctr))
        y_pred.append(1 if float(ctr) > pa_thr else 0)

        if idx % 50 == 0 or idx == len(files):
            print(f"  [CTR vs VinDr Cardiomegaly] {idx}/{len(files)} ảnh...", flush=True)

    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(ctr_scores, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=int)

    pos_ctrs = ys[yt == 1]
    neg_ctrs = ys[yt == 0]
    mw_p = float(mannwhitneyu(pos_ctrs, neg_ctrs, alternative="greater").pvalue) if (len(pos_ctrs) >= 2 and len(neg_ctrs) >= 2) else 1.0

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))

    sens = tp / float(max(1, tp + fn))
    spec = tn / float(max(1, tn + fp))
    ppv = tp / float(max(1, tp + fp))
    npv = tn / float(max(1, tn + fn))
    acc = (tp + tn) / float(max(1, len(yt)))
    f1 = 2.0 * ppv * sens / max(1e-9, ppv + sens)
    kappa = float(cohen_kappa_score(yt, yp)) if len(np.unique(yt)) >= 2 else 0.0

    return {
        "dataset": f"VinDr Dev/Diagnostic Subset ({data_dir}, demo_cases excluded={len(demo_ids)}, merged GT IoU>=0.50)",
        "total_images_checked": len(files),
        "valid_ctr_images": int(len(yt)),
        "invalid_ctr_images": int(invalid_ctr),
        "ctr_valid_rate": round(len(yt) / float(max(1, len(files))), 4),
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "unified_thresholds": {"pa_threshold": pa_thr, "ap_threshold": ap_thr},
        "cardiomegaly_positive_count": int(len(pos_ctrs)),
        "cardiomegaly_negative_count": int(len(neg_ctrs)),
        "ctr_cardiomegaly_pos_mean": round(float(np.mean(pos_ctrs)), 4) if len(pos_ctrs) else None,
        "ctr_cardiomegaly_pos_std": round(float(np.std(pos_ctrs, ddof=1)), 4) if len(pos_ctrs) > 1 else None,
        "ctr_cardiomegaly_neg_mean": round(float(np.mean(neg_ctrs)), 4) if len(neg_ctrs) else None,
        "ctr_cardiomegaly_neg_std": round(float(np.std(neg_ctrs, ddof=1)), 4) if len(neg_ctrs) > 1 else None,
        "mann_whitney_u_pvalue": float(f"{mw_p:.3e}"),
        "ctr_auroc_for_cardiomegaly": _bootstrap_auc_ci(yt, ys),
        "consistency_at_pa_threshold": {
            "threshold": pa_thr,
            "accuracy": round(acc, 4),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "ppv": round(ppv, 4),
            "npv": round(npv, 4),
            "f1": round(f1, 4),
            "cohen_kappa": round(kappa, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Đánh giá định lượng PSPNet & CTR (Phase 3 P3-04)")
    parser.add_argument("--montgomery-dir", default="data/external/montgomery/MontgomerySet")
    parser.add_argument("--vindr-dir", default="data/val_subset")
    parser.add_argument("--out-path", default="data/evaluation/anatomy_report.json")
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()

    use_cuda = ENGINE.use_cuda
    pa_thr, ap_thr = get_ctr_thresholds()
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pspnet_preprocess": "aspect_preserving_square_letterbox_512",
        "heart_width_method": "largest_component_robust_row_p95",
        "unified_ctr_thresholds": {"pa_threshold": pa_thr, "ap_threshold": ap_thr},
        "montgomery_external_lung_segmentation": evaluate_montgomery_anatomy(
            args.montgomery_dir, use_cuda=use_cuda, max_images=args.max_images, compare_legacy_stretch=True
        ),
        "vindr_ctr_cardiomegaly_consistency": evaluate_ctr_vs_vindr_cardiomegaly(
            args.vindr_dir, use_cuda=use_cuda, max_images=args.max_images
        ),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[Anatomy Eval] Hoàn tất! Báo cáo lưu tại {args.out_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

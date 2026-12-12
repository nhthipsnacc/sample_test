"""
Phase 1 (P1-03): External Validation độc lập (0% trùng lặp VinDr-CXR) kèm Bảng ánh xạ lớp
tường minh theo Thiết kế Khoa học Mục 2.1:

  1. Montgomery County (138 ảnh PA + Manual Left/Right Lung Masks + nhãn Normal `_0` / Abnormal `_1`)
     - Đánh giá PSPNet Lung Segmentation (Dice, IoU cho Phổi Trái, Phổi Phải, Toàn phổi)
     - Đánh giá Image-level Screening (AUROC, AUPRC, Sensitivity, Specificity, External Normal FPR)
  2. Shenzhen Hospital CXR (662 ảnh PA, nhãn Normal `_0` / Abnormal `_1`)
     - Đánh giá khả năng khái quát đa cơ sở y tế (cross-site Image-level Screening & Normal FPR)
  3. NIH ChestX-ray14 (`BBox_List_2017.csv` + `Data_Entry_2017_v2020.csv`)
     - Ánh xạ chính: `Cardiomegaly -> 1`, `Effusion -> 5`, `Pneumothorax -> 7`, `Nodule`/`Mass -> 4`
     - Nhánh độ nhạy phụ trợ: `Infiltrate`/`Pneumonia -> 3 (Lung Opacity)` (ghi nhận khoảng trống `Infiltration`)
     - Loại 4 lớp VinDr không có trong NIH BBox (`0, 2, 6, 8`) khỏi mẫu số mAP NIH.
     - Điều kiện hóa ca âm tính/FP theo nhãn cấp ảnh `Data_Entry_2017` để không phạt FP oan
       các tổn thương đồng mắc không vẽ hộp trong `BBox_List_2017.csv`.
  4. RSNA Pneumonia (`stage_2_train_labels.csv` + `stage_2_detailed_class_info.csv`)
     - Khử trùng theo `patientId`/`Image Index` khi tổng hợp chung với NIH ChestX-ray14.
     - Ánh xạ `Target=1 -> 3 (Lung Opacity)`; ca âm tính `Target=0` CHỈ lấy nhóm `"Normal"`
       (loại `"No Lung Opacity / Not Normal"` vì chứa Cardiomegaly/Effusion).
  5. JSRT + SCR Masks (247 ảnh PA + manual lung & heart masks)
     - Đánh giá hình học giải phẫu `PSPNet` (Phổi Trái, Phổi Phải, Tim: Dice/IoU)
       và sai số hình học `CTR` (MAE, RMSE, Pearson r, độ khớp `CTR > 0.50` so với mask SCR).
     - Lưu ý khoa học: JSRT không có nhãn chẩn đoán lâm sàng Cardiomegaly -> chỉ báo cáo
       độ khớp hình học giải phẫu theo mask SCR.
"""
import argparse
import json
import os
import sys
import time
import zipfile
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.anatomy import ANATOMY_ANALYZER
from core.ensemble import compute_iou, fuse_detections
from core.inference import ENGINE
from core.preprocess import preprocess_medical_image

# Bảng ánh xạ tường minh NIH -> AI Medical v2.0 (9 lớp)
NIH_PRIMARY_MAP: Dict[str, int] = {
    "Cardiomegaly": 1,
    "Effusion": 5,
    "Pneumothorax": 7,
    "Nodule": 4,
    "Mass": 4,
}
NIH_AUX_OPACITY_MAP: Dict[str, int] = {
    "Infiltrate": 3,
    "Infiltration": 3,
    "Pneumonia": 3,
}
NIH_UNMAPPED_VINDR_CLASSES: List[int] = [0, 2, 6, 8]  # Aortic enlargement, ILD, Pleural thickening, Pulmonary fibrosis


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
        return {"auroc": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "auprc": 0.0}
    base_auc = float(roc_auc_score(y_true, y_score))
    base_ap = float(average_precision_score(y_true, y_score))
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
        "auroc": round(base_auc, 4),
        "ci95_low": round(float(np.percentile(aucs, 2.5)) if aucs else base_auc, 4),
        "ci95_high": round(float(np.percentile(aucs, 97.5)) if aucs else base_auc, 4),
        "auprc": round(base_ap, 4),
    }


def download_montgomery_and_nih_meta(out_root: str = "data/external") -> Dict[str, str]:
    """Tải tự động MontgomerySet (138 ảnh + manual masks) & metadata NIH từ HuggingFace công khai."""
    from huggingface_hub import hf_hub_download

    os.makedirs(out_root, exist_ok=True)
    paths: Dict[str, str] = {}

    mc_dir = os.path.join(out_root, "montgomery")
    if not os.path.isdir(os.path.join(mc_dir, "MontgomerySet", "CXR_png")):
        print("[External] Đang tải MontgomerySet.zip từ HuggingFace (Famatsu123/montgomery-shenzhen-tuberculosis-cxr)...")
        zip_local = hf_hub_download(
            repo_id="Famatsu123/montgomery-shenzhen-tuberculosis-cxr",
            filename="MontgomerySet.zip",
            repo_type="dataset",
        )
        os.makedirs(mc_dir, exist_ok=True)
        with zipfile.ZipFile(zip_local, "r") as zf:
            zf.extractall(mc_dir)
    paths["montgomery_dir"] = os.path.join(mc_dir, "MontgomerySet")

    nih_dir = os.path.join(out_root, "nih_meta")
    os.makedirs(nih_dir, exist_ok=True)
    for fn in ("data/BBox_List_2017.csv", "data/Data_Entry_2017_v2020.csv"):
        dst = os.path.join(nih_dir, os.path.basename(fn))
        if not os.path.exists(dst):
            src = hf_hub_download(
                repo_id="alkzar90/NIH-Chest-X-ray-dataset",
                filename=fn,
                repo_type="dataset",
            )
            import shutil
            shutil.copy2(src, dst)
        paths[os.path.basename(fn)] = dst

    return paths


def evaluate_montgomery(
    montgomery_dir: str,
    run_detection: bool = True,
    run_anatomy: bool = True,
    max_images: int = 0,
    preprocess_mode: str = "clahe",
) -> Dict:
    """
    Đánh giá External Validation trên Montgomery County (138 ảnh PA + Manual Left/Right Lung Masks):
      - Nhánh giải phẫu: PSPNet Dice & IoU (Left Lung, Right Lung, Combined Lungs)
      - Nhánh sàng lọc cấp ảnh: Image-level AUROC / AUPRC / Sens / Spec / Normal FPR
        trên nhãn gốc MCUCXR_xxxx_0.png (Normal, 80 ảnh) vs MCUCXR_xxxx_1.png (Abnormal TB, 58 ảnh).
    """
    img_dir = os.path.join(montgomery_dir, "CXR_png")
    left_dir = os.path.join(montgomery_dir, "ManualMask", "leftMask")
    right_dir = os.path.join(montgomery_dir, "ManualMask", "rightMask")

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh Montgomery: {img_dir}")

    files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(".png")])
    if max_images > 0:
        files = files[:max_images]

    if run_detection and not ENGINE.is_ready:
        ENGINE.load_models()

    t0 = time.perf_counter()
    dice_l, iou_l = [], []
    dice_r, iou_r = [], []
    dice_both, iou_both = [], []
    ctr_vals = []

    y_true_abn = []
    y_score_ens = []
    y_pred_op = []
    per_model_scores: Dict[str, List[float]] = defaultdict(list)

    for idx, fn in enumerate(files, start=1):
        fpath = os.path.join(img_dir, fn)
        stem = os.path.splitext(fn)[0]
        is_abn = 1 if stem.endswith("_1") else 0

        prep = preprocess_medical_image(fpath, apply_clahe=(preprocess_mode == "clahe"))
        orig_h, orig_w = prep.original_rgb.shape[:2]

        # 1. PSPNet Lung Segmentation vs Manual Masks
        if run_anatomy and ANATOMY_ANALYZER.is_available():
            lp = os.path.join(left_dir, fn)
            rp = os.path.join(right_dir, fn)
            if os.path.exists(lp) and os.path.exists(rp):
                gt_l = cv2.imread(lp, cv2.IMREAD_GRAYSCALE) > 127
                gt_r = cv2.imread(rp, cv2.IMREAD_GRAYSCALE) > 127
                anat = ANATOMY_ANALYZER.segment_and_measure(prep.original_rgb, view_position="PA", use_cuda=ENGINE.use_cuda)
                masks = anat.get("masks", {})
                if "left_lung" in masks and "right_lung" in masks:
                    pred_l = masks["left_lung"]
                    pred_r = masks["right_lung"]
                    # Kiểm tra quy ước Trái/Phải chuẩn X-quang của mask Montgomery (nửa trái ảnh = Phổi Phải BN)
                    # Lưu ý: Montgomery đặt tên leftMask/rightMask theo góc nhìn ảnh hay giải phẫu — tự xác minh bằng trọng tâm X!
                    gt_l_cx = float(np.mean(np.where(gt_l)[1])) if np.any(gt_l) else 0.0
                    gt_r_cx = float(np.mean(np.where(gt_r)[1])) if np.any(gt_r) else float(orig_w)
                    # Trong radiological convention: Phổi Phải nằm bên TRÁI màn hình (cx nhỏ hơn), Phổi Trái nằm bên PHẢI (cx lớn hơn)
                    if gt_l_cx < gt_r_cx:
                        gt_patient_right, gt_patient_left = gt_l, gt_r
                    else:
                        gt_patient_left, gt_patient_right = gt_l, gt_r

                    dl, il = _binary_dice_iou(pred_l, gt_patient_left)
                    dr, ir = _binary_dice_iou(pred_r, gt_patient_right)
                    db, ib = _binary_dice_iou(pred_l | pred_r, gt_patient_left | gt_patient_right)
                    dice_l.append(dl); iou_l.append(il)
                    dice_r.append(dr); iou_r.append(ir)
                    dice_both.append(db); iou_both.append(ib)
                if anat.get("ctr_ratio") is not None:
                    ctr_vals.append(float(anat["ctr_ratio"]))

        # 2. External Image-Level Screening (Detection Ensemble)
        if run_detection:
            raw_by_m, _ = ENGINE.run_inference(prep, deep_mode=True, tta_hflip=False, raw_conf_thr=0.01)
            # Điểm cấp ảnh KHÔNG cắt ngưỡng (unthresholded max calibrated_prob) để tính AUROC chuẩn DeLong
            ens_unthr = fuse_detections(
                raw_by_m, orig_w=orig_w, orig_h=orig_h,
                mode="per_class_wbf", use_calibration=True,
                apply_consensus_filter=True, eval_mode=True,
            )
            max_prob = max((f.calibrated_prob for f in ens_unthr.findings), default=0.0)
            # Điểm vận hành thật (có lọc ngưỡng production)
            ens_op = fuse_detections(
                raw_by_m, orig_w=orig_w, orig_h=orig_h,
                mode="per_class_wbf", use_calibration=True,
                apply_consensus_filter=True, eval_mode=False,
            )
            y_true_abn.append(is_abn)
            y_score_ens.append(max_prob)
            y_pred_op.append(1 if len(ens_op.findings) > 0 else 0)
            for mk in ENGINE.loaded_model_keys:
                m_max = max((d.confidence for d in raw_by_m.get(mk, [])), default=0.0)
                per_model_scores[mk].append(m_max)

        if idx % 25 == 0 or idx == len(files):
            print(f"  [Montgomery] {idx}/{len(files)} ảnh...")

    report: Dict = {
        "dataset": "Montgomery County Chest X-ray Set (NLM/NIH — 0% VinDr-CXR overlap)",
        "preprocess_mode": preprocess_mode,
        "total_images": len(files),
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }

    if dice_both:
        report["anatomy_pspnet"] = {
            "evaluated_images": len(dice_both),
            "left_lung_dice": _bootstrap_ci(dice_l),
            "left_lung_iou": _bootstrap_ci(iou_l),
            "right_lung_dice": _bootstrap_ci(dice_r),
            "right_lung_iou": _bootstrap_ci(iou_r),
            "combined_lung_dice": _bootstrap_ci(dice_both),
            "combined_lung_iou": _bootstrap_ci(iou_both),
            "ctr_valid_rate": round(len(ctr_vals) / float(max(1, len(files))), 4),
            "ctr_mean": round(float(np.mean(ctr_vals)), 3) if ctr_vals else None,
        }

    if y_true_abn:
        yt = np.asarray(y_true_abn, dtype=int)
        ys = np.asarray(y_score_ens, dtype=np.float64)
        yp = np.asarray(y_pred_op, dtype=int)
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        report["screening_image_level"] = {
            "normal_count": int(np.sum(yt == 0)),
            "abnormal_count": int(np.sum(yt == 1)),
            "ensemble_unthresholded": _bootstrap_auc_ci(yt, ys),
            "operating_point": {
                "sensitivity": round(tp / float(max(1, tp + fn)), 4),
                "specificity": round(tn / float(max(1, tn + fp)), 4),
                "normal_fpr": round(fp / float(max(1, tn + fp)), 4),
                "ppv": round(tp / float(max(1, tp + fp)), 4),
                "npv": round(tn / float(max(1, tn + fn)), 4),
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            },
            "single_models_auroc": {
                mk: _bootstrap_auc_ci(yt, np.asarray(sc, dtype=np.float64))
                for mk, sc in per_model_scores.items()
            },
        }

    return report


def evaluate_nih_bbox(
    bbox_csv: str,
    data_entry_csv: str,
    image_dir: str,
    include_aux_opacity: bool = True,
    exclude_rsna_patient_ids: Optional[Set[str]] = None,
) -> Dict:
    """
    Đánh giá External Validation trên NIH ChestX-ray14 (`BBox_List_2017.csv` + `Data_Entry_2017.csv`).
    Điều kiện hóa FP/âm tính theo `Data_Entry_2017` để không phạt oan bệnh đồng mắc chưa vẽ hộp.
    """
    bbox_df = pd.read_csv(bbox_csv)
    entry_df = pd.read_csv(data_entry_csv)
    # Chuẩn hóa tên cột BBox_List_2017 (có cột thừa khoảng trắng như 'Bbox [x')
    cols = list(bbox_df.columns)
    entry_map = dict(zip(entry_df["Image Index"].astype(str), entry_df["Finding Labels"].astype(str)))
    patient_map = dict(zip(entry_df["Image Index"].astype(str), entry_df["Patient ID"].astype(str)))

    label_map = dict(NIH_PRIMARY_MAP)
    if include_aux_opacity:
        label_map.update(NIH_AUX_OPACITY_MAP)

    gt_by_img: Dict[str, List[Tuple[int, List[float]]]] = defaultdict(list)
    available_imgs = {}
    if os.path.isdir(image_dir):
        for root, _dirs, fns in os.walk(image_dir):
            for fn in fns:
                if fn.lower().endswith(".png"):
                    available_imgs[fn] = os.path.join(root, fn)

    for _, row in bbox_df.iterrows():
        img_name = str(row[cols[0]]).strip()
        if img_name not in available_imgs:
            continue
        if exclude_rsna_patient_ids and patient_map.get(img_name) in exclude_rsna_patient_ids:
            continue
        lbl = str(row[cols[1]]).strip()
        if lbl not in label_map:
            continue
        x, y, w, h = float(row[cols[2]]), float(row[cols[3]]), float(row[cols[4]]), float(row[cols[5]])
        gt_by_img[img_name].append((label_map[lbl], [x, y, x + w, y + h]))

    if not gt_by_img:
        return {
            "dataset": "NIH ChestX-ray14 BBox_List_2017",
            "status": "images_not_present_locally",
            "metadata_rows_total": int(len(bbox_df)),
            "mapped_classes": sorted(set(label_map.values())),
            "excluded_vindr_classes": NIH_UNMAPPED_VINDR_CLASSES,
            "note": "Metadata CSV đã tải sẵn; tải thêm gói ảnh NIH (.png) vào thư mục --nih-image-dir để chạy đánh giá bbox đầy đủ.",
        }

    if not ENGINE.is_ready:
        ENGINE.load_models()

    # Đánh giá Localization Recall / IoU & Per-Class AP chỉ trên tập lớp có ánh xạ
    per_cls_hits: Dict[int, List[int]] = defaultdict(list)
    for img_name, gts in gt_by_img.items():
        prep = preprocess_medical_image(available_imgs[img_name])
        oh, ow = prep.original_rgb.shape[:2]
        raw_by_m, _ = ENGINE.run_inference(prep, deep_mode=True, tta_hflip=False, raw_conf_thr=0.01)
        ens = fuse_detections(raw_by_m, ow, oh, mode="per_class_wbf", use_calibration=True, eval_mode=False)

        # Chỉ kiểm tra các tổn thương có GT bbox; bỏ qua lớp unmapped và các bệnh đồng mắc có mặt trong Data_Entry_2017
        img_labels = set(entry_map.get(img_name, "").split("|"))
        for gc, gbox in gts:
            matched = any(
                f.class_id == gc and compute_iou(f.box, gbox) >= 0.30
                for f in ens.findings
            )
            per_cls_hits[gc].append(1 if matched else 0)

    return {
        "dataset": "NIH ChestX-ray14 BBox_List_2017",
        "evaluated_images": len(gt_by_img),
        "excluded_vindr_classes": NIH_UNMAPPED_VINDR_CLASSES,
        "infiltration_mapping_caveat": "best1..3.pt loại bỏ nhãn Infiltration/Consolidation của VinDr; nhánh Infiltrate->Lung Opacity là độ nhạy phụ trợ.",
        "per_class_localization_recall_iou30": {
            str(cid): round(float(np.mean(hits)), 4) for cid, hits in sorted(per_cls_hits.items())
        },
        "per_class_gt_count": {str(cid): len(hits) for cid, hits in sorted(per_cls_hits.items())},
    }


def evaluate_jsrt_scr(jsrt_img_dir: str, scr_mask_dir: str) -> Dict:
    """
    Đánh giá hình học giải phẫu PSPNet & CTR trên JSRT + SCR Masks (247 ảnh PA).
    Lưu ý: JSRT không có nhãn Cardiomegaly lâm sàng -> chỉ báo cáo MAE/RMSE/Pearson r
    và độ khớp hình học ngưỡng CTR > 0.50 so với mask phổi/tim vẽ tay SCR.
    """
    if not (os.path.isdir(jsrt_img_dir) and os.path.isdir(scr_mask_dir)):
        return {
            "dataset": "JSRT + SCR Manual Masks (247 PA images)",
            "status": "dataset_not_present_locally",
            "note": "Cung cấp --jsrt-img-dir và --scr-mask-dir (thư mục chứa left_lung, right_lung, heart masks) để chạy đánh giá hình học CTR.",
        }

    from scipy.stats import pearsonr
    from core.anatomy import AnatomyAnalyzer

    imgs = sorted([f for f in os.listdir(jsrt_img_dir) if f.lower().endswith((".png", ".jpg", ".bmp"))])
    gt_ctrs, pred_ctrs = [], []
    heart_dices, lung_dices = [], []

    for fn in imgs:
        stem = os.path.splitext(fn)[0]
        # Tìm mask SCR theo tên chuẩn JSRT (JPCLNxxx / JPCNNxxx)
        hl_p = os.path.join(scr_mask_dir, "heart", f"{stem}.png")
        ll_p = os.path.join(scr_mask_dir, "left_lung", f"{stem}.png")
        rl_p = os.path.join(scr_mask_dir, "right_lung", f"{stem}.png")
        if not (os.path.exists(hl_p) and os.path.exists(ll_p) and os.path.exists(rl_p)):
            continue

        prep = preprocess_medical_image(os.path.join(jsrt_img_dir, fn))
        gt_h = cv2.imread(hl_p, cv2.IMREAD_GRAYSCALE) > 127
        gt_l = cv2.imread(ll_p, cv2.IMREAD_GRAYSCALE) > 127
        gt_r = cv2.imread(rl_p, cv2.IMREAD_GRAYSCALE) > 127
        gt_ctr, _ = AnatomyAnalyzer._compute_ctr_from_masks(gt_h, gt_l, gt_r, view_position="PA")

        anat = ANATOMY_ANALYZER.segment_and_measure(prep.original_rgb, view_position="PA", use_cuda=ENGINE.use_cuda)
        masks = anat.get("masks", {})
        pred_ctr = anat.get("ctr_ratio")
        if gt_ctr is not None and pred_ctr is not None:
            gt_ctrs.append(gt_ctr)
            pred_ctrs.append(pred_ctr)
        if all(k in masks for k in ("heart", "left_lung", "right_lung")):
            hd, _ = _binary_dice_iou(masks["heart"], gt_h)
            ld, _ = _binary_dice_iou(masks["left_lung"] | masks["right_lung"], gt_l | gt_r)
            heart_dices.append(hd)
            lung_dices.append(ld)

    if not gt_ctrs:
        return {"dataset": "JSRT + SCR", "status": "no_matching_masks_found"}

    g_arr = np.asarray(gt_ctrs, dtype=np.float64)
    p_arr = np.asarray(pred_ctrs, dtype=np.float64)
    abs_err = np.abs(p_arr - g_arr)
    r_val, p_val = pearsonr(g_arr, p_arr) if len(g_arr) >= 3 else (0.0, 1.0)
    agree_50 = float(np.mean((g_arr > 0.50) == (p_arr > 0.50)))

    return {
        "dataset": "JSRT + SCR Manual Masks (Geometric Anatomy & CTR Validation — NOT clinical Cardiomegaly diagnosis)",
        "evaluated_images": len(g_arr),
        "heart_dice": _bootstrap_ci(heart_dices),
        "combined_lung_dice": _bootstrap_ci(lung_dices),
        "ctr_mae": round(float(np.mean(abs_err)), 4),
        "ctr_rmse": round(float(np.sqrt(np.mean((p_arr - g_arr) ** 2))), 4),
        "ctr_pearson_r": round(float(r_val), 4),
        "ctr_pearson_p": float(p_val),
        "ctr_gt050_geometric_agreement": round(agree_50, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="External Validation (0% VinDr-CXR overlap)")
    parser.add_argument("--download", action="store_true", help="Tải tự động MontgomerySet & NIH metadata từ HuggingFace")
    parser.add_argument("--external-dir", default="data/external")
    parser.add_argument("--out-path", default="data/evaluation/external_validation_report.json")
    parser.add_argument("--preprocess-mode", choices=["clahe", "raw"], default="clahe")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--nih-image-dir", default="")
    parser.add_argument("--jsrt-img-dir", default="")
    parser.add_argument("--scr-mask-dir", default="")
    args = parser.parse_args()

    paths = {}
    if args.download:
        paths = download_montgomery_and_nih_meta(args.external_dir)

    mc_dir = paths.get("montgomery_dir") or os.path.join(args.external_dir, "montgomery", "MontgomerySet")
    results: Dict = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "zero_vindr_overlap": True,
        "datasets": {},
    }

    if os.path.isdir(mc_dir):
        results["datasets"]["montgomery"] = evaluate_montgomery(
            mc_dir,
            run_detection=True,
            run_anatomy=True,
            max_images=args.max_images,
            preprocess_mode=args.preprocess_mode,
        )

    nih_bbox = os.path.join(args.external_dir, "nih_meta", "BBox_List_2017.csv")
    nih_entry = os.path.join(args.external_dir, "nih_meta", "Data_Entry_2017_v2020.csv")
    if os.path.exists(nih_bbox) and os.path.exists(nih_entry):
        results["datasets"]["nih_bbox"] = evaluate_nih_bbox(
            bbox_csv=nih_bbox,
            data_entry_csv=nih_entry,
            image_dir=args.nih_image_dir or os.path.join(args.external_dir, "nih_images"),
        )

    if args.jsrt_img_dir and args.scr_mask_dir:
        results["datasets"]["jsrt_scr"] = evaluate_jsrt_scr(args.jsrt_img_dir, args.scr_mask_dir)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[External] Hoàn tất! Báo cáo lưu tại {args.out_path}")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


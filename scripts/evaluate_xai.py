"""
Phase 3 (P3-01 & P3-02): Đánh giá định lượng XAI trung thực trên >= 100 ảnh bệnh VinDr-CXR
(đã gộp GT đa bác sĩ IoU >= 0.50 & loại trừ tuyệt đối 6 ca Demo):
  1. Tách biệt rạch ròi `raw_model_saliency` (0 box prior: EigenCAM, Detection Grad-CAM,
     Detection HiResCAM, RT-DETR-L XAI, YOLOv8m XAI, YOLO11m XAI) khỏi `hybrid_display`
     (chỉ phục vụ hiển thị trực quan UI, không chấm như XAI trung thực).
  2. Chấm điểm đúng theo lớp (`compute_class_specific_xai_metrics`, ngưỡng 0.50) -> loại bỏ lỗi union xuyên lớp.
  3. Kiểm chứng tách biệt Per-Instance: đo `cosine_sim(map_inst1, map_inst2)` trên các ca có >= 2 tổn thương CÙNG LỚP.
  4. Faithfulness (Insertion AUC & Deletion AUC) theo chế độ per-model single-load (micro-batch=2, 1024x1024).
  5. Model Parameter Randomization Sanity Check (Adebayo et al., NeurIPS 2018) cho cả CNN (YOLOv8m) và Transformer (RT-DETR-L).
"""
import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import wilcoxon

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.ensemble import fuse_detections
from core.inference import ENGINE, get_gpu_vram_mb
from core.preprocess import preprocess_medical_image
from core.xai import (
    _capture_detection_gradcam_single,
    _cosine_similarity_maps,
    compute_class_specific_xai_metrics,
    compute_insertion_deletion_auc,
    compute_xai_metrics,
    generate_detection_gradcam,
    generate_dual_architecture_xai,
    run_weight_randomization_sanity_check,
)
from scripts.evaluate import load_gt_boxes


def _agg_metrics(bucket: Dict[str, List[float]]) -> Dict[str, float]:
    out = {}
    for k, vals in bucket.items():
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
        else:
            out[k] = 0.0
    out["n_samples"] = len(next(iter(bucket.values()), []))
    return out


def main():
    parser = argparse.ArgumentParser(description="Đánh giá XAI trung thực + Faithfulness + Sanity Check (Phase 3)")
    parser.add_argument("--data-dir", default="data/val_subset")
    parser.add_argument("--out-path", default="data/evaluation/xai_report.json")
    parser.add_argument("--max-images", type=int, default=105)
    parser.add_argument("--faithfulness-images", type=int, default=60)
    parser.add_argument("--sanity-images", type=int, default=25)
    parser.add_argument("--ins-del-steps", type=int, default=16)
    args = parser.parse_args()

    img_dir = os.path.join(args.data_dir, "images")
    lbl_dir = os.path.join(args.data_dir, "labels")
    if not os.path.isdir(img_dir):
        print("Không tìm thấy thư mục dữ liệu:", img_dir)
        return

    # Cô lập tuyệt đối 6 ca Demo
    demo_ids = set()
    demo_manifest = os.path.join(BASE_DIR, "data", "demo_cases", "manifest.json")
    if os.path.exists(demo_manifest):
        with open(demo_manifest, "r", encoding="utf-8") as f:
            for item in json.load(f):
                if item.get("source_vindr_id"):
                    demo_ids.add(str(item["source_vindr_id"]))

    candidates = []
    for fname in sorted(os.listdir(img_dir)):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        stem = os.path.splitext(fname)[0]
        if stem in demo_ids:
            continue
        lpath = os.path.join(lbl_dir, f"{stem}.txt")
        if os.path.exists(lpath) and os.path.getsize(lpath) > 0:
            candidates.append((stem, os.path.join(img_dir, fname), lpath))

    selected = candidates[: max(100, args.max_images)]
    print(
        f"[XAI Eval] Bắt đầu kiểm chứng trên {len(selected)} ảnh bệnh (demo excluded={len(demo_ids)}, merged GT IoU>=0.50)...",
        flush=True,
    )

    ENGINE.load_models()
    t0 = time.perf_counter()

    # Buckets tách rạch ròi: raw_model_saliency vs hybrid_display
    raw_overall = {
        "raw_multiscale_eigencam": {"pointing_game_accuracy": [], "ebpg_energy_in_gt": [], "heatmap_box_iou": []},
        "detection_gradcam": {"pointing_game_accuracy": [], "ebpg_energy_in_gt": [], "heatmap_box_iou": []},
        "detection_hirescam": {"pointing_game_accuracy": [], "ebpg_energy_in_gt": [], "heatmap_box_iou": []},
        "rtdetr_l_hirescam": {"pointing_game_accuracy": [], "ebpg_energy_in_gt": [], "heatmap_box_iou": []},
        "yolov8m_hirescam": {"pointing_game_accuracy": [], "ebpg_energy_in_gt": [], "heatmap_box_iou": []},
        "yolo11m_hirescam": {"pointing_game_accuracy": [], "ebpg_energy_in_gt": [], "heatmap_box_iou": []},
    }
    raw_class_matched = {
        "detection_gradcam_class_matched": {"pointing_game_accuracy": [], "ebpg_energy_in_gt": [], "heatmap_box_iou": []},
        "detection_hirescam_class_matched": {"pointing_game_accuracy": [], "ebpg_energy_in_gt": [], "heatmap_box_iou": []},
    }
    hybrid_display_bucket = {
        "pointing_game_accuracy": [],
        "ebpg_energy_in_gt": [],
        "heatmap_box_iou": [],
    }

    # Lưu bản đồ để đánh giá Faithfulness (Insertion/Deletion) theo chế độ per-model single-load
    faithfulness_items = []
    same_class_pair_cosines: List[float] = []
    rtdetr_vram_reserved_peaks: List[float] = []
    all_xai_vram_reserved_peaks: List[float] = []
    sanity_candidates = []

    evaluated_count = 0
    for idx, (stem, fpath, lpath) in enumerate(selected, start=1):
        prep = preprocess_medical_image(fpath)
        h, w = prep.original_rgb.shape[:2]
        gts = load_gt_boxes(lpath, w, h, merge_iou_thr=0.50)
        gt_boxes = [b for _c, b in gts]
        if not gt_boxes:
            continue

        raw_by_m, _ = ENGINE.run_inference(prep, deep_mode=True, tta_hflip=False, raw_conf_thr=0.10)
        ens = fuse_detections(raw_by_m, w, h, mode="per_class_wbf", use_calibration=True, apply_consensus_filter=True)
        if not ens.findings:
            # Nếu ensemble không phát hiện ở ngưỡng vận hành, dùng top-1 findings (eval_mode=True) để vẫn kiểm chứng XAI của mô hình
            ens_fallback = fuse_detections(raw_by_m, w, h, mode="per_class_wbf", use_calibration=True, apply_consensus_filter=False, eval_mode=True)
            findings_for_xai = ens_fallback.findings[:3]
        else:
            findings_for_xai = ens.findings

        if not findings_for_xai:
            continue

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)

        xai_out = generate_dual_architecture_xai(ENGINE, prep, findings_for_xai)
        # Grad-CAM & HiResCAM thuần gradient cho TẤT CẢ 3 kiến trúc (gồm RT-DETR-L, YOLOv8m, YOLO11m) + Per-Instance!
        gc_out = generate_detection_gradcam(ENGINE, prep, findings_for_xai, method="gradcam", include_per_class=True)
        hr_out = generate_detection_gradcam(ENGINE, prep, findings_for_xai, method="hirescam", include_per_class=True)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            all_xai_vram_reserved_peaks.append(torch.cuda.max_memory_reserved(0) / (1024 * 1024))

        evaluated_count += 1

        # 1. Chấm Overall Localization (threshold=0.50)
        for key, hm in (
            ("raw_multiscale_eigencam", xai_out["raw_base_cam"]),
            ("detection_gradcam", gc_out["overall_gradcam"]),
            ("detection_hirescam", hr_out["overall_gradcam"]),
        ):
            m = compute_xai_metrics(hm, gt_boxes, threshold=0.50)
            raw_overall[key]["pointing_game_accuracy"].append(m["pointing_hit"])
            raw_overall[key]["ebpg_energy_in_gt"].append(m["ebpg"])
            raw_overall[key]["heatmap_box_iou"].append(m["heatmap_iou"])

        for m_key, b_key in (
            ("rtdetr_l", "rtdetr_l_hirescam"),
            ("yolov8m", "yolov8m_hirescam"),
            ("yolo11m", "yolo11m_hirescam"),
        ):
            m_hm = hr_out.get("per_model_gradcam", {}).get(m_key)
            if m_hm is not None and float(np.max(m_hm)) > 1e-8:
                m = compute_xai_metrics(m_hm, gt_boxes, threshold=0.50)
                raw_overall[b_key]["pointing_game_accuracy"].append(m["pointing_hit"])
                raw_overall[b_key]["ebpg_energy_in_gt"].append(m["ebpg"])
                raw_overall[b_key]["heatmap_box_iou"].append(m["heatmap_iou"])

        # 2. Chấm Class-Specific Same-Class GT (P3-01: KHÔNG union xuyên lớp!)
        if gc_out.get("per_class_gradcam"):
            cm_gc = compute_class_specific_xai_metrics(gc_out["per_class_gradcam"], gts, threshold=0.50)
            raw_class_matched["detection_gradcam_class_matched"]["pointing_game_accuracy"].append(cm_gc["pointing_hit"])
            raw_class_matched["detection_gradcam_class_matched"]["ebpg_energy_in_gt"].append(cm_gc["ebpg"])
            raw_class_matched["detection_gradcam_class_matched"]["heatmap_box_iou"].append(cm_gc["heatmap_iou"])

        if hr_out.get("per_class_gradcam"):
            cm_hr = compute_class_specific_xai_metrics(hr_out["per_class_gradcam"], gts, threshold=0.50)
            raw_class_matched["detection_hirescam_class_matched"]["pointing_game_accuracy"].append(cm_hr["pointing_hit"])
            raw_class_matched["detection_hirescam_class_matched"]["ebpg_energy_in_gt"].append(cm_hr["ebpg"])
            raw_class_matched["detection_hirescam_class_matched"]["heatmap_box_iou"].append(cm_hr["heatmap_iou"])

        # 3. Hybrid Display (ghi nhận tách riêng, KHÔNG đưa vào raw_model_saliency!)
        hm_hyb = compute_xai_metrics(xai_out["hybrid_heatmap"], gt_boxes, threshold=0.50)
        hybrid_display_bucket["pointing_game_accuracy"].append(hm_hyb["pointing_hit"])
        hybrid_display_bucket["ebpg_energy_in_gt"].append(hm_hyb["ebpg"])
        hybrid_display_bucket["heatmap_box_iou"].append(hm_hyb["heatmap_iou"])

        # 4. Kiểm chứng Per-Instance Separation trên các ca có >= 2 tổn thương CÙNG LỚP
        per_f_hr = hr_out.get("per_finding_gradcam", [])
        if len(per_f_hr) == len(findings_for_xai):
            for i in range(len(findings_for_xai)):
                for j in range(i + 1, len(findings_for_xai)):
                    if int(findings_for_xai[i].class_id) == int(findings_for_xai[j].class_id):
                        if float(np.max(per_f_hr[i])) > 1e-8 and float(np.max(per_f_hr[j])) > 1e-8:
                            same_class_pair_cosines.append(_cosine_similarity_maps(per_f_hr[i], per_f_hr[j]))

        # Lưu thông tin nhẹ (heatmap downsampled 128x128 đủ cho grid 32x32) cho bước Faithfulness per-model single-load
        target_cids = sorted({int(f.class_id) for f in findings_for_xai})
        if len(faithfulness_items) < args.faithfulness_images:
            faithfulness_items.append({
                "stem": stem,
                "fpath": fpath,
                "target_cids": target_cids,
                "eigencam": xai_out["raw_base_cam"].astype(np.float16),
                "gradcam": gc_out["overall_gradcam"].astype(np.float16),
                "hirescam": hr_out["overall_gradcam"].astype(np.float16),
                "rtdetr_hirescam": hr_out.get("per_model_gradcam", {}).get("rtdetr_l", np.zeros((h, w), dtype=np.float32)).astype(np.float16),
            })

        if len(sanity_candidates) < args.sanity_images:
            sanity_candidates.append({
                "stem": stem,
                "fpath": fpath,
                "target_cids": target_cids,
                "gt_boxes": gt_boxes,
                "top_box": findings_for_xai[0].box,
            })

        if idx % 20 == 0 or idx == len(selected):
            print(
                f"  [XAI {idx}/{len(selected)}] EigenCAM PG={np.mean(raw_overall['raw_multiscale_eigencam']['pointing_game_accuracy'])*100:.1f}% "
                f"| Grad-CAM PG={np.mean(raw_overall['detection_gradcam']['pointing_game_accuracy'])*100:.1f}% "
                f"| HiResCAM PG={np.mean(raw_overall['detection_hirescam']['pointing_game_accuracy'])*100:.1f}% "
                f"| RT-DETR PG={np.mean(raw_overall['rtdetr_l_hirescam']['pointing_game_accuracy'])*100:.1f}%",
                flush=True,
            )

    # =========================================================================
    # Bước 2: Faithfulness (Insertion AUC & Deletion AUC) — Per-Model Single-Load!
    # Giữ 1 mô hình duy nhất trên GPU qua toàn bộ các ảnh (KHÔNG swap giữa các bước!)
    # =========================================================================
    print(f"[XAI Faithfulness] Đang đo Insertion/Deletion AUC (per-model single-load, {len(faithfulness_items)} ảnh, steps={args.ins_del_steps})...", flush=True)
    faithfulness_report: Dict[str, Dict] = {}
    rng_rand = np.random.default_rng(42)

    for eval_mk, method_pairs in (
        ("yolov8m", [("eigencam", "raw_multiscale_eigencam"), ("gradcam", "detection_gradcam"), ("hirescam", "detection_hirescam"), ("random", "random_saliency_baseline")]),
        ("rtdetr_l", [("rtdetr_hirescam", "rtdetr_l_hirescam"), ("random", "random_saliency_baseline")]),
    ):
        model_obj, meta = ENGINE.get_model_for_xai(eval_mk)
        if model_obj is None:
            continue
        is_rt = meta.get("family", "cnn") == "transformer"
        acc = {out_k: {"insertion_auc": [], "deletion_auc": [], "ins_minus_del": []} for _, out_k in method_pairs}

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)

        try:
            for f_idx, item in enumerate(faithfulness_items, start=1):
                prep = preprocess_medical_image(item["fpath"])
                for src_k, out_k in method_pairs:
                    if src_k == "random":
                        hm = rng_rand.random(prep.original_rgb.shape[:2], dtype=np.float32)
                    else:
                        hm = item[src_k].astype(np.float32)
                    if float(np.max(hm)) < 1e-8:
                        continue
                    res_id = compute_insertion_deletion_auc(
                        ultralytics_model=model_obj,
                        bgr_1024=prep.model_input_bgr,
                        lb_meta=prep.letterbox_meta,
                        heatmap_orig=hm,
                        target_class_ids=item["target_cids"],
                        is_rtdetr=is_rt,
                        device_str=ENGINE.device_str,
                        use_fp16=ENGINE.use_fp16,
                        n_steps=args.ins_del_steps,
                        batch_size=2,
                        grid_size=32,
                        keep_model_on_device=True,
                    )
                    acc[out_k]["insertion_auc"].append(res_id["insertion_auc"])
                    acc[out_k]["deletion_auc"].append(res_id["deletion_auc"])
                    acc[out_k]["ins_minus_del"].append(res_id["ins_minus_del"])
        finally:
            if hasattr(model_obj, "model") and model_obj.model is not None:
                model_obj.model.to("cpu")
                model_obj.model.float()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                pk_res = torch.cuda.max_memory_reserved(0) / (1024 * 1024)
                if is_rt:
                    rtdetr_vram_reserved_peaks.append(pk_res)
                torch.cuda.empty_cache()

        faithfulness_report[eval_mk] = {out_k: _agg_metrics(vals) for out_k, vals in acc.items()}
        print(f"  [Faithfulness {eval_mk}] {json.dumps(faithfulness_report[eval_mk])}", flush=True)

    # =========================================================================
    # Bước 3: Weight-Randomization Sanity Check (Adebayo et al., NeurIPS 2018)
    # =========================================================================
    print(f"[XAI Sanity Check] Đang chạy Model Parameter Randomization trên {len(sanity_candidates)} ảnh (YOLOv8m & RT-DETR-L)...", flush=True)
    sanity_report: Dict[str, Dict] = {}

    for eval_mk in ("yolov8m", "rtdetr_l"):
        model_obj, meta = ENGINE.get_model_for_xai(eval_mk)
        if model_obj is None:
            continue
        is_rt = meta.get("family", "cnn") == "transformer"
        orig_pgs, rand_pgs = [], []
        orig_ebpgs, rand_ebpgs = [], []
        orig_ins, rand_ins = [], []
        cos_sims, sp_corrs = [], []

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)

        try:
            for item in sanity_candidates:
                prep = preprocess_medical_image(item["fpath"])
                sc = run_weight_randomization_sanity_check(
                    ultralytics_model=model_obj,
                    bgr_1024=prep.model_input_bgr,
                    lb_meta=prep.letterbox_meta,
                    target_class_ids=item["target_cids"],
                    gt_boxes=item["gt_boxes"],
                    is_rtdetr=is_rt,
                    method="hirescam",
                    device_str=ENGINE.device_str,
                    use_fp16=ENGINE.use_fp16,
                    target_box_orig=item["top_box"],
                    seed=1234,
                )
                if not sc.get("valid"):
                    continue
                orig_pgs.append(sc["orig_pointing_hit"])
                rand_pgs.append(sc["rand_pointing_hit"])
                orig_ebpgs.append(sc["orig_ebpg"])
                rand_ebpgs.append(sc["rand_ebpg"])
                cos_sims.append(sc["cosine_sim_orig_vs_rand"])
                sp_corrs.append(sc["spearman_orig_vs_rand"])

                # So sánh Insertion AUC giữa heatmap gốc vs heatmap sau khi ngẫu nhiên hóa trọng số (trên cùng model gốc đã khôi phục!)
                orig_hm = _capture_detection_gradcam_single(
                    ultralytics_model=model_obj,
                    bgr_1024=prep.model_input_bgr,
                    lb_meta=prep.letterbox_meta,
                    target_class_ids=item["target_cids"],
                    is_rtdetr=is_rt,
                    method="hirescam",
                    device_str=ENGINE.device_str,
                    use_fp16=ENGINE.use_fp16,
                    target_box_orig=item["top_box"],
                )
                rand_hm = sc["randomized_heatmap"]
                if orig_hm is not None and float(np.max(rand_hm)) > 1e-8:
                    r_o = compute_insertion_deletion_auc(
                        model_obj, prep.model_input_bgr, prep.letterbox_meta, orig_hm,
                        item["target_cids"], is_rtdetr=is_rt, device_str=ENGINE.device_str,
                        use_fp16=ENGINE.use_fp16, n_steps=12, batch_size=2, grid_size=32, keep_model_on_device=True,
                    )
                    r_r = compute_insertion_deletion_auc(
                        model_obj, prep.model_input_bgr, prep.letterbox_meta, rand_hm,
                        item["target_cids"], is_rtdetr=is_rt, device_str=ENGINE.device_str,
                        use_fp16=ENGINE.use_fp16, n_steps=12, batch_size=2, grid_size=32, keep_model_on_device=True,
                    )
                    orig_ins.append(r_o["insertion_auc"])
                    rand_ins.append(r_r["insertion_auc"])
        finally:
            if hasattr(model_obj, "model") and model_obj.model is not None:
                model_obj.model.to("cpu")
                model_obj.model.float()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                pk_res = torch.cuda.max_memory_reserved(0) / (1024 * 1024)
                if is_rt:
                    rtdetr_vram_reserved_peaks.append(pk_res)
                torch.cuda.empty_cache()

        def _paired_p(a_vals, b_vals):
            diff = np.asarray(a_vals) - np.asarray(b_vals)
            if len(diff) < 5 or np.all(np.abs(diff) < 1e-9):
                return 1.0
            try:
                return float(wilcoxon(a_vals, b_vals, alternative="greater").pvalue)
            except Exception:
                return 1.0

        sanity_report[eval_mk] = {
            "n_images": len(orig_pgs),
            "orig_pointing_game": round(float(np.mean(orig_pgs)), 4) if orig_pgs else 0.0,
            "rand_pointing_game": round(float(np.mean(rand_pgs)), 4) if rand_pgs else 0.0,
            "pointing_game_drop": round(float(np.mean(orig_pgs) - np.mean(rand_pgs)), 4) if orig_pgs else 0.0,
            "orig_ebpg": round(float(np.mean(orig_ebpgs)), 4) if orig_ebpgs else 0.0,
            "rand_ebpg": round(float(np.mean(rand_ebpgs)), 4) if rand_ebpgs else 0.0,
            "ebpg_drop": round(float(np.mean(orig_ebpgs) - np.mean(rand_ebpgs)), 4) if orig_ebpgs else 0.0,
            "ebpg_wilcoxon_p": round(_paired_p(orig_ebpgs, rand_ebpgs), 6),
            "orig_insertion_auc": round(float(np.mean(orig_ins)), 4) if orig_ins else 0.0,
            "rand_insertion_auc": round(float(np.mean(rand_ins)), 4) if rand_ins else 0.0,
            "insertion_auc_drop": round(float(np.mean(orig_ins) - np.mean(rand_ins)), 4) if orig_ins else 0.0,
            "insertion_wilcoxon_p": round(_paired_p(orig_ins, rand_ins), 6),
            "mean_cosine_sim_orig_vs_rand": round(float(np.mean(cos_sims)), 4) if cos_sims else 0.0,
            "mean_spearman_orig_vs_rand": round(float(np.mean(sp_corrs)), 4) if sp_corrs else 0.0,
            "sanity_passed": bool(
                (orig_ebpgs and float(np.mean(orig_ebpgs)) > float(np.mean(rand_ebpgs)))
                and (orig_ins and float(np.mean(orig_ins)) > float(np.mean(rand_ins)))
            ),
        }
        print(f"  [Sanity {eval_mk}] {json.dumps(sanity_report[eval_mk])}", flush=True)

    peak_xai_res = round(float(max(all_xai_vram_reserved_peaks)), 1) if all_xai_vram_reserved_peaks else 0.0
    peak_rtdetr_res = round(float(max(rtdetr_vram_reserved_peaks)), 1) if rtdetr_vram_reserved_peaks else peak_xai_res

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "tested_abnormal_images": evaluated_count,
        "demo_cases_excluded": len(demo_ids),
        "gt_merge_iou_thr": 0.50,
        "binarization_threshold": 0.50,
        "vram_safety": {
            "peak_xai_reserved_mb": peak_xai_res,
            "peak_rtdetr_xai_reserved_mb": peak_rtdetr_res,
            "within_3300mb_budget": bool(max(peak_xai_res, peak_rtdetr_res) <= 3300.0),
        },
        # Phần chính: XAI thuần từ mô hình (0 box prior!)
        "raw_model_saliency": {
            "overall_union_gt": {k: _agg_metrics(v) for k, v in raw_overall.items()},
            "class_specific_same_class_gt": {k: _agg_metrics(v) for k, v in raw_class_matched.items()},
            "per_instance_same_class_separation": {
                "same_class_finding_pairs_tested": len(same_class_pair_cosines),
                "mean_cosine_sim": round(float(np.mean(same_class_pair_cosines)), 4) if same_class_pair_cosines else None,
                "median_cosine_sim": round(float(np.median(same_class_pair_cosines)), 4) if same_class_pair_cosines else None,
                "pct_pairs_below_0_90": round(float(np.mean(np.array(same_class_pair_cosines) < 0.90)), 4) if same_class_pair_cosines else None,
                "criterion_passed_below_0_90": bool(same_class_pair_cosines and float(np.mean(same_class_pair_cosines)) < 0.90),
            },
            "faithfulness_insertion_deletion": faithfulness_report,
            "weight_randomization_sanity_check": sanity_report,
        },
        # Tách riêng hoàn toàn khỏi điểm trung thực XAI
        "hybrid_display": {
            "is_pure_xai": False,
            "warning": "Visualization-only box-conditioned display mode (contains spatial_prior); NOT scored as pure model saliency.",
            "dual_architecture_hybrid_display": _agg_metrics(hybrid_display_bucket),
        },
        # Giữ các khóa top-level tương thích ngược cho analytics.html (chỉ trỏ vào raw_model_saliency!)
        "raw_multiscale_eigencam": _agg_metrics(raw_overall["raw_multiscale_eigencam"]),
        "detection_gradcam": _agg_metrics(raw_overall["detection_gradcam"]),
        "detection_hirescam": _agg_metrics(raw_overall["detection_hirescam"]),
        "rtdetr_l_hirescam": _agg_metrics(raw_overall["rtdetr_l_hirescam"]),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[XAI Eval] Hoàn tất! Kết quả lưu tại {args.out_path}", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

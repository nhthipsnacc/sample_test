import numpy as np
import pytest

from core.ensemble import RawDetection, compute_iou, fuse_detections
from scripts.evaluate import (
    compute_calibration_metrics,
    compute_froc,
    delong_paired_test,
    fit_temperature_scaling,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
)
from scripts.prepare_splits import (
    ReaderBox,
    assert_zero_overlap,
    assert_zero_patient_leakage,
    count_same_class_overlaps,
    merge_multi_reader_gt_boxes,
    stratified_group_split,
)
from scripts.train_clean import build_train_kwargs


# ---------------------------------------------------------------------------
# Phase 1: Multi-reader GT merge, centroid drift, patient leakage, train_clean
# ---------------------------------------------------------------------------

def test_multi_reader_gt_merge_zero_overlap_and_reader_support():
    boxes = [
        # 3 bác sĩ vẽ 3 hộp chồng lấn mạnh cùng lớp 1 (Cardiomegaly)
        ReaderBox(class_id=1, box=[100.0, 200.0, 400.0, 500.0], rad_id="R1"),
        ReaderBox(class_id=1, box=[110.0, 205.0, 410.0, 505.0], rad_id="R2"),
        ReaderBox(class_id=1, box=[105.0, 195.0, 405.0, 495.0], rad_id="R3"),
        # 1 bác sĩ đơn lẻ vẽ tổn thương riêng ở lớp 4 (Nodule/Mass)
        ReaderBox(class_id=4, box=[700.0, 150.0, 760.0, 210.0], rad_id="R1"),
        # Lớp khác (0) chồng tọa độ với lớp 1 -> không được gộp chéo lớp
        ReaderBox(class_id=0, box=[105.0, 200.0, 405.0, 500.0], rad_id="R2"),
    ]
    merged_all = merge_multi_reader_gt_boxes(boxes, iou_thr=0.50, min_readers=1)
    assert len(merged_all) == 3

    by_cls = {m.class_id: m for m in merged_all}
    assert by_cls[1].reader_support_count == 3
    assert by_cls[1].merged_box_count == 3
    assert by_cls[4].reader_support_count == 1

    # Kiểm chứng 0 cặp chồng lấn cùng lớp
    assert_zero_overlap({"img_1": [(m.class_id, m.box) for m in merged_all]}, iou_thr=0.50)

    # Nhạy min_readers >= 2 chỉ giữ lớp có >= 2 bác sĩ đồng thuận
    merged_2 = merge_multi_reader_gt_boxes(boxes, iou_thr=0.50, min_readers=2)
    assert len(merged_2) == 1
    assert merged_2[0].class_id == 1


def test_multi_reader_gt_merge_handles_centroid_drift_transitive_pass():
    # Thiết kế 3 hộp cùng lớp gây trôi tâm (centroid drift):
    # - A (rộng nhất, đứng đầu sau sort): [0, 0, 100, 100] (area = 10,000)
    # - C (nhỏ hơn một chút): [36, 0, 134, 100] (area = 9,800) -> IoU(A, C) = 64*100 / 13400 = 0.4776 < 0.50 => lập cụm 2
    # - B (nhỏ hơn C): [20, 0, 117, 100] (area = 9,700) -> IoU(A, B) = 80*100 / 11700 = 0.6838 >= 0.50
    #   và IoU(B, C) = 81*100 / 11400 = 0.7105 (nếu gộp B vào C -> tâm mới [28, 0, 125.5, 100]
    #   có IoU với A = 72*100 / 12550 = 0.5737 >= 0.50!).
    # Nếu KHÔNG có post-WBF iterative/transitive merge pass, cụm A và cụm (B+C) sẽ còn IoU >= 0.50!
    boxes = [
        ReaderBox(class_id=3, box=[0.0, 0.0, 100.0, 100.0], rad_id="R1"),
        ReaderBox(class_id=3, box=[36.0, 0.0, 134.0, 100.0], rad_id="R2"),
        ReaderBox(class_id=3, box=[20.0, 0.0, 117.0, 100.0], rad_id="R3"),
    ]
    merged = merge_multi_reader_gt_boxes(boxes, iou_thr=0.50, min_readers=1)
    assert len(merged) == 1
    assert merged[0].reader_support_count == 3
    ov, _ = count_same_class_overlaps([(m.class_id, m.box) for m in merged], iou_thr=0.50)
    assert ov == 0
    assert_zero_overlap({"drift_img": [(m.class_id, m.box) for m in merged]}, iou_thr=0.50)


def test_stratified_group_split_zero_patient_leakage_and_detection():
    # 20 bệnh nhân, mỗi bệnh nhân 2 phim (40 ảnh) với đa lớp bệnh
    image_ids = []
    image_labels = {}
    image_to_patient = {}
    for p_idx in range(20):
        pid = f"PAT_{p_idx:03d}"
        cls_list = [] if p_idx % 4 == 0 else ([7] if p_idx % 4 == 1 else ([1, 3] if p_idx % 4 == 2 else [4]))
        for s in range(2):
            img_id = f"{pid}_S{s}"
            image_ids.append(img_id)
            image_labels[img_id] = list(cls_list)
            image_to_patient[img_id] = pid

    split_a, split_b = stratified_group_split(
        image_ids=image_ids,
        image_labels=image_labels,
        image_to_group=image_to_patient,
        val_ratio=0.50,
        seed=42,
    )
    assert len(split_a) + len(split_b) == len(image_ids)
    report = assert_zero_patient_leakage(
        {"cal": split_a, "test": split_b},
        image_to_patient=image_to_patient,
    )
    assert report["patient_overlap"] == 0
    assert report["image_overlap"] == 0

    # Cố tình bơm rò rỉ cùng PatientID vào cả 2 tập -> phải ném AssertionError
    with pytest.raises(AssertionError, match="PatientID"):
        assert_zero_patient_leakage(
            {"cal": ["PAT_000_S0"], "test": ["PAT_000_S1"]},
            image_to_patient=image_to_patient,
        )


def test_train_clean_locks_medical_noflip_constraints():
    for m_key in ("rtdetr_l", "yolov8m", "yolo11m"):
        for prep in ("raw", "clahe"):
            kw = build_train_kwargs(model_key=m_key, dataset_yaml="dataset.yaml", preprocess_mode=prep)
            assert kw["fliplr"] == 0.0
            assert kw["flipud"] == 0.0
            assert kw["copy_paste"] == 0.0
            assert kw["deterministic"] is True
            assert prep in kw["name"]

    with pytest.raises(ValueError):
        build_train_kwargs(model_key="unknown_model", dataset_yaml="dataset.yaml")


# ---------------------------------------------------------------------------
# Phase 2: Continuous Temperature Scaling, Out-of-Sample ECE/Brier/NLL,
#          DeLong, McNemar, Holm-Bonferroni, FROC, and Ensemble fixes
# ---------------------------------------------------------------------------

def test_fit_temperature_scaling_continuous_not_stuck_at_050():
    # Dữ liệu tổng hợp under-confident cực mạnh (TP có prob ~0.58, FP có prob ~0.42)
    # -> NLL tối ưu yêu cầu T < 0.50 (không bị kẹp tại biên cũ 0.50!)
    gt_by_image = {}
    raw_by_image = {}
    for i in range(40):
        img_id = f"img_{i:02d}"
        gt_by_image[img_id] = [(1, [100.0, 100.0, 300.0, 300.0])]
        raw_by_image[img_id] = [
            RawDetection(1, 0.58, [102.0, 98.0, 298.0, 302.0], "rtdetr_l", "RT-DETR-L", "transformer"),
            RawDetection(1, 0.42, [600.0, 600.0, 750.0, 750.0], "rtdetr_l", "RT-DETR-L", "transformer"),
        ]

    best_t, before, after = fit_temperature_scaling(gt_by_image, raw_by_image, iou_thr=0.50)
    assert 0.12 <= best_t < 0.50, f"Expected continuous T < 0.50 (not clipped at old 0.50 grid), got {best_t}"
    assert after["nll"] < before["nll"]
    assert after["brier"] < before["brier"]
    assert before["n_samples"] == 80


def test_out_of_sample_calibration_metrics_ece_brier_nll():
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    good_probs = [0.92, 0.88, 0.95, 0.90, 0.08, 0.12, 0.05, 0.10]
    bad_probs = [0.55, 0.52, 0.58, 0.51, 0.48, 0.49, 0.45, 0.47]

    m_good = compute_calibration_metrics(good_probs, labels, n_bins=15)
    m_bad = compute_calibration_metrics(bad_probs, labels, n_bins=15)
    assert m_good["ece"] < m_bad["ece"]
    assert m_good["brier"] < m_bad["brier"]
    assert m_good["nll"] < m_bad["nll"]
    assert m_good["n_samples"] == 8


def test_statistical_tests_delong_mcnemar_holm_bonferroni_and_froc():
    rng = np.random.default_rng(42)
    y_true = np.array([1] * 30 + [0] * 30)
    score_strong = np.concatenate([rng.uniform(0.65, 0.98, 30), rng.uniform(0.02, 0.35, 30)])
    score_weak = np.concatenate([rng.uniform(0.35, 0.70, 30), rng.uniform(0.30, 0.65, 30)])

    dl = delong_paired_test(y_true, score_strong, score_weak)
    assert dl["auc_a"] > dl["auc_b"]
    assert dl["diff"] > 0.2
    assert dl["p_value"] < 0.01

    # McNemar: A đúng 12 ca mà B sai, B đúng 1 ca mà A sai -> p < 0.01
    pred_a = y_true.copy()
    pred_b = y_true.copy()
    pred_b[:12] = 1 - pred_b[:12]
    pred_a[30] = 1 - pred_a[30]
    mc = mcnemar_exact_test(y_true, pred_a, pred_b)
    assert mc["n_a_only_correct"] == 12
    assert mc["n_b_only_correct"] == 1
    assert mc["p_value"] < 0.01

    # Holm-Bonferroni
    adj = holm_bonferroni_adjust([0.004, 0.02, 0.04, 0.50])
    assert len(adj) == 4
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert adj[0] == pytest.approx(0.016, abs=1e-5)
    assert adj[1] == pytest.approx(0.06, abs=1e-5)
    assert adj[2] >= adj[1]

    # FROC monotonic sensitivity across FP/image points
    gt = {
        "i1": [(1, [10, 10, 100, 100])],
        "i2": [(1, [10, 10, 100, 100])],
        "i3": [],
        "i4": [],
    }
    preds = {
        "i1": [(1, 0.95, [12, 12, 98, 98]), (1, 0.40, [300, 300, 360, 360])],
        "i2": [(1, 0.60, [500, 500, 600, 600]), (1, 0.55, [10, 10, 100, 100])],
        "i3": [(1, 0.50, [20, 20, 80, 80])],
        "i4": [],
    }
    froc = compute_froc(gt, preds, fp_points=(0.25, 0.5, 1.0, 2.0, 4.0), iou_thr=0.50)
    vals = [froc["points"][str(fp)] for fp in (0.25, 0.5, 1.0, 2.0, 4.0)]
    assert vals == sorted(vals)
    assert vals[-1] == 1.0
    assert 0.0 <= froc["mean_froc"] <= 1.0


def test_ensemble_separates_calibrated_prob_from_ranking_score():
    # Chỉ 1/3 model phát hiện tổn thương độ tin cậy cao 0.88:
    # ranking_score bị nén bởi tỷ trọng 1/3 * cons_factor(0.78),
    # trong khi calibrated_prob phải giữ nguyên thang xác suất ~0.88 (không bị nén dưới 0.50)
    dets = {
        "rtdetr_l": [
            RawDetection(7, 0.88, [100, 100, 300, 300], "rtdetr_l", "RT-DETR-L", "transformer"),
        ],
        "yolov8m": [],
        "yolo11m": [],
    }
    out = fuse_detections(
        dets,
        orig_w=1000,
        orig_h=1000,
        mode="per_class_wbf",
        use_calibration=False,
        apply_consensus_filter=True,
    )
    assert len(out.findings) == 1
    f = out.findings[0]
    assert f.consensus_count == 1
    assert f.calibrated_prob == pytest.approx(0.88, abs=1e-3)
    assert f.ranking_score < 0.45
    assert f.calibrated_prob > f.ranking_score


def test_ensemble_fixed_single_model_consensus_rule_and_eval_mode():
    # Kiểm chứng sửa lỗi logic `and` cũ ở nhánh consensus_cnt == 1:
    # Lớp 0 (Aortic enlargement, không thuộc high_recall_classes) có single_boost = 0.12.
    # Khi user_conf_override = 0.25, base_thr = 0.25 -> cần max_single_raw >= 0.37.
    # Hộp 1/3 model với raw = 0.31 phải BỊ LOẠI ở production (eval_mode=False)
    # và gắn passes_operating_point=False ở eval_mode=True.
    dets_borderline = {
        "rtdetr_l": [
            RawDetection(0, 0.31, [400, 200, 560, 360], "rtdetr_l", "RT-DETR-L", "transformer"),
        ],
        "yolov8m": [],
        "yolo11m": [],
    }
    out_prod = fuse_detections(
        dets_borderline,
        orig_w=1000,
        orig_h=1000,
        mode="per_class_wbf",
        user_conf_override=0.25,
        use_calibration=False,
        apply_consensus_filter=True,
        eval_mode=False,
    )
    assert len(out_prod.findings) == 0

    # Trong eval_mode=True với hộp cực thấp (0.03 < sàn cũ 0.08): KHÔNG bị cắt cụt cho PR/FROC!
    dets_low = {
        "rtdetr_l": [
            RawDetection(0, 0.03, [400, 200, 560, 360], "rtdetr_l", "RT-DETR-L", "transformer"),
        ],
        "yolov8m": [],
        "yolo11m": [],
    }
    out_eval = fuse_detections(
        dets_low,
        orig_w=1000,
        orig_h=1000,
        mode="per_class_wbf",
        user_conf_override=0.01,
        use_calibration=False,
        apply_consensus_filter=True,
        eval_mode=True,
    )
    assert len(out_eval.findings) == 1
    assert out_eval.findings[0].calibrated_prob == pytest.approx(0.03, abs=1e-3)
    assert out_eval.findings[0].passes_operating_point is False


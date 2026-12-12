from core.ensemble import RawDetection, calibrate_confidence, compute_iou, fuse_detections


def test_temperature_calibration_behavior():
    p = 0.85
    # T > 1 làm mềm xác suất (kéo gần 0.5 hơn), T < 1 làm sắc hơn
    assert calibrate_confidence(p, 1.5) < p
    assert calibrate_confidence(p, 0.7) > p
    assert abs(calibrate_confidence(p, 1.0) - p) < 1e-6


def test_per_class_wbf_fuses_agreeing_boxes_and_keeps_multilabel():
    dets = {
        "rtdetr_l": [
            RawDetection(7, 0.72, [100, 100, 300, 350], "rtdetr_l", "RT-DETR-L", "transformer"),
            RawDetection(1, 0.80, [350, 450, 680, 760], "rtdetr_l", "RT-DETR-L", "transformer"),
        ],
        "yolov8m": [
            RawDetection(7, 0.78, [105, 95, 295, 345], "yolov8m", "YOLOv8m", "cnn"),
            RawDetection(1, 0.84, [355, 455, 675, 755], "yolov8m", "YOLOv8m", "cnn"),
        ],
        "yolo11m": [
            RawDetection(7, 0.75, [102, 104, 305, 348], "yolo11m", "YOLO11m", "cnn"),
        ],
    }
    out = fuse_detections(dets, orig_w=1000, orig_h=1000, mode="per_class_wbf")
    assert len(out.findings) == 2
    # Pneumothorax (severity 3) phải được xếp trước Cardiomegaly (severity 2)
    assert out.findings[0].class_name == "Pneumothorax"
    assert out.findings[0].consensus_count == 3
    assert out.findings[1].class_name == "Cardiomegaly"
    assert out.findings[1].consensus_count == 2
    assert out.max_severity == 3
    assert out.is_warning is True


def test_no_finding_suppresses_weak_single_model_fp():
    dets = {
        "rtdetr_l": [
            RawDetection(0, 0.20, [400, 200, 550, 350], "rtdetr_l", "RT-DETR-L", "transformer"),
        ],
        "yolov8m": [],
        "yolo11m": [],
    }
    out = fuse_detections(dets, orig_w=1000, orig_h=1000, mode="per_class_wbf", apply_consensus_filter=True)
    assert len(out.findings) == 0
    assert out.is_warning is False
    assert out.top_confidence == 0.0
    assert "Không phát hiện bất thường" in out.summary_label


def test_transformer_cnn_disagreement_raises_uncertainty():
    dets = {
        "rtdetr_l": [
            RawDetection(4, 0.88, [200, 200, 280, 280], "rtdetr_l", "RT-DETR-L", "transformer"),
        ],
        "yolov8m": [],
        "yolo11m": [],
    }
    out = fuse_detections(dets, orig_w=1000, orig_h=1000, mode="per_class_wbf", apply_consensus_filter=True)
    assert len(out.findings) == 1
    assert out.transformer_cnn_disagree is True
    assert out.uncertainty_level == "High"


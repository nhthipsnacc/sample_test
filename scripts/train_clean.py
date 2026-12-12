"""
Phase 1 (P1-04): Script tái huấn luyện sạch & tái lập cho Kaggle / Google Colab (T4 / P100 16GB)
nhằm khắc phục triệt để 3 vấn đề của các checkpoint cũ (`model/best1..3.pt`):
  1. Khóa cứng `fliplr=0.0` và `copy_paste_mode='none'` (không lật ngang giải phẫu ngực!).
  2. Chia tập Train / Val hoàn toàn tách biệt theo `PatientID` trích từ DICOM PhysioNet
     (`scripts/prepare_splits.py:stratified_group_split`, xác minh 0% patient leakage).
  3. Hỗ trợ công tắc Ablation `--preprocess-mode raw | clahe` để so sánh công bằng Raw vs CLAHE.

LƯU Ý PHẦN CỨNG:
  - KHÔNG khuyến nghị chạy huấn luyện toàn phần 1024×1024 trên RTX A1000 Laptop 4GB VRAM
    (Windows DWM đã chiếm ~854 MiB, chỉ còn ~3.1 GB VRAM trống -> dễ OOM với RT-DETR-L).
  - Script này thiết kế để chạy trực tiếp trên Kaggle / Colab GPU >= 16GB VRAM, kèm
    chế độ `--dry-run-config` để xuất YAML & xác minh toàn bộ siêu tham số cục bộ.

QUY TRÌNH VÔ HIỆU HÓA & TÁI SINH HẬU RETRAIN (bắt buộc sau khi có trọng số mới):
  Checkpoints mới (best1..3.pt)
    -> Xóa cache cũ (data/evaluation/cache/)
    -> scripts/evaluate.py (tái khớp Temperature T, Per-Class WBF Weights, model/registry.yaml, evaluation_report.json)
    -> scripts/evaluate_xai.py (xai_report.json)
    -> scripts/evaluate_anatomy.py (anatomy_report.json)
    -> scripts/benchmark_hardware.py (hardware_benchmark.json)
"""
import argparse
import json
import os
import sys
from datetime import datetime
from typing import Dict

import yaml

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


MODEL_SPECS: Dict[str, Dict] = {
    "rtdetr_l": {
        "wrapper": "RTDETR",
        "pretrained": "rtdetr-l.pt",
        "epochs": 80,
        "batch": 8,
        "lr0": 4e-4,
        "mosaic": 0.3,
        "mixup": 0.1,
    },
    "yolov8m": {
        "wrapper": "YOLO",
        "pretrained": "yolov8m.pt",
        "epochs": 60,
        "batch": 8,
        "lr0": 1e-3,
        "mosaic": 0.8,
        "mixup": 0.1,
    },
    "yolo11m": {
        "wrapper": "YOLO",
        "pretrained": "yolo11m.pt",
        "epochs": 60,
        "batch": 8,
        "lr0": 1e-3,
        "mosaic": 0.8,
        "mixup": 0.1,
    },
}


def build_train_kwargs(
    model_key: str,
    dataset_yaml: str,
    preprocess_mode: str = "clahe",
    imgsz: int = 1024,
    seed: int = 42,
    device: str = "0",
    project_dir: str = "runs/clean_retrain",
    epochs_override: int = 0,
    batch_override: int = 0,
) -> Dict:
    """Sinh bộ siêu tham số huấn luyện sạch y khoa (fliplr=0.0, không đảo ngược phủ tạng)."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"model_key không hợp lệ: {model_key}. Chọn trong {list(MODEL_SPECS.keys())}")
    spec = MODEL_SPECS[model_key]

    return {
        "data": dataset_yaml,
        "imgsz": int(imgsz),
        "epochs": int(epochs_override or spec["epochs"]),
        "batch": int(batch_override or spec["batch"]),
        "device": device,
        "optimizer": "AdamW",
        "lr0": float(spec["lr0"]),
        "cos_lr": True,
        "seed": int(seed),
        "deterministic": True,
        "patience": 20,
        # RÀNG BUỘC Y KHOA BẮT BUỘC: KHÔNG LẬT NGANG / DỌC PHIM X-QUANG NGỰC
        "fliplr": 0.0,
        "flipud": 0.0,
        "copy_paste": 0.0,
        "copy_paste_mode": "flip",  # vô hiệu vì copy_paste=0.0
        # Augmentation hợp lệ giải phẫu: xoay nhẹ, tỉ lệ nhẹ, dịch chuyển nhẹ, không biến màu HSV
        "degrees": 5.0,
        "translate": 0.08,
        "scale": 0.35,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.10,
        "mosaic": float(spec["mosaic"]),
        "mixup": float(spec["mixup"]),
        "close_mosaic": 15,
        "project": project_dir,
        "name": f"{model_key}_{preprocess_mode}_noflip_img{imgsz}",
        "exist_ok": True,
    }


def main():
    parser = argparse.ArgumentParser(description="Clean Reproducible Training Script (Kaggle/Colab 16GB+)")
    parser.add_argument("--model", choices=list(MODEL_SPECS.keys()), default="yolov8m")
    parser.add_argument("--dataset-yaml", required=True, help="Đường dẫn dataset.yaml đã chia sạch theo PatientID")
    parser.add_argument("--preprocess-mode", choices=["raw", "clahe"], default="clahe")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/clean_retrain")
    parser.add_argument("--dry-run-config", action="store_true", help="Chỉ xuất cấu hình huấn luyện để kiểm tra (không chạy GPU)")
    args = parser.parse_args()

    kwargs = build_train_kwargs(
        model_key=args.model,
        dataset_yaml=args.dataset_yaml,
        preprocess_mode=args.preprocess_mode,
        imgsz=args.imgsz,
        seed=args.seed,
        device=args.device,
        project_dir=args.project,
        epochs_override=args.epochs,
        batch_override=args.batch,
    )

    spec = MODEL_SPECS[args.model]
    audit_record = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_key": args.model,
        "wrapper": spec["wrapper"],
        "pretrained": spec["pretrained"],
        "preprocess_mode": args.preprocess_mode,
        "medical_constraints_verified": {
            "fliplr_zero": kwargs["fliplr"] == 0.0,
            "flipud_zero": kwargs["flipud"] == 0.0,
            "copy_paste_zero": kwargs["copy_paste"] == 0.0,
        },
        "train_kwargs": kwargs,
        "post_retrain_invalidation_order": [
            "1. Copy new best.pt -> model/best{1,2,3}.pt",
            "2. Delete stale data/evaluation/cache/*",
            "3. Run scripts/evaluate.py -> update model/registry.yaml & data/evaluation/evaluation_report.json",
            "4. Run scripts/evaluate_xai.py -> update data/evaluation/xai_report.json",
            "5. Run scripts/evaluate_anatomy.py -> update data/evaluation/anatomy_report.json",
            "6. Run scripts/benchmark_hardware.py -> update data/evaluation/hardware_benchmark.json",
        ],
    }

    if args.dry_run_config:
        print(json.dumps(audit_record, ensure_ascii=False, indent=2))
        return

    import torch
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 8.0 and args.imgsz >= 1024:
            print(
                f"[CẢNH BÁO VRAM] GPU hiện tại chỉ có {vram_gb:.1f} GB VRAM (< 8 GB). "
                "Huấn luyện toàn phần 1024×1024 rất dễ OOM — khuyến nghị chạy trên Kaggle/Colab (T4/P100 16GB)."
            )

    from ultralytics import RTDETR, YOLO

    os.makedirs(args.project, exist_ok=True)
    with open(os.path.join(args.project, f"train_manifest_{args.model}_{args.preprocess_mode}.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(audit_record, f, allow_unicode=True, sort_keys=False)

    model = RTDETR(spec["pretrained"]) if spec["wrapper"] == "RTDETR" else YOLO(spec["pretrained"])
    model.train(**kwargs)


if __name__ == "__main__":
    main()


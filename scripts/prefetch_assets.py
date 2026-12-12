"""
Phase 4 (P4-03): Đóng gói & kiểm chứng tài sản trọng số offline cho trình diễn 100% không cần Internet.
Sao chép/xác minh trọng số TorchXRayVision ChestX-Det PSPNet (`pspnet_chestxray_best_model_4.pth`)
từ cache người dùng vào `model/pspnet_chestxray_best_model_4.pth` và kiểm tra đủ 3 checkpoint `best1..3.pt`.
"""
import argparse
import hashlib
import os
import shutil
import sys
from typing import Dict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.anatomy import PSPNET_WEIGHTS_FILENAME


def _sha256_prefix(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def prefetch_offline_assets(download_if_missing: bool = False) -> Dict:
    model_dir = os.path.join(BASE_DIR, "model")
    os.makedirs(model_dir, exist_ok=True)
    dst_pspnet = os.path.join(model_dir, PSPNET_WEIGHTS_FILENAME)

    candidate_sources = [
        os.path.join(os.path.expanduser("~"), ".torchxrayvision", "models_data", PSPNET_WEIGHTS_FILENAME),
        os.path.join(os.environ.get("TORCHXRAYVISION_CACHE", ""), PSPNET_WEIGHTS_FILENAME),
        os.path.join(os.environ.get("TORCHXRAYVISION_CACHE", ""), "models_data", PSPNET_WEIGHTS_FILENAME),
    ]

    status = {"pspnet": {}, "detectors": {}}

    if os.path.isfile(dst_pspnet) and os.path.getsize(dst_pspnet) > 10_000_000:
        status["pspnet"] = {
            "ready": True,
            "action": "already_present",
            "path": dst_pspnet,
            "size_mb": round(os.path.getsize(dst_pspnet) / (1024 * 1024), 2),
            "sha256_prefix": _sha256_prefix(dst_pspnet),
        }
    else:
        copied = False
        for src in candidate_sources:
            if src and os.path.isfile(src) and os.path.getsize(src) > 10_000_000:
                shutil.copy2(src, dst_pspnet)
                status["pspnet"] = {
                    "ready": True,
                    "action": "copied_from_local_cache",
                    "source": src,
                    "path": dst_pspnet,
                    "size_mb": round(os.path.getsize(dst_pspnet) / (1024 * 1024), 2),
                    "sha256_prefix": _sha256_prefix(dst_pspnet),
                }
                copied = True
                break

        if not copied and download_if_missing:
            try:
                import torchxrayvision as xrv
                xrv.baseline_models.chestx_det.PSPNet(cache_dir=model_dir)
                status["pspnet"] = {
                    "ready": os.path.isfile(dst_pspnet),
                    "action": "downloaded_to_model_dir",
                    "path": dst_pspnet,
                    "size_mb": round(os.path.getsize(dst_pspnet) / (1024 * 1024), 2) if os.path.isfile(dst_pspnet) else 0.0,
                    "sha256_prefix": _sha256_prefix(dst_pspnet) if os.path.isfile(dst_pspnet) else "",
                }
            except Exception as e:
                status["pspnet"] = {"ready": False, "action": "download_failed", "error": str(e)}
        elif not copied:
            status["pspnet"] = {
                "ready": False,
                "action": "missing_locally",
                "expected_path": dst_pspnet,
                "hint": "Chạy với --download khi có mạng hoặc sao chép từ ~/.torchxrayvision/models_data/.",
            }

    for fname in ("best1.pt", "best2.pt", "best3.pt"):
        p = os.path.join(model_dir, fname)
        exists = os.path.isfile(p)
        status["detectors"][fname] = {
            "ready": exists,
            "path": p,
            "size_mb": round(os.path.getsize(p) / (1024 * 1024), 2) if exists else 0.0,
        }

    status["all_offline_assets_ready"] = bool(
        status["pspnet"].get("ready") and all(v["ready"] for v in status["detectors"].values())
    )
    return status


def main():
    parser = argparse.ArgumentParser(description="Đóng gói và kiểm chứng trọng số Offline (P4-03)")
    parser.add_argument("--download", action="store_true", help="Tải PSPNet trực tiếp vào model/ nếu chưa có trong cache")
    args = parser.parse_args()

    res = prefetch_offline_assets(download_if_missing=args.download)
    import json
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if not res["all_offline_assets_ready"]:
        sys.exit(1)


if __name__ == "__main__":
    main()


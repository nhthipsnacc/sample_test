"""
Phase 4 (P4-05): Benchmark phần cứng chuẩn khoa học trên NVIDIA RTX A1000 Laptop 4GB VRAM + 16GB RAM:
  - Đo đầy đủ 3 tầng bộ nhớ GPU: `max_memory_allocated`, `max_memory_reserved` và `pynvml` (bao gồm Windows DWM).
  - Warm-up + `torch.cuda.synchronize()` trước và sau mỗi phép đo.
  - Chạy trên >= 10 ảnh đa dạng (Normal, Multi-lesion, DICOM `sample_cardiomegaly_PA.dcm`, PNG),
    báo cáo `mean ± std` và `p95` latency.
  - Bao gồm đối chứng inference-only `no_swap` (`vram_strategy="no_swap"`, gọi `ENGINE.release_all_to_cpu()` ngay sau đó).
  - Khớp cấu hình production cho XAI (`include_per_class=True`) và bổ sung End-to-End Pipeline latency
    (preprocess + inference + WBF + PSPNet CTR + render).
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

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.anatomy import ANATOMY_ANALYZER, localize_anatomical_region
from core.ensemble import fuse_detections
from core.inference import ENGINE, get_gpu_vram_mb
from core.preprocess import preprocess_medical_image
from core.xai import (
    generate_detection_gradcam,
    generate_dual_architecture_xai,
    render_consensus_map,
    render_ensemble_image,
)


def _sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_cuda_peaks():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(0)
        except Exception:
            pass


def _read_vram_peaks() -> Tuple[float, float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0, 0.0
    _sync_cuda()
    info = get_gpu_vram_mb()
    return float(info["peak_mb"]), float(info["peak_reserved_mb"]), float(info["nvml_used_mb"])


def _summarize_runs(
    label: str,
    latencies: List[float],
    alloc_peaks: List[float],
    res_peaks: List[float],
    nvml_peaks: List[float],
    extra: Dict = None,
) -> Dict:
    arr = np.asarray(latencies, dtype=np.float64)
    mean_ms = float(np.mean(arr)) if arr.size else 0.0
    std_ms = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    p95_ms = float(np.percentile(arr, 95)) if arr.size else 0.0
    pk_alloc = float(max(alloc_peaks)) if alloc_peaks else 0.0
    pk_res = float(max(res_peaks)) if res_peaks else 0.0
    pk_nvml = float(max(nvml_peaks)) if nvml_peaks else 0.0
    out = {
        "label": label,
        "n_images": int(arr.size),
        "mean_latency_ms": round(mean_ms, 1),
        "std_latency_ms": round(std_ms, 1),
        "p95_latency_ms": round(p95_ms, 1),
        "fps": round(1000.0 / max(1.0, mean_ms), 2),
        "peak_vram_mb": round(pk_alloc, 1),  # backward-compatible alias for allocated
        "peak_vram_allocated_mb": round(pk_alloc, 1),
        "peak_vram_reserved_mb": round(pk_res, 1),
        "peak_nvml_used_mb": round(pk_nvml, 1),
        "within_4gb_budget": bool(pk_res < 3500.0 and (pk_nvml == 0.0 or pk_nvml < 3950.0)),
    }
    if extra:
        out.update(extra)
    return out


def _collect_diverse_samples(sample_dir: str, val_dir: str, min_images: int = 12) -> List[Dict]:
    """Thu thập >= 10 ảnh đa dạng: DICOM thật, Normal, Single-lesion, Multi-lesion PNG."""
    samples: List[Dict] = []
    seen_paths = set()

    if os.path.isdir(sample_dir):
        for fn in sorted(os.listdir(sample_dir)):
            if not fn.lower().endswith((".dcm", ".dicom", ".png", ".jpg", ".jpeg")):
                continue
            p = os.path.join(sample_dir, fn)
            kind = "dicom" if fn.lower().endswith((".dcm", ".dicom")) else (
                "normal" if "normal" in fn.lower() else (
                    "multi_lesion" if "multi" in fn.lower() else "abnormal_png"
                )
            )
            samples.append({"path": p, "name": fn, "category": kind})
            seen_paths.add(os.path.abspath(p))

    img_dir = os.path.join(val_dir, "images")
    lbl_dir = os.path.join(val_dir, "labels")
    if os.path.isdir(img_dir) and len(samples) < min_images:
        normals, multis, singles = [], [], []
        for fn in sorted(os.listdir(img_dir)):
            if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            p = os.path.join(img_dir, fn)
            if os.path.abspath(p) in seen_paths:
                continue
            stem = os.path.splitext(fn)[0]
            lp = os.path.join(lbl_dir, f"{stem}.txt")
            n_lines = 0
            if os.path.exists(lp):
                with open(lp, "r", encoding="utf-8") as f:
                    n_lines = sum(1 for ln in f if ln.strip())
            if n_lines == 0:
                normals.append({"path": p, "name": fn, "category": "normal"})
            elif n_lines >= 4:
                multis.append({"path": p, "name": fn, "category": "multi_lesion"})
            else:
                singles.append({"path": p, "name": fn, "category": "abnormal_png"})

        # Xen kẽ Normal & Multi-lesion để tập benchmark thực sự đa dạng
        interleaved = []
        for i in range(max(len(normals), len(multis), len(singles))):
            if i < len(normals):
                interleaved.append(normals[i])
            if i < len(multis):
                interleaved.append(multis[i])
            if i < len(singles):
                interleaved.append(singles[i])

        for item in interleaved:
            if len(samples) >= min_images:
                break
            samples.append(item)

    return samples


def main():
    parser = argparse.ArgumentParser(description="Benchmark phần cứng RTX A1000 4GB VRAM (Phase 4 P4-05)")
    parser.add_argument("--sample-dir", default="data/demo_cases")
    parser.add_argument("--val-dir", default="data/val_subset")
    parser.add_argument("--out-path", default="data/evaluation/hardware_benchmark.json")
    parser.add_argument("--num-images", type=int, default=12)
    parser.add_argument("--cpu-images", type=int, default=3)
    args = parser.parse_args()

    samples = _collect_diverse_samples(args.sample_dir, args.val_dir, min_images=max(10, args.num_images))
    if not samples:
        print("Không tìm thấy ảnh mẫu để benchmark.")
        return

    print(f"[Bench] Tập mẫu đa dạng ({len(samples)} ảnh): " + ", ".join(f"{s['name']}({s['category']})" for s in samples[:6]) + " ...")
    preps = [preprocess_medical_image(s["path"]) for s in samples]

    ENGINE.load_models()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    vram_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    baseline_vram = get_gpu_vram_mb()

    benchmarks: Dict[str, Dict] = {}

    # 1. Inference configs (CPU FP32, GPU FP32 Swap, GPU FP16 Swap, GPU FP16 No-Swap Control, GPU Fast FP16)
    configs = [
        {"key": "cpu_deep_fp32", "label": "CPU (FP32) — Ensemble 3 mô hình", "cuda": False, "fp16": False, "deep": True, "strategy": "sequential_swap", "limit": args.cpu_images},
    ]
    if torch.cuda.is_available():
        configs.extend([
            {"key": "gpu_deep_fp32", "label": f"{gpu_name} (FP32 Swap) — Ensemble 3 mô hình", "cuda": True, "fp16": False, "deep": True, "strategy": "sequential_swap", "limit": len(preps)},
            {"key": "gpu_deep_fp16", "label": f"{gpu_name} (FP16 Swap) — Ensemble 3 mô hình", "cuda": True, "fp16": True, "deep": True, "strategy": "sequential_swap", "limit": len(preps)},
            {"key": "gpu_deep_fp16_no_swap", "label": f"{gpu_name} (FP16 No-Swap Control, Inference-Only) — 3 mô hình", "cuda": True, "fp16": True, "deep": True, "strategy": "no_swap", "limit": len(preps)},
            {"key": "gpu_fast_fp16", "label": f"{gpu_name} (FP16) — Chế độ Nhanh (YOLOv8m)", "cuda": True, "fp16": True, "deep": False, "strategy": "sequential_swap", "limit": len(preps)},
        ])

    for cfg in configs:
        ENGINE.release_all_to_cpu()
        ENGINE.use_cuda = cfg["cuda"]
        ENGINE.device_str = "cuda:0" if cfg["cuda"] else "cpu"
        ENGINE.use_fp16 = cfg["fp16"]
        ENGINE.vram_strategy = cfg["strategy"]

        # Warm-up 1 lần trên GPU (bỏ qua trên CPU vì chậm)
        if cfg["cuda"]:
            ENGINE.run_inference(preps[0], deep_mode=cfg["deep"], raw_conf_thr=0.10)
            _sync_cuda()

        lats, allocs, ress, nvmls = [], [], [], []
        for p in preps[: cfg["limit"]]:
            if cfg["strategy"] != "no_swap":
                _reset_cuda_peaks()
            elif cfg["cuda"]:
                torch.cuda.reset_peak_memory_stats(0)
            _sync_cuda()
            t0 = time.perf_counter()
            _, perf = ENGINE.run_inference(p, deep_mode=cfg["deep"], raw_conf_thr=0.10)
            _sync_cuda()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lats.append(dt_ms)
            allocs.append(float(perf.get("vram_peak_mb", 0.0)))
            ress.append(float(perf.get("vram_reserved_peak_mb", 0.0)))
            nvmls.append(float(perf.get("nvml_used_mb", 0.0)))

        # BẮT BUỘC giải phóng toàn bộ model về CPU sau đối chứng no_swap (trước khi chạy Grad-CAM/PSPNet!)
        if cfg["strategy"] == "no_swap":
            ENGINE.release_all_to_cpu()
            ENGINE.vram_strategy = "sequential_swap"

        benchmarks[cfg["key"]] = _summarize_runs(cfg["label"], lats, allocs, ress, nvmls)
        b = benchmarks[cfg["key"]]
        print(
            f"  [Bench] {b['label']}: {b['mean_latency_ms']} ± {b['std_latency_ms']} ms (p95={b['p95_latency_ms']} ms) "
            f"| Alloc={b['peak_vram_allocated_mb']} MB | Res={b['peak_vram_reserved_mb']} MB | NVML={b['peak_nvml_used_mb']} MB"
        )

    # Khôi phục chế độ production GPU FP16 Sequential Swap
    ENGINE.release_all_to_cpu()
    ENGINE.use_cuda = torch.cuda.is_available()
    ENGINE.device_str = "cuda:0" if ENGINE.use_cuda else "cpu"
    ENGINE.use_fp16 = ENGINE.use_cuda
    ENGINE.vram_strategy = "sequential_swap"

    # Chạy sẵn inference + WBF trên từng ảnh mẫu để benchmark XAI đúng dữ liệu findings thật
    findings_per_sample = []
    for p in preps:
        h, w = p.original_rgb.shape[:2]
        raw_by_m, _ = ENGINE.run_inference(p, deep_mode=True, raw_conf_thr=0.10)
        ens = fuse_detections(raw_by_m, w, h, mode="per_class_wbf")
        findings_per_sample.append(ens.findings)

    # 2. On-Demand Dual-Architecture EigenCAM (3 models)
    generate_dual_architecture_xai(ENGINE, preps[0], findings_per_sample[0])  # warm-up
    lats, allocs, ress, nvmls = [], [], [], []
    for p, fnds in zip(preps, findings_per_sample):
        _reset_cuda_peaks()
        _sync_cuda()
        t0 = time.perf_counter()
        generate_dual_architecture_xai(ENGINE, p, fnds)
        _sync_cuda()
        lats.append((time.perf_counter() - t0) * 1000.0)
        a, r, nv = _read_vram_peaks()
        allocs.append(a); ress.append(r); nvmls.append(nv)
    benchmarks["gpu_xai_ondemand"] = _summarize_runs(
        "On-Demand Dual-Architecture EigenCAM (3 mô hình)", lats, allocs, ress, nvmls
    )

    # 3. On-Demand Detection HiResCAM matching production (include_per_class=True, gồm cả RT-DETR-L + YOLOv8m + YOLO11m)
    generate_detection_gradcam(ENGINE, preps[0], findings_per_sample[0], method="hirescam", include_per_class=True)  # warm-up
    lats, allocs, ress, nvmls = [], [], [], []
    for p, fnds in zip(preps, findings_per_sample):
        _reset_cuda_peaks()
        _sync_cuda()
        t0 = time.perf_counter()
        generate_detection_gradcam(ENGINE, p, fnds, method="hirescam", include_per_class=True)
        _sync_cuda()
        lats.append((time.perf_counter() - t0) * 1000.0)
        a, r, nv = _read_vram_peaks()
        allocs.append(a); ress.append(r); nvmls.append(nv)
    benchmarks["gpu_gradcam_ondemand"] = _summarize_runs(
        "On-Demand Detection HiResCAM (Production: include_per_class=True, Per-Instance, 3 mô hình)",
        lats, allocs, ress, nvmls,
        extra={"include_per_class": True, "models_included": ENGINE.loaded_model_keys},
    )
    b = benchmarks["gpu_gradcam_ondemand"]
    print(
        f"  [Bench] {b['label']}: {b['mean_latency_ms']} ± {b['std_latency_ms']} ms (p95={b['p95_latency_ms']} ms) "
        f"| Alloc={b['peak_vram_allocated_mb']} MB | Res={b['peak_vram_reserved_mb']} MB | NVML={b['peak_nvml_used_mb']} MB"
    )

    # 4. PSPNet 512 Aspect-Preserving Letterbox + CTR
    if ANATOMY_ANALYZER.is_available():
        ANATOMY_ANALYZER.segment_and_measure(preps[0].original_rgb, use_cuda=ENGINE.use_cuda)  # warm-up
        lats, allocs, ress, nvmls, sample_ctrs = [], [], [], [], []
        for p in preps:
            _reset_cuda_peaks()
            _sync_cuda()
            t0 = time.perf_counter()
            anat = ANATOMY_ANALYZER.segment_and_measure(p.original_rgb, use_cuda=ENGINE.use_cuda)
            _sync_cuda()
            lats.append((time.perf_counter() - t0) * 1000.0)
            a, r, nv = _read_vram_peaks()
            allocs.append(a); ress.append(r); nvmls.append(nv)
            if anat.get("ctr_ratio") is not None:
                sample_ctrs.append(float(anat["ctr_ratio"]))
        benchmarks["gpu_anatomy_ctr"] = _summarize_runs(
            "Lung & Heart Segmentation (PSPNet 512 Aspect-Preserving Letterbox) + CTR",
            lats, allocs, ress, nvmls,
            extra={"sample_ctr_mean": round(float(np.mean(sample_ctrs)), 3) if sample_ctrs else None},
        )
        b = benchmarks["gpu_anatomy_ctr"]
        print(
            f"  [Bench] {b['label']}: {b['mean_latency_ms']} ± {b['std_latency_ms']} ms (p95={b['p95_latency_ms']} ms) "
            f"| Alloc={b['peak_vram_allocated_mb']} MB | Res={b['peak_vram_reserved_mb']} MB | NVML={b['peak_nvml_used_mb']} MB"
        )

    # 5. End-to-End Pipeline Latency (Preprocess + 3-model FP16 Swap Inference + WBF + PSPNet CTR + Render)
    e2e_lats, e2e_allocs, e2e_ress, e2e_nvmls = [], [], [], []
    stage_breakdown = {"preprocess_ms": [], "inference_ms": [], "wbf_ms": [], "anatomy_ms": [], "render_ms": []}
    for s in samples:
        _reset_cuda_peaks()
        _sync_cuda()
        t_all = time.perf_counter()

        t1 = time.perf_counter()
        prep = preprocess_medical_image(s["path"])
        oh, ow = prep.original_rgb.shape[:2]
        stage_breakdown["preprocess_ms"].append((time.perf_counter() - t1) * 1000.0)

        t2 = time.perf_counter()
        raw_by_m, perf = ENGINE.run_inference(prep, deep_mode=True, tta_hflip=False, raw_conf_thr=0.10)
        _sync_cuda()
        stage_breakdown["inference_ms"].append((time.perf_counter() - t2) * 1000.0)

        t3 = time.perf_counter()
        ens = fuse_detections(raw_by_m, ow, oh, mode="per_class_wbf", use_calibration=True, apply_consensus_filter=True)
        stage_breakdown["wbf_ms"].append((time.perf_counter() - t3) * 1000.0)

        t4 = time.perf_counter()
        anat = ANATOMY_ANALYZER.segment_and_measure(prep.original_rgb, view_position=prep.dicom_meta.get("view_position"), use_cuda=ENGINE.use_cuda) if ANATOMY_ANALYZER.is_available() else {"masks": {}, "ctr_meta": {}}
        _sync_cuda()
        stage_breakdown["anatomy_ms"].append((time.perf_counter() - t4) * 1000.0)

        t5 = time.perf_counter()
        for f in ens.findings:
            _ = localize_anatomical_region(f.box, ow, oh, class_name=f.class_name, anatomy_masks=anat.get("masks", {}))
        _ = render_ensemble_image(prep.original_rgb, ens.findings, ctr_meta=anat.get("ctr_meta") or None)
        _ = render_consensus_map(prep.original_rgb, raw_by_m, ens.findings)
        stage_breakdown["render_ms"].append((time.perf_counter() - t5) * 1000.0)

        e2e_lats.append((time.perf_counter() - t_all) * 1000.0)
        a, r, nv = _read_vram_peaks()
        e2e_allocs.append(max(a, float(perf.get("vram_peak_mb", 0.0))))
        e2e_ress.append(max(r, float(perf.get("vram_reserved_peak_mb", 0.0))))
        e2e_nvmls.append(max(nv, float(perf.get("nvml_used_mb", 0.0))))

    benchmarks["gpu_e2e_pipeline"] = _summarize_runs(
        "End-to-End Pipeline (Preprocess + 3-Model FP16 Swap + WBF + PSPNet CTR + Render)",
        e2e_lats, e2e_allocs, e2e_ress, e2e_nvmls,
        extra={
            "stage_mean_ms": {k: round(float(np.mean(v)), 1) for k, v in stage_breakdown.items()},
        },
    )
    b = benchmarks["gpu_e2e_pipeline"]
    print(
        f"  [Bench] {b['label']}: {b['mean_latency_ms']} ± {b['std_latency_ms']} ms (p95={b['p95_latency_ms']} ms) "
        f"| Alloc={b['peak_vram_allocated_mb']} MB | Res={b['peak_vram_reserved_mb']} MB | NVML={b['peak_nvml_used_mb']} MB"
    )

    result = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu_name": gpu_name,
        "vram_total_mb": vram_total_mb,
        "baseline_nvml_used_mb": baseline_vram.get("nvml_used_mb", 0.0),
        "imgsz": 1024,
        "num_diverse_samples": len(samples),
        "sample_categories": {
            cat: sum(1 for s in samples if s["category"] == cat)
            for cat in sorted({s["category"] for s in samples})
        },
        "benchmarks": benchmarks,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[Bench] Hoàn tất! Kết quả lưu tại {args.out_path}")


if __name__ == "__main__":
    main()

import gc
import os
import queue
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    from ultralytics import YOLO, RTDETR
except ImportError:
    YOLO = None
    RTDETR = None

from core.config_loader import BASE_DIR, load_config, load_registry
from core.ensemble import RawDetection
from core.preprocess import PreprocessedImage, unletterbox_box


try:
    import pynvml
except ImportError:
    pynvml = None


def get_gpu_vram_mb() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_mb": 0.0,
            "peak_reserved_mb": 0.0,
            "nvml_used_mb": 0.0,
            "total_mb": 0.0,
        }
    props = torch.cuda.get_device_properties(0)
    nvml_used_mb = 0.0
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            nvml_used_mb = round(mem_info.used / (1024 * 1024), 1)
            pynvml.nvmlShutdown()
        except Exception:
            nvml_used_mb = 0.0
    return {
        "allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1),
        "reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1),
        "peak_mb": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(0) / (1024 * 1024), 1),
        "nvml_used_mb": nvml_used_mb,
        "total_mb": round(props.total_memory / (1024 * 1024), 1),
    }


def _cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class HybridInferenceEngine:
    """
    Engine suy luận tối ưu đặc thù cho NVIDIA RTX A1000 Laptop 4GB VRAM + 16GB RAM:
    - Giữ trọng số 3 mô hình trên RAM hệ thống (~500MB), không giữ cả 3 trên VRAM cùng lúc.
    - Chạy tuần tự từng mô hình trên GPU ở FP16 (half=True) + torch.inference_mode() ở ĐÚNG imgsz=1024.
    - Hỗ trợ Fast Mode (YOLOv8m) và Deep Hybrid Ensemble Mode (RT-DETR-L + YOLOv8m + YOLO11m).
    - Khóa bằng threading.Lock để GPU chỉ xử lý 1 tác vụ tại 1 thời điểm (chống OOM).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._models_ram: Dict[str, Any] = {}
        self._model_meta: Dict[str, Dict] = {}
        self._initialized = False
        self.cfg = load_config()
        self.registry = load_registry()
        hw = self.cfg.get("hardware", {})
        self.use_cuda = bool(hw.get("prefer_cuda", True)) and torch.cuda.is_available()
        self.device_str = "cuda:0" if self.use_cuda else "cpu"
        self.use_fp16 = bool(hw.get("use_fp16", True)) and self.use_cuda
        self.vram_strategy = hw.get("vram_strategy", "sequential_swap")

    @property
    def is_ready(self) -> bool:
        return len(self._models_ram) > 0

    @property
    def loaded_model_keys(self) -> List[str]:
        return list(self._models_ram.keys())

    def get_hardware_status(self) -> Dict:
        return {
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "fp16_enabled": self.use_fp16,
            "vram_strategy": self.vram_strategy,
            "loaded_models": self.loaded_model_keys,
            "model_version": self.registry.get("active_version", "v2.0-hybrid-ensemble"),
            "vram": get_gpu_vram_mb(),
        }

    def load_models(self, force_reload: bool = False) -> bool:
        """Nạp cả 3 model vào RAM (CPU) để sẵn sàng swap sang GPU không cần đọc ổ cứng lại."""
        with self._lock:
            if self._initialized and not force_reload:
                return self.is_ready
            if YOLO is None:
                print("[Engine] Thiếu thư viện ultralytics.")
                return False

            self.registry = load_registry(reload=True)
            models_cfg = self.registry.get("models", {})
            self._models_ram.clear()
            self._model_meta.clear()

            for m_key, meta in models_cfg.items():
                if not meta.get("enabled", True):
                    continue
                rel_path = meta.get("path", "")
                abs_path = rel_path if os.path.isabs(rel_path) else os.path.join(BASE_DIR, rel_path)
                if not os.path.exists(abs_path):
                    print(f"[Engine] Không tìm thấy file model: {abs_path}")
                    continue
                try:
                    wrapper_name = meta.get("wrapper", "YOLO").upper()
                    if wrapper_name == "RTDETR" and RTDETR is not None:
                        model = RTDETR(abs_path)
                    else:
                        model = YOLO(abs_path)
                    # Giữ model trên CPU RAM trước khi chạy để tiết kiệm VRAM 4GB
                    if hasattr(model, "model") and model.model is not None:
                        model.model.to("cpu")
                    self._models_ram[m_key] = model
                    self._model_meta[m_key] = meta
                    print(f"[Engine] Đã nạp {meta.get('display_name', m_key)} ({wrapper_name}) vào RAM.")
                except Exception as e:
                    print(f"[Engine] Lỗi nạp model {m_key}: {e}")

            self._initialized = True
            _cleanup_cuda()
            return self.is_ready

    def get_model_for_xai(self, model_key: str) -> Tuple[Any, Dict]:
        """Trả về model và metadata (caller phải tự giữ lock hoặc dùng context manager)."""
        if not self._initialized:
            self.load_models()
        return self._models_ram.get(model_key), self._model_meta.get(model_key, {})

    def _predict_single_model_on_bgr(
        self,
        model: Any,
        meta: Dict,
        model_key: str,
        bgr_1024: np.ndarray,
        lb_meta: Dict,
        conf_thr: float,
        tta_hflip: bool = False,
    ) -> List[RawDetection]:
        imgsz = int(meta.get("imgsz", 1024))
        display_name = meta.get("display_name", model_key)
        family = meta.get("family", "cnn")

        def _run_once(img_arr: np.ndarray, flipped: bool = False) -> List[RawDetection]:
            res_list = model.predict(
                source=img_arr,
                imgsz=imgsz,
                conf=conf_thr,
                device=self.device_str,
                half=self.use_fp16,
                verbose=False,
            )
            if not res_list:
                return []
            res = res_list[0]
            dets: List[RawDetection] = []
            if res.boxes is None or len(res.boxes) == 0:
                return dets

            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            clss = res.boxes.cls.detach().cpu().numpy()
            target_w = float(lb_meta["target_size"])

            for box_1024, c, cls_idx in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = float(box_1024[0]), float(box_1024[1]), float(box_1024[2]), float(box_1024[3])
                if flipped:
                    x1, x2 = target_w - x2, target_w - x1
                orig_box = unletterbox_box([x1, y1, x2, y2], lb_meta)
                if orig_box[2] - orig_box[0] < 2.0 or orig_box[3] - orig_box[1] < 2.0:
                    continue
                dets.append(
                    RawDetection(
                        class_id=int(cls_idx),
                        confidence=float(c),
                        box=orig_box,
                        model_key=model_key,
                        model_name=display_name,
                        family=family,
                    )
                )
            return dets

        dets = _run_once(bgr_1024, flipped=False)
        # Phase 3 (P3-03): Khóa cứng KHÔNG lật ngang phim X-quang ngực (bảo toàn giải phẫu tim/động mạch chủ/vòm hoành)
        if tta_hflip:
            print("[Engine] Bỏ qua tta_hflip=True: không cho phép lật ngang giải phẫu phim X-quang ngực.")
        return dets

    def run_inference(
        self,
        preprocessed: PreprocessedImage,
        deep_mode: bool = True,
        tta_hflip: bool = False,
        raw_conf_thr: float = 0.10,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> Tuple[Dict[str, List[RawDetection]], Dict[str, float]]:
        """
        Chạy suy luận an toàn VRAM cho 1 ảnh đã tiền xử lý.
        Trả về: (detections_by_model, perf_metrics {latency_ms, vram_peak_mb, device}).
        """
        if not self._initialized:
            self.load_models()
        if not self._models_ram:
            return {}, {"latency_ms": 0.0, "vram_peak_mb": 0.0, "device": self.device_str}

        # Chọn tập model theo Fast Mode hay Deep Hybrid Ensemble Mode
        if deep_mode:
            selected_keys = list(self._models_ram.keys())
        else:
            fast_keys = [k for k, m in self._model_meta.items() if m.get("is_fast_model")]
            selected_keys = fast_keys[:1] if fast_keys else [list(self._models_ram.keys())[0]]

        results_by_model: Dict[str, List[RawDetection]] = {}
        t0 = time.perf_counter()
        peak_vram_mb = 0.0
        peak_reserved_mb = 0.0

        with self._lock:
            if self.use_cuda:
                try:
                    torch.cuda.init()
                    torch.cuda.reset_peak_memory_stats(0)
                except Exception:
                    pass

            with torch.inference_mode():
                total_steps = len(selected_keys)
                for idx, m_key in enumerate(selected_keys, start=1):
                    model = self._models_ram[m_key]
                    meta = self._model_meta[m_key]
                    display_name = meta.get("display_name", m_key)

                    if progress_cb:
                        progress_cb(idx, total_steps, f"Đang chạy {display_name} ({idx}/{total_steps})...")

                    # Hỗ trợ định tuyến đầu vào Raw vs CLAHE riêng theo từng model_key (P1-04)
                    pref_mode = str(meta.get("preprocess_mode", "default")).lower()
                    if pref_mode == "raw" and preprocessed.raw_model_input_bgr is not None:
                        img_for_model = preprocessed.raw_model_input_bgr
                    else:
                        img_for_model = preprocessed.model_input_bgr

                    try:
                        dets = self._predict_single_model_on_bgr(
                            model=model,
                            meta=meta,
                            model_key=m_key,
                            bgr_1024=img_for_model,
                            lb_meta=preprocessed.letterbox_meta,
                            conf_thr=raw_conf_thr,
                            tta_hflip=False,
                        )
                        results_by_model[m_key] = dets
                    finally:
                        if self.use_cuda:
                            torch.cuda.synchronize()
                            cur_peak = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
                            cur_res = torch.cuda.max_memory_reserved(0) / (1024 * 1024)
                            peak_vram_mb = max(peak_vram_mb, cur_peak)
                            peak_reserved_mb = max(peak_reserved_mb, cur_res)
                            # Chuyển model về CPU RAM ngay nếu chiến lược là sequential_swap (bảo vệ 4GB VRAM)
                            if self.vram_strategy == "sequential_swap" and hasattr(model, "model") and model.model is not None:
                                model.model.to("cpu")
                                # Đưa về fp32 trên CPU để tương thích khi reload sang CUDA lần sau
                                if self.use_fp16:
                                    model.model.float()
                                torch.cuda.empty_cache()

            if self.vram_strategy == "sequential_swap":
                _cleanup_cuda()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        nvml_used = get_gpu_vram_mb().get("nvml_used_mb", 0.0) if self.use_cuda else 0.0
        perf = {
            "latency_ms": latency_ms,
            "vram_peak_mb": round(peak_vram_mb, 1),
            "vram_reserved_peak_mb": round(peak_reserved_mb, 1),
            "nvml_used_mb": round(nvml_used, 1),
            "device": self.device_str,
            "fp16": self.use_fp16,
            "vram_strategy": self.vram_strategy,
            "models_run": selected_keys,
        }
        return results_by_model, perf

    def release_all_to_cpu(self) -> None:
        """Đưa toàn bộ model về CPU FP32 (dùng sau nhánh đối chứng no_swap trong benchmark)."""
        with self._lock:
            for model in self._models_ram.values():
                if hasattr(model, "model") and model.model is not None:
                    model.model.to("cpu")
                    model.model.float()
            _cleanup_cuda()


class AsyncJobManager:
    """
    Hàng đợi bất đồng bộ đơn luồng cho GPU (1 job tại 1 thời điểm trên RTX A1000 4GB),
    giúp web phản hồi tức thì và hiển thị tiến độ phân tích thời gian thực.
    """

    def __init__(self):
        self._queue: "queue.Queue[Tuple[str, Callable]]" = queue.Queue()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run_loop, daemon=True, name="gpu-inference-worker")
        self._worker.start()

    def submit(self, fn: Callable[[Callable[[int, str], None]], Any], doctor_id: Optional[int] = None) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "doctor_id": doctor_id,
                "status": "queued",
                "progress": 0,
                "message": "Đang chờ hàng đợi GPU...",
                "result": None,
                "error": None,
                "created_at": time.time(),
            }
        self._queue.put((job_id, fn))
        return job_id

    def get_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def _update(self, job_id: str, **kwargs):
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(kwargs)

    def _run_loop(self):
        while True:
            job_id, fn = self._queue.get()
            self._update(job_id, status="running", progress=5, message="Đang khởi động phân tích...")
            try:
                def report(pct: int, msg: str):
                    self._update(job_id, progress=max(0, min(99, int(pct))), message=msg)

                result = fn(report)
                self._update(job_id, status="done", progress=100, message="Hoàn tất phân tích!", result=result)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._update(job_id, status="error", progress=100, message=f"Lỗi xử lý: {e}", error=str(e))
            finally:
                self._queue.task_done()
                # Dọn job cũ hơn 30 phút để tránh phình RAM
                now = time.time()
                with self._lock:
                    stale = [k for k, v in self._jobs.items() if now - v["created_at"] > 1800]
                    for k in stale:
                        self._jobs.pop(k, None)


# Singleton instances dùng chung toàn app
ENGINE = HybridInferenceEngine()
JOB_MANAGER = AsyncJobManager()

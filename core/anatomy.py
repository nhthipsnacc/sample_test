import gc
import os
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from core.config_loader import BASE_DIR, load_config

try:
    import torchxrayvision as xrv
except ImportError:
    xrv = None


PSPNET_WEIGHTS_FILENAME = "pspnet_chestxray_best_model_4.pth"


def get_ctr_thresholds() -> Tuple[float, float]:
    """Đọc ngưỡng CTR thống nhất (PA, AP) từ config.yaml (mặc định PA=0.50, AP=0.55)."""
    try:
        cfg = load_config()
        ctr_cfg = cfg.get("ctr", {}) or {}
        pa_thr = float(ctr_cfg.get("pa_threshold", 0.50))
        ap_thr = float(ctr_cfg.get("ap_threshold", 0.55))
        return pa_thr, ap_thr
    except Exception:
        return 0.50, 0.55


def resolve_pspnet_cache_dir() -> Optional[str]:
    """
    Ưu tiên tìm trọng số PSPNet cục bộ để đảm bảo 100% offline:
      1. `model/pspnet_chestxray_best_model_4.pth` trong repo
      2. Biến môi trường `TORCHXRAYVISION_CACHE` (trực tiếp hoặc trong `models_data/`)
      3. Fallback mặc định của TorchXRayVision (`~/.torchxrayvision/models_data/`)
    """
    local_model_dir = os.path.join(BASE_DIR, "model")
    if os.path.isfile(os.path.join(local_model_dir, PSPNET_WEIGHTS_FILENAME)):
        return local_model_dir

    env_cache = os.environ.get("TORCHXRAYVISION_CACHE", "").strip()
    if env_cache:
        if os.path.isfile(os.path.join(env_cache, PSPNET_WEIGHTS_FILENAME)):
            return env_cache
        sub = os.path.join(env_cache, "models_data")
        if os.path.isfile(os.path.join(sub, PSPNET_WEIGHTS_FILENAME)):
            return sub

    return None


def letterbox_gray_square(
    gray: np.ndarray,
    target_size: int = 512,
    fill_value: float = 0.0,
) -> Tuple[np.ndarray, Dict]:
    """
    Resize giữ nguyên tỉ lệ khung hình (aspect-preserving) và đệm đen thành hình vuông target_size x target_size
    trước khi đưa vào PSPNet, tránh làm méo hình học bóng tim và lồng ngực trên ảnh chữ nhật.
    """
    orig_h, orig_w = gray.shape[:2]
    scale = min(float(target_size) / float(max(1, orig_w)), float(target_size) / float(max(1, orig_h)))
    new_w = max(1, min(target_size, int(round(orig_w * scale))))
    new_h = max(1, min(target_size, int(round(orig_h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray.astype(np.float32), (new_w, new_h), interpolation=interp)

    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas = np.full((target_size, target_size), float(fill_value), dtype=np.float32)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    lb_meta = {
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "new_w": int(new_w),
        "new_h": int(new_h),
        "pad_x": int(pad_x),
        "pad_y": int(pad_y),
        "target_size": int(target_size),
        "scale": float(scale),
    }
    return canvas, lb_meta


def unletterbox_mask(mask_or_prob: np.ndarray, lb_meta: Dict, threshold: Optional[float] = None) -> np.ndarray:
    """
    Cắt bỏ viền đệm letterbox và ánh xạ mask/xác suất từ 512x512 về chính xác kích thước gốc (orig_h, orig_w).
    """
    pad_x = int(lb_meta["pad_x"])
    pad_y = int(lb_meta["pad_y"])
    new_w = int(lb_meta["new_w"])
    new_h = int(lb_meta["new_h"])
    orig_w = int(lb_meta["orig_w"])
    orig_h = int(lb_meta["orig_h"])

    cropped = mask_or_prob[pad_y:pad_y + new_h, pad_x:pad_x + new_w]
    if cropped.size == 0:
        return np.zeros((orig_h, orig_w), dtype=bool)

    if np.issubdtype(cropped.dtype, np.floating):
        resized = cv2.resize(cropped.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        thr = 0.5 if threshold is None else float(threshold)
        return resized > thr
    resized_u8 = cv2.resize(cropped.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return resized_u8 > 0


class AnatomyAnalyzer:
    """
    Phân tích giải phẫu học X-quang ngực bằng TorchXRayVision ChestX-Det PSPNet (14 cấu trúc):
    - Phân vùng Phổi Trái, Phổi Phải, Tim, Động mạch chủ, Trung thất (chuẩn Radiological Convention).
    - Resize giữ tỉ lệ khung hình (square letterbox 512x512) & ánh xạ mask ngược về ảnh gốc chính xác.
    - Tự động tính Chỉ số Tim-Ngực (CTR = Robust Max Heart Width / Max Thoracic Width) đọc ngưỡng từ config.yaml.
    - Tự động giải phóng VRAM sau suy luận để đảm bảo an toàn trên RTX A1000 4GB.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._model = None
        self._available = None

    def is_available(self) -> bool:
        return xrv is not None

    def _ensure_loaded(self) -> bool:
        if xrv is None:
            return False
        if self._model is not None:
            return True
        try:
            cache_dir = resolve_pspnet_cache_dir()
            if cache_dir is not None:
                self._model = xrv.baseline_models.chestx_det.PSPNet(cache_dir=cache_dir)
                src_info = cache_dir
            else:
                self._model = xrv.baseline_models.chestx_det.PSPNet()
                src_info = "default cache"
            self._model.eval()
            self._model.to("cpu")
            print(f"[Anatomy] Đã nạp TorchXRayVision ChestX-Det PSPNet (14 lớp giải phẫu) từ {src_info}.")
            return True
        except Exception as e:
            print(f"[Anatomy] Không thể nạp PSPNet (sẽ dùng fallback giải phẫu hình học): {e}")
            self._model = None
            return False

    @staticmethod
    def _largest_component(binary_mask: np.ndarray) -> np.ndarray:
        mask_u8 = (binary_mask > 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        if num_labels <= 1:
            return mask_u8.astype(bool)
        # Bỏ label 0 (background), giữ thành phần lớn nhất
        largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return labels == largest_idx

    @staticmethod
    def _compute_ctr_from_masks(
        heart_mask: np.ndarray,
        left_lung_mask: np.ndarray,
        right_lung_mask: np.ndarray,
        view_position: Optional[str] = None,
    ) -> Tuple[Optional[float], Dict]:
        """
        Tính Chỉ số Tim-Ngực (CTR) chuẩn X-quang:
        CTR = (Đường kính ngang bền vững của bóng tim) / (Đường kính ngang lớn nhất của lồng ngực).
        Cải tiến P3-04: giữ thành phần liên thông lớn nhất + đo bề rộng theo từng hàng ngang
        với lọc ngoại lai (95th percentile bề rộng hàng thay vì 1st..99th percentile toàn cục).
        """
        h, w = heart_mask.shape[:2]
        # Tăng tốc 50x trên ảnh độ phân giải cực cao (vd 4020x4892 Montgomery/DICOM) mà vẫn giữ nguyên tỉ lệ hình học
        max_dim = max(h, w)
        if max_dim > 1024:
            ds_scale = 1024.0 / float(max_dim)
            sw = max(64, int(round(w * ds_scale)))
            sh = max(64, int(round(h * ds_scale)))
            h_work = cv2.resize(heart_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            l_work = cv2.resize(left_lung_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            r_work = cv2.resize(right_lung_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            inv_sx = float(w) / float(sw)
            inv_sy = float(h) / float(sh)
            wh, ww = sh, sw
        else:
            h_work, l_work, r_work = heart_mask, left_lung_mask, right_lung_mask
            inv_sx = inv_sy = 1.0
            wh, ww = h, w

        heart_bin = AnatomyAnalyzer._largest_component(h_work)
        l_lung = AnatomyAnalyzer._largest_component(l_work)
        r_lung = AnatomyAnalyzer._largest_component(r_work)
        lungs_bin = l_lung | r_lung

        heart_ys, heart_xs = np.where(heart_bin)
        lung_ys, _ = np.where(lungs_bin)
        if len(heart_ys) < 100 or len(lung_ys) < 400:
            return None, {}

        # Đo bề rộng tim theo từng hàng ngang để loại ngoại lai ở đỉnh/rìa mạch máu
        heart_rows = np.unique(heart_ys)
        if len(heart_rows) >= 10:
            y_lo = int(np.percentile(heart_rows, 5))
            y_hi = int(np.percentile(heart_rows, 95))
            valid_h_rows = heart_rows[(heart_rows >= y_lo) & (heart_rows <= y_hi)]
        else:
            valid_h_rows = heart_rows

        row_spans: List[Tuple[int, int, int, int]] = []  # (width, y, x1, x2)
        for y in valid_h_rows:
            xs = np.where(heart_bin[int(y)])[0]
            if len(xs) >= 3:
                x1_r, x2_r = int(xs[0]), int(xs[-1])
                span_w = x2_r - x1_r
                if span_w >= 3:
                    row_spans.append((span_w, int(y), x1_r, x2_r))

        if not row_spans:
            return None, {}

        widths_arr = np.array([s[0] for s in row_spans], dtype=np.float64)
        p95_width = float(np.percentile(widths_arr, 95))
        # Chọn hàng thật có bề rộng gần nhất với mức p95 (đảm bảo tọa độ vẽ thước đo nhất quán)
        best_span = min(row_spans, key=lambda s: abs(float(s[0]) - p95_width))
        heart_w_work = max(1, int(best_span[0]))
        heart_y = int(round(best_span[1] * inv_sy))
        heart_x1 = int(round(best_span[2] * inv_sx))
        heart_x2 = int(round(best_span[3] * inv_sx))
        heart_w = max(1, heart_x2 - heart_x1)

        # Chiều ngang lồng ngực: quét từng hàng trong vùng thân phổi & dùng mức 98th percentile tránh gai đơn điểm
        lung_y_min = int(np.percentile(lung_ys, 15))
        lung_y_max = int(np.percentile(lung_ys, 98))
        thorax_spans: List[Tuple[int, int, int, int]] = []
        for y in range(lung_y_min, min(wh, lung_y_max + 1), 2):
            xs = np.where(lungs_bin[y])[0]
            if len(xs) >= 10:
                tx1, tx2 = int(xs[0]), int(xs[-1])
                tw = tx2 - tx1
                if tw > 0:
                    thorax_spans.append((tw, int(y), tx1, tx2))

        if not thorax_spans:
            return None, {}

        t_widths = np.array([s[0] for s in thorax_spans], dtype=np.float64)
        p98_thorax = float(np.percentile(t_widths, 98))
        best_t_span = min(thorax_spans, key=lambda s: abs(float(s[0]) - p98_thorax))
        best_thorax_w_work = int(best_t_span[0])
        best_ty = int(round(best_t_span[1] * inv_sy))
        best_tx1 = int(round(best_t_span[2] * inv_sx))
        best_tx2 = int(round(best_t_span[3] * inv_sx))
        best_thorax_w = max(1, best_tx2 - best_tx1)

        if best_thorax_w_work < max(40, int(0.25 * ww)):
            return None, {}

        ctr = round(float(heart_w_work) / float(best_thorax_w_work), 3)
        # Loại trừ giá trị phi sinh lý (ảnh sai/cắt hỏng)
        if ctr < 0.20 or ctr > 0.90:
            return None, {}

        pa_thr, ap_thr = get_ctr_thresholds()
        is_ap = (view_position or "").upper() == "AP"
        threshold = ap_thr if is_ap else pa_thr
        is_enlarged = ctr > threshold

        meta = {
            "ctr": ctr,
            "threshold": threshold,
            "is_cardiomegaly": is_enlarged,
            "view_position": view_position or "PA (giả định)",
            "heart_x1": heart_x1,
            "heart_x2": heart_x2,
            "heart_y": heart_y,
            "heart_w_px": heart_w,
            "thorax_x1": best_tx1,
            "thorax_x2": best_tx2,
            "thorax_y": best_ty,
            "thorax_w_px": best_thorax_w,
            "interpretation": (
                f"CTR = {ctr:.2f} (> {threshold:.2f}): Gợi ý bóng tim to"
                + (" (lưu ý phim AP dễ phóng đại giả)" if is_ap else "")
                if is_enlarged
                else f"CTR = {ctr:.2f} (≤ {threshold:.2f}): Trong giới hạn bình thường"
            ),
        }
        return ctr, meta

    def segment_and_measure(
        self,
        original_rgb: np.ndarray,
        view_position: Optional[str] = None,
        use_cuda: bool = True,
    ) -> Dict:
        """
        Chạy phân vùng giải phẫu PSPNet (letterbox vuông 512x512 giữ tỉ lệ khung hình)
        -> cắt viền và ánh xạ mask về kích thước ảnh gốc -> tính CTR.
        Trả về dict gồm masks (left_lung, right_lung, heart, aorta, mediastinum) và ctr_ratio/ctr_meta.
        """
        result = {
            "available": False,
            "masks": {},
            "ctr_ratio": None,
            "ctr_meta": {},
        }

        with self._lock:
            if not self._ensure_loaded():
                return result

            device = torch.device("cuda:0" if (use_cuda and torch.cuda.is_available()) else "cpu")
            try:
                gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
                # Phase 3 (P3-04): Letterbox vuông 512x512 giữ nguyên tỉ lệ khung hình (đệm nền đen 0 -> -1024)
                img_512_u8, lb_meta = letterbox_gray_square(gray, target_size=512, fill_value=0.0)
                img_512_norm = (2.0 * (img_512_u8 / 255.0) - 1.0) * 1024.0
                tensor = torch.from_numpy(img_512_norm)[None, None, ...].to(device)

                self._model.to(device)
                with torch.inference_mode():
                    logits = self._model(tensor)
                    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

                targets = list(self._model.targets)
                wanted = {
                    "left_lung": "Left Lung",
                    "right_lung": "Right Lung",
                    "heart": "Heart",
                    "aorta": "Aorta",
                    "mediastinum": "Mediastinum",
                }
                masks_orig = {}
                for k, t_name in wanted.items():
                    if t_name in targets:
                        idx = targets.index(t_name)
                        masks_orig[k] = unletterbox_mask(probs[idx], lb_meta, threshold=0.5)

                ctr_ratio, ctr_meta = None, {}
                if all(k in masks_orig for k in ("heart", "left_lung", "right_lung")):
                    ctr_ratio, ctr_meta = self._compute_ctr_from_masks(
                        masks_orig["heart"],
                        masks_orig["left_lung"],
                        masks_orig["right_lung"],
                        view_position=view_position,
                    )

                result["available"] = True
                result["masks"] = masks_orig
                result["ctr_ratio"] = ctr_ratio
                result["ctr_meta"] = ctr_meta
            except Exception as e:
                print(f"[Anatomy] Lỗi khi chạy PSPNet: {e}")
            finally:
                if self._model is not None:
                    self._model.to("cpu")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return result


def localize_anatomical_region(
    box: List[float],
    orig_w: int,
    orig_h: int,
    class_name: str = "",
    anatomy_masks: Optional[Dict[str, np.ndarray]] = None,
) -> str:
    """
    Định vị vùng giải phẫu theo ĐÚNG QUY ƯỚC X-QUANG (Radiological Convention):
    - Nửa TRÁI màn hình = Phổi PHẢI của bệnh nhân.
    - Nửa PHẢI màn hình = Phổi TRÁI của bệnh nhân.
    Ưu tiên dùng mask phân vùng thật từ PSPNet nếu có, fallback về tọa độ chuẩn X-quang.
    """
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(orig_w, max(x1 + 1, x2)), min(orig_h, max(y1 + 1, y2))

    # Các cấu trúc trung tâm đặc thù
    cls_lower = class_name.lower()
    if "cardiomegaly" in cls_lower:
        return "Vùng bóng tim / Trung thất dưới"
    if "aortic" in cls_lower:
        return "Cung động mạch chủ / Trung thất trên"

    box_area = float(max(1, (x2 - x1) * (y2 - y1)))
    cy = 0.5 * (y1 + y2)
    cx = 0.5 * (x1 + x2)

    if anatomy_masks and ("right_lung" in anatomy_masks and "left_lung" in anatomy_masks):
        r_mask = anatomy_masks["right_lung"]
        l_mask = anatomy_masks["left_lung"]
        h_mask = anatomy_masks.get("heart")
        m_mask = anatomy_masks.get("mediastinum")

        r_ov = float(np.sum(r_mask[y1:y2, x1:x2])) / box_area
        l_ov = float(np.sum(l_mask[y1:y2, x1:x2])) / box_area
        h_ov = float(np.sum(h_mask[y1:y2, x1:x2])) / box_area if h_mask is not None else 0.0
        m_ov = float(np.sum(m_mask[y1:y2, x1:x2])) / box_area if m_mask is not None else 0.0

        # Xác định ranh giới dọc của phổi để chia 1/3 trên - giữa - dưới chính xác theo giải phẫu thật
        combined_lung = r_mask | l_mask
        lung_ys = np.where(combined_lung)[0]
        if len(lung_ys) > 50:
            ly_top = float(np.percentile(lung_ys, 2))
            ly_bot = float(np.percentile(lung_ys, 98))
            rel_y = (cy - ly_top) / max(1.0, ly_bot - ly_top)
        else:
            rel_y = cy / float(max(orig_h, 1))

        if rel_y < 0.33:
            zone = "1/3 trên (Đỉnh phổi)"
        elif rel_y < 0.68:
            zone = "1/3 giữa (Vùng rốn/giữa phổi)"
        else:
            zone = "1/3 dưới (Đáy phổi / Góc sườn hoành)"

        if r_ov > 0.15 and l_ov > 0.15:
            return f"Lan tỏa hai bên phổi ({zone})"
        if r_ov >= l_ov and r_ov > 0.08:
            return f"{zone} — Phổi Phải"
        if l_ov > r_ov and l_ov > 0.08:
            return f"{zone} — Phổi Trái"
        if (h_ov + m_ov) > 0.25:
            return "Vùng trung thất / Bóng tim"

    # Fallback hình học theo ĐÚNG quy ước X-quang (trái ảnh = Phổi Phải bệnh nhân!)
    rel_x = cx / float(max(orig_w, 1))
    rel_y = cy / float(max(orig_h, 1))

    if rel_y < 0.36:
        zone = "1/3 trên (Đỉnh phổi)"
    elif rel_y < 0.66:
        zone = "1/3 giữa"
    else:
        zone = "1/3 dưới (Đáy phổi)"

    if (x2 - x1) > 0.55 * orig_w:
        return f"Lan tỏa hai bên phổi ({zone})"
    if rel_x < 0.44:
        return f"{zone} — Phổi Phải"
    if rel_x > 0.56:
        return f"{zone} — Phổi Trái"
    return "Vùng trung thất / Trung tâm"


ANATOMY_ANALYZER = AnatomyAnalyzer()


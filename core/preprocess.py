import os
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from PIL import Image

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut, apply_modality_lut
except ImportError:
    pydicom = None
    apply_voi_lut = None
    apply_modality_lut = None

from core.config_loader import load_config


@dataclass
class PreprocessedImage:
    original_rgb: np.ndarray          # (H, W, 3) uint8 - ảnh gốc đã chuẩn hóa đúng cực tính X-quang
    clahe_rgb: np.ndarray             # (H, W, 3) uint8 - ảnh CLAHE ở độ phân giải gốc
    model_input_bgr: np.ndarray       # (1024, 1024, 3) uint8 - letterbox BGR đưa vào YOLO/RT-DETR
    letterbox_meta: Dict              # orig_w, orig_h, target_size, scale, pad_x, pad_y, new_w, new_h
    dicom_meta: Dict = field(default_factory=dict)
    qc_status: str = "pass"           # pass / warning / rejected
    qc_messages: List[str] = field(default_factory=list)
    raw_model_input_bgr: Optional[np.ndarray] = None  # (1024, 1024, 3) uint8 - letterbox KHÔNG CLAHE (hỗ trợ ablation & routing theo model)


def _safe_normalize_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    denom = max_v - min_v
    if denom < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    norm = (arr - min_v) / denom
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


def _extract_pixel_spacing(dcm) -> Optional[List[float]]:
    for attr in ("ImagerPixelSpacing", "PixelSpacing"):
        if hasattr(dcm, attr):
            val = getattr(dcm, attr)
            try:
                vals = [float(x) for x in val]
                if len(vals) >= 2 and vals[0] > 0 and vals[1] > 0:
                    return [vals[0], vals[1]]
            except Exception:
                pass
    return None


def read_dicom_array(dicom_path: str) -> Tuple[np.ndarray, Dict]:
    """Đọc ảnh DICOM chuẩn y khoa: Modality LUT -> VOI LUT -> xử lý MONOCHROME1 -> uint8."""
    if pydicom is None:
        raise RuntimeError("Thiếu thư viện pydicom để đọc file DICOM.")

    dcm = pydicom.dcmread(dicom_path, force=True)
    pixel_array = dcm.pixel_array

    # Nếu DICOM multi-frame, lấy frame đầu tiên
    if pixel_array.ndim == 3 and pixel_array.shape[-1] not in (3, 4):
        pixel_array = pixel_array[0]

    # Áp dụng Modality LUT (RescaleSlope / RescaleIntercept) nếu có
    try:
        if apply_modality_lut is not None and ("RescaleSlope" in dcm or "ModalityLUTSequence" in dcm):
            img = apply_modality_lut(pixel_array, dcm)
        else:
            img = pixel_array
    except Exception:
        img = pixel_array

    # Áp dụng VOI LUT (WindowCenter / WindowWidth) nếu có
    try:
        if apply_voi_lut is not None and ("WindowWidth" in dcm or "VOILUTSequence" in dcm):
            img = apply_voi_lut(img, dcm)
    except Exception:
        pass

    # QUAN TRỌNG: Kiểm tra MONOCHROME1 SAU khi apply_voi_lut (sửa lỗi âm bản cũ)
    photometric = str(getattr(dcm, "PhotometricInterpretation", "")).upper().strip()
    img = img.astype(np.float32)
    if photometric == "MONOCHROME1":
        img = float(np.max(img)) - img

    img_u8 = _safe_normalize_uint8(img)
    if img_u8.ndim == 2:
        original_rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
    elif img_u8.ndim == 3 and img_u8.shape[2] == 4:
        original_rgb = cv2.cvtColor(img_u8, cv2.COLOR_RGBA2RGB)
    else:
        original_rgb = img_u8

    def _first_float(val):
        if val is None:
            return None
        try:
            if isinstance(val, (list, tuple)) or hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
                val = list(val)[0]
            return float(val)
        except Exception:
            return None

    dicom_meta = {
        "is_dicom": True,
        "modality": str(getattr(dcm, "Modality", "")).upper().strip() or None,
        "body_part": str(getattr(dcm, "BodyPartExamined", "")).upper().strip() or None,
        "view_position": str(getattr(dcm, "ViewPosition", "")).upper().strip() or None,
        "photometric": photometric or None,
        "pixel_spacing": _extract_pixel_spacing(dcm),
        "patient_sex": str(getattr(dcm, "PatientSex", "")).upper().strip() or None,
        "patient_age": str(getattr(dcm, "PatientAge", "")).strip() or None,
        "bits_stored": int(getattr(dcm, "BitsStored", 0)) or None,
        "window_center": _first_float(getattr(dcm, "WindowCenter", None)),
        "window_width": _first_float(getattr(dcm, "WindowWidth", None)),
        "rescale_slope": _first_float(getattr(dcm, "RescaleSlope", None)),
        "rescale_intercept": _first_float(getattr(dcm, "RescaleIntercept", None)),
    }
    return original_rgb, dicom_meta


def read_standard_image(image_path: str) -> Tuple[np.ndarray, Dict]:
    """Đọc ảnh JPG/PNG/BMP/TIFF an toàn theo định dạng RGB uint8 (hỗ trợ cả đường dẫn Unicode)."""
    with Image.open(image_path) as pil_img:
        rgb_img = pil_img.convert("RGB")
        original_rgb = np.array(rgb_img, dtype=np.uint8)
    dicom_meta = {
        "is_dicom": False,
        "modality": None,
        "body_part": None,
        "view_position": None,
        "photometric": None,
        "pixel_spacing": None,
    }
    return original_rgb, dicom_meta


def apply_clahe_rgb(rgb_img: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Áp dụng CLAHE đồng nhất (khớp cấu hình huấn luyện VinDr-CXR CLAHE)."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def letterbox_image(
    rgb_img: np.ndarray,
    target_size: int = 1024,
    fill_value: int = 114,
) -> Tuple[np.ndarray, Dict]:
    """Resize giữ nguyên tỉ lệ kèm đệm xám 114 về target_size x target_size."""
    orig_h, orig_w = rgb_img.shape[:2]
    scale = min(target_size / float(orig_h), target_size / float(orig_w))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb_img, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_size, target_size, 3), fill_value, dtype=np.uint8)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    meta = {
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "target_size": int(target_size),
        "scale": float(scale),
        "pad_x": int(pad_x),
        "pad_y": int(pad_y),
        "new_w": int(new_w),
        "new_h": int(new_h),
    }
    return canvas, meta


def unletterbox_box(box: List[float], meta: Dict) -> List[float]:
    """Quy đổi tọa độ [x1, y1, x2, y2] từ không gian letterbox 1024 về tọa độ ảnh gốc."""
    scale = float(meta["scale"])
    pad_x = float(meta["pad_x"])
    pad_y = float(meta["pad_y"])
    orig_w = float(meta["orig_w"])
    orig_h = float(meta["orig_h"])

    x1 = max(0.0, min(orig_w, (box[0] - pad_x) / scale))
    y1 = max(0.0, min(orig_h, (box[1] - pad_y) / scale))
    x2 = max(0.0, min(orig_w, (box[2] - pad_x) / scale))
    y2 = max(0.0, min(orig_h, (box[3] - pad_y) / scale))
    return [x1, y1, x2, y2]


def unletterbox_heatmap(heatmap_2d: np.ndarray, meta: Dict) -> np.ndarray:
    """Cắt bỏ phần đệm letterbox và đưa heatmap về kích thước (orig_h, orig_w) của ảnh gốc."""
    target_size = int(meta["target_size"])
    if heatmap_2d.shape[0] != target_size or heatmap_2d.shape[1] != target_size:
        heatmap_2d = cv2.resize(heatmap_2d.astype(np.float32), (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    pad_x = int(meta["pad_x"])
    pad_y = int(meta["pad_y"])
    new_w = int(meta["new_w"])
    new_h = int(meta["new_h"])
    cropped = heatmap_2d[pad_y : pad_y + new_h, pad_x : pad_x + new_w]
    return cv2.resize(cropped.astype(np.float32), (int(meta["orig_w"]), int(meta["orig_h"])), interpolation=cv2.INTER_LINEAR)


def estimate_box_size_mm(box_orig: List[float], pixel_spacing: Optional[List[float]]) -> Optional[float]:
    """Ước tính đường kính lớn nhất của tổn thương (mm) nếu DICOM có PixelSpacing."""
    if not pixel_spacing or len(pixel_spacing) < 2:
        return None
    row_mm, col_mm = float(pixel_spacing[0]), float(pixel_spacing[1])
    w_mm = abs(box_orig[2] - box_orig[0]) * col_mm
    h_mm = abs(box_orig[3] - box_orig[1]) * row_mm
    return round(max(w_mm, h_mm), 1)


def run_input_qc(original_rgb: np.ndarray, dicom_meta: Dict) -> Tuple[str, List[str]]:
    """Cổng kiểm tra chất lượng & tính hợp lệ của phim X-quang ngực đầu vào."""
    cfg = load_config().get("preprocessing", {}).get("qc", {})
    messages: List[str] = []
    status = "pass"

    h, w = original_rgb.shape[:2]
    gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    aspect = w / float(max(h, 1))

    # 1. Kiểm tra ảnh trống / đồng nhất
    if std_val < 3.0:
        return "rejected", ["Ảnh trống hoặc mất hoàn toàn thông tin pixel (độ lệch chuẩn < 3)."]

    # 2. Kiểm tra ảnh màu (phim X-quang thật luôn là ảnh xám, độ bão hòa màu rất thấp)
    hsv = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    color_pixel_ratio = float(np.mean(hsv[:, :, 1] > 45))
    if mean_sat > 25.0 or color_pixel_ratio > 0.15:
        status = "warning"
        messages.append(
            f"Ảnh có độ bão hòa màu cao ({mean_sat:.1f}) — có thể không phải phim X-quang ngực chuẩn. Hãy kiểm tra lại ảnh đầu vào."
        )

    # 3. Độ phân giải & tỉ lệ khung hình
    min_res = int(cfg.get("min_resolution", 256))
    if min(h, w) < min_res:
        status = "warning"
        messages.append(f"Độ phân giải ảnh thấp ({w}×{h} px, khuyến nghị ≥ {min_res} px).")

    min_ar = float(cfg.get("min_aspect_ratio", 0.55))
    max_ar = float(cfg.get("max_aspect_ratio", 1.85))
    if aspect < min_ar or aspect > max_ar:
        status = "warning"
        messages.append(f"Tỉ lệ khung hình bất thường ({aspect:.2f}) — phim có thể bị cắt xén hoặc xoay sai chiều.")

    # 4. Độ sáng / tương phản / độ nét
    if mean_val < float(cfg.get("min_mean_intensity", 15.0)):
        status = "warning"
        messages.append(f"Ảnh quá tối (độ sáng TB {mean_val:.0f}/255), khó quan sát nhu mô phổi.")
    elif mean_val > float(cfg.get("max_mean_intensity", 240.0)):
        status = "warning"
        messages.append(f"Ảnh bị cháy sáng (độ sáng TB {mean_val:.0f}/255), có thể mất chi tiết tổn thương.")

    if std_val < float(cfg.get("min_std_intensity", 18.0)):
        status = "warning"
        messages.append(f"Độ tương phản ảnh rất thấp (std={std_val:.1f}).")

    if lap_var < float(cfg.get("min_laplacian_var", 15.0)):
        status = "warning"
        messages.append(f"Ảnh có dấu hiệu mờ/nhòe (chỉ số nét Laplacian={lap_var:.1f}).")

    # 5. Metadata DICOM
    if dicom_meta.get("is_dicom"):
        modality = dicom_meta.get("modality")
        if modality and modality not in ("CR", "DX", "DR", "RG", "OT"):
            status = "warning"
            messages.append(f"Loại thiết bị DICOM là '{modality}' (không phải X-quang CR/DX).")
        view_pos = dicom_meta.get("view_position")
        if view_pos == "AP":
            if status == "pass":
                status = "warning"
            messages.append("Phim chụp tư thế AP (trước-sau/nằm): bóng tim có thể phóng đại giả khi đánh giá CTR.")
        elif view_pos in ("LL", "RL", "LATERAL", "LAT"):
            status = "warning"
            messages.append(f"Phim chụp tư thế nghiêng ({view_pos}) — mô hình được tối ưu cho X-quang ngực thẳng (PA/AP).")

    return status, messages


def is_dicom_file(file_path: str) -> bool:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in (".dcm", ".dicom"):
        return True
    # Kiểm tra magic header 'DICM' ở byte 128..132 cho file DICOM không có đuôi
    try:
        with open(file_path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except Exception:
        return False


def preprocess_medical_image(file_path: str, apply_clahe: bool = True) -> PreprocessedImage:
    """
    Pipeline tiền xử lý thống nhất cho cả DICOM và JPG/PNG:
    Đọc gốc -> chuẩn hóa cực tính -> Input QC -> CLAHE -> Letterbox 1024 (giữ tỉ lệ).
    Luôn chuẩn bị song song `raw_model_input_bgr` (không CLAHE) để hỗ trợ ablation Raw vs CLAHE
    và định tuyến đầu vào riêng theo từng `model_key` trong `registry.yaml`.
    """
    cfg = load_config().get("preprocessing", {})
    target_size = int(cfg.get("target_size", 1024))
    clip_limit = float(cfg.get("clahe_clip_limit", 2.0))
    tile_grid = tuple(cfg.get("clahe_tile_grid", [8, 8]))
    fill_val = int(cfg.get("letterbox_fill", 114))

    if is_dicom_file(file_path):
        original_rgb, dicom_meta = read_dicom_array(file_path)
    else:
        original_rgb, dicom_meta = read_standard_image(file_path)

    qc_status, qc_messages = run_input_qc(original_rgb, dicom_meta)
    clahe_rgb = apply_clahe_rgb(original_rgb, clip_limit=clip_limit, tile_grid=tile_grid)

    raw_lb_rgb, lb_meta = letterbox_image(original_rgb, target_size=target_size, fill_value=fill_val)
    raw_model_input_bgr = cv2.cvtColor(raw_lb_rgb, cv2.COLOR_RGB2BGR)

    if apply_clahe:
        letterboxed_rgb, _ = letterbox_image(clahe_rgb, target_size=target_size, fill_value=fill_val)
        model_input_bgr = cv2.cvtColor(letterboxed_rgb, cv2.COLOR_RGB2BGR)
    else:
        model_input_bgr = raw_model_input_bgr

    dicom_meta = {**dicom_meta, **lb_meta}

    return PreprocessedImage(
        original_rgb=original_rgb,
        clahe_rgb=clahe_rgb,
        model_input_bgr=model_input_bgr,
        letterbox_meta=lb_meta,
        dicom_meta=dicom_meta,
        qc_status=qc_status,
        qc_messages=qc_messages,
        raw_model_input_bgr=raw_model_input_bgr,
    )


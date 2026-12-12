"""
DICOM PHI De-identification, Real 12/16-bit VOI Windowing (WW/WL),
and Medical Upload File Validation (Magic Bytes + PIL / PyDICOM).
"""
import io
import os
import tempfile
from typing import Dict, Iterable, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image
from werkzeug.utils import secure_filename

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_modality_lut
    from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian, generate_uid
except ImportError:
    pydicom = None
    apply_modality_lut = None
    ExplicitVRBigEndian = None
    ExplicitVRLittleEndian = None
    ImplicitVRLittleEndian = None


DEFAULT_ALLOWED_MEDICAL_EXTS: Set[str] = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}
DEFAULT_ALLOWED_LOGO_EXTS: Set[str] = {".png", ".jpg", ".jpeg", ".webp"}

# Danh sách đầy đủ thẻ định danh cá nhân (PHI) cần xóa theo chuẩn HIPAA / DICOM PS3.15 Basic Profile
PHI_TAG_KEYWORDS: Tuple[str, ...] = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "PatientComments",
    "OtherPatientIDs",
    "OtherPatientIDsSequence",
    "OtherPatientNames",
    "IssuerOfPatientID",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "PhysiciansOfRecord",
    "NameOfPhysiciansReadingStudy",
    "OperatorsName",
    "RequestingPhysician",
    "RequestingService",
    "AccessionNumber",
    "StudyID",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "ContentTime",
    "DeviceSerialNumber",
    "StationName",
    "MedicalAlerts",
    "Allergies",
)

# Các thẻ giải phẫu & hiển thị ảnh 12/16-bit bắt buộc bảo toàn
PRESERVED_CLINICAL_TAGS: Tuple[str, ...] = (
    "PixelData",
    "WindowCenter",
    "WindowWidth",
    "RescaleSlope",
    "RescaleIntercept",
    "PhotometricInterpretation",
    "PixelSpacing",
    "ImagerPixelSpacing",
    "ViewPosition",
    "Modality",
    "BodyPartExamined",
    "BitsStored",
    "BitsAllocated",
    "HighBit",
    "PixelRepresentation",
    "SamplesPerPixel",
    "Rows",
    "Columns",
    "PatientSex",
    "PatientAge",
)


def make_safe_medical_filename(raw_filename: str, fallback_stem: str = "xray") -> Tuple[str, str]:
    """
    Tách phần mở rộng TRƯỚC khi gọi secure_filename() để không hỏng tên file tiếng Việt
    (VD: 'ảnh_phổi.dcm' -> secure_filename ra 'dcm' làm mất đuôi '.dcm').
    Trả về (safe_filename_with_ext, lowercase_ext).
    """
    raw = os.path.basename((raw_filename or "").strip())
    stem, ext = os.path.splitext(raw)
    ext = ext.lower()
    safe_stem = secure_filename(stem) or fallback_stem
    return f"{safe_stem}{ext}", ext


def _check_raster_magic(raw_bytes: bytes, ext: str) -> bool:
    if len(raw_bytes) < 12:
        return False
    if ext == ".png":
        return raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in (".jpg", ".jpeg"):
        return raw_bytes.startswith(b"\xff\xd8\xff")
    if ext == ".webp":
        return raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"
    if ext == ".bmp":
        return raw_bytes.startswith(b"BM")
    if ext in (".tif", ".tiff"):
        return raw_bytes.startswith((b"II*\x00", b"MM\x00*"))
    return False


def _ensure_transfer_syntax(ds) -> None:
    """Đảm bảo dataset DICOM (kể cả không có preamble 128-byte) luôn có file_meta hợp lệ trước khi giải mã hoặc lưu."""
    if pydicom is None:
        return
    if not hasattr(ds, "file_meta") or ds.file_meta is None:
        ds.file_meta = pydicom.dataset.FileMetaDataset()
    if not getattr(ds.file_meta, "TransferSyntaxUID", None):
        is_implicit = bool(getattr(ds, "is_implicit_VR", False))
        is_little = getattr(ds, "is_little_endian", True)
        if is_implicit:
            ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
        elif is_little is False and ExplicitVRBigEndian is not None:
            ds.file_meta.TransferSyntaxUID = ExplicitVRBigEndian
        else:
            ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    if not getattr(ds.file_meta, "MediaStorageSOPClassUID", None):
        ds.file_meta.MediaStorageSOPClassUID = getattr(ds, "SOPClassUID", "1.2.840.10008.5.1.4.1.1.1.1")
    if not getattr(ds.file_meta, "MediaStorageSOPInstanceUID", None):
        ds.file_meta.MediaStorageSOPInstanceUID = getattr(ds, "SOPInstanceUID", None) or generate_uid()


def validate_uploaded_medical_file(
    file_storage,
    allowed_exts: Optional[Iterable[str]] = None,
) -> Tuple[bool, str, Dict]:
    """
    Xác thực tệp X-quang tải lên TRƯỚC KHI lưu chính thức hoặc ghi CSDL:
    - Tách phần mở rộng trước secure_filename() (hỗ trợ tên file tiếng Việt Unicode).
    - Kiểm tra allowlist phần mở rộng (.png, .jpg, .jpeg, .dcm, .dicom).
    - Kiểm tra magic bytes + đọc thử nội dung thật bằng PIL.Image.verify() (ảnh thường)
      hoặc pydicom.dcmread(..., force=True) kèm kiểm tra PixelData hợp lệ (hỗ trợ cả DICOM không preamble).
    """
    if file_storage is None or not getattr(file_storage, "filename", ""):
        return False, "Thiếu tên tệp tải lên.", {}

    allowed = {e.lower() for e in (allowed_exts or DEFAULT_ALLOWED_MEDICAL_EXTS)}
    safe_name, ext = make_safe_medical_filename(file_storage.filename)
    if ext not in allowed:
        return (
            False,
            f"Định dạng tệp '{ext or '(không có đuôi)'}' không được hỗ trợ. Chỉ chấp nhận: {', '.join(sorted(allowed))}.",
            {},
        )

    stream = file_storage.stream
    try:
        stream.seek(0)
        raw_bytes = stream.read()
        stream.seek(0)
    except Exception as e:
        return False, f"Không thể đọc luồng dữ liệu tệp: {e}", {}

    if not raw_bytes or len(raw_bytes) < 16:
        return False, "Tệp rỗng hoặc quá nhỏ, không phải ảnh y khoa hợp lệ.", {}

    is_dcm = ext in (".dcm", ".dicom")
    if is_dcm:
        if pydicom is None:
            return False, "Máy chủ thiếu thư viện pydicom để xác thực tệp DICOM.", {}
        try:
            ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=True)
            if "PixelData" not in ds:
                return False, "Tệp DICOM không chứa dữ liệu hình ảnh (PixelData).", {}
            _ensure_transfer_syntax(ds)
            arr = ds.pixel_array
            if arr is None or arr.ndim < 2 or min(arr.shape[:2]) < 16:
                return False, "Dữ liệu pixel trong tệp DICOM không hợp lệ.", {}
        except Exception as e:
            return False, f"Tệp DICOM bị hỏng hoặc không hợp lệ: {e}", {}

        return True, "", {
            "ext": ext,
            "safe_name": safe_name,
            "is_dicom": True,
            "has_dicm_preamble": len(raw_bytes) >= 132 and raw_bytes[128:132] == b"DICM",
        }

    # Ảnh raster (.png, .jpg, .jpeg, ...)
    if not _check_raster_magic(raw_bytes, ext):
        return False, f"Chữ ký nhị phân (magic bytes) không khớp với định dạng '{ext}'.", {}

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img2:
            w, h = img2.size
            if w < 16 or h < 16:
                return False, "Kích thước ảnh quá nhỏ (< 16×16 px).", {}
            img2.load()
    except Exception as e:
        return False, f"Ảnh tải lên bị hỏng hoặc giả mạo định dạng: {e}", {}

    return True, "", {
        "ext": ext,
        "safe_name": safe_name,
        "is_dicom": False,
        "has_dicm_preamble": False,
    }


def validate_uploaded_image_file(
    file_storage,
    allowed_exts: Optional[Iterable[str]] = None,
) -> Tuple[bool, str, Dict]:
    """Xác thực tệp ảnh thông thường (VD: logo phòng khám) qua magic bytes + PIL.Image.verify()."""
    return validate_uploaded_medical_file(
        file_storage,
        allowed_exts=allowed_exts or DEFAULT_ALLOWED_LOGO_EXTS,
    )


def deidentify_dicom_file(src_path: str, dst_path: str) -> Dict:
    """
    Ẩn danh hóa toàn diện tệp DICOM (xóa toàn bộ thẻ PHI & Private Tags) trước khi lưu trữ,
    đồng thời bảo toàn nguyên vẹn PixelData (12/16-bit), WindowCenter/WindowWidth, RescaleSlope/Intercept,
    PhotometricInterpretation, PixelSpacing, ViewPosition, Modality, PatientSex/PatientAge.
    """
    if pydicom is None:
        raise RuntimeError("Thiếu thư viện pydicom để ẩn danh hóa tệp DICOM.")

    ds = pydicom.dcmread(src_path, force=True)
    if "PixelData" not in ds:
        raise ValueError("Tệp DICOM không chứa PixelData hợp lệ.")

    removed_tags = []
    for kw in PHI_TAG_KEYWORDS:
        if kw in ds:
            del ds[kw]
            removed_tags.append(kw)

    # Xóa toàn bộ Private Tags (thẻ hãng sản xuất có thể chứa tên/ID bệnh nhân)
    private_before = sum(1 for elem in ds if elem.tag.is_private)
    ds.remove_private_tags()
    if private_before > 0:
        removed_tags.append(f"PrivateTags({private_before})")

    # Đảm bảo file_meta có TransferSyntaxUID hợp lệ khi lưu DICOM không có preamble
    _ensure_transfer_syntax(ds)

    dst_abs = os.path.abspath(dst_path)
    dst_dir = os.path.dirname(dst_abs)
    os.makedirs(dst_dir, exist_ok=True)

    # Ghi nguyên tử qua file tạm để hỗ trợ an toàn cả trường hợp src_path == dst_path
    fd, tmp_path = tempfile.mkstemp(prefix=".dcm_deid_", suffix=".dcm", dir=dst_dir)
    os.close(fd)
    try:
        ds.save_as(tmp_path, enforce_file_format=True)
        os.replace(tmp_path, dst_abs)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    return {
        "removed_tags": removed_tags,
        "bits_stored": int(getattr(ds, "BitsStored", 0)) or None,
        "photometric": str(getattr(ds, "PhotometricInterpretation", "")).upper().strip() or None,
    }


def render_dicom_window_png(
    dicom_path: str,
    wc: Optional[float] = None,
    ww: Optional[float] = None,
    invert: bool = False,
) -> bytes:
    """
    Thực hiện biến đổi Window Center / Window Width (VOI LUT tuyến tính) THỰC SỰ trên dữ liệu pixel 12/16-bit gốc
    sau khi áp dụng Modality LUT (RescaleSlope/RescaleIntercept) và chuẩn hóa cực tính MONOCHROME1.
    Trả về PNG bytes (uint8 grayscale) để hiển thị trực tiếp trên Medical Viewer.
    """
    if pydicom is None:
        raise RuntimeError("Thiếu thư viện pydicom.")

    ds = pydicom.dcmread(dicom_path, force=True)
    _ensure_transfer_syntax(ds)
    pixel_array = ds.pixel_array

    # Multi-frame -> lấy frame đầu tiên
    if pixel_array.ndim == 3 and pixel_array.shape[-1] not in (3, 4):
        pixel_array = pixel_array[0]

    # Bước 1: Áp dụng Modality LUT (chuyển đổi sang giá trị HU / tuyến tính thiết bị)
    try:
        if apply_modality_lut is not None and ("RescaleSlope" in ds or "RescaleIntercept" in ds or "ModalityLUTSequence" in ds):
            arr = apply_modality_lut(pixel_array, ds).astype(np.float32)
        else:
            arr = pixel_array.astype(np.float32)
    except Exception:
        arr = pixel_array.astype(np.float32)

    # Xác định mặc định WC/WW nếu người dùng không truyền
    def _first_float(val):
        if val is None:
            return None
        try:
            if isinstance(val, (list, tuple)) or (hasattr(val, "__iter__") and not isinstance(val, (str, bytes))):
                val = list(val)[0]
            return float(val)
        except Exception:
            return None

    arr_min = float(np.min(arr))
    arr_max = float(np.max(arr))
    default_wc = _first_float(getattr(ds, "WindowCenter", None))
    default_ww = _first_float(getattr(ds, "WindowWidth", None))

    if wc is None:
        wc = default_wc if default_wc is not None else 0.5 * (arr_min + arr_max)
    if ww is None:
        ww = default_ww if (default_ww is not None and default_ww >= 1.0) else max(1.0, arr_max - arr_min)

    wc_f = float(wc)
    ww_f = max(1.0, float(ww))

    # Bước 2: Linear VOI Windowing theo chuẩn DICOM PS3.3 C.11.2.1.2
    low = wc_f - 0.5 * ww_f
    high = wc_f + 0.5 * ww_f
    if high - low < 1e-6:
        img_u8 = np.zeros(arr.shape[:2], dtype=np.uint8)
    else:
        norm = np.clip((arr - low) / (high - low), 0.0, 1.0)
        photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper().strip()
        if photometric == "MONOCHROME1":
            norm = 1.0 - norm
        if invert:
            norm = 1.0 - norm
        img_u8 = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)

    if img_u8.ndim == 3 and img_u8.shape[2] == 3:
        img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img_u8

    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Không thể mã hóa PNG sau khi áp dụng DICOM WW/WL.")
    return buf.tobytes()

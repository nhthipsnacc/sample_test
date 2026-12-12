import os
import tempfile
import cv2
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from core.preprocess import (
    estimate_box_size_mm,
    letterbox_image,
    preprocess_medical_image,
    run_input_qc,
    unletterbox_box,
    unletterbox_heatmap,
)


def _create_synthetic_dicom(path: str, photometric: str = "MONOCHROME1", add_window: bool = True):
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.ComputedRadiographyImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(path, {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.Modality = "DX"
    ds.ViewPosition = "PA"
    ds.PhotometricInterpretation = photometric
    ds.PixelSpacing = [0.2, 0.2]
    ds.SamplesPerPixel = 1
    ds.Rows = 512
    ds.Columns = 400
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    if add_window:
        ds.WindowCenter = 2048
        ds.WindowWidth = 4096

    # Tạo gradient rõ rệt: góc trên trái tối (giá trị cao ở MONOCHROME1), trung tâm sáng hơn
    arr = np.linspace(100, 3900, 512 * 400, dtype=np.uint16).reshape(512, 400)
    ds.PixelData = arr.tobytes()
    ds.save_as(path, enforce_file_format=True)


def test_dicom_monochrome1_with_window_width_inverts_correctly():
    with tempfile.TemporaryDirectory() as tmp:
        dcm_m1 = os.path.join(tmp, "m1.dcm")
        dcm_m2 = os.path.join(tmp, "m2.dcm")
        _create_synthetic_dicom(dcm_m1, photometric="MONOCHROME1", add_window=True)
        _create_synthetic_dicom(dcm_m2, photometric="MONOCHROME2", add_window=True)

        p1 = preprocess_medical_image(dcm_m1)
        p2 = preprocess_medical_image(dcm_m2)

        # Với cùng pixel gốc, MONOCHROME1 phải đảo ngược cực tính so với MONOCHROME2 kể cả khi có WindowWidth
        assert p1.dicom_meta["is_dicom"] is True
        assert p1.dicom_meta["pixel_spacing"] == [0.2, 0.2]
        assert p1.original_rgb[0, 0, 0] > p1.original_rgb[-1, -1, 0]
        assert p2.original_rgb[0, 0, 0] < p2.original_rgb[-1, -1, 0]


def test_letterbox_and_unletterbox_roundtrip():
    img = np.full((600, 800, 3), 120, dtype=np.uint8)
    lb, meta = letterbox_image(img, target_size=1024)
    assert lb.shape == (1024, 1024, 3)

    # Box gốc [100, 150, 400, 450] -> chuyển sang 1024 -> unletterbox phải khớp lại
    s, px, py = meta["scale"], meta["pad_x"], meta["pad_y"]
    box_1024 = [100 * s + px, 150 * s + py, 400 * s + px, 450 * s + py]
    recovered = unletterbox_box(box_1024, meta)
    assert np.allclose(recovered, [100.0, 150.0, 400.0, 450.0], atol=1.5)

    hm_1024 = np.ones((1024, 1024), dtype=np.float32) * 0.5
    hm_orig = unletterbox_heatmap(hm_1024, meta)
    assert hm_orig.shape == (600, 800)


def test_qc_rejects_blank_and_warns_color_photo():
    blank = np.full((512, 512, 3), 128, dtype=np.uint8)
    status, msgs = run_input_qc(blank, {"is_dicom": False})
    assert status == "rejected"
    assert len(msgs) >= 1

    # Ảnh màu sặc sỡ không phải X-quang
    color_img = np.zeros((512, 512, 3), dtype=np.uint8)
    color_img[:, :256] = (240, 30, 30)
    color_img[:, 256:] = (30, 220, 40)
    status2, msgs2 = run_input_qc(color_img, {"is_dicom": False})
    assert status2 == "warning"
    assert any("màu" in m.lower() for m in msgs2)


def test_estimate_box_size_mm():
    mm = estimate_box_size_mm([100.0, 100.0, 200.0, 150.0], [0.2, 0.2])
    assert mm == 20.0
    assert estimate_box_size_mm([100.0, 100.0, 200.0, 150.0], None) is None


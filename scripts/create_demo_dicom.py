"""Tạo file mẫu DICOM chuẩn bệnh viện (.dcm với MONOCHROME1 + WindowWidth + PixelSpacing)
từ phim VinDr-CXR thật để dùng trực tiếp khi demo upload DICOM và thước đo mm trước hội đồng KHKT."""
import os
import cv2
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PNG = os.path.join(BASE_DIR, "data", "demo_cases", "case_02_cardiomegaly.png")
DST_DCM = os.path.join(BASE_DIR, "data", "demo_cases", "sample_cardiomegaly_PA.dcm")


def main():
    if not os.path.exists(SRC_PNG):
        print("Không tìm thấy ảnh nguồn:", SRC_PNG)
        return
    gray = cv2.imread(SRC_PNG, cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape[:2]

    # Chuyển sang 12-bit MONOCHROME1 (đảo ngược cường độ như nhiều máy X-quang bệnh viện)
    arr_12 = ((255 - gray).astype(np.uint16)) * 16

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.DigitalXRayImageStorageForPresentation
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(DST_DCM, {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientName = "TRAN^THI^MAI"
    ds.PatientID = "DEMO-DCM-02"
    ds.PatientSex = "F"
    ds.PatientAge = "070Y"
    ds.Modality = "DX"
    ds.BodyPartExamined = "CHEST"
    ds.ViewPosition = "PA"
    ds.PhotometricInterpretation = "MONOCHROME1"
    # PixelSpacing thực tế của phim X-quang ngực kỹ thuật số chuẩn (≈ 0.143 mm/px ở bản gốc, ~0.35 mm/px ở bản 1024px)
    px_mm = round(350.0 / float(max(w, 1)), 4)
    ds.PixelSpacing = [px_mm, px_mm]
    ds.ImagerPixelSpacing = [px_mm, px_mm]
    ds.SamplesPerPixel = 1
    ds.Rows = h
    ds.Columns = w
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.WindowCenter = 2048
    ds.WindowWidth = 4096
    ds.PixelData = arr_12.tobytes()
    ds.save_as(DST_DCM, enforce_file_format=True)
    print(f"[DICOM Demo] Đã tạo file DICOM chuẩn MONOCHROME1 + PixelSpacing={px_mm} mm/px tại: {DST_DCM}")


if __name__ == "__main__":
    main()


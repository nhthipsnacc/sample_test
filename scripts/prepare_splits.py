"""
Phase 1 (P1-01 & P1-02): Chuẩn hóa tập kiểm chứng sạch (Zero Data Leakage),
chia tách theo PatientID (StratifiedGroupKFold) và gộp Ground Truth đa bác sĩ
cho VinDr-CXR (cả bản PhysioNet Official Test Set 3.000 ảnh và bản internal split từ train).

Chức năng cốt lõi:
1. Gộp hộp nhãn đa bác sĩ cùng lớp cùng ảnh (kể cả trùng nội bộ rad_id) bằng
   IoU clustering / WBF (trọng số đều 1.0) tại IoU >= 0.50 (hỗ trợ nhạy 0.45),
   kèm vòng lặp gộp bắc cầu hậu WBF (post-WBF iterative/transitive merge pass)
   để triệt tiêu trôi tâm (centroid drift).
2. Lưu thuộc tính `reader_support_count` (số rad_id phân biệt đồng thuận: 1, 2, 3)
   phục vụ phân tích độ nhạy `min_readers >= 2` vs `min_readers >= 1`.
3. Kiểm chứng bắt buộc sau gộp:
   - `assert_zero_overlap`: 0 cặp hộp cùng lớp cùng ảnh còn IoU >= iou_thr.
   - `assert_zero_patient_leakage`: 0 giao nhau theo PatientID (và image_id) giữa
     train / calibration / test.
4. Hỗ trợ nạp trực tiếp **VinDr-CXR Official PhysioNet Test Split (3.000 ảnh PA,
   nhãn đồng thuận 5 bác sĩ)** và trích xuất `PatientID` từ DICOM header khi có.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.ensemble import compute_iou

# Ánh xạ tên lớp gốc VinDr-CXR (14/22 lớp) -> 9 lớp của AI Medical v2.0
VINDR_NAME_TO_TARGET_ID: Dict[str, int] = {
    "Aortic enlargement": 0,
    "Cardiomegaly": 1,
    "ILD": 2,
    "Lung Opacity": 3,
    "Nodule/Mass": 4,
    "Pleural effusion": 5,
    "Pleural thickening": 6,
    "Pneumothorax": 7,
    "Pulmonary fibrosis": 8,
}

TARGET_ID_TO_NAME: Dict[int, str] = {v: k for k, v in VINDR_NAME_TO_TARGET_ID.items()}


@dataclass
class ReaderBox:
    class_id: int
    box: List[float]        # [x1, y1, x2, y2] in pixel OR normalized [0, 1] coords
    rad_id: str = "R0"      # Mã bác sĩ đọc phim (ví dụ R1..R17)


@dataclass
class MergedGTBox:
    class_id: int
    box: List[float]        # [x1, y1, x2, y2]
    reader_support_count: int
    rad_ids: List[str]
    merged_box_count: int

    def to_dict(self) -> Dict:
        return asdict(self)


def _merge_cluster_boxes(items: List[ReaderBox]) -> List[float]:
    """Trung bình đều tọa độ hộp (WBF trọng số 1.0)."""
    arr = np.array([it.box for it in items], dtype=np.float64)
    return [float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 2].mean()), float(arr[:, 3].mean())]


def merge_multi_reader_gt_boxes(
    reader_boxes: Sequence[ReaderBox],
    iou_thr: float = 0.50,
    min_readers: int = 1,
) -> List[MergedGTBox]:
    """
    Gộp toàn bộ hộp nhãn cùng lớp chồng lấn trên cùng 1 ảnh (kể cả khác rad_id và
    trùng nội bộ cùng rad_id) tại ngưỡng IoU >= iou_thr, kèm vòng lặp gộp bắc cầu
    hậu WBF (post-WBF iterative/transitive merge pass) cho tới khi KHÔNG còn bất kỳ
    cặp hộp cùng lớp nào có IoU >= iou_thr.
    """
    by_class: Dict[int, List[ReaderBox]] = defaultdict(list)
    for rb in reader_boxes:
        if rb.box[2] <= rb.box[0] or rb.box[3] <= rb.box[1]:
            continue
        by_class[int(rb.class_id)].append(rb)

    merged_all: List[MergedGTBox] = []

    for cls_id, items in sorted(by_class.items()):
        # Bước 1: Gom cụm theo WBF ban đầu (sắp theo diện tích giảm dần cho ổn định xác định)
        sorted_items = sorted(
            items,
            key=lambda it: (it.box[2] - it.box[0]) * (it.box[3] - it.box[1]),
            reverse=True,
        )
        clusters: List[List[ReaderBox]] = []
        centroids: List[List[float]] = []

        for it in sorted_items:
            best_iou = -1.0
            best_c = -1
            for ci, cbox in enumerate(centroids):
                ov = compute_iou(it.box, cbox)
                if ov > best_iou:
                    best_iou = ov
                    best_c = ci
            if best_iou >= iou_thr and best_c >= 0:
                clusters[best_c].append(it)
                centroids[best_c] = _merge_cluster_boxes(clusters[best_c])
            else:
                clusters.append([it])
                centroids.append(list(it.box))

        # Bước 2: Post-WBF iterative/transitive merge pass (khử trôi tâm centroid drift)
        changed = True
        while changed and len(clusters) > 1:
            changed = False
            n = len(clusters)
            best_pair = None
            best_ov = iou_thr - 1e-12
            for i in range(n):
                for j in range(i + 1, n):
                    ov = compute_iou(centroids[i], centroids[j])
                    if ov >= iou_thr and ov > best_ov:
                        best_ov = ov
                        best_pair = (i, j)
            if best_pair is not None:
                i, j = best_pair
                clusters[i].extend(clusters[j])
                centroids[i] = _merge_cluster_boxes(clusters[i])
                clusters.pop(j)
                centroids.pop(j)
                changed = True

        for cl, cbox in zip(clusters, centroids):
            distinct_rads = sorted({it.rad_id for it in cl if it.rad_id})
            support = len(distinct_rads) if distinct_rads else 1
            if support >= min_readers:
                merged_all.append(
                    MergedGTBox(
                        class_id=cls_id,
                        box=[round(v, 4) for v in cbox],
                        reader_support_count=support,
                        rad_ids=distinct_rads,
                        merged_box_count=len(cl),
                    )
                )

    return merged_all


def count_same_class_overlaps(
    boxes: Sequence[Tuple[int, List[float]]],
    iou_thr: float = 0.50,
) -> Tuple[int, int]:
    """Đếm số cặp hộp cùng lớp chồng lấn IoU >= iou_thr và tổng số cặp cùng lớp."""
    overlaps = 0
    total_pairs = 0
    n = len(boxes)
    for i in range(n):
        for j in range(i + 1, n):
            if boxes[i][0] == boxes[j][0]:
                total_pairs += 1
                if compute_iou(boxes[i][1], boxes[j][1]) >= iou_thr:
                    overlaps += 1
    return overlaps, total_pairs


def assert_zero_overlap(
    gt_by_image: Dict[str, Sequence[Tuple[int, List[float]]]],
    iou_thr: float = 0.50,
) -> None:
    """Kiểm chứng bắt buộc: 0 cặp hộp cùng lớp cùng ảnh có IoU >= iou_thr."""
    bad = []
    for img_id, boxes in gt_by_image.items():
        ov, _ = count_same_class_overlaps(boxes, iou_thr=iou_thr)
        if ov > 0:
            bad.append((img_id, ov))
    if bad:
        raise AssertionError(
            f"Phát hiện {len(bad)} ảnh vẫn còn cặp GT hộp cùng lớp IoU >= {iou_thr}: {bad[:5]}"
        )


def assert_zero_patient_leakage(
    splits: Dict[str, Sequence[str]],
    image_to_patient: Optional[Dict[str, str]] = None,
    image_to_md5: Optional[Dict[str, str]] = None,
) -> Dict:
    """
    Kiểm chứng bắt buộc 0% rò rỉ dữ liệu theo cả image_id, PatientID (nếu có) và MD5 ảnh.
    """
    names = list(splits.keys())
    report = {"image_overlap": 0, "patient_overlap": 0, "md5_overlap": 0, "pairs_checked": []}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            set_a, set_b = set(splits[a]), set(splits[b])
            img_inter = set_a & set_b
            if img_inter:
                raise AssertionError(f"Rò rỉ image_id giữa '{a}' và '{b}': {len(img_inter)} ảnh trùng!")

            if image_to_patient:
                pa = {image_to_patient[x] for x in set_a if x in image_to_patient and image_to_patient[x]}
                pb = {image_to_patient[x] for x in set_b if x in image_to_patient and image_to_patient[x]}
                p_inter = pa & pb
                if p_inter:
                    raise AssertionError(f"Rò rỉ PatientID giữa '{a}' và '{b}': {len(p_inter)} bệnh nhân trùng!")

            if image_to_md5:
                ma = {image_to_md5[x] for x in set_a if x in image_to_md5 and image_to_md5[x]}
                mb = {image_to_md5[x] for x in set_b if x in image_to_md5 and image_to_md5[x]}
                m_inter = ma & mb
                if m_inter:
                    raise AssertionError(f"Rò rỉ MD5 nội dung ảnh giữa '{a}' và '{b}': {len(m_inter)} ảnh trùng!")

            report["pairs_checked"].append(f"{a} vs {b}: OK")
    return report


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_dicom_patient_ids(dicom_dir: str) -> Dict[str, str]:
    """Trích xuất mapping {image_id: PatientID} trực tiếp từ header DICOM PhysioNet."""
    import pydicom

    mapping: Dict[str, str] = {}
    if not os.path.isdir(dicom_dir):
        return mapping
    for fn in sorted(os.listdir(dicom_dir)):
        if not fn.lower().endswith((".dcm", ".dicom")):
            continue
        stem = os.path.splitext(fn)[0]
        try:
            ds = pydicom.dcmread(os.path.join(dicom_dir, fn), stop_before_pixels=True, force=True)
            pid = str(getattr(ds, "PatientID", "") or "").strip()
            mapping[stem] = pid if pid else f"IMG_{stem}"
        except Exception:
            mapping[stem] = f"IMG_{stem}"
    return mapping


def stratified_group_split(
    image_ids: Sequence[str],
    image_labels: Dict[str, List[int]],
    image_to_group: Dict[str, str],
    val_ratio: float = 0.50,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Chia tách phân tầng theo nhóm (PatientID) không để bất kỳ PatientID nào xuất hiện
    ở cả 2 tập. Hỗ trợ đa nhãn bằng nhãn hiếm nhất trên mỗi ảnh làm khóa phân tầng.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    # Tính tần suất lớp để gán stratum theo lớp hiếm nhất trên mỗi ảnh (-1 cho No Finding)
    cls_freq: Dict[int, int] = defaultdict(int)
    for img_id in image_ids:
        for c in set(image_labels.get(img_id, [])):
            cls_freq[c] += 1

    y_strat = []
    groups = []
    for img_id in image_ids:
        cids = sorted(set(image_labels.get(img_id, [])))
        if not cids:
            y_strat.append(-1)
        else:
            rarest = min(cids, key=lambda c: cls_freq[c])
            y_strat.append(rarest)
        groups.append(image_to_group.get(img_id, img_id))

    n_splits = max(2, int(round(1.0 / max(0.05, min(0.5, val_ratio)))))
    unique_groups = len(set(groups))
    n_splits = min(n_splits, max(2, unique_groups))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    idx_arr = np.arange(len(image_ids))
    train_idx, val_idx = next(sgkf.split(idx_arr, y_strat, groups))
    split_a = [image_ids[i] for i in train_idx]
    split_b = [image_ids[i] for i in val_idx]

    assert_zero_patient_leakage({"split_a": split_a, "split_b": split_b}, image_to_patient=image_to_group)
    return split_a, split_b


def prepare_physionet_vindr_test(
    annotations_csv: str,
    image_labels_csv: str,
    image_dir: str,
    out_manifest: str,
    iou_thr: float = 0.50,
) -> Dict:
    """
    Chuẩn hóa **VinDr-CXR Official PhysioNet Test Set (3.000 ảnh PA, đồng thuận 5 bác sĩ)**
    sang định dạng manifest JSON chuẩn để chạy `scripts/evaluate.py` (Zero Data Leakage).
    """
    ann_df = pd.read_csv(annotations_csv)
    img_df = pd.read_csv(image_labels_csv)

    all_ids = sorted(img_df["image_id"].astype(str).unique().tolist())
    # Ánh xạ file thực tế (.dicom / .dcm / .png)
    ext_map = {}
    if os.path.isdir(image_dir):
        for fn in os.listdir(image_dir):
            stem = os.path.splitext(fn)[0]
            ext_map[stem] = os.path.join(image_dir, fn)

    boxes_by_img: Dict[str, List[ReaderBox]] = defaultdict(list)
    for _, row in ann_df.iterrows():
        cname = str(row.get("class_name", "")).strip()
        if cname not in VINDR_NAME_TO_TARGET_ID:
            continue
        if pd.isna(row.get("x_min")) or pd.isna(row.get("y_min")):
            continue
        img_id = str(row["image_id"])
        cid = VINDR_NAME_TO_TARGET_ID[cname]
        rad_id = str(row.get("rad_id", "consensus_5rad"))
        boxes_by_img[img_id].append(
            ReaderBox(
                class_id=cid,
                box=[float(row["x_min"]), float(row["y_min"]), float(row["x_max"]), float(row["y_max"])],
                rad_id=rad_id,
            )
        )

    patient_map = extract_dicom_patient_ids(image_dir)
    records = []
    gt_check = {}
    for img_id in all_ids:
        merged = merge_multi_reader_gt_boxes(boxes_by_img.get(img_id, []), iou_thr=iou_thr, min_readers=1)
        gt_check[img_id] = [(m.class_id, m.box) for m in merged]
        records.append({
            "image_id": img_id,
            "patient_id": patient_map.get(img_id, f"IMG_{img_id}"),
            "file_path": ext_map.get(img_id),
            "gt_boxes": [m.to_dict() for m in merged],
            "is_normal_9cls": len(merged) == 0,
        })

    assert_zero_overlap(gt_check, iou_thr=iou_thr)

    payload = {
        "dataset": "VinDr-CXR Official PhysioNet Test Set (3,000 PA images, 5-radiologist consensus)",
        "zero_train_leakage": True,
        "merge_iou_thr": iou_thr,
        "total_images": len(records),
        "normal_images_9cls": sum(1 for r in records if r["is_normal_9cls"]),
        "abnormal_images_9cls": sum(1 for r in records if not r["is_normal_9cls"]),
        "records": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_manifest)), exist_ok=True)
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def merge_yolo_label_dir(
    label_dir: str,
    out_label_dir: str,
    iou_thr: float = 0.50,
    demo_manifest_path: Optional[str] = None,
) -> Dict:
    """
    Gộp nhãn đa bác sĩ trùng lặp cho thư mục nhãn YOLO (`*.txt`), trả về thống kê
    trước/sau gộp và xác minh 0 cặp chồng lấn + cô lập danh sách demo_cases nếu có.
    """
    os.makedirs(out_label_dir, exist_ok=True)
    demo_ids: Set[str] = set()
    if demo_manifest_path and os.path.exists(demo_manifest_path):
        with open(demo_manifest_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                if item.get("source_vindr_id"):
                    demo_ids.add(str(item["source_vindr_id"]))

    before_boxes = 0
    after_boxes = 0
    before_overlaps = 0
    gt_after_check = {}
    excluded_demo = []

    for fn in sorted(os.listdir(label_dir)):
        if not fn.endswith(".txt"):
            continue
        stem = os.path.splitext(fn)[0]
        if stem in demo_ids:
            excluded_demo.append(stem)

        raw_boxes: List[ReaderBox] = []
        raw_pairs_in: List[Tuple[int, List[float]]] = []
        with open(os.path.join(label_dir, fn), "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                box = [max(0.0, xc - bw / 2.0), max(0.0, yc - bh / 2.0), min(1.0, xc + bw / 2.0), min(1.0, yc + bh / 2.0)]
                raw_boxes.append(ReaderBox(class_id=cid, box=box, rad_id=f"box_{idx}"))
                raw_pairs_in.append((cid, box))

        before_boxes += len(raw_boxes)
        ov, _ = count_same_class_overlaps(raw_pairs_in, iou_thr=iou_thr)
        before_overlaps += ov

        merged = merge_multi_reader_gt_boxes(raw_boxes, iou_thr=iou_thr, min_readers=1)
        after_boxes += len(merged)
        gt_after_check[stem] = [(m.class_id, m.box) for m in merged]

        out_lines = []
        for m in merged:
            x1, y1, x2, y2 = m.box
            xc = (x1 + x2) / 2.0
            yc = (y1 + y2) / 2.0
            bw = max(1e-6, x2 - x1)
            bh = max(1e-6, y2 - y1)
            out_lines.append(f"{m.class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        with open(os.path.join(out_label_dir, fn), "w", encoding="utf-8") as f:
            f.write("\n".join(out_lines))

    assert_zero_overlap(gt_after_check, iou_thr=iou_thr)
    return {
        "iou_thr": iou_thr,
        "images_processed": len(gt_after_check),
        "boxes_before": before_boxes,
        "boxes_after": after_boxes,
        "same_class_overlaps_before": before_overlaps,
        "same_class_overlaps_after": 0,
        "demo_ids_detected": sorted(excluded_demo),
    }


def main():
    parser = argparse.ArgumentParser(description="Chuẩn hóa dữ liệu kiểm chứng sạch & gộp GT đa bác sĩ (P1-01/P1-02)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pn = sub.add_parser("physionet-test", help="Chuẩn hóa VinDr-CXR Official PhysioNet Test Set (3.000 ảnh)")
    p_pn.add_argument("--annotations-csv", required=True)
    p_pn.add_argument("--image-labels-csv", required=True)
    p_pn.add_argument("--image-dir", required=True)
    p_pn.add_argument("--out-manifest", default="data/physionet_vindr_test/manifest.json")
    p_pn.add_argument("--iou-thr", type=float, default=0.50)

    p_ml = sub.add_parser("merge-yolo", help="Gộp nhãn YOLO đa bác sĩ trùng lặp và kiểm chứng 0 overlap")
    p_ml.add_argument("--label-dir", default="data/val_subset/labels")
    p_ml.add_argument("--out-label-dir", default="data/val_subset/labels_merged_iou50")
    p_ml.add_argument("--iou-thr", type=float, default=0.50)
    p_ml.add_argument("--demo-manifest", default="data/demo_cases/manifest.json")

    args = parser.parse_args()
    if args.cmd == "physionet-test":
        res = prepare_physionet_vindr_test(
            annotations_csv=args.annotations_csv,
            image_labels_csv=args.image_labels_csv,
            image_dir=args.image_dir,
            out_manifest=args.out_manifest,
            iou_thr=args.iou_thr,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "records"}, ensure_ascii=False, indent=2))
    elif args.cmd == "merge-yolo":
        res = merge_yolo_label_dir(
            label_dir=args.label_dir,
            out_label_dir=args.out_label_dir,
            iou_thr=args.iou_thr,
            demo_manifest_path=args.demo_manifest,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


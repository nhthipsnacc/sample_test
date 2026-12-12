"""
Tải bộ dữ liệu MẪU PHÁT TRIỂN & DEMO HỘI TRƯỜNG (Dev/Demo Subset) từ tập công khai
VinDr-CXR YOLO trên Hugging Face (Benxelua/vindr-png-yolo-demo).

LƯU Ý KHOA HỌC (Phase 1 — P1-01):
  - Bộ `data/val_subset` và `data/demo_cases` CHỈ dùng cho kiểm thử tích hợp UI,
    demo hội trường offline và kiểm tra nhanh pipeline; KHÔNG dùng làm tập Test chính
    để báo cáo độ chính xác khoa học vì tập `Benxelua/vindr-png-yolo-demo` được cắt
    từ 15.000 ảnh train công khai của VinDr-CXR (tiềm ẩn trùng lặp với tập train gốc).
  - Để đánh giá khoa học không rò rỉ (Zero Leakage), dùng:
      1) VinDr-CXR Official PhysioNet Test Set (3.000 ảnh, 5 bác sĩ đồng thuận) qua `scripts/prepare_splits.py`
      2) External Validation độc lập (JSRT+SCR, Montgomery/Shenzhen, NIH BBox/RSNA) qua `scripts/evaluate_external.py`

Ánh xạ chính xác 9 lớp của dự án từ 22 lớp gốc VinDr-CXR:
  0: Aortic enlargement  <- src 0
  1: Cardiomegaly        <- src 3
  2: ILD                 <- src 9
  3: Lung Opacity        <- src 11
  4: Nodule/Mass         <- src 15
  5: Pleural effusion    <- src 17
  6: Pleural thickening  <- src 18
  7: Pneumothorax        <- src 19
  8: Pulmonary fibrosis  <- src 20
"""
import argparse
import json
import os
import random
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "Benxelua/vindr-png-yolo-demo"

# Map từ class_id gốc của Benxelua (22 lớp VinDr) -> class_id dự án (9 lớp)
SRC_TO_TARGET = {
    0: 0,   # Aortic enlargement
    3: 1,   # Cardiomegaly
    9: 2,   # ILD
    11: 3,  # Lung Opacity
    15: 4,  # Nodule/Mass
    17: 5,  # Pleural effusion
    18: 6,  # Pleural thickening
    19: 7,  # Pneumothorax
    20: 8,  # Pulmonary fibrosis
}

TARGET_NAMES = {
    0: "Aortic enlargement",
    1: "Cardiomegaly",
    2: "ILD",
    3: "Lung Opacity",
    4: "Nodule/Mass",
    5: "Pleural effusion",
    6: "Pleural thickening",
    7: "Pneumothorax",
    8: "Pulmonary fibrosis",
}


def remap_yolo_label(raw_text: str) -> Tuple[List[str], List[int]]:
    lines = []
    cls_ids = []
    for line in raw_text.strip().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        src_cls = int(float(parts[0]))
        if src_cls in SRC_TO_TARGET:
            tgt = SRC_TO_TARGET[src_cls]
            lines.append(f"{tgt} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
            cls_ids.append(tgt)
    return lines, cls_ids


def _download_one_label(lbl_rel_path: str) -> Tuple[str, List[str], List[int]]:
    local = hf_hub_download(REPO_ID, lbl_rel_path, repo_type="dataset")
    with open(local, "r", encoding="utf-8") as f:
        txt = f.read()
    lines, cids = remap_yolo_label(txt)
    stem = os.path.splitext(os.path.basename(lbl_rel_path))[0]
    return stem, lines, cids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/val_subset")
    parser.add_argument("--demo-dir", default="data/demo_cases")
    parser.add_argument("--max-abnormal", type=int, default=160, help="Số ảnh bệnh phân tầng cần tải (khớp 160 ảnh dev/demo)")
    parser.add_argument("--max-normal", type=int, default=40, help="Số ảnh bình thường (No Finding) cần tải (khớp 40 ảnh dev/demo)")
    parser.add_argument("--scan-labels", type=int, default=650, help="Số file nhãn val cần quét để chọn đủ 9 lớp (kể cả lớp hiếm)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    random.seed(42)
    api = HfApi()
    print(f"[Download] Đang liệt kê file từ {REPO_ID}...")
    all_files = api.list_repo_files(REPO_ID, repo_type="dataset")
    val_imgs = {
        os.path.splitext(os.path.basename(f))[0]: f
        for f in all_files
        if f.startswith("images/val/") and f.endswith(".png")
    }
    val_lbls = {
        os.path.splitext(os.path.basename(f))[0]: f
        for f in all_files
        if f.startswith("labels/val/") and f.endswith(".txt")
    }

    # Ảnh có trong images/val nhưng không có trong labels/val (hoặc file nhãn rỗng) = No finding
    no_label_stems = sorted(set(val_imgs.keys()) - set(val_lbls.keys()))
    labeled_stems = sorted(set(val_imgs.keys()) & set(val_lbls.keys()))
    print(f"[Download] Val images: {len(val_imgs)} | Labeled: {len(labeled_stems)} | No-label (Normal): {len(no_label_stems)}")

    random.shuffle(labeled_stems)
    to_scan = labeled_stems[: min(len(labeled_stems), args.scan_labels)]
    print(f"[Download] Đang quét {len(to_scan)} file nhãn để lấy mẫu phân tầng đủ 9 lớp...")

    stem_to_lines: Dict[str, List[str]] = {}
    stem_to_classes: Dict[str, List[int]] = {}
    class_to_stems: Dict[int, List[str]] = defaultdict(list)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_download_one_label, val_lbls[s]) for s in to_scan]
        for fut in as_completed(futs):
            try:
                stem, lines, cids = fut.result()
                if lines:
                    stem_to_lines[stem] = lines
                    stem_to_classes[stem] = sorted(set(cids))
                    for c in set(cids):
                        class_to_stems[c].append(stem)
                else:
                    # Không có nhãn trong 9 lớp -> bỏ qua để không nhầm lẫn với No Finding thật
                    pass
            except Exception:
                pass

    print("[Download] Phân bố mẫu tìm thấy trong batch quét:")
    for cid in range(9):
        print(f"  [{cid}] {TARGET_NAMES[cid]}: {len(class_to_stems[cid])} ảnh")

    # Lấy mẫu phân tầng: ưu tiên lớp hiếm trước (Pneumothorax, ILD, Nodule/Mass...)
    selected_abnormal: List[str] = []
    selected_set = set()
    classes_by_rarity = sorted(range(9), key=lambda c: len(class_to_stems[c]))
    per_class_quota = max(12, args.max_abnormal // 7)

    for cid in classes_by_rarity:
        candidates = [s for s in class_to_stems[cid] if s not in selected_set]
        random.shuffle(candidates)
        take = candidates[:per_class_quota]
        for s in take:
            if len(selected_abnormal) >= args.max_abnormal:
                break
            selected_abnormal.append(s)
            selected_set.add(s)

    # Bổ sung thêm nếu chưa đủ max_abnormal
    remaining = [s for s in stem_to_lines.keys() if s not in selected_set]
    random.shuffle(remaining)
    for s in remaining:
        if len(selected_abnormal) >= args.max_abnormal:
            break
        selected_abnormal.append(s)
        selected_set.add(s)

    # Chọn ảnh Normal (No Finding)
    random.shuffle(no_label_stems)
    selected_normal = no_label_stems[: args.max_normal]

    img_out = os.path.join(args.out_dir, "images")
    lbl_out = os.path.join(args.out_dir, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    all_selected = selected_abnormal + selected_normal
    print(f"[Download] Đang tải {len(selected_abnormal)} ảnh bệnh + {len(selected_normal)} ảnh bình thường...")

    def _fetch_image(stem: str) -> Tuple[str, bool]:
        try:
            src = hf_hub_download(REPO_ID, val_imgs[stem], repo_type="dataset")
            dst_img = os.path.join(img_out, f"{stem}.png")
            shutil.copy2(src, dst_img)
            dst_lbl = os.path.join(lbl_out, f"{stem}.txt")
            lines = stem_to_lines.get(stem, [])
            with open(dst_lbl, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            return stem, True
        except Exception as e:
            print(f"  Lỗi tải {stem}: {e}")
            return stem, False

    ok_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for stem, ok in ex.map(_fetch_image, all_selected):
            if ok:
                ok_count += 1

    print(f"[Download] Hoàn tất tải {ok_count}/{len(all_selected)} ảnh vào {args.out_dir}")

    # Chọn 6 ca tiêu biểu cho Chế độ Demo 1-Click Offline (data/demo_cases)
    os.makedirs(args.demo_dir, exist_ok=True)
    demo_specs = [
        ("case_01_pneumothorax", "Ca khẩn cấp — Tràn khí màng phổi", 7,
         "Nguyễn Văn Hùng", "15/04/1988", "Nam", "Phường Ba Đình, Thành phố Hà Nội",
         ["sudden_chest_pain", "dyspnea"], "Đau nhói ngực phải đột ngột kèm khó thở tăng dần 2 giờ nay."),
        ("case_02_cardiomegaly", "Ca tim mạch — Bóng tim to (Đo CTR tự động)", 1,
         "Trần Thị Mai", "22/09/1956", "Nữ", "Phường Hoàn Kiếm, Thành phố Hà Nội",
         ["dyspnea", "hypertension"], "Tiền sử tăng huyết áp 10 năm, khó thở khi gắng sức, phù nhẹ 2 chi dưới."),
        ("case_03_nodule", "Ca tầm soát ung thư — Nốt / Khối u phổi", 4,
         "Lê Minh Đức", "03/11/1962", "Nam", "Phường Bạch Mai, Thành phố Hà Nội",
         ["chronic_cough", "weight_loss", "smoking"], "Ho khan kéo dài 1 tháng, sụt 4kg, hút thuốc lá 25 năm."),
        ("case_04_effusion", "Ca tràn dịch — Tràn dịch màng phổi", 5,
         "Phạm Thị Lan", "10/06/1971", "Nữ", "Phường Đống Đa, Thành phố Hà Nội",
         ["dyspnea", "fever"], "Sốt nhẹ về chiều, nặng tức ngực và khó thở khi nằm."),
        ("case_05_multilesion", "Ca phức tạp — Đa tổn thương phối hợp", None,
         "Hoàng Văn Sơn", "18/02/1954", "Nam", "Phường Vĩnh Tuy, Thành phố Hà Nội",
         ["chronic_cough", "dyspnea", "hypertension"], "Bệnh phổi mạn tính, khó thở kéo dài, tái khám định kỳ."),
        ("case_06_normal", "Ca bình thường — Sàng lọc âm tính (No Finding)", -1,
         "Đỗ Thị Ngọc Anh", "28/07/1995", "Nữ", "Phường Cửa Nam, Thành phố Hà Nội",
         [], "Khám sức khỏe định kỳ hàng năm, không có triệu chứng hô hấp."),
    ]

    demo_manifest = []
    used_demo_stems = set()
    for case_id, title, target_cls, pname, dob, gender, addr, chips, symp in demo_specs:
        chosen = None
        if target_cls == -1:
            for s in selected_normal:
                if os.path.exists(os.path.join(img_out, f"{s}.png")) and s not in used_demo_stems:
                    chosen = s
                    break
        elif target_cls is None:
            # Ca có >= 3 lớp bệnh khác nhau
            multi = [
                s for s in selected_abnormal
                if len(stem_to_classes.get(s, [])) >= 3
                and os.path.exists(os.path.join(img_out, f"{s}.png"))
                and s not in used_demo_stems
            ]
            if not multi:
                multi = [
                    s for s in selected_abnormal
                    if len(stem_to_classes.get(s, [])) >= 2
                    and os.path.exists(os.path.join(img_out, f"{s}.png"))
                    and s not in used_demo_stems
                ]
            chosen = multi[0] if multi else None
        else:
            cands = [
                s for s in selected_abnormal
                if target_cls in stem_to_classes.get(s, [])
                and os.path.exists(os.path.join(img_out, f"{s}.png"))
                and s not in used_demo_stems
            ]
            # Ưu tiên ảnh có ít lớp gây nhiễu cho ca đơn bệnh
            cands.sort(key=lambda s: len(stem_to_classes.get(s, [])))
            chosen = cands[0] if cands else None

        if chosen:
            used_demo_stems.add(chosen)
            dst_name = f"{case_id}.png"
            shutil.copy2(os.path.join(img_out, f"{chosen}.png"), os.path.join(args.demo_dir, dst_name))
            gt_classes = [TARGET_NAMES[c] for c in stem_to_classes.get(chosen, [])]
            demo_manifest.append({
                "id": case_id,
                "title": title,
                "image_file": dst_name,
                "source_vindr_id": chosen,
                "ground_truth_classes": gt_classes if gt_classes else ["No finding"],
                "patient": {
                    "name": pname,
                    "dob": dob,
                    "gender": gender,
                    "address": addr,
                    "symptom_chips": chips,
                    "symptoms": symp,
                },
            })

    manifest_path = os.path.join(args.demo_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(demo_manifest, f, ensure_ascii=False, indent=2)
    print(f"[Demo] Đã đóng gói {len(demo_manifest)} ca Demo Offline tại {args.demo_dir}/manifest.json")


if __name__ == "__main__":
    main()


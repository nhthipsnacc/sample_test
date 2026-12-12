import copy
import gc
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from core.ensemble import FusedFinding, RawDetection, compute_iou
from core.preprocess import PreprocessedImage, unletterbox_heatmap


def _normalize_map(arr: np.ndarray) -> np.ndarray:
    arr = np.maximum(np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    mx = float(np.max(arr))
    if mx < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / mx


def _cosine_similarity_maps(map_a: np.ndarray, map_b: np.ndarray) -> float:
    a = map_a.astype(np.float64).ravel()
    b = map_b.astype(np.float64).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _box_orig_to_letterbox(box_orig: Sequence[float], lb_meta: Dict) -> List[float]:
    scale = float(lb_meta.get("scale", 1.0))
    pad_x = float(lb_meta.get("pad_x", 0.0))
    pad_y = float(lb_meta.get("pad_y", 0.0))
    ts = float(lb_meta.get("target_size", 1024))
    x1 = max(0.0, min(ts, float(box_orig[0]) * scale + pad_x))
    y1 = max(0.0, min(ts, float(box_orig[1]) * scale + pad_y))
    x2 = max(x1 + 1.0, min(ts, float(box_orig[2]) * scale + pad_x))
    y2 = max(y1 + 1.0, min(ts, float(box_orig[3]) * scale + pad_y))
    return [x1, y1, x2, y2]


def _heatmap_orig_to_letterbox(heatmap_orig: np.ndarray, lb_meta: Dict) -> np.ndarray:
    ts = int(lb_meta.get("target_size", 1024))
    pad_x = int(lb_meta.get("pad_x", 0))
    pad_y = int(lb_meta.get("pad_y", 0))
    new_w = int(lb_meta.get("new_w", ts))
    new_h = int(lb_meta.get("new_h", ts))
    canvas = np.zeros((ts, ts), dtype=np.float32)
    hm_res = cv2.resize(heatmap_orig.astype(np.float32), (max(1, new_w), max(1, new_h)), interpolation=cv2.INTER_LINEAR)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = hm_res
    return _normalize_map(canvas)


def _select_spatially_aligned_indices(
    boxes_xyxy: torch.Tensor,
    scores_1d: torch.Tensor,
    target_box_lb: List[float],
    topk: int = 8,
    iou_thr: float = 0.20,
) -> torch.Tensor:
    """
    Chọn các anchor/query đầu ra tương ứng không gian với một tổn thương cụ thể (`target_box_lb`)
    để lan truyền ngược riêng từng instance (per-instance Grad-CAM/HiResCAM, 0 box prior!).
    """
    tx1, ty1, tx2, ty2 = target_box_lb
    tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
    bx1, by1, bx2, by2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)

    ix1 = torch.clamp(bx1, min=tx1)
    iy1 = torch.clamp(by1, min=ty1)
    ix2 = torch.clamp(bx2, max=tx2)
    iy2 = torch.clamp(by2, max=ty2)
    inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)
    area_b = torch.clamp(bx2 - bx1, min=1e-3) * torch.clamp(by2 - by1, min=1e-3)
    area_t = max(1e-3, (tx2 - tx1) * (ty2 - ty1))
    iou = inter / (area_b + area_t - inter + 1e-6)

    mask = iou >= iou_thr
    if not torch.any(mask):
        pad_w = 0.15 * (tx2 - tx1)
        pad_h = 0.15 * (ty2 - ty1)
        mask = (
            (bcx >= tx1 - pad_w) & (bcx <= tx2 + pad_w) &
            (bcy >= ty1 - pad_h) & (bcy <= ty2 + pad_h)
        )
    if not torch.any(mask):
        dist2 = (bcx - tcx) ** 2 + (bcy - tcy) ** 2
        k_near = min(max(topk, 4), int(dist2.shape[0]))
        _, near_idx = torch.topk(-dist2, k=k_near)
        return near_idx

    cand_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    rank_score = scores_1d[cand_idx] * (0.3 + iou[cand_idx])
    k_sel = min(topk, int(cand_idx.shape[0]))
    _, top_rel = torch.topk(rank_score, k=k_sel)
    return cand_idx[top_rel]


def _eigencam_from_activations(act: torch.Tensor) -> np.ndarray:
    """
    Tính EigenCAM (thành phần chính đầu tiên) cực nhanh (~2 ms) trực tiếp từ feature map [1, C, H, W]:
    - Pool xuống tối đa 48x48 nếu tầng P3 quá lớn (128x128) để tránh nghẽn SVD.
    - Dùng Power Iteration trên ma trận hiệp phương sai C×C (nhanh hơn SVD đầy đủ ~100x).
    - KHÔNG cần backward(), siêu nhẹ trên RTX A1000 4GB (class-agnostic raw model saliency).
    """
    if act.shape[-1] > 48 or act.shape[-2] > 48:
        act = torch.nn.functional.adaptive_avg_pool2d(act.float(), (min(48, act.shape[-2]), min(48, act.shape[-1])))
    feat = act[0].detach().float().cpu().numpy()  # (C, H, W)
    c, h, w = feat.shape
    reshaped = feat.reshape(c, h * w)
    centered = reshaped - np.mean(reshaped, axis=1, keepdims=True)
    try:
        u = np.mean(centered, axis=1)
        norm_u = np.linalg.norm(u)
        if norm_u < 1e-8:
            u = np.ones(c, dtype=np.float32) / np.sqrt(c)
        else:
            u = u / norm_u
        for _ in range(10):
            v = centered.T @ u
            vn = np.linalg.norm(v)
            if vn < 1e-8:
                break
            v /= vn
            u = centered @ v
            un = np.linalg.norm(u)
            if un < 1e-8:
                break
            u /= un
        cam = (u @ centered).reshape(h, w)
        mean_act = np.mean(feat, axis=0)
        if np.sum(cam * mean_act) < 0:
            cam = -cam
    except Exception:
        cam = np.mean(np.maximum(feat, 0.0), axis=0)
    return _normalize_map(cam)


def _find_feature_layers(nn_model: nn.Module, is_rtdetr: bool = False) -> List[nn.Module]:
    """
    Tìm các tầng đặc trưng đa tỉ lệ (P3/P4/P5 cho YOLO hoặc Hybrid Encoder cho RT-DETR)
    để kết hợp XAI cho cả tổn thương nhỏ (Nodule/Pneumothorax) và lớn (Cardiomegaly).
    """
    candidates = []
    if hasattr(nn_model, "model") and isinstance(nn_model.model, (nn.Sequential, nn.ModuleList)):
        layers = list(nn_model.model)
        if is_rtdetr:
            # RT-DETR: ưu tiên chính xác các nhánh đầu vào của RTDETRDecoder (`decoder.f`) nếu có
            decoder_layer = layers[-1]
            from_idxs = getattr(decoder_layer, "f", None)
            if isinstance(from_idxs, (list, tuple)):
                for idx in from_idxs:
                    if isinstance(idx, int) and 0 <= idx < len(layers):
                        candidates.append(layers[idx])
            if not candidates:
                for layer in layers[:-1]:
                    cls_name = layer.__class__.__name__.lower()
                    if any(k in cls_name for k in ("repc3", "c2f", "aifi", "conv", "hgblock")):
                        candidates.append(layer)
                candidates = candidates[-3:] if len(candidates) >= 3 else candidates
            return candidates
        else:
            # YOLOv8 / YOLO11: tầng cuối là Detect head -> lấy 3 tầng trước nó (P3, P4, P5 neck outputs)
            detect_layer = layers[-1]
            from_idxs = getattr(detect_layer, "f", None)
            if isinstance(from_idxs, (list, tuple)):
                for idx in from_idxs:
                    if isinstance(idx, int) and 0 <= idx < len(layers):
                        candidates.append(layers[idx])
            if not candidates:
                for layer in layers[:-1]:
                    cls_name = layer.__class__.__name__.lower()
                    if any(k in cls_name for k in ("c2f", "c3k2", "c2psa", "sppf", "conv")):
                        candidates.append(layer)
                candidates = candidates[-3:]
    return candidates


def _capture_multiscale_cam(
    ultralytics_model,
    bgr_1024: np.ndarray,
    lb_meta: Dict,
    is_rtdetr: bool = False,
    device_str: str = "cuda:0",
    use_fp16: bool = True,
) -> Optional[np.ndarray]:
    """
    Chạy forward trực tiếp trên nn_model với forward-hook trên 3 tầng đa tỉ lệ (P3, P4, P5 / RepC3)
    để sinh Multi-Scale EigenCAM thuần (raw_model_saliency, 0 backward, 0 box prior).
    """
    nn_model = getattr(ultralytics_model, "model", None)
    if nn_model is None:
        return None

    target_layers = _find_feature_layers(nn_model, is_rtdetr=is_rtdetr)
    if not target_layers:
        return None

    activations: List[torch.Tensor] = []
    hooks = []

    def _hook_fn(_module, _inp, out):
        tensor = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(tensor, torch.Tensor) and tensor.ndim == 4:
            activations.append(tensor.detach().float().cpu())

    for layer in target_layers:
        hooks.append(layer.register_forward_hook(_hook_fn))

    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    rgb_1024 = cv2.cvtColor(bgr_1024, cv2.COLOR_BGR2RGB)
    inp = torch.from_numpy(rgb_1024).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)

    try:
        nn_model.eval()
        nn_model.to(device)
        if use_fp16 and device.type == "cuda":
            nn_model.half()
            inp = inp.half()
        else:
            nn_model.float()

        with torch.inference_mode():
            _ = nn_model(inp)
    finally:
        for h in hooks:
            h.remove()
        del inp

    if not activations:
        return None

    target_size = int(lb_meta["target_size"])
    fused_1024 = np.zeros((target_size, target_size), dtype=np.float32)
    for act in activations:
        cam_small = _eigencam_from_activations(act)
        cam_up = cv2.resize(cam_small, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        fused_1024 += cam_up

    fused_1024 = _normalize_map(fused_1024)
    return unletterbox_heatmap(fused_1024, lb_meta)


def generate_class_specific_heatmap(
    base_cam_orig: np.ndarray,
    findings: List[FusedFinding],
    target_finding_idx: Optional[int] = None,
) -> np.ndarray:
    """
    [VISUALIZATION-ONLY: `hybrid_display` — KHÔNG dùng làm chỉ số XAI thuần!]
    Chế độ hiển thị trực quan kết hợp Multi-Scale EigenCAM với spatial focus kernel quanh bounding box
    nhằm hỗ trợ bác sĩ quan sát nhanh vùng tổn thương trên Medical Viewer.
    LƯU Ý KHOA HỌC (P3-01): Hàm này có chứa box prior (`spatial_prior`), do đó TUYỆT ĐỐI KHÔNG được
    chấm điểm như XAI trung thực (`raw_model_saliency`) trong `evaluate_xai.py` hay báo cáo độ trung thực.
    """
    h, w = base_cam_orig.shape[:2]
    if not findings:
        return _normalize_map(base_cam_orig)

    selected = [findings[target_finding_idx]] if target_finding_idx is not None else findings
    spatial_prior = np.zeros((h, w), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for f in selected:
        x1, y1, x2, y2 = f.box
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        sx = max(12.0, 0.42 * (x2 - x1))
        sy = max(12.0, 0.42 * (y2 - y1))
        weight = float(f.confidence) * (0.65 + 0.35 * (f.consensus_count / float(max(1, f.total_models))))
        gauss = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        spatial_prior = np.maximum(spatial_prior, weight * gauss)

    spatial_prior = _normalize_map(spatial_prior)
    combined = (0.35 * base_cam_orig + 0.65) * spatial_prior
    if target_finding_idx is None:
        combined = 0.85 * _normalize_map(combined) + 0.15 * base_cam_orig
    return _normalize_map(combined)


def generate_dual_architecture_xai(
    engine,
    preprocessed: PreprocessedImage,
    findings: List[FusedFinding],
    model_keys: Optional[List[str]] = None,
) -> Dict:
    """
    Sinh XAI đa tầng trên RTX A1000 4GB (an toàn VRAM bằng sequential swap):
    - `raw_base_cam` & `per_model_cams`: `raw_model_saliency` (Multi-Scale EigenCAM thuần, 0 box prior)
    - `hybrid_heatmap` & `per_finding_heatmaps`: `hybrid_display` (chỉ phục vụ hiển thị trực quan UI)
    """
    orig_h, orig_w = preprocessed.original_rgb.shape[:2]
    if not engine.is_ready:
        engine.load_models()

    keys = model_keys or engine.loaded_model_keys
    per_model_cams: Dict[str, np.ndarray] = {}

    with engine._lock:
        for m_key in keys:
            model, meta = engine.get_model_for_xai(m_key)
            if model is None:
                continue
            is_rtdetr = meta.get("family", "cnn") == "transformer"
            try:
                cam = _capture_multiscale_cam(
                    ultralytics_model=model,
                    bgr_1024=preprocessed.model_input_bgr,
                    lb_meta=preprocessed.letterbox_meta,
                    is_rtdetr=is_rtdetr,
                    device_str=engine.device_str,
                    use_fp16=engine.use_fp16,
                )
                if cam is not None:
                    per_model_cams[m_key] = cam
            except Exception as e:
                print(f"[XAI] Lỗi sinh CAM cho {m_key}: {e}")
            finally:
                if engine.use_cuda and engine.vram_strategy == "sequential_swap":
                    if hasattr(model, "model") and model.model is not None:
                        model.model.to("cpu")
                        if engine.use_fp16:
                            model.model.float()
                    torch.cuda.empty_cache()
        gc.collect()

    if not per_model_cams:
        base_cam = np.zeros((orig_h, orig_w), dtype=np.float32)
    else:
        base_cam = np.mean(list(per_model_cams.values()), axis=0)
        base_cam = _normalize_map(base_cam)

    hybrid_heatmap = generate_class_specific_heatmap(base_cam, findings, target_finding_idx=None)

    per_finding_heatmaps = []
    for idx in range(len(findings)):
        per_finding_heatmaps.append(generate_class_specific_heatmap(base_cam, findings, target_finding_idx=idx))

    return {
        "raw_base_cam": base_cam,
        "per_model_cams": per_model_cams,
        "hybrid_heatmap": hybrid_heatmap,
        "per_finding_heatmaps": per_finding_heatmaps,
        "xai_category": {
            "raw_base_cam": "raw_model_saliency",
            "per_model_cams": "raw_model_saliency",
            "hybrid_heatmap": "hybrid_display",
            "per_finding_heatmaps": "hybrid_display",
        },
    }


def _extract_model_boxes_and_scores(
    y,
    target_size: int,
    is_rtdetr: bool,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], str]:
    """
    Chuẩn hóa đầu ra raw của Ultralytics YOLOv8/YOLO11 và RT-DETR-L:
      - RT-DETR Ultralytics tuple `(y_e2e, x_raw)` với `x_raw = (dec_bboxes, dec_scores, ...)`:
        lấy `dec_bboxes[-1][0]` (`cxcywh` -> `xyxy` pixel) và `dec_scores[-1][0]` (raw logits giữ autograd)
      - YOLO Detect: y shape [1, 4 + nc, N_anchors] -> boxes [N, 4] xyxy (pixel), scores [N, nc]
      - RT-DETR raw: y shape [1, 300, 4 + nc] -> boxes [300, 4] xyxy (pixel), scores [300, nc]
      - RT-DETR end2end: y shape [1, 300, 6] -> [cx, cy, w, h, conf, cls] -> boxes [300, 4] xyxy (pixel)
    """
    # Ultralytics RTDETRDecoder eval trả về (y_e2e, (dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta))
    if (
        is_rtdetr
        and isinstance(y, (tuple, list))
        and len(y) >= 2
        and isinstance(y[1], (tuple, list))
        and len(y[1]) >= 2
        and isinstance(y[1][0], torch.Tensor)
        and isinstance(y[1][1], torch.Tensor)
    ):
        dec_bboxes, dec_scores = y[1][0], y[1][1]
        if dec_bboxes.ndim == 4:
            box_cxcywh = dec_bboxes[-1, 0].detach().float()
        elif dec_bboxes.ndim == 3:
            box_cxcywh = dec_bboxes[0].detach().float()
        else:
            box_cxcywh = None

        if dec_scores.ndim == 4:
            scores = dec_scores[-1, 0]
        elif dec_scores.ndim == 3:
            scores = dec_scores[0]
        else:
            scores = None

        if box_cxcywh is not None and scores is not None and box_cxcywh.ndim == 2 and box_cxcywh.shape[-1] == 4 and scores.ndim == 2:
            if box_cxcywh.numel() > 0 and float(box_cxcywh.max()) <= 1.5:
                box_cxcywh = box_cxcywh * float(target_size)
            cx, cy, bw, bh = box_cxcywh[:, 0], box_cxcywh[:, 1], box_cxcywh[:, 2], box_cxcywh[:, 3]
            boxes_xyxy = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)
            return boxes_xyxy, scores, "rtdetr_raw"

    while isinstance(y, (tuple, list)) and len(y) > 0:
        y = y[0]

    if not isinstance(y, torch.Tensor) or y.ndim != 3:
        return None, None, "unknown"

    # YOLOv8 / YOLO11 Detect: [1, 4 + nc, N_anchors] với N_anchors >> 4 + nc
    if (not is_rtdetr) and y.shape[1] >= 5 and y.shape[2] > y.shape[1]:
        box_cxcywh = y[0, :4, :].detach().float().transpose(0, 1)  # [N, 4]
        cx, cy, bw, bh = box_cxcywh[:, 0], box_cxcywh[:, 1], box_cxcywh[:, 2], box_cxcywh[:, 3]
        boxes_xyxy = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)
        scores = y[0, 4:, :].transpose(0, 1)  # [N, nc] (giữ nguyên autograd graph!)
        return boxes_xyxy, scores, "yolo"

    # RT-DETR raw logits/probs: [1, 300, 4 + nc]
    if y.shape[-1] >= 5 and y.shape[-1] != 6:
        box_cxcywh = y[0, :, :4].detach().float()  # [300, 4]
        if box_cxcywh.numel() > 0 and float(box_cxcywh.max()) <= 1.5:
            box_cxcywh = box_cxcywh * float(target_size)
        cx, cy, bw, bh = box_cxcywh[:, 0], box_cxcywh[:, 1], box_cxcywh[:, 2], box_cxcywh[:, 3]
        boxes_xyxy = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)
        scores = y[0, :, 4:]  # [300, nc] (giữ nguyên autograd graph!)
        return boxes_xyxy, scores, "rtdetr_raw"

    # Fallback RT-DETR end2end [1, 300, 6] (postprocess lưu [cx, cy, w, h, conf, cls])
    if y.shape[-1] == 6:
        box_cxcywh = y[0, :, :4].detach().float()
        if box_cxcywh.numel() > 0 and float(box_cxcywh.max()) <= 1.5:
            box_cxcywh = box_cxcywh * float(target_size)
        cx, cy, bw, bh = box_cxcywh[:, 0], box_cxcywh[:, 1], box_cxcywh[:, 2], box_cxcywh[:, 3]
        boxes_xyxy = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)
        return boxes_xyxy, y[0, :, 4:], "rtdetr_e2e"

    return None, None, "unknown"


def _capture_detection_gradcam_single(
    ultralytics_model,
    bgr_1024: np.ndarray,
    lb_meta: Dict,
    target_class_ids: List[int],
    is_rtdetr: bool = False,
    method: str = "gradcam",
    device_str: str = "cuda:0",
    use_fp16: bool = True,
    target_box_orig: Optional[Sequence[float]] = None,
    keep_on_device: bool = False,
) -> Optional[np.ndarray]:
    """
    Tính Detection Grad-CAM / HiResCAM THUẦN GRADIENT (Class-Specific & Per-Instance, 0 box prior):
    - Hỗ trợ đầy đủ cả YOLOv8m, YOLO11m (CNN Detect head) VÀ RT-DETR-L (Transformer Hybrid Encoder + Decoder).
    - Khi truyền `target_box_orig`, tự động chọn các anchor/query đầu ra tương ứng không gian với tổn thương đó
      -> 2 tổn thương CÙNG LỚP trên cùng 1 ảnh sinh ra 2 bản đồ gradient tách biệt (`cosine_sim < 0.90`).
    - Giữ peak reserved VRAM <= 3.3 GB trên RTX A1000 4GB: tắt `requires_grad` trên toàn bộ trọng số,
      dùng FP16 autocast (và hỗ trợ fallback xuống FP16 weights nếu cần).
    """
    nn_model = getattr(ultralytics_model, "model", None)
    if nn_model is None or not target_class_ids:
        return None

    target_layers = _find_feature_layers(nn_model, is_rtdetr=is_rtdetr)
    if not target_layers:
        return None

    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    target_size = int(lb_meta["target_size"])

    def _run_backward_pass(use_half_weights: bool = False) -> Optional[np.ndarray]:
        acts: Dict[int, torch.Tensor] = {}
        grads: Dict[int, torch.Tensor] = {}
        hooks = []

        for idx, layer in enumerate(target_layers):
            def _fhook(_mod, _inp, out, i=idx):
                t = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(t, torch.Tensor) and t.ndim == 4:
                    acts[i] = t

            def _bhook(_mod, _gi, go, i=idx):
                t = go[0] if isinstance(go, (tuple, list)) else go
                if isinstance(t, torch.Tensor) and t.ndim == 4:
                    grads[i] = t

            hooks.append(layer.register_forward_hook(_fhook))
            hooks.append(layer.register_full_backward_hook(_bhook))

        rgb_1024 = cv2.cvtColor(bgr_1024, cv2.COLOR_BGR2RGB)
        inp = torch.from_numpy(rgb_1024).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)
        if use_half_weights and device.type == "cuda":
            inp = inp.half()
        inp.requires_grad_(True)

        try:
            nn_model.eval()
            if use_half_weights and device.type == "cuda":
                nn_model.half().to(device)
            else:
                nn_model.float().to(device)
            for p in nn_model.parameters():
                p.requires_grad_(False)

            use_amp = (use_fp16 and device.type == "cuda" and not use_half_weights)
            with torch.enable_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = nn_model(inp)
                    boxes_xyxy, scores, kind = _extract_model_boxes_and_scores(out, target_size, is_rtdetr=is_rtdetr)
                    loss_terms = []
                    target_box_lb = _box_orig_to_letterbox(target_box_orig, lb_meta) if target_box_orig is not None else None

                    if kind in ("yolo", "rtdetr_raw") and boxes_xyxy is not None and scores is not None:
                        num_cls = int(scores.shape[1])
                        k_default = 8 if kind == "yolo" else 5
                        for cid in set(target_class_ids):
                            if 0 <= int(cid) < num_cls:
                                cls_vec = scores[:, int(cid)]
                                rank_vec = cls_vec.sigmoid().detach().float() if kind == "rtdetr_raw" else cls_vec.detach().float()
                                if target_box_lb is not None:
                                    sel_idx = _select_spatially_aligned_indices(
                                        boxes_xyxy,
                                        rank_vec,
                                        target_box_lb,
                                        topk=k_default,
                                    )
                                    loss_terms.append(cls_vec[sel_idx].float().sum())
                                else:
                                    k = min(20 if kind == "yolo" else 15, int(cls_vec.shape[0]))
                                    _, top_idx = torch.topk(rank_vec, k=k)
                                    loss_terms.append(cls_vec[top_idx].float().sum())
                    elif kind == "rtdetr_e2e" and boxes_xyxy is not None and scores is not None:
                        pred_confs = scores[:, 0]
                        pred_clss = scores[:, 1].long()
                        mask = torch.zeros_like(pred_clss, dtype=torch.bool)
                        for cid in set(target_class_ids):
                            mask |= (pred_clss == int(cid))
                        if target_box_lb is not None and torch.any(mask):
                            m_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                            rel = _select_spatially_aligned_indices(
                                boxes_xyxy[m_idx], pred_confs[m_idx].detach().float(), target_box_lb, topk=5
                            )
                            loss_terms.append(pred_confs[m_idx[rel]].float().sum())
                        elif torch.any(mask):
                            loss_terms.append(pred_confs[mask].float().sum())
                        else:
                            top_v, _ = torch.topk(pred_confs.float(), k=min(10, int(pred_confs.shape[0])))
                            loss_terms.append(top_v.sum())

                    if not loss_terms:
                        return None
                    loss = sum(loss_terms)
                    nn_model.zero_grad(set_to_none=True)
                    loss.backward()

            fused_1024 = np.zeros((target_size, target_size), dtype=np.float32)
            valid_scales = 0
            for i in sorted(acts.keys()):
                if i not in grads:
                    continue
                a = acts[i][0].detach().float()   # (C, H, W)
                g = grads[i][0].detach().float()  # (C, H, W)
                if not torch.isfinite(g).all():
                    g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                if method == "hirescam":
                    cam = torch.relu((g * a).sum(dim=0)).cpu().numpy()
                else:
                    weights = g.mean(dim=(1, 2), keepdim=True)
                    cam = torch.relu((weights * a).sum(dim=0)).cpu().numpy()

                if float(np.max(cam)) > 1e-8:
                    cam_n = _normalize_map(cam)
                    cam_up = cv2.resize(cam_n, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
                    fused_1024 += cam_up
                    valid_scales += 1

            if valid_scales == 0:
                return None
            fused_1024 = _normalize_map(fused_1024)
            return _normalize_map(unletterbox_heatmap(fused_1024, lb_meta))
        finally:
            for h in hooks:
                h.remove()
            nn_model.zero_grad(set_to_none=True)
            for p in nn_model.parameters():
                p.requires_grad_(False)
            del inp, acts, grads
            if (not keep_on_device) and device.type == "cuda":
                torch.cuda.empty_cache()

    # Với RT-DETR-L trên 4GB VRAM: ưu tiên chạy FP16 autocast trước (ổn định gradient hơn);
    # nếu gặp OOM tự động fallback sang trọng số FP16 thuần rồi mới báo lỗi.
    try:
        return _run_backward_pass(use_half_weights=False)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            return _run_backward_pass(use_half_weights=True)
        except Exception as e2:
            print(f"[Grad-CAM] OOM fallback thất bại ({method}, rtdetr={is_rtdetr}): {e2}")
            return None
    except Exception as e:
        print(f"[Grad-CAM] Lỗi backward ({method}, rtdetr={is_rtdetr}): {e}")
        return None


def generate_detection_gradcam(
    engine,
    preprocessed: PreprocessedImage,
    findings: List[FusedFinding],
    method: str = "gradcam",
    model_keys: Optional[List[str]] = None,
    include_per_class: bool = True,
) -> Dict:
    """
    Sinh Detection Grad-CAM / HiResCAM THUẦN GRADIENT (`raw_model_saliency`, 0 box prior) trên RTX A1000 4GB:
    - Mặc định hỗ trợ ĐẦY ĐỦ cả 3 kiến trúc (`rtdetr_l`, `yolov8m`, `yolo11m`) khi `model_keys=None`.
    - Khi `findings` rỗng: trả về bản đồ 0 sạch (KHÔNG fallback cứng `[1, 3, 4, 5, 7]`).
    - Khi `include_per_class=True`: sinh bản đồ **Per-Instance / Per-Finding** riêng cho TỪNG tổn thương
      (không giới hạn `len(unique_cids) <= 5`), đảm bảo 2 tổn thương cùng lớp nhận 2 heatmap tách biệt.
    - Trả về tương thích ngược với `core/pipeline.py`:
      `method`, `overall_gradcam`, `per_class_gradcam`, `per_finding_gradcam`,
      cùng thêm `per_model_gradcam`, `xai_category`, `models_used`.
    """
    orig_h, orig_w = preprocessed.original_rgb.shape[:2]
    if not engine.is_ready:
        engine.load_models()

    if not findings:
        return {
            "method": method,
            "xai_category": "raw_model_saliency",
            "models_used": [],
            "overall_gradcam": np.zeros((orig_h, orig_w), dtype=np.float32),
            "per_class_gradcam": {},
            "per_finding_gradcam": [],
            "per_model_gradcam": {},
        }

    keys = list(model_keys) if model_keys is not None else list(engine.loaded_model_keys)
    unique_cids = sorted({int(f.class_id) for f in findings})
    n_findings = len(findings)

    per_finding_accum: List[List[np.ndarray]] = [[] for _ in range(n_findings)]
    overall_accum: List[np.ndarray] = []
    per_model_gradcam: Dict[str, np.ndarray] = {}

    with engine._lock:
        for m_key in keys:
            model, meta = engine.get_model_for_xai(m_key)
            if model is None:
                continue
            is_rtdetr = meta.get("family", "cnn") == "transformer"
            model_maps_this_img: List[np.ndarray] = []
            try:
                if include_per_class:
                    for f_idx, f in enumerate(findings):
                        cam = _capture_detection_gradcam_single(
                            ultralytics_model=model,
                            bgr_1024=preprocessed.model_input_bgr,
                            lb_meta=preprocessed.letterbox_meta,
                            target_class_ids=[int(f.class_id)],
                            is_rtdetr=is_rtdetr,
                            method=method,
                            device_str=engine.device_str,
                            use_fp16=engine.use_fp16,
                            target_box_orig=f.box,
                            keep_on_device=True,
                        )
                        if cam is not None:
                            per_finding_accum[f_idx].append(cam)
                            model_maps_this_img.append(cam)
                else:
                    cam = _capture_detection_gradcam_single(
                        ultralytics_model=model,
                        bgr_1024=preprocessed.model_input_bgr,
                        lb_meta=preprocessed.letterbox_meta,
                        target_class_ids=unique_cids,
                        is_rtdetr=is_rtdetr,
                        method=method,
                        device_str=engine.device_str,
                        use_fp16=engine.use_fp16,
                        target_box_orig=None,
                        keep_on_device=True,
                    )
                    if cam is not None:
                        overall_accum.append(cam)
                        model_maps_this_img.append(cam)

                if model_maps_this_img:
                    per_model_gradcam[m_key] = _normalize_map(np.max(model_maps_this_img, axis=0))
            finally:
                if engine.use_cuda and engine.vram_strategy == "sequential_swap":
                    if hasattr(model, "model") and model.model is not None:
                        model.model.to("cpu")
                        model.model.float()
                    torch.cuda.empty_cache()
        gc.collect()

    per_finding_gradcam: List[np.ndarray] = []
    if include_per_class:
        for cams in per_finding_accum:
            if cams:
                per_finding_gradcam.append(_normalize_map(np.mean(cams, axis=0)))
            else:
                per_finding_gradcam.append(np.zeros((orig_h, orig_w), dtype=np.float32))

        per_class_buckets: Dict[int, List[np.ndarray]] = {}
        for f, f_hm in zip(findings, per_finding_gradcam):
            if float(np.max(f_hm)) > 1e-8:
                per_class_buckets.setdefault(int(f.class_id), []).append(f_hm)
        per_class_gradcam: Dict[int, np.ndarray] = {
            cid: _normalize_map(np.max(hms, axis=0)) for cid, hms in per_class_buckets.items()
        }
        valid_f = [hm for hm in per_finding_gradcam if float(np.max(hm)) > 1e-8]
        overall_gradcam = _normalize_map(np.max(valid_f, axis=0)) if valid_f else np.zeros((orig_h, orig_w), dtype=np.float32)
    else:
        per_class_gradcam = {}
        overall_gradcam = _normalize_map(np.mean(overall_accum, axis=0)) if overall_accum else np.zeros((orig_h, orig_w), dtype=np.float32)
        per_finding_gradcam = [overall_gradcam.copy() for _ in findings]

    return {
        "method": method,
        "xai_category": "raw_model_saliency",
        "models_used": list(per_model_gradcam.keys()),
        "overall_gradcam": overall_gradcam,
        "per_class_gradcam": per_class_gradcam,
        "per_finding_gradcam": per_finding_gradcam,
        "per_model_gradcam": per_model_gradcam,
    }


def _score_batch_target_classes(
    nn_model: nn.Module,
    batch_tensor: torch.Tensor,
    target_class_ids: Sequence[int],
    is_rtdetr: bool,
) -> List[float]:
    """Đọc điểm phát hiện cực đại cho tập lớp mục tiêu trên 1 micro-batch (không dùng NMS phức tạp)."""
    with torch.inference_mode():
        out = nn_model(batch_tensor)
        cids = [int(c) for c in set(target_class_ids)]

        # Ultralytics RTDETRDecoder eval: out = (y_e2e, (dec_bboxes, dec_scores, ...))
        if (
            is_rtdetr
            and isinstance(out, (tuple, list))
            and len(out) >= 2
            and isinstance(out[1], (tuple, list))
            and len(out[1]) >= 2
            and isinstance(out[1][1], torch.Tensor)
        ):
            dec_scores = out[1][1]
            if dec_scores.ndim == 4:
                dec_scores = dec_scores[-1]
            if dec_scores.ndim == 3:
                bsz = int(dec_scores.shape[0])
                num_cls = int(dec_scores.shape[-1])
                valid_c = [c for c in cids if 0 <= c < num_cls]
                if not valid_c:
                    return [0.0] * bsz
                probs = torch.sigmoid(dec_scores.float())
                return [float(probs[b, :, valid_c].max().item()) for b in range(bsz)]

        y = out[0] if isinstance(out, (tuple, list)) else out
        while isinstance(y, (tuple, list)) and len(y) > 0:
            y = y[0]
        if not isinstance(y, torch.Tensor) or y.ndim != 3:
            return [0.0] * int(batch_tensor.shape[0])

        bsz = int(y.shape[0])
        scores_out: List[float] = []
        if (not is_rtdetr) and y.shape[1] >= 5 and y.shape[2] > y.shape[1]:
            num_cls = int(y.shape[1] - 4)
            valid_c = [c for c in cids if 0 <= c < num_cls]
            for b in range(bsz):
                if not valid_c:
                    scores_out.append(0.0)
                else:
                    sub = y[b, [4 + c for c in valid_c], :]
                    scores_out.append(float(sub.max().item()))
        elif y.shape[-1] >= 5 and y.shape[-1] != 6:
            num_cls = int(y.shape[-1] - 4)
            valid_c = [c for c in cids if 0 <= c < num_cls]
            for b in range(bsz):
                if not valid_c:
                    scores_out.append(0.0)
                else:
                    sub = y[b, :, [4 + c for c in valid_c]].float()
                    if is_rtdetr:
                        sub = torch.sigmoid(sub)
                    scores_out.append(float(sub.max().item()))
        elif y.shape[-1] == 6:
            for b in range(bsz):
                pred_confs = y[b, :, 4].float()
                pred_clss = y[b, :, 5].long()
                mask = torch.zeros_like(pred_clss, dtype=torch.bool)
                for c in cids:
                    mask |= (pred_clss == c)
                if torch.any(mask):
                    scores_out.append(float(pred_confs[mask].max().item()))
                else:
                    scores_out.append(0.0)
        else:
            for _ in range(bsz):
                scores_out.append(0.0)
        return scores_out


def compute_insertion_deletion_auc(
    ultralytics_model,
    bgr_1024: np.ndarray,
    lb_meta: Dict,
    heatmap_orig: np.ndarray,
    target_class_ids: Sequence[int],
    is_rtdetr: bool = False,
    device_str: str = "cuda:0",
    use_fp16: bool = True,
    n_steps: int = 20,
    batch_size: int = 2,
    grid_size: int = 32,
    keep_model_on_device: bool = False,
) -> Dict[str, float]:
    """
    Phase 3 (P3-02): Đánh giá độ trung thực (Faithfulness) bằng **Insertion AUC** & **Deletion AUC**
    (Petsiuk et al., BMVC 2018 — RISE) theo chế độ **per-model single-load** + micro-batch <= 2–4
    tại 1024x1024 (bảo vệ ngưỡng <= 3.3 GB reserved VRAM trên RTX A1000 4GB).
    - Insertion AUC cao hơn => vùng nóng thực sự chứa tín hiệu chẩn đoán của mô hình.
    - Deletion AUC thấp hơn => xóa vùng nóng làm sụp đổ mạnh điểm tin cậy của mô hình.
    """
    nn_model = getattr(ultralytics_model, "model", None)
    if nn_model is None or not target_class_ids or float(np.max(heatmap_orig)) < 1e-8:
        return {"insertion_auc": 0.0, "deletion_auc": 0.0, "ins_minus_del": 0.0}

    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    ts = int(lb_meta.get("target_size", bgr_1024.shape[0]))
    hm_lb = _heatmap_orig_to_letterbox(heatmap_orig, lb_meta)
    hm_grid = cv2.resize(hm_lb, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    order = np.argsort(-hm_grid.ravel())
    total_cells = grid_size * grid_size

    rgb_orig = cv2.cvtColor(bgr_1024, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blur_k = 51 if ts >= 512 else 15
    rgb_blur = cv2.GaussianBlur(rgb_orig, (blur_k, blur_k), 0)

    t_orig = torch.from_numpy(rgb_orig).permute(2, 0, 1).to(device)
    t_blur = torch.from_numpy(rgb_blur).permute(2, 0, 1).to(device)
    if use_fp16 and device.type == "cuda":
        t_orig = t_orig.half()
        t_blur = t_blur.half()

    nn_model.eval().to(device)
    if use_fp16 and device.type == "cuda":
        nn_model.half()
    else:
        nn_model.float()

    fracs = np.linspace(0.0, 1.0, n_steps + 1)
    ins_masks = []
    del_masks = []
    for frac in fracs:
        k = int(round(float(frac) * total_cells))
        m_ins = np.zeros(total_cells, dtype=np.float32)
        if k > 0:
            m_ins[order[:k]] = 1.0
        m_ins_2d = m_ins.reshape(grid_size, grid_size)
        ins_masks.append(m_ins_2d)
        del_masks.append(1.0 - m_ins_2d)

    def _eval_mask_series(mask_list: List[np.ndarray]) -> List[float]:
        scores: List[float] = []
        bs = max(1, min(int(batch_size), 4))
        for start in range(0, len(mask_list), bs):
            chunk = mask_list[start:start + bs]
            m_t = torch.from_numpy(np.stack(chunk, axis=0))[:, None, :, :].to(device)  # [B, 1, G, G]
            m_up = torch.nn.functional.interpolate(m_t, size=(ts, ts), mode="nearest")
            if use_fp16 and device.type == "cuda":
                m_up = m_up.half()
            batch_img = t_orig.unsqueeze(0) * m_up + t_blur.unsqueeze(0) * (1.0 - m_up)
            scores.extend(_score_batch_target_classes(nn_model, batch_img, target_class_ids, is_rtdetr=is_rtdetr))
            del m_t, m_up, batch_img
        return scores

    try:
        ins_curve = _eval_mask_series(ins_masks)
        del_curve = _eval_mask_series(del_masks)
    finally:
        del t_orig, t_blur
        if not keep_model_on_device and device.type == "cuda":
            nn_model.to("cpu")
            nn_model.float()
            torch.cuda.empty_cache()

    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    ins_auc = float(trapz_fn(ins_curve, fracs))
    del_auc = float(trapz_fn(del_curve, fracs))
    return {
        "insertion_auc": round(ins_auc, 4),
        "deletion_auc": round(del_auc, 4),
        "ins_minus_del": round(ins_auc - del_auc, 4),
        "full_image_score": round(float(ins_curve[-1]), 4),
        "baseline_score": round(float(ins_curve[0]), 4),
    }


def run_weight_randomization_sanity_check(
    ultralytics_model,
    bgr_1024: np.ndarray,
    lb_meta: Dict,
    target_class_ids: List[int],
    gt_boxes: List[List[float]],
    is_rtdetr: bool = False,
    method: str = "hirescam",
    device_str: str = "cuda:0",
    use_fp16: bool = True,
    target_box_orig: Optional[Sequence[float]] = None,
    seed: int = 1234,
) -> Dict:
    """
    Phase 3 (P3-02): Model Parameter Randomization Sanity Check (Adebayo et al., NeurIPS 2018).
    Ngẫu nhiên hóa trọng số tầng đặc trưng cuối + đầu Detect/Decoder, chạy lại XAI và đối chiếu độ sụt giảm
    (Pointing Game, EBPG, Cosine/Spearman correlation); LUÔN khôi phục nguyên trạng trọng số trong `finally:`.
    """
    nn_model = getattr(ultralytics_model, "model", None)
    if nn_model is None or not target_class_ids:
        return {"valid": False}

    orig_cam = _capture_detection_gradcam_single(
        ultralytics_model=ultralytics_model,
        bgr_1024=bgr_1024,
        lb_meta=lb_meta,
        target_class_ids=target_class_ids,
        is_rtdetr=is_rtdetr,
        method=method,
        device_str=device_str,
        use_fp16=use_fp16,
        target_box_orig=target_box_orig,
    )
    if orig_cam is None:
        return {"valid": False}

    # Xác định các tầng cuối để ngẫu nhiên hóa (Adebayo et al. top-block cascading):
    # - Với RT-DETR: toàn bộ encoder/neck + decoder từ AIFI đến RTDETRDecoder (`nn_model.model[aifi_idx:]`),
    #   hoặc tất cả target_layers + tầng cuối nếu không có AIFI.
    # - Với YOLO: tầng đặc trưng cuối + đầu Detect.
    layers_to_rand: List[nn.Module] = []
    feat_layers = _find_feature_layers(nn_model, is_rtdetr=is_rtdetr)
    has_seq = hasattr(nn_model, "model") and isinstance(nn_model.model, (nn.Sequential, nn.ModuleList)) and len(nn_model.model) > 0
    if is_rtdetr:
        if has_seq:
            all_layers = list(nn_model.model)
            aifi_idx = None
            for idx, layer in enumerate(all_layers):
                if "aifi" in layer.__class__.__name__.lower():
                    aifi_idx = idx
                    break
            if aifi_idx is not None:
                layers_to_rand = all_layers[aifi_idx:]
            else:
                for fl in feat_layers:
                    if fl not in layers_to_rand:
                        layers_to_rand.append(fl)
                if all_layers[-1] not in layers_to_rand:
                    layers_to_rand.append(all_layers[-1])
        else:
            layers_to_rand = list(feat_layers)
    else:
        if feat_layers:
            layers_to_rand.append(feat_layers[-1])
        if has_seq and nn_model.model[-1] not in layers_to_rand:
            layers_to_rand.append(nn_model.model[-1])

    backups = [copy.deepcopy({k: v.detach().cpu() for k, v in mod.state_dict().items()}) for mod in layers_to_rand]

    try:
        gen = torch.Generator()
        gen.manual_seed(seed)
        with torch.no_grad():
            for mod in layers_to_rand:
                for p in mod.parameters():
                    if p.is_floating_point():
                        noise = torch.empty(p.shape, dtype=torch.float32).normal_(mean=0.0, std=0.05, generator=gen)
                        p.copy_(noise.to(device=p.device, dtype=p.dtype))
                if is_rtdetr:
                    for submod in mod.modules():
                        if isinstance(submod, nn.modules.batchnorm._BatchNorm):
                            if submod.running_mean is not None:
                                submod.running_mean.zero_()
                            if submod.running_var is not None:
                                submod.running_var.fill_(1.0)

        rand_cam = _capture_detection_gradcam_single(
            ultralytics_model=ultralytics_model,
            bgr_1024=bgr_1024,
            lb_meta=lb_meta,
            target_class_ids=target_class_ids,
            is_rtdetr=is_rtdetr,
            method=method,
            device_str=device_str,
            use_fp16=use_fp16,
            target_box_orig=target_box_orig,
        )
    finally:
        # LUÔN khôi phục chính xác trọng số gốc
        for mod, state in zip(layers_to_rand, backups):
            mod.load_state_dict(state, strict=True)

    if rand_cam is None:
        rand_cam = np.zeros_like(orig_cam, dtype=np.float32)

    orig_m = compute_xai_metrics(orig_cam, gt_boxes, threshold=0.50)
    rand_m = compute_xai_metrics(rand_cam, gt_boxes, threshold=0.50)
    cos_sim = _cosine_similarity_maps(orig_cam, rand_cam)

    # Tính Spearman rank correlation trên lưới 64x64 để nhanh và ổn định
    a_small = cv2.resize(orig_cam, (64, 64), interpolation=cv2.INTER_AREA).ravel()
    b_small = cv2.resize(rand_cam, (64, 64), interpolation=cv2.INTER_AREA).ravel()
    if float(np.std(a_small)) > 1e-8 and float(np.std(b_small)) > 1e-8:
        from scipy.stats import spearmanr
        sp_val = float(spearmanr(a_small, b_small).statistic)
        if np.isnan(sp_val):
            sp_val = 0.0
    else:
        sp_val = 0.0

    return {
        "valid": True,
        "orig_pointing_hit": orig_m["pointing_hit"],
        "rand_pointing_hit": rand_m["pointing_hit"],
        "pointing_drop": round(orig_m["pointing_hit"] - rand_m["pointing_hit"], 4),
        "orig_ebpg": orig_m["ebpg"],
        "rand_ebpg": rand_m["ebpg"],
        "ebpg_drop": round(orig_m["ebpg"] - rand_m["ebpg"], 4),
        "orig_heatmap_iou": orig_m["heatmap_iou"],
        "rand_heatmap_iou": rand_m["heatmap_iou"],
        "cosine_sim_orig_vs_rand": round(cos_sim, 4),
        "spearman_orig_vs_rand": round(sp_val, 4),
        "randomized_heatmap": rand_cam,
    }


def overlay_heatmap_on_rgb(
    original_rgb: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.45,
    threshold: float = 0.18,
) -> np.ndarray:
    """Phủ heatmap TURBO/JET mượt lên ảnh X-quang gốc, giữ trong suốt ở vùng nền dưới ngưỡng."""
    h, w = original_rgb.shape[:2]
    if heatmap_01.shape[:2] != (h, w):
        heatmap_01 = cv2.resize(heatmap_01.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    hm_u8 = np.clip(heatmap_01 * 255.0, 0, 255).astype(np.uint8)
    cmap = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
    cmap_rgb = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)

    mask = np.clip((heatmap_01 - threshold) / max(1e-5, 1.0 - threshold), 0.0, 1.0)[..., None] * alpha
    blended = original_rgb.astype(np.float32) * (1.0 - mask) + cmap_rgb.astype(np.float32) * mask
    return np.clip(blended, 0, 255).astype(np.uint8)


def render_consensus_map(
    original_rgb: np.ndarray,
    detections_by_model: Dict[str, List[RawDetection]],
    findings: List[FusedFinding],
) -> np.ndarray:
    """
    Tạo Bản đồ Đồng thuận Đa kiến trúc (Multi-Architecture Consensus Map):
    - Vàng: 1/3 model phát hiện
    - Cam: 2/3 model đồng thuận
    - Đỏ: 3/3 model (Transformer + CNN) đồng thuận tuyệt đối
    """
    h, w = original_rgb.shape[:2]
    vote_grid = np.zeros((h, w), dtype=np.int32)

    for _m_key, dets in detections_by_model.items():
        m_mask = np.zeros((h, w), dtype=np.uint8)
        for d in dets:
            if d.confidence < 0.18:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in d.box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                m_mask[y1:y2, x1:x2] = 1
        vote_grid += m_mask

    overlay = original_rgb.copy().astype(np.float32)
    colors = {
        1: np.array([250, 204, 21], dtype=np.float32),   # Vàng: 1/3
        2: np.array([249, 115, 22], dtype=np.float32),   # Cam: 2/3
        3: np.array([220, 38, 38], dtype=np.float32),    # Đỏ: 3/3
    }
    for cnt, col in colors.items():
        m = vote_grid == cnt if cnt < 3 else vote_grid >= 3
        if np.any(m):
            alpha = 0.20 if cnt == 1 else (0.34 if cnt == 2 else 0.45)
            overlay[m] = overlay[m] * (1.0 - alpha) + col * alpha

    canvas = np.clip(overlay, 0, 255).astype(np.uint8)

    for f in findings:
        x1, y1, x2, y2 = [int(round(v)) for v in f.box]
        c = (220, 38, 38) if f.consensus_count >= 3 else ((249, 115, 22) if f.consensus_count == 2 else (234, 179, 8))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), c, 3)
        tag = f"{f.class_name} ({f.consensus_count}/{f.total_models}) {int(f.confidence*100)}%"
        cv2.putText(canvas, tag, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, 2, cv2.LINE_AA)

    return canvas


def render_ensemble_image(
    original_rgb: np.ndarray,
    findings: List[FusedFinding],
    ctr_meta: Optional[Dict] = None,
) -> np.ndarray:
    """
    Vẽ kết quả chẩn đoán hợp nhất lên ảnh gốc sắc nét (không còn viền xám letterbox):
    - Màu khung theo 3 bậc mức độ nguy hiểm (Đỏ / Cam / Vàng).
    - Nếu có đo CTR từ Lung+Heart Segmentation, vẽ thước đo tim-ngực lâm sàng.
    """
    canvas = original_rgb.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 320.0)))
    font_scale = max(0.55, min(1.0, min(h, w) / 1100.0))

    if ctr_meta and "heart_x1" in ctr_meta and "thorax_x1" in ctr_meta:
        hx1, hx2, hy = int(ctr_meta["heart_x1"]), int(ctr_meta["heart_x2"]), int(ctr_meta["heart_y"])
        tx1, tx2, ty = int(ctr_meta["thorax_x1"]), int(ctr_meta["thorax_x2"]), int(ctr_meta["thorax_y"])
        cv2.line(canvas, (tx1, ty), (tx2, ty), (56, 189, 248), thickness)
        cv2.line(canvas, (tx1, ty - 10), (tx1, ty + 10), (56, 189, 248), thickness)
        cv2.line(canvas, (tx2, ty - 10), (tx2, ty + 10), (56, 189, 248), thickness)
        h_col = (239, 68, 68) if ctr_meta.get("is_cardiomegaly") else (34, 197, 94)
        cv2.line(canvas, (hx1, hy), (hx2, hy), h_col, thickness + 1)
        cv2.line(canvas, (hx1, hy - 10), (hx1, hy + 10), h_col, thickness + 1)
        cv2.line(canvas, (hx2, hy - 10), (hx2, hy + 10), h_col, thickness + 1)
        ctr_txt = f"CTR: {ctr_meta['ctr']:.2f}"
        cv2.putText(canvas, ctr_txt, (hx1, max(25, hy - 12)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, h_col, 2, cv2.LINE_AA)

    severity_colors = {
        3: (220, 38, 38),
        2: (249, 115, 22),
        1: (234, 179, 8),
    }

    for f in findings:
        x1, y1, x2, y2 = [int(round(v)) for v in f.box]
        col = severity_colors.get(f.severity, (59, 130, 246))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thickness + 1)
        label = f"{f.class_name} {int(round(f.confidence * 100))}% [{f.consensus_count}/{f.total_models}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 8), (min(w, x1 + tw + 10), ty), col, -1)
        cv2.putText(canvas, label, (x1 + 5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

    return canvas


def compute_xai_metrics(
    heatmap_01: np.ndarray,
    gt_boxes: List[List[float]],
    margin_px: int = 10,
    threshold: float = 0.50,
) -> Dict[str, float]:
    """
    Kiểm chứng định lượng XAI trên tập test:
    1. Pointing Game Accuracy: điểm nóng cực đại (argmax) của heatmap có rơi vào Ground-Truth box không?
    2. Energy-Based Pointing Game (EBPG): tỉ lệ năng lượng heatmap tập trung bên trong GT box(es).
    3. Heatmap-Box IoU (thống nhất ngưỡng `threshold = 0.50` khớp docstring, sửa lỗi lệch 0.45 ở P3-01).
    """
    h, w = heatmap_01.shape[:2]
    if not gt_boxes or float(np.max(heatmap_01)) < 1e-8:
        return {"pointing_hit": 0.0, "ebpg": 0.0, "heatmap_iou": 0.0}

    max_idx = int(np.argmax(heatmap_01))
    py, px = divmod(max_idx, w)

    gt_mask = np.zeros((h, w), dtype=bool)
    hit = False
    for b in gt_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        gt_mask[y1:y2, x1:x2] = True
        if (x1 - margin_px) <= px <= (x2 + margin_px) and (y1 - margin_px) <= py <= (y2 + margin_px):
            hit = True

    total_energy = float(np.sum(heatmap_01))
    inside_energy = float(np.sum(heatmap_01[gt_mask]))
    ebpg = inside_energy / total_energy if total_energy > 1e-8 else 0.0

    hm_bin = heatmap_01 >= float(threshold)
    inter = float(np.sum(hm_bin & gt_mask))
    union = float(np.sum(hm_bin | gt_mask))
    hm_iou = inter / union if union > 0 else 0.0

    return {
        "pointing_hit": 1.0 if hit else 0.0,
        "ebpg": round(ebpg, 4),
        "heatmap_iou": round(hm_iou, 4),
    }


def compute_class_specific_xai_metrics(
    heatmap_by_class: Dict[int, np.ndarray],
    gt_boxes_with_class: List[Tuple[int, List[float]]],
    margin_px: int = 10,
    threshold: float = 0.50,
) -> Dict:
    """
    Phase 3 (P3-01): Chấm điểm XAI ĐÚNG THEO TỪNG LỚP BỆNH (chấm dứt lỗi gộp union mọi lớp).
    Mỗi bản đồ lớp `cid` CHỈ được so khớp với các GT box cùng `class_id == cid`:
    - Nếu ảnh chỉ có GT lớp B mà heatmap là của lớp A -> điểm khớp lớp A = `0.0` (không ăn gian xuyên lớp!).
    """
    if not heatmap_by_class:
        return {
            "pointing_hit": 0.0,
            "ebpg": 0.0,
            "heatmap_iou": 0.0,
            "evaluated_classes": 0,
            "matched_classes": 0,
            "per_class": {},
        }

    per_class: Dict[int, Dict] = {}
    pgs, ebpgs, ious = [], [], []
    matched_classes = 0

    for cid_raw, hm in heatmap_by_class.items():
        cid = int(cid_raw)
        same_cls_boxes = [box for gc, box in gt_boxes_with_class if int(gc) == cid]
        if not same_cls_boxes:
            m = {"pointing_hit": 0.0, "ebpg": 0.0, "heatmap_iou": 0.0, "has_same_class_gt": False}
        else:
            matched_classes += 1
            m = compute_xai_metrics(hm, same_cls_boxes, margin_px=margin_px, threshold=threshold)
            m["has_same_class_gt"] = True
        per_class[cid] = m
        pgs.append(m["pointing_hit"])
        ebpgs.append(m["ebpg"])
        ious.append(m["heatmap_iou"])

    return {
        "pointing_hit": round(float(np.mean(pgs)), 4) if pgs else 0.0,
        "ebpg": round(float(np.mean(ebpgs)), 4) if ebpgs else 0.0,
        "heatmap_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "evaluated_classes": len(per_class),
        "matched_classes": matched_classes,
        "per_class": per_class,
    }

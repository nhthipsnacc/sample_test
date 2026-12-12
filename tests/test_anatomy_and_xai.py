import io
import os
import re
from pathlib import Path

import numpy as np
import pydicom
import pytest
import torch
import torch.nn as nn
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    generate_uid,
)
from werkzeug.datastructures import FileStorage

os.environ["SKIP_MODEL_LOAD"] = "1"

from core.anatomy import (
    AnatomyAnalyzer,
    get_ctr_thresholds,
    letterbox_gray_square,
    unletterbox_mask,
)
from core.dicom_security import (
    PHI_TAG_KEYWORDS,
    _ensure_transfer_syntax,
    deidentify_dicom_file,
    render_dicom_window_png,
    validate_uploaded_medical_file,
)
from core.ensemble import FusedFinding
from core.preprocess import PreprocessedImage, preprocess_medical_image
from core.xai import (
    _capture_detection_gradcam_single,
    _cosine_similarity_maps,
    _extract_model_boxes_and_scores,
    _score_batch_target_classes,
    compute_class_specific_xai_metrics,
    compute_insertion_deletion_auc,
    generate_detection_gradcam,
    run_weight_randomization_sanity_check,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Lightweight deterministic neural-network stubs for CPU unit/integration tests
# ---------------------------------------------------------------------------


class _DualLesionCNNStub(nn.Module):
    """Lightweight CNN detector stub mapping spatial features directly to [1, 4+nc, N] anchors."""

    def __init__(self, nc: int = 9, img_size: int = 64):
        super().__init__()
        self.img_size = img_size
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.head = nn.Conv2d(8, 4 + nc, kernel_size=1)
        self.head.f = [1]  # point _find_feature_layers to self.relu
        self.model = nn.Sequential(self.conv, self.relu, self.head)

    def forward(self, x: torch.Tensor):
        feat = self.model[1](self.model[0](x))  # [B, 8, H, W]
        raw = self.model[2](feat)  # [B, 4+nc, H, W]
        b, _, h, w = raw.shape
        stride_x = float(self.img_size) / float(w)
        stride_y = float(self.img_size) / float(h)

        gy, gx = torch.meshgrid(
            torch.arange(h, device=x.device, dtype=torch.float32),
            torch.arange(w, device=x.device, dtype=torch.float32),
            indexing="ij",
        )
        cx = ((gx + 0.5) * stride_x).reshape(1, 1, h * w).expand(b, -1, -1)
        cy = ((gy + 0.5) * stride_y).reshape(1, 1, h * w).expand(b, -1, -1)
        bw = torch.full_like(cx, 12.0)
        bh = torch.full_like(cy, 12.0)
        boxes = torch.cat([cx, cy, bw, bh], dim=1)  # [B, 4, N]
        cls_scores = torch.sigmoid(raw[:, 4:, :, :].reshape(b, -1, h * w))
        out = torch.cat([boxes, cls_scores], dim=1)  # [B, 4+nc, N]
        return (out,)


class _AIFILayerStub(nn.Module):
    """Named 'AIFI' so run_weight_randomization_sanity_check detects the transformer encoder block."""

    def __init__(self, channels: int = 8):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _RTDETRDecoderStub(nn.Module):
    """Outputs Ultralytics-style (y_e2e, (dec_bboxes, dec_scores, None, None, None))."""

    def __init__(self, channels: int = 8, nc: int = 9, num_queries: int = 300):
        super().__init__()
        self.nc = nc
        self.num_queries = num_queries
        self.f = [1]  # point _find_feature_layers(..., is_rtdetr=True) to _AIFILayerStub
        self.cls_proj = nn.Conv2d(channels, nc, kernel_size=1)
        with torch.no_grad():
            self.cls_proj.weight.fill_(0.5)
            self.cls_proj.bias.fill_(0.2)

    def forward(self, feat: torch.Tensor):
        b, _, h, w = feat.shape
        # Pool to fixed 16x16 = 256 grid cells, then pad to 300 queries
        pooled = torch.nn.functional.adaptive_avg_pool2d(feat, (16, 16))
        logits_map = self.cls_proj(pooled)  # [B, nc, 16, 16]
        q_scores_256 = logits_map.flatten(2).transpose(1, 2)  # [B, 256, nc]

        gy, gx = torch.meshgrid(
            (torch.arange(16, device=feat.device, dtype=torch.float32) + 0.5) / 16.0,
            (torch.arange(16, device=feat.device, dtype=torch.float32) + 0.5) / 16.0,
            indexing="ij",
        )
        grid_cx = gx.reshape(-1)
        grid_cy = gy.reshape(-1)
        grid_wh = torch.full_like(grid_cx, 0.25)
        q_boxes_256 = torch.stack([grid_cx, grid_cy, grid_wh, grid_wh], dim=-1)  # [256, 4]

        pad_n = self.num_queries - 256
        pad_boxes = torch.tensor([[0.5, 0.5, 0.1, 0.1]], device=feat.device).expand(pad_n, 4)
        q_boxes = torch.cat([q_boxes_256, pad_boxes], dim=0).unsqueeze(0).expand(b, -1, -1)  # [B, 300, 4]

        pad_scores = q_scores_256[:, :pad_n, :] * 0.0 - 4.0
        q_scores = torch.cat([q_scores_256, pad_scores], dim=1)  # [B, 300, nc]

        dec_bboxes = q_boxes.unsqueeze(0)  # [1, B, 300, 4]
        dec_scores = q_scores.unsqueeze(0)  # [1, B, 300, nc]

        probs = torch.sigmoid(q_scores)
        max_conf, max_cls = probs.max(dim=-1, keepdim=True)
        y_e2e = torch.cat([q_boxes, max_conf, max_cls.float()], dim=-1)  # [B, 300, 6]
        return y_e2e, (dec_bboxes, dec_scores, None, None, None)


class _RTDETRStubNet(nn.Module):
    def __init__(self, nc: int = 9):
        super().__init__()
        stem = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            stem[0].weight.fill_(0.25)
            stem[0].bias.fill_(0.1)
        aifi = _AIFILayerStub(channels=8)
        with torch.no_grad():
            aifi.conv.weight.fill_(0.15)
            aifi.conv.bias.fill_(0.1)
        decoder = _RTDETRDecoderStub(channels=8, nc=nc)
        self.model = nn.Sequential(stem, aifi, decoder)

    def forward(self, x: torch.Tensor):
        f0 = self.model[0](x)
        f1 = self.model[1](f0)
        return self.model[2](f1)


class _StubModelWrapper:
    def __init__(self, nn_model: nn.Module):
        self.model = nn_model


class _StubEngine:
    def __init__(self, models_with_meta):
        import threading

        self._lock = threading.Lock()
        self.is_ready = True
        self.device_str = "cpu"
        self.use_fp16 = False
        self.use_cuda = False
        self.vram_strategy = "none"
        self._models = models_with_meta
        self.loaded_model_keys = list(models_with_meta.keys())

    def get_model_for_xai(self, key: str):
        return self._models.get(key, (None, {}))


def _make_dicom_bytes(
    *,
    with_preamble: bool,
    implicit_vr: bool,
    little_endian: bool = True,
    strip_file_meta: bool = False,
    include_phi: bool = True,
) -> bytes:
    ds = FileDataset(None, {}, file_meta=FileMetaDataset(), preamble=(b"\0" * 128) if with_preamble else None)
    ds.is_little_endian = little_endian
    ds.is_implicit_VR = implicit_vr
    ds.SOPClassUID = pydicom.uid.ComputedRadiographyImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.Modality = "DX"
    ds.BodyPartExamined = "CHEST"
    ds.ViewPosition = "PA"
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelSpacing = [0.15, 0.15]
    ds.SamplesPerPixel = 1
    ds.Rows = 64
    ds.Columns = 64
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.WindowCenter = 2048
    ds.WindowWidth = 4096

    yy, xx = np.mgrid[0:64, 0:64]
    arr = (400 + ((xx * 37 + yy * 53) % 3200)).astype(np.uint16)
    ds.PixelData = arr.tobytes()

    if include_phi:
        ds.PatientName = "TRAN^VAN^TEST"
        ds.PatientID = "PAT-NO-PREAMBLE-01"
        ds.InstitutionName = "Test Clinic PHI"
        ds.ReferringPhysicianName = "BS^ANONYMIZE"
        ds.add_new((0x0011, 0x1010), "LO", "VENDOR_PRIVATE_PHI")

    if not strip_file_meta:
        ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        if implicit_vr:
            ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
        elif not little_endian:
            ds.file_meta.TransferSyntaxUID = ExplicitVRBigEndian
        else:
            ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    else:
        ds.file_meta = FileMetaDataset()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=with_preamble)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Tests 1-8 per SPEC.md §3 M3
# ---------------------------------------------------------------------------


def test_pspnet_letterbox_aspect_preservation_and_unletterbox_recovery():
    # 1. Landscape (400, 800) -> 512x512
    land = np.full((400, 800), 120.0, dtype=np.float32)
    canvas_l, meta_l = letterbox_gray_square(land, target_size=512, fill_value=0.0)
    assert canvas_l.shape == (512, 512)
    assert meta_l["scale"] == pytest.approx(512.0 / 800.0)
    assert (meta_l["new_w"], meta_l["new_h"]) == (512, 256)
    assert (meta_l["pad_x"], meta_l["pad_y"]) == (0, 128)
    assert float(np.max(canvas_l[:128, :])) == 0.0
    assert float(np.max(canvas_l[384:, :])) == 0.0

    # Place a square prob region inside content area of padded 512x512 and recover exact orig coords
    prob_l = np.zeros((512, 512), dtype=np.float32)
    # In orig (800w x 400h): x in [200, 400) -> [128, 256), y in [100, 200) -> 128 + [64, 128) = [192, 256)
    prob_l[192:256, 128:256] = 0.9
    mask_l = unletterbox_mask(prob_l, meta_l, threshold=0.5)
    assert mask_l.shape == (400, 800)
    assert mask_l.dtype == bool
    ys, xs = np.where(mask_l)
    assert abs(int(xs.min()) - 200) <= 2 and abs(int(xs.max()) - 399) <= 2
    assert abs(int(ys.min()) - 100) <= 2 and abs(int(ys.max()) - 199) <= 2

    # 2. Portrait (800, 400) -> 512x512
    port = np.full((800, 400), 180.0, dtype=np.float32)
    canvas_p, meta_p = letterbox_gray_square(port, target_size=512, fill_value=0.0)
    assert canvas_p.shape == (512, 512)
    assert meta_p["scale"] == pytest.approx(512.0 / 800.0)
    assert (meta_p["new_w"], meta_p["new_h"]) == (256, 512)
    assert (meta_p["pad_x"], meta_p["pad_y"]) == (128, 0)
    assert float(np.max(canvas_p[:, :128])) == 0.0
    assert float(np.max(canvas_p[:, 384:])) == 0.0

    # Binary uint8 mask unletterbox
    bin_p = np.zeros((512, 512), dtype=np.uint8)
    # In orig (400w x 800h): x in [100, 200) -> 128+[64, 128)=[192, 256), y in [200, 400) -> [128, 256)
    bin_p[128:256, 192:256] = 1
    mask_p = unletterbox_mask(bin_p, meta_p)
    assert mask_p.shape == (800, 400)
    ys_p, xs_p = np.where(mask_p)
    assert abs(int(xs_p.min()) - 100) <= 2 and abs(int(xs_p.max()) - 199) <= 2
    assert abs(int(ys_p.min()) - 200) <= 2 and abs(int(ys_p.max()) - 399) <= 2


def test_ctr_computation_thresholds_largest_component_and_bounds():
    pa_thr, ap_thr = get_ctr_thresholds()
    assert pa_thr == pytest.approx(0.50)
    assert ap_thr == pytest.approx(0.55)

    # Synthetic 512x512 lung & heart masks (thorax span 60..449 = 389 px, heart span 160..359 = 199 px -> ~0.512)
    right_lung = np.zeros((512, 512), dtype=bool)
    left_lung = np.zeros((512, 512), dtype=bool)
    heart = np.zeros((512, 512), dtype=bool)

    right_lung[80:420, 60:230] = True
    left_lung[80:420, 280:450] = True
    heart[180:380, 160:360] = True

    # Add small outlier noise islands that _largest_component must discard
    heart[10:20, 10:20] = True
    left_lung[490:500, 490:500] = True

    ctr_pa, meta_pa = AnatomyAnalyzer._compute_ctr_from_masks(
        heart, left_lung, right_lung, view_position="PA"
    )
    assert ctr_pa is not None
    assert ctr_pa == pytest.approx(199.0 / 389.0, abs=0.01)
    assert meta_pa["threshold"] == pytest.approx(0.50)
    assert meta_pa["is_cardiomegaly"] is True

    ctr_ap, meta_ap = AnatomyAnalyzer._compute_ctr_from_masks(
        heart, left_lung, right_lung, view_position="AP"
    )
    assert ctr_ap == pytest.approx(ctr_pa, abs=1e-4)
    assert meta_ap["threshold"] == pytest.approx(0.55)
    assert meta_ap["is_cardiomegaly"] is False

    # Physiological bounds rejection: < 0.20 and > 0.90
    tiny_heart = np.zeros((512, 512), dtype=bool)
    tiny_heart[180:380, 220:250] = True  # width 29 / 389 ~= 0.075 < 0.20
    assert AnatomyAnalyzer._compute_ctr_from_masks(tiny_heart, left_lung, right_lung) == (None, {})

    giant_heart = np.zeros((512, 512), dtype=bool)
    giant_heart[180:380, 65:445] = True  # width 379 / 389 ~= 0.974 > 0.90
    assert AnatomyAnalyzer._compute_ctr_from_masks(giant_heart, left_lung, right_lung) == (None, {})


def test_class_specific_xai_metrics_rejects_cross_class_overlap():
    hm_a = np.zeros((100, 100), dtype=np.float32)
    hm_a[20:60, 20:60] = 1.0

    # Heatmap of class 1 overlapping GT box of class 7 -> must score 0.0 (no cross-class cheating)
    cross_res = compute_class_specific_xai_metrics(
        heatmap_by_class={1: hm_a},
        gt_boxes_with_class=[(7, [20.0, 20.0, 60.0, 60.0])],
        threshold=0.50,
    )
    assert cross_res["evaluated_classes"] == 1
    assert cross_res["matched_classes"] == 0
    assert cross_res["pointing_hit"] == 0.0
    assert cross_res["ebpg"] == 0.0
    assert cross_res["heatmap_iou"] == 0.0
    assert cross_res["per_class"][1]["has_same_class_gt"] is False

    # Same-class match -> hit=1.0, ebpg=1.0, high IoU
    same_res = compute_class_specific_xai_metrics(
        heatmap_by_class={1: hm_a},
        gt_boxes_with_class=[(1, [20.0, 20.0, 60.0, 60.0]), (7, [70.0, 70.0, 95.0, 95.0])],
        threshold=0.50,
    )
    assert same_res["matched_classes"] == 1
    assert same_res["pointing_hit"] == 1.0
    assert same_res["ebpg"] == 1.0
    assert same_res["heatmap_iou"] >= 0.9
    assert same_res["per_class"][1]["has_same_class_gt"] is True


def test_per_instance_same_class_xai_separation():
    torch.manual_seed(42)
    stub_engine = _StubEngine({"stub_cnn": (_StubModelWrapper(_DualLesionCNNStub(nc=9, img_size=64)), {"family": "cnn"})})

    # Structured 64x64 image with distinct patterns in top-left and bottom-right
    rng = np.random.default_rng(7)
    img = rng.integers(30, 220, (64, 64, 3), dtype=np.uint8)
    lb_meta = {
        "orig_w": 64,
        "orig_h": 64,
        "target_size": 64,
        "scale": 1.0,
        "pad_x": 0,
        "pad_y": 0,
        "new_w": 64,
        "new_h": 64,
    }
    prep = PreprocessedImage(
        original_rgb=img,
        clahe_rgb=img,
        model_input_bgr=img,
        letterbox_meta=lb_meta,
    )

    # Two spatially separated findings of the SAME class_id=4
    f1 = FusedFinding(
        class_id=4,
        class_name="Nodule/Mass",
        class_name_vi="Nốt phổi",
        confidence=0.88,
        box=[4.0, 4.0, 20.0, 20.0],
        consensus_count=1,
        total_models=1,
        contributing_models=["stub_cnn"],
        contributing_families=["cnn"],
        severity=2,
    )
    f2 = FusedFinding(
        class_id=4,
        class_name="Nodule/Mass",
        class_name_vi="Nốt phổi",
        confidence=0.84,
        box=[44.0, 44.0, 60.0, 60.0],
        consensus_count=1,
        total_models=1,
        contributing_models=["stub_cnn"],
        contributing_families=["cnn"],
        severity=2,
    )

    out = generate_detection_gradcam(
        stub_engine,
        prep,
        [f1, f2],
        method="hirescam",
        include_per_class=True,
    )
    per_f = out["per_finding_gradcam"]
    assert len(per_f) == 2
    assert float(np.max(per_f[0])) > 0.0 and float(np.max(per_f[1])) > 0.0
    cos_sim = _cosine_similarity_maps(per_f[0], per_f[1])
    assert cos_sim < 0.90, f"Expected per-instance maps to separate (<0.90), got {cos_sim:.4f}"


def test_rtdetr_cxcywh_to_xyxy_and_gradcam_generation():
    net = _RTDETRStubNet(nc=9)
    wrapper = _StubModelWrapper(net)

    # 1. Verify _extract_model_boxes_and_scores converts normalized cxcywh -> pixel xyxy accurately
    y_e2e = torch.zeros((1, 300, 6), dtype=torch.float32)
    dec_bboxes = torch.zeros((1, 1, 300, 4), dtype=torch.float32)
    dec_scores = torch.zeros((1, 1, 300, 9), dtype=torch.float32)
    dec_bboxes[0, 0, 0] = torch.tensor([0.25, 0.25, 0.25, 0.25])  # at target_size=64 -> [8, 8, 24, 24]
    dec_scores[0, 0, 0, 1] = 3.5

    boxes_xyxy, scores, kind = _extract_model_boxes_and_scores(
        (y_e2e, (dec_bboxes, dec_scores, None, None, None)),
        target_size=64,
        is_rtdetr=True,
    )
    assert kind == "rtdetr_raw"
    assert boxes_xyxy is not None and boxes_xyxy.shape == (300, 4)
    assert scores is not None and scores.shape == (300, 9)
    assert torch.allclose(boxes_xyxy[0], torch.tensor([8.0, 8.0, 24.0, 24.0]), atol=1e-4)

    # 2. Verify _capture_detection_gradcam_single(..., is_rtdetr=True) generates aligned non-zero heatmap
    rng = np.random.default_rng(11)
    bgr = rng.integers(40, 220, (64, 64, 3), dtype=np.uint8)
    lb_meta = {
        "orig_w": 80,
        "orig_h": 60,
        "target_size": 64,
        "scale": 0.8,
        "pad_x": 0,
        "pad_y": 8,
        "new_w": 64,
        "new_h": 48,
    }
    hm = _capture_detection_gradcam_single(
        ultralytics_model=wrapper,
        bgr_1024=bgr,
        lb_meta=lb_meta,
        target_class_ids=[1],
        is_rtdetr=True,
        method="hirescam",
        device_str="cpu",
        use_fp16=False,
        target_box_orig=[10.0, 10.0, 35.0, 30.0],
    )
    assert hm is not None
    assert hm.shape == (60, 80)
    assert float(np.min(hm)) >= 0.0
    assert float(np.max(hm)) <= 1.0001
    assert float(np.max(hm)) > 0.0


def test_rtdetr_batch_scoring_insertion_deletion_and_sanity_weight_restoration():
    torch.manual_seed(99)
    net = _RTDETRStubNet(nc=9)
    with torch.no_grad():
        net.model[1].bn.running_mean.fill_(0.42)
        net.model[1].bn.running_var.fill_(1.37)
    net.eval()
    wrapper = _StubModelWrapper(net)

    # Snapshot every parameter & buffer before any checks
    orig_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    # 1. Batch target-class scoring (batch_size=2, non-zero)
    batch = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    batch_scores = _score_batch_target_classes(net, batch, target_class_ids=[1], is_rtdetr=True)
    assert len(batch_scores) == 2
    assert all(0.0 < s <= 1.0 for s in batch_scores)

    # 2. Insertion/Deletion AUC (is_rtdetr=True)
    bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    bgr[12:44, 12:44] = 230  # strong high-contrast lesion pattern so unblurred > blurred
    lb_meta = {
        "orig_w": 64,
        "orig_h": 64,
        "target_size": 64,
        "scale": 1.0,
        "pad_x": 0,
        "pad_y": 0,
        "new_w": 64,
        "new_h": 64,
    }
    hm = _capture_detection_gradcam_single(
        ultralytics_model=wrapper,
        bgr_1024=bgr,
        lb_meta=lb_meta,
        target_class_ids=[1],
        is_rtdetr=True,
        method="hirescam",
        device_str="cpu",
        use_fp16=False,
        target_box_orig=[12.0, 12.0, 44.0, 44.0],
    )
    assert hm is not None and float(np.max(hm)) > 0.0

    faith = compute_insertion_deletion_auc(
        ultralytics_model=wrapper,
        bgr_1024=bgr,
        lb_meta=lb_meta,
        heatmap_orig=hm,
        target_class_ids=[1],
        is_rtdetr=True,
        device_str="cpu",
        use_fp16=False,
        n_steps=4,
        batch_size=2,
        grid_size=8,
    )
    assert faith["insertion_auc"] > 0.0
    assert faith["deletion_auc"] > 0.0

    # 3. Weight-randomization sanity check + bit-for-bit restoration in finally:
    sanity = run_weight_randomization_sanity_check(
        ultralytics_model=wrapper,
        bgr_1024=bgr,
        lb_meta=lb_meta,
        target_class_ids=[1],
        gt_boxes=[[12.0, 12.0, 44.0, 44.0]],
        is_rtdetr=True,
        method="hirescam",
        device_str="cpu",
        use_fp16=False,
        target_box_orig=[12.0, 12.0, 44.0, 44.0],
    )
    assert sanity["valid"] is True
    for key in ("cosine_sim_orig_vs_rand", "spearman_orig_vs_rand", "pointing_drop", "ebpg_drop"):
        assert key in sanity

    after_state = net.state_dict()
    assert set(after_state.keys()) == set(orig_state.keys())
    for k in orig_state:
        assert torch.equal(after_state[k], orig_state[k]), f"Tensor '{k}' was not restored bit-for-bit!"


def test_preambleless_dicom_transfer_syntax_and_e2e_security_preprocess(tmp_path):
    # Direct unit check of _ensure_transfer_syntax on Implicit VR LE, Explicit VR LE, Explicit VR BE
    for is_imp, is_le, expected_uid in (
        (True, True, ImplicitVRLittleEndian),
        (False, True, ExplicitVRLittleEndian),
        (False, False, ExplicitVRBigEndian),
    ):
        ds_bare = Dataset()
        ds_bare.is_implicit_VR = is_imp
        ds_bare.is_little_endian = is_le
        _ensure_transfer_syntax(ds_bare)
        assert ds_bare.file_meta.TransferSyntaxUID == expected_uid
        assert ds_bare.file_meta.MediaStorageSOPClassUID
        assert ds_bare.file_meta.MediaStorageSOPInstanceUID

    # End-to-end preamble-less DICOM pipeline for both Implicit VR LE and Explicit VR LE with stripped file_meta
    for label, implicit_vr in (("implicit_le", True), ("explicit_le", False)):
        raw_bytes = _make_dicom_bytes(
            with_preamble=False,
            implicit_vr=implicit_vr,
            little_endian=True,
            strip_file_meta=True,
            include_phi=True,
        )
        assert not (len(raw_bytes) >= 132 and raw_bytes[128:132] == b"DICM")

        fs = FileStorage(stream=io.BytesIO(raw_bytes), filename=f"nopreamble_{label}.dcm")
        ok, err, meta = validate_uploaded_medical_file(fs)
        assert ok is True, f"{label} validation failed: {err}"
        assert meta["is_dicom"] is True
        assert meta["has_dicm_preamble"] is False

        dirty_path = tmp_path / f"dirty_{label}.dcm"
        clean_path = tmp_path / f"clean_{label}.dcm"
        dirty_path.write_bytes(raw_bytes)

        deid_info = deidentify_dicom_file(str(dirty_path), str(clean_path))
        assert "PatientName" in deid_info["removed_tags"]
        assert any(t.startswith("PrivateTags(") for t in deid_info["removed_tags"])

        ds_clean = pydicom.dcmread(str(clean_path), force=True)
        for kw in PHI_TAG_KEYWORDS:
            assert kw not in ds_clean, f"{label}: PHI tag '{kw}' remained after de-identification"
        assert sum(1 for elem in ds_clean if elem.tag.is_private) == 0

        png_bytes = render_dicom_window_png(str(clean_path), wc=2048, ww=3000)
        assert png_bytes.startswith(b"\x89PNG")

        prep = preprocess_medical_image(str(clean_path), apply_clahe=True)
        assert prep.dicom_meta["is_dicom"] is True
        assert prep.model_input_bgr.shape == (1024, 1024, 3)


def test_offline_templates_zero_external_urls_and_sample_dicom_phi_clean():
    # 1. Verify 0 http:// or https:// URLs in templates/
    templates_dir = REPO_ROOT / "templates"
    html_files = sorted(templates_dir.glob("*.html"))
    assert len(html_files) > 0
    url_pattern = re.compile(r"https?://", re.IGNORECASE)
    offending = []
    for path in html_files:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if url_pattern.search(line):
                offending.append(f"{path.name}:{lineno}: {line.strip()}")
    assert offending == [], f"External URLs found in templates: {offending}"

    # 2. Verify 0 PHI tags & 0 private tags in data/demo_cases/sample_cardiomegaly_PA.dcm
    sample_dcm = REPO_ROOT / "data" / "demo_cases" / "sample_cardiomegaly_PA.dcm"
    assert sample_dcm.is_file(), f"Missing demo DICOM: {sample_dcm}"
    ds = pydicom.dcmread(str(sample_dcm), stop_before_pixels=True, force=True)
    for kw in PHI_TAG_KEYWORDS:
        assert kw not in ds, f"PHI tag '{kw}' found in sample_cardiomegaly_PA.dcm"
    private_count = sum(1 for elem in ds if elem.tag.is_private)
    assert private_count == 0, f"Found {private_count} private tags in sample_cardiomegaly_PA.dcm"

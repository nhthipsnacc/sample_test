import numpy as np
import torch
import torch.nn as nn

from core.xai import _capture_detection_gradcam_single, compute_xai_metrics


class _TinyDetectNet(nn.Module):
    """Mô hình giả lập nhẹ cấu trúc Detect head [1, 4+nc, N] để unit test luồng backward Grad-CAM/HiResCAM."""
    def __init__(self, nc: int = 9):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.head = nn.Conv2d(16, 4 + nc, kernel_size=1)
        # Bọc dưới self.model như Ultralytics
        self.model = nn.Sequential(self.conv, nn.ReLU(), self.head)

    def forward(self, x):
        f = self.model[1](self.model[0](x))
        out = self.model[2](f)  # [1, 13, H, W]
        b, c, h, w = out.shape
        return (torch.sigmoid(out.reshape(b, c, h * w)),)


class _DummyWrapper:
    def __init__(self):
        self.model = _TinyDetectNet()


def test_gradcam_and_hirescam_produce_valid_heatmaps():
    wrapper = _DummyWrapper()
    bgr = np.random.randint(30, 220, (64, 64, 3), dtype=np.uint8)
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
    for method in ("gradcam", "hirescam"):
        hm = _capture_detection_gradcam_single(
            ultralytics_model=wrapper,
            bgr_1024=bgr,
            lb_meta=lb_meta,
            target_class_ids=[7],
            is_rtdetr=False,
            method=method,
            device_str="cpu",
            use_fp16=False,
        )
        assert hm is not None
        assert hm.shape == (60, 80)
        assert float(np.min(hm)) >= 0.0
        assert float(np.max(hm)) <= 1.0001
        assert float(np.max(hm)) > 0.0


def test_xai_pointing_game_and_ebpg_metrics():
    hm = np.zeros((100, 100), dtype=np.float32)
    hm[30:50, 40:60] = 1.0
    m = compute_xai_metrics(hm, [[35, 25, 65, 55]])
    assert m["pointing_hit"] == 1.0
    assert m["ebpg"] == 1.0
    assert m["heatmap_iou"] > 0.4


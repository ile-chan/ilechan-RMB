from __future__ import annotations
import numpy as np, torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from torch.nn import functional as F

# Keep CUDA reference features comparable to the float32 CPU/mobile export.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def tensor(rgb, size):
    import cv2

    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(
        ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy()
    )


def classifier(pretrained=True):
    m = mobilenet_v3_small(
        weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    )
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 3)
    return m


class LocalFeatures(nn.Module):
    """MobileNet local descriptor candidate; NOT standard PatchCore."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.features = mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        ).features[:9]

    def forward(self, x):
        low = None
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 3:
                low = x
        x = F.interpolate(x, size=low.shape[-2:], mode="bilinear", align_corners=False)
        result = torch.cat([F.avg_pool2d(low, 3, 1, 1), F.avg_pool2d(x, 3, 1, 1)], 1)
        return F.normalize(result, p=2, dim=1, eps=1e-12)


def nearest_scores(features, bank, chunk=256):
    """Chunk both query and bank: no unbounded pairwise distance matrix."""
    a = np.asarray(features, np.float32)
    b = np.asarray(bank, np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or not len(b):
        raise ValueError("Invalid bank or feature shape")
    result = np.empty(len(a), np.float32)
    for start in range(0, len(a), chunk):
        q = a[start : start + chunk]
        best = np.full(len(q), np.inf, np.float32)
        for j in range(0, len(b), chunk):
            ref = b[j : j + chunk]
            dist = np.maximum(
                (q * q).sum(1)[:, None] + (ref * ref).sum(1)[None, :] - 2 * q @ ref.T, 0
            )
            best = np.minimum(best, dist.min(1))
        result[start : start + len(q)] = np.sqrt(best)
    return result


def feature_matrix(model, rgb, size, device):
    with torch.inference_mode():
        f = model(tensor(rgb, size).unsqueeze(0).to(device))[0].cpu().numpy()
    c, h, w = f.shape
    return f.transpose(1, 2, 0).reshape(h * w, c), (h, w)

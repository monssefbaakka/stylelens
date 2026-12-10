"""Versioned visual-search profile: image-only descriptors with weighted cosine."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stylelens.visual import color_signature, fuse

PROFILE_NAME = "stylelens_visual_v1"

# Frozen after validation. A different profile requires a new name and reindex.
PROFILE = (("mobile", 0.36), ("res18", 0.54), ("color", 0.10))

ALIAS = {"mobile": "mobilenet_v3_large", "eff": "efficientnet_b0", "res18": "resnet18"}

class VisualProfile(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        from stylelens.embeddings import build_model
        model_ids = dict.fromkeys(ALIAS[k]
                                  for k, w in PROFILE if w > 0 and k != "color")
        self.backbones = nn.ModuleDict({k: build_model(k, pretrained) for k in model_ids})

    @torch.inference_mode()
    def encode_pil(self, images, image_size, device):
        from stylelens.embeddings import make_transform
        tf = make_transform(image_size)
        blocks = []
        weights = []
        for key, w in PROFILE:
            if w <= 1e-12:
                continue
            if key == "color":
                block = np.stack([color_signature(image) for image in images])
            else:
                model = self.backbones[ALIAS[key]]
                x = torch.stack([tf(image) for image in images]).to(device)
                block = F.normalize(model(x).flatten(1).float(), dim=1).cpu().numpy()
            blocks.append(block)
            weights.append(w)
        return fuse(blocks, weights)

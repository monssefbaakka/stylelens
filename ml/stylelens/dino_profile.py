"""DINOv2-S plus a bounded colour descriptor (416 dimensions)."""
from __future__ import annotations

import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stylelens.visual import color_signature, fuse
from stylelens.visual_profile import VisualProfile

NAME = "stylelens_dino_v2"
REPOSITORY = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINO_SIZE = 168


class DinoProfile(VisualProfile):
    def __init__(self):
        nn.Module.__init__(self)
        from transformers import Dinov2Model

        local = os.environ.get("DINO_MODEL_DIR")
        options = {"local_files_only": True} if local else {"revision": REVISION}
        self.encoder = Dinov2Model.from_pretrained(local or REPOSITORY, **options).eval()

    @torch.inference_mode()
    def encode_pil(self, images, image_size, device):
        from stylelens.embeddings import make_transform

        if image_size != DINO_SIZE:
            raise ValueError(f"{NAME} requires {DINO_SIZE}px for a compatible catalogue")
        transform = make_transform(image_size)
        batch = torch.stack([transform(image) for image in images]).to(device)
        visual = F.normalize(self.encoder(pixel_values=batch).last_hidden_state[:, 0].float(), dim=1).cpu().numpy()
        colour = np.stack([color_signature(image) for image in images])
        return fuse((visual, colour), (.9, .1))

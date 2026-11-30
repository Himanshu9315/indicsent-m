"""Image encoder (ViT / CLIP vision / ResNet-50) and image-only classifier.

Every encoder returns:
  pooled  [B, D]     global feature (CLS token or pooled CNN map, projected to D=768 for ResNet)
  tokens  [B, N, D]  patch tokens (ViT patches or the 7x7 ResNet grid, projected)
  spatial [B, N, C]  raw patch features used for Grad-CAM (grid is sqrt(N) x sqrt(N))
"""
from __future__ import annotations

import torch
from torch import nn

from src.utils import attn_implementation


class ImageEncoder(nn.Module):
    def __init__(self, name: str = "google/vit-base-patch16-224-in21k", proj_dim: int = 768):
        super().__init__()
        self.name = name
        self.kind = "cnn" if "resnet" in name.lower() else ("clip" if "clip" in name.lower() else "vit")
        self._cam_src: torch.Tensor | None = None
        self.keep_spatial_grad = False  # set by explain.py for Grad-CAM
        if self.kind == "cnn":
            import timm

            self.model = timm.create_model(name, pretrained=True, num_classes=0, global_pool="")
            c = self.model.num_features
            self.proj = nn.Linear(c, proj_dim)
            self.out_dim = proj_dim
        else:
            if self.kind == "clip":
                from transformers import CLIPVisionModel

                self.model = CLIPVisionModel.from_pretrained(name, attn_implementation=attn_implementation())
            else:
                from transformers import ViTModel

                self.model = ViTModel.from_pretrained(name, add_pooling_layer=False, attn_implementation=attn_implementation())
            self.out_dim = self.model.config.hidden_size

    @property
    def blocks(self) -> nn.ModuleList | list:
        if self.kind == "cnn":
            return [self.model.layer1, self.model.layer2, self.model.layer3, self.model.layer4]
        if self.kind == "clip":
            return self.model.vision_model.encoder.layers
        return self.model.encoder.layer

    def cam_activations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(activations, gradients) as [B, N, C] patch grids for Grad-CAM, after a backward pass."""
        a, g = self._cam_src, self._cam_src.grad
        if self.kind == "cnn":
            return a.flatten(2).transpose(1, 2), g.flatten(2).transpose(1, 2)
        return a[:, 1:], g[:, 1:]  # drop CLS

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.kind == "cnn":
            fmap = self.model.forward_features(pixel_values)  # [B, C, H, W]
            cam_src = fmap
            spatial = fmap.flatten(2).transpose(1, 2)  # [B, HW, C]
            tokens = self.proj(spatial)
            pooled = self.proj(fmap.mean(dim=(2, 3)))
        else:
            out = self.model(pixel_values=pixel_values, output_hidden_states=self.keep_spatial_grad)
            h = out.last_hidden_state
            pooled, tokens = h[:, 0], h[:, 1:]
            # For Grad-CAM use the input to the last block: the final CLS token attends to it,
            # whereas the final patch tokens do not feed CLS-only heads.
            cam_src = out.hidden_states[-2] if self.keep_spatial_grad else h
            spatial = tokens
        if self.keep_spatial_grad and cam_src.requires_grad:
            cam_src.retain_grad()  # retain on the tensor the forward pass actually uses
        self._cam_src = cam_src
        return {"pooled": pooled, "tokens": tokens, "spatial": spatial}


class ImageClassifier(nn.Module):
    modalities = ("image",)

    def __init__(self, encoder: ImageEncoder, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.image_encoder = encoder
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.out_dim, num_classes))

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None) -> torch.Tensor:
        return self.head(self.image_encoder(pixel_values)["pooled"])

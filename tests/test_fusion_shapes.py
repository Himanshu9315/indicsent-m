"""Fusion heads on random features: no model downloads needed."""
import torch

from src.models.fusion import ConcatFusion, CrossAttentionFusion, LateFusion, MultimodalModel

B, L, N, D = 4, 16, 49, 768


def feats():
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[:, 10:] = False
    t = {"pooled": torch.randn(B, D), "tokens": torch.randn(B, L, D), "mask": mask}
    v = {"pooled": torch.randn(B, D), "tokens": torch.randn(B, N, D)}
    return t, v


def test_concat():
    assert ConcatFusion(D)(*feats()).shape == (B, 3)


def test_cross_attention():
    out = CrossAttentionFusion(D, heads=8)(*feats())
    assert out.shape == (B, 3) and torch.isfinite(out).all()


def test_late_average_and_learned():
    for mode in ("average", "learned"):
        f = LateFusion(D, D, mode=mode)
        assert f(*feats()).shape == (B, 3)
        assert f.weight_logits.requires_grad == (mode == "learned")


class _Enc(torch.nn.Module):
    def __init__(self, out):
        super().__init__()
        self.out = out

    def forward(self, *args):
        return self.out


def test_multimodal_wrapper_backward():
    t, v = feats()
    model = MultimodalModel(_Enc(t), _Enc(v), CrossAttentionFusion(D))
    logits = model(input_ids=None, attention_mask=None, pixel_values=None)
    logits.sum().backward()
    assert logits.shape == (B, 3)

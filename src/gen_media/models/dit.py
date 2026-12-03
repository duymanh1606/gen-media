import torch
import torch.nn as nn
from einops import rearrange
from .layers import DiTBlock, TimestepEmbedder, modulate

class DiT(nn.Module):
    def __init__(self, img_size=32, patch=2, in_ch=3, dim=384, depth=12, heads=6, num_classes=10):
        super().__init__()
        self.patch, self.in_ch, self.num_classes = patch, in_ch, num_classes
        self.x_embed = nn.Conv2d(in_ch, dim, patch, patch)
        self.pos = nn.Parameter(torch.randn(1, (img_size // patch) ** 2, dim) * 0.02)
        self.t_embed = TimestepEmbedder(dim)
        self.y_embed = nn.Embedding(num_classes + 1, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.final = nn.Linear(dim, patch * patch * in_ch)
        for m in (self.final_adaLN[-1], self.final):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, t, y):
        H, W = x.shape[-2:]
        h = rearrange(self.x_embed(x), "b d h w -> b (h w) d") + self.pos
        c = self.t_embed(t) + self.y_embed(y)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        h = self.final(modulate(self.final_norm(h), shift, scale))
        p = self.patch
        return rearrange(h, "b (hh ww) (p q c) -> b c (hh p) (ww q)", hh=H // p, ww=W // p, p=p, q=p)
import torch.nn as nn
from natten.functional import na2d

class LocalSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size=3):
        super().__init__()

        if num_heads < 1 or dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads.")

        if window_size < 1 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd number.")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.scale = self.head_dim ** -0.5

        self.norm = nn.LayerNorm(dim, eps=1e-8)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, height, width):
        batch, num_patches, dim = x.shape
        if num_patches != height * width:
            raise ValueError("N must equal height * width.")

        # NATTEN cần Q, K, V có shape [B, H, W, heads, head_dim].
        qkv = self.qkv(self.norm(x)).reshape(
            batch, height, width, 3, self.num_heads, self.head_dim
        )
        q, k, v = qkv.unbind(dim=3)

        out = na2d(
            q, k, v,
            kernel_size=self.window_size,
            stride=1,
            dilation=1,
            is_causal=False,
            scale=self.scale,
        )
        return self.proj(out.reshape(batch, num_patches, dim))

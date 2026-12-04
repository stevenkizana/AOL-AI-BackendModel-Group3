"""BiLSTM + Attention Pooling classifier over skeleton feature sequences (SIGNLY ADR-003).

Input : x [B, T, D] (T=48, D=318: landmark 2 tangan + 7 titik pose tubuh atas + velocity)
Output: (logits [B, C], embedding [B, E]) dengan C = 43 kelas kata + 1 kelas `none`.
"""
from __future__ import annotations

import torch
from torch import nn


class SignBiLSTM(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        hidden: int = 128,
        layers: int = 2,
        embed_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        # Standardisasi input (diisi dari data latih dan ikut diekspor ke ONNX).
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sigma", torch.ones(in_dim))
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            hidden * 2,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden * 2, 1)
        self.embed = nn.Sequential(
            nn.Linear(hidden * 4, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(embed_dim, n_classes)

    def set_normalization(self, mu: torch.Tensor, sigma: torch.Tensor) -> None:
        self.mu.copy_(mu)
        self.sigma.copy_(torch.clamp(sigma, min=1e-3))

    def forward(self, x: torch.Tensor):
        """x [B, T, D] -> (logits [B, C], embedding [B, E])."""
        x = (x - self.mu) / self.sigma
        h, _ = self.lstm(self.proj(x))                      # [B, T, 2H]
        w = torch.softmax(self.attn(h).squeeze(-1), dim=1)  # [B, T]
        attn_pool = (h * w.unsqueeze(-1)).sum(1)
        mean_pool = h.mean(1)
        e = self.embed(torch.cat([attn_pool, mean_pool], dim=-1))
        return self.head(e), e

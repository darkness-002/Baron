"""PyTorch 2-channel Convolutional Autoencoder (CAE) for frame + motion diff."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAutoencoder2Ch(nn.Module):
    """Lightweight 2-channel CAE taking (B, 2, H, W) -> reconstructed (B, 2, H, W).

    Channel 0: Normalized grayscale frame I_t in [0, 1].
    Channel 1: Normalized absolute frame difference |I_t - I_{t-1}| in [0, 1].
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 32,
        latent_dim: int = 128,
        input_size: tuple[int, int] = (128, 128),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_size[0] % 32 != 0 or input_size[1] % 32 != 0:
            raise ValueError(f"input_size must be divisible by 32, got {input_size}")

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.latent_dim = latent_dim
        self.input_size = input_size
        bottleneck_h = input_size[0] // 32
        bottleneck_w = input_size[1] // 32

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c4, c4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c4),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.to_latent = nn.Sequential(
            nn.Conv2d(c4, latent_dim, kernel_size=(bottleneck_h, bottleneck_w), stride=1, padding=0),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
        )

        self.from_latent = nn.Sequential(
            nn.ConvTranspose2d(
                latent_dim, c4, kernel_size=(bottleneck_h, bottleneck_w), stride=1, padding=0
            ),
            nn.BatchNorm2d(c4),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c4, c4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(c4, c3, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(c1, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.to_latent(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z)


def build_model(cfg: dict[str, Any]) -> ConvAutoencoder2Ch:
    """Instantiate ConvAutoencoder2Ch from the global configuration dictionary."""
    m_cfg = cfg.get("model", {})
    input_size = tuple(int(v) for v in m_cfg.get("input_size", [128, 128]))
    return ConvAutoencoder2Ch(
        in_channels=int(m_cfg.get("in_channels", 2)),
        base_channels=int(m_cfg.get("base_channels", 32)),
        latent_dim=int(m_cfg.get("latent_dim", 128)),
        input_size=(input_size[0], input_size[1]),
        dropout=float(m_cfg.get("dropout", 0.0)),
    )


def compute_reconstruction_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = "mse",
) -> torch.Tensor:
    """Compute scalar reconstruction loss for training."""
    if loss_type == "l1_mse":
        return 0.5 * F.mse_loss(recon, target) + 0.5 * F.l1_loss(recon, target)
    return F.mse_loss(recon, target)

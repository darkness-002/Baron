"""PyTorch training and evaluation loops for the 2-channel CAE."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.model.cae import ConvAutoencoder2Ch, compute_reconstruction_loss


def train_one_epoch(
    model: ConvAutoencoder2Ch,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
    loss_type: str = "mse",
    global_params: list[torch.Tensor] | None = None,
    proximal_mu: float = 0.0,
) -> float:
    """Train the CAE for one epoch; optionally applies FedProx proximal term."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x, _ in dataloader:
        x = x.to(device)
        optimizer.zero_grad(set_to_none=True)
        recon = model(x)
        loss = compute_reconstruction_loss(recon, x, loss_type=loss_type)

        if proximal_mu > 0.0 and global_params is not None:
            prox_term = torch.tensor(0.0, device=device)
            for local_p, global_p in zip(model.parameters(), global_params):
                prox_term = prox_term + torch.sum((local_p - global_p) ** 2)
            loss = loss + 0.5 * proximal_mu * prox_term

        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

    return total_loss / max(1, total_samples)


@torch.no_grad()
def evaluate_reconstruction_loss(
    model: ConvAutoencoder2Ch,
    dataloader: DataLoader,
    device: str = "cpu",
    loss_type: str = "mse",
) -> float:
    """Compute average reconstruction loss over a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    for x, _ in dataloader:
        x = x.to(device)
        recon = model(x)
        loss = compute_reconstruction_loss(recon, x, loss_type=loss_type)
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

    return total_loss / max(1, total_samples)


@torch.no_grad()
def predict_reconstructions(
    model: ConvAutoencoder2Ch,
    samples: np.ndarray,
    batch_size: int = 32,
    device: str = "cpu",
) -> np.ndarray:
    """Run batched PyTorch reconstruction on (N, 2, H, W) numpy samples."""
    model.eval()
    outputs: list[np.ndarray] = []
    for start in range(0, len(samples), batch_size):
        batch = torch.from_numpy(samples[start : start + batch_size]).to(device)
        recon = model(batch).cpu().numpy()
        outputs.append(recon)
    if not outputs:
        return np.empty_like(samples)
    return np.concatenate(outputs, axis=0)


def fit_model(
    model: ConvAutoencoder2Ch,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    cfg: dict[str, Any],
    device: str = "cpu",
    epochs: int | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, list[float]]:
    """Train model end-to-end with Adam + CosineAnnealingLR and optional checkpointing."""
    t_cfg = cfg.get("training", {})
    m_cfg = cfg.get("model", {})
    num_epochs = int(epochs if epochs is not None else t_cfg.get("epochs", 20))
    lr = float(t_cfg.get("learning_rate", 1e-3))
    wd = float(t_cfg.get("weight_decay", 1e-5))
    loss_type = str(m_cfg.get("loss", "mse"))
    patience = int(t_cfg.get("early_stopping_patience", 5))

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, num_epochs)
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    no_improve = 0

    for _epoch in range(num_epochs):
        tr_loss = train_one_epoch(
            model, train_loader, optimizer, device=device, loss_type=loss_type
        )
        history["train_loss"].append(tr_loss)
        scheduler.step()

        if val_loader is not None and len(val_loader) > 0:
            va_loss = evaluate_reconstruction_loss(
                model, val_loader, device=device, loss_type=loss_type
            )
            history["val_loss"].append(va_loss)
            if va_loss < best_val:
                best_val = va_loss
                no_improve = 0
                if checkpoint_path is not None:
                    ckpt = Path(checkpoint_path)
                    ckpt.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), ckpt)
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
        elif checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt)

    return history

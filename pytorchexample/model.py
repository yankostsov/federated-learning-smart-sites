"""Model architecture and local training/evaluation utilities.

Framing note: in this project each Flower "client" stands in for one
*site* in a portfolio of buildings, branches, or plants. Every site
trains this model on its own local data and only ever shares the
resulting weights (never the raw data) with the server.

This file is shared by all three algorithms compared in the project:

- FedAvg: call ``train_epoch`` with no extra keyword arguments.
- FedProx: pass ``prox_mu > 0`` and ``global_params`` (the weights the
  site received from the server at the start of the round) so the loss
  gets a proximal penalty ``(mu/2) * ||w - w_global||^2`` that discourages
  the local model from drifting far from the shared one.
- SCAFFOLD: pass ``scaffold_c_local`` and ``scaffold_c_global`` (the
  site's own control variate and the server's global control variate,
  both lists of tensors matching ``self.parameters()``) so each
  gradient is corrected as ``grad <- grad - c_local + c_global`` before
  the optimizer step.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


class CustomFashionModel(nn.Module):
    """FashionMNIST classifier + local utilities for federated learning.

    - forward(): inference
    - train_epoch(): one local training epoch (plain, FedProx- or
      SCAFFOLD-corrected depending on the arguments passed)
    - test_epoch(): one local evaluation epoch
    - get_model_parameters() / set_model_parameters(): exchange weights
      with the server as list[np.ndarray]
    """

    def __init__(self) -> None:
        super().__init__()
        # Recommended CNN baseline from the course spec.
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def train_epoch(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        *,
        prox_mu: float = 0.0,
        global_params: Optional[List[torch.Tensor]] = None,
        scaffold_c_local: Optional[List[torch.Tensor]] = None,
        scaffold_c_global: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[float, float]:
        """Run one local training epoch over ``train_loader``.

        Returns (avg_loss, accuracy) for this epoch. ``avg_loss`` is the
        *task* loss (cross-entropy), reported without the FedProx penalty
        added back in, so loss curves stay comparable across algorithms.
        """
        self.train()
        self.to(device)

        use_prox = prox_mu > 0 and global_params is not None
        use_scaffold = scaffold_c_local is not None and scaffold_c_global is not None

        total_task_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = self(images)
            task_loss = criterion(outputs, labels)
            loss = task_loss

            if use_prox:
                prox_term = torch.zeros((), device=device)
                for w, w_global in zip(self.parameters(), global_params):
                    prox_term = prox_term + torch.sum((w - w_global.to(device)) ** 2)
                loss = loss + (prox_mu / 2.0) * prox_term

            loss.backward()

            if use_scaffold:
                # w <- w - eta * (grad - c_local + c_global)
                # i.e. correct the gradient itself before optimizer.step().
                with torch.no_grad():
                    for p, c_local, c_global in zip(
                        self.parameters(), scaffold_c_local, scaffold_c_global
                    ):
                        if p.grad is not None:
                            p.grad.add_(c_global.to(device) - c_local.to(device))

            optimizer.step()

            batch_size = images.size(0)
            total_task_loss += task_loss.item() * batch_size
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

        avg_loss = total_task_loss / total_samples
        accuracy = total_correct / total_samples
        return avg_loss, accuracy

    @torch.no_grad()
    def test_epoch(
        self,
        test_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> Tuple[float, float]:
        """Run one local evaluation epoch over ``test_loader``."""
        self.eval()
        self.to(device)

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = self(images)
            loss = criterion(outputs, labels)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        return avg_loss, accuracy

    def get_model_parameters(self) -> List[np.ndarray]:
        """Export parameters in a deterministic order (state_dict order)."""
        return [val.detach().cpu().numpy() for _, val in self.state_dict().items()]

    def set_model_parameters(self, params: List[np.ndarray]) -> None:
        """Load parameters back. ``params`` must match the order and
        shapes produced by ``get_model_parameters()``."""
        state_dict_keys = list(self.state_dict().keys())
        new_state_dict = {
            key: torch.tensor(val) for key, val in zip(state_dict_keys, params)
        }
        self.load_state_dict(new_state_dict, strict=True)


if __name__ == "__main__":
    # Quick shape sanity check — run with `python model.py` (needs torch
    # installed, no Flower/data required).
    model = CustomFashionModel()
    dummy = torch.randn(4, 1, 28, 28)
    out = model(dummy)
    assert out.shape == (4, 10), f"unexpected output shape: {out.shape}"
    params = model.get_model_parameters()
    model.set_model_parameters(params)
    print(f"OK — forward pass shape {tuple(out.shape)}, {len(params)} parameter tensors.")

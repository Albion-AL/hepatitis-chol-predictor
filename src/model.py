"""
model.py — Архитектуры полносвязных нейронных сетей для задачи регрессии.

Модели:
  FNN_Large — 3 скрытых слоя (128 → 64 → 32 → 1)
  FNN_Small — 2 скрытых слоя (64 → 32 → 1)
"""

import torch
import torch.nn as nn


class FNN_Large(nn.Module):
    """
    Большая FNN с тремя скрытыми слоями.

    Архитектура: input → 128 (ReLU) → 64 (ReLU) → 32 (ReLU) → 1

    Args:
        input_dim (int): Размерность входного вектора признаков.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FNN_Small(nn.Module):
    """
    Упрощённая FNN с двумя скрытыми слоями.

    Архитектура: input → 64 (ReLU) → 32 (ReLU) → 1

    Args:
        input_dim (int): Размерность входного вектора признаков.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

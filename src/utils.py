"""
utils.py — Утилиты для обучения, оценки и визуализации моделей.
"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, r2_score


# ────────────────────────────────────────────────────────────
# Обучение
# ────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> float:
    """Одна эпоха обучения. Возвращает средний MSE loss."""
    model.train()
    total_loss = 0.0
    total_n    = 0
    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(Xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(yb)
        total_n    += len(yb)
    return total_loss / total_n


def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> float:
    """Валидационный MSE loss."""
    model.eval()
    total_loss = 0.0
    total_n    = 0
    with torch.no_grad():
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            pred = model(Xb)
            loss = criterion(pred, yb)
            total_loss += loss.item() * len(yb)
            total_n    += len(yb)
    return total_loss / total_n


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 100,
    lr: float = 1e-3,
    optimizer_name: str = "Adam",
    device: str = "cpu",
    verbose_every: int = 20,
) -> dict[str, list[float]]:
    """
    Полный цикл обучения модели.

    Returns:
        history — словарь с ключами 'train_loss', 'val_loss'.
    """
    criterion = nn.MSELoss()
    if optimizer_name == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Неизвестный оптимизатор: {optimizer_name}")

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        t_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        v_loss = evaluate_loss(model, val_loader, criterion, device)
        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        if epoch % verbose_every == 0:
            print(f"Epoch {epoch:3d}/{epochs} | train MSE: {t_loss:.4f} | val MSE: {v_loss:.4f}")

    return history


# ────────────────────────────────────────────────────────────
# Метрики
# ────────────────────────────────────────────────────────────

def evaluate_metrics(
    model: nn.Module,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: str = "cpu",
    repeats: int = 50,
) -> dict[str, float]:
    """
    Вычисляет MSE, MAE, R² и FPS на валидационной выборке.

    Args:
        model:   Обученная PyTorch-модель.
        X_val:   Валидационные признаки (numpy float32).
        y_val:   Истинные значения (numpy float32).
        device:  'cpu' или 'cuda'.
        repeats: Количество повторов для измерения FPS.

    Returns:
        Словарь с ключами 'MSE', 'MAE', 'R2', 'FPS'.
    """
    model.eval()
    X_t = torch.tensor(X_val, dtype=torch.float32).to(device)

    # Прогрев
    with torch.no_grad():
        _ = model(X_t)

    # FPS
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeats):
            y_pred_t = model(X_t)
    elapsed = time.perf_counter() - start
    fps = (len(X_val) * repeats) / elapsed

    y_pred = y_pred_t.cpu().numpy()
    mse = float(np.mean((y_val - y_pred) ** 2))
    mae = float(mean_absolute_error(y_val, y_pred))
    r2  = float(r2_score(y_val, y_pred))

    return {"MSE": mse, "MAE": mae, "R2": r2, "FPS": fps}


def predict_single(
    model: nn.Module,
    features: np.ndarray,
    device: str = "cpu",
) -> float:
    """
    Предсказание для одного образца.

    Args:
        features: 1D numpy-массив признаков (уже предобработанных).

    Returns:
        Предсказанное значение CHOL (float).
    """
    model.eval()
    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(x)
    return float(pred.cpu().item())

"""
dataset.py — Загрузка и предобработка датасета Hepatitis C.

Шаги предобработки:
  1. Удаление лишнего индексного столбца
  2. Заполнение пропусков медианой внутри каждой категории
  3. Feature engineering: возраст → возрастные группы
  4. One-Hot Encoding категориальных признаков
  5. Стандартизация непрерывных признаков (StandardScaler)
  6. Разбивка train/val

Также содержит PyTorch Dataset-класс для DataLoader.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ────────────────────────────────────────────────────────────
# Константы
# ────────────────────────────────────────────────────────────

KAGGLE_DATASET = "fedesoriano/hepatitis-c-dataset"
CSV_NAME       = "HepatitisCdata.csv"
TARGET_COL     = "CHOL"
DROP_COLS      = ["Unnamed: 0", TARGET_COL]
CONT_COLS      = ["ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CREA", "GGT", "PROT"]
CAT_COLS       = ["Category", "Age", "Sex"]
AGE_BINS       = [0, 18, 25, 40, 60, 200]
AGE_LABELS     = ["<18", "18-25", "25-40", "40-60", "60+"]


# ────────────────────────────────────────────────────────────
# Основная функция
# ────────────────────────────────────────────────────────────

def load_and_preprocess(
    csv_path: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Загружает датасет Hepatitis C и выполняет полную предобработку.

    Args:
        csv_path:     Путь к CSV-файлу. Если None — скачивается с Kaggle через kagglehub.
        test_size:    Доля валидационной выборки (по умолчанию 0.2).
        random_state: Зерно генератора случайных чисел.

    Returns:
        X_train, X_val, y_train, y_val — numpy-массивы float32.
        scaler — обученный StandardScaler (нужен для обратного преобразования).
    """
    df = _load_csv(csv_path)
    df, target = _preprocess(df)
    X_train, X_val, y_train, y_val, scaler = _split_and_scale(df, target, test_size, random_state)
    return X_train, X_val, y_train, y_val, scaler


# ────────────────────────────────────────────────────────────
# Вспомогательные функции
# ────────────────────────────────────────────────────────────

def _load_csv(csv_path: str | None) -> pd.DataFrame:
    if csv_path and os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    try:
        import kagglehub
        path = kagglehub.dataset_download(KAGGLE_DATASET)
        return pd.read_csv(os.path.join(path, CSV_NAME))
    except Exception as e:
        raise RuntimeError(
            f"Не удалось загрузить датасет. Передайте csv_path вручную.\nОригинальная ошибка: {e}"
        )


def _preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # 1. Целевой признак и удаление лишних столбцов
    target = df[TARGET_COL].copy()
    df = df.drop(columns=DROP_COLS, errors="ignore")

    # 2. Заполнение пропусков медианой внутри Category
    cols_with_na = [c for c in df.columns if df[c].isna().sum() > 0]
    for col in cols_with_na:
        df[col] = df.groupby("Category")[col].transform(
            lambda x: x.fillna(x.median())
        )
    target = target.fillna(target.median())

    # 3. Feature engineering: возраст → группы
    df["Age"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)

    # 4. One-Hot Encoding
    df = pd.get_dummies(df, columns=CAT_COLS, drop_first=False)

    # Приводим bool → int
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    return df, target


def _split_and_scale(
    df: pd.DataFrame,
    target: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    X = df.values.astype(np.float32)
    y = target.values.astype(np.float32)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Масштабируем только непрерывные признаки
    # (они идут первыми в df — первые len(CONT_COLS) столбцов)
    scaler = StandardScaler()
    n = len(CONT_COLS)
    X_train[:, :n] = scaler.fit_transform(X_train[:, :n])
    X_val[:, :n]   = scaler.transform(X_val[:, :n])

    return X_train, X_val, y_train, y_val, scaler


# ────────────────────────────────────────────────────────────
# PyTorch Dataset
# ────────────────────────────────────────────────────────────

class RegressionDataset(Dataset):
    """PyTorch Dataset для задачи регрессии."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]
